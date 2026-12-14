import Claim

/-!
# The helpers of the program, and the translation's body

`attn_fwd_inner_k` is `_attn_fwd_inner` inlined with a continuation (the helper is inlined at each
call). `body_gen` says that the translation (`Translated`) is the program written out below, which
calls it twice.
-/

namespace Claims.AttnFwd

open TVA

set_option linter.unusedVariables false in
/-- `_maybe_make_tensor_desc` (source lines 168–173), inlined at each call. Every covered launch
passes a host `TensorDescriptor` (`warp_specialize = False`), so line 170's
`isinstance(desc_or_ptr, tl.tensor_descriptor)`, which Python evaluates at compile time, is
true: the front end visits only line 171, which returns the descriptor; lines
172–173 are never visited. -/
def maybe_make_tensor_desc (desc_or_ptr : TensorDesc .f16) (shape : List I32) (strides : List I64)
    (block_shape : Shape) : Prog (TensorDesc .f16) :=
  pure desc_or_ptr

/-- The `tl.dot` configuration of lines 73 and 103: `float16` operands into `float32`, no
`input_precision` (the default `tf32`, which Triton ignores for `float16` operands) and no
`max_num_imprecise_acc` (`0`). -/
def cfg16 : DotCfg := { a := .f16, b := .f16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

/-- `_attn_fwd_inner` (source lines 47–110), inlined at each call (a `@triton.jit` helper is
inlined, so the code after the call is its continuation `k`, as `attn_fwd_inner_k` has it; `attn_fwd_inner`
below is the same with `k = pure`), with `dtype = tl.float16` (the only value `_attn_fwd` passes on covered launches, line
187), `IS_HOPPER = True` (the H200) and the call's `STAGE`. `offs_m`, `offs_n` and `N_CTX` are
annotated `tl.constexpr` but receive tensors (`_attn_fwd`'s `int32` blocks and its runtime `int32`
`N_CTX`), which they hold (an annotation on a helper's parameter changes nothing). `qk_scale` is the
`float32` scalar of line 219. `BLOCK_M`, `HEAD_DIM`, `BLOCK_N`, `STAGE` are compile-time values
(Lean parameters); `warp_specialize` (`False` on every covered launch) is used only as `tl.range`'s
scheduling keyword (line 69) and in line 87's condition, whose `not IS_HOPPER` is false, so the
model has no parameter for it. -/
def attn_fwd_inner_k {α : Type} {BLOCK_M HEAD_DIM BLOCK_N : Nat}
    (acc : Tensor [BLOCK_M, HEAD_DIM] F32) (l_i m_i : Tensor [BLOCK_M] F32)
    (q : Tensor [BLOCK_M, HEAD_DIM] F16) (desc_k desc_v : TensorDesc .f16)
    (offset_y start_m : I32) (qk_scale : F32) (STAGE : Int)
    (offs_m : Tensor [BLOCK_M] I32) (offs_n : Tensor [BLOCK_N] I32) (N_CTX : I32)
    (k : Tensor [BLOCK_M, HEAD_DIM] F32 × Tensor [BLOCK_M] F32 × Tensor [BLOCK_M] F32 → Prog α) :
    Prog α := do
  -- lines 55–62: a compile-time `if` on `STAGE`; a Python `0` assigned to `lo` holds the `int32`
  -- `+0`; `start_m * BLOCK_M` and `(start_m + 1) * BLOCK_M` are `int32` (the constexprs built in
  -- `int32`), wrapping; line 59's hint checks `lo` where it is defined (line 58)
  let (lo, hi) ← if STAGE = 1 then
      pure ((IntV.ofInt 0 : I32), start_m * (IntV.ofNat BLOCK_M : I32))
    else if STAGE = 2 then do
      let lo := start_m * (IntV.ofNat BLOCK_M : I32)
      let hi := (start_m + (IntV.ofInt 1 : I32)) * (IntV.ofNat BLOCK_M : I32)
      let lo ← tl.multiple_of1 lo BLOCK_M
      pure (lo, hi)
    else
      pure ((IntV.ofInt 0 : I32), N_CTX)
  -- line 63
  let offsetk_y := offset_y + lo
  -- lines 64–67: `dtype == tl.float8e5` is false (compile time): line 67
  let offsetv_y := offset_y + lo
  -- line 69: `tl.range(lo, hi, BLOCK_N)` with `int32` bounds and step (the constexpr), an `int32`
  -- induction variable; the loop carries `acc`, `l_i`, `m_i`, `offsetk_y`, `offsetv_y`
  let (acc, l_i, m_i, _offsetk_y, _offsetv_y) ← tl.forRange lo hi (IntV.ofNat BLOCK_N : I32)
      (acc, l_i, m_i, offsetk_y, offsetv_y) fun start_n (acc, l_i, m_i, offsetk_y, offsetv_y) => do
    -- line 70: a hint on the induction variable, which has no effect (not modelled)
    -- line 72: the `[BLOCK_N, HEAD_DIM]` block at `[offsetk_y, 0]` (the Python `0` an `int32`),
    -- transposed
    let k : Tensor [HEAD_DIM, BLOCK_N] F16 :=
      (← tl.desc_load (bs := [BLOCK_N, HEAD_DIM]) desc_k [offsetk_y, (IntV.ofInt 0 : I32)]).trans
    -- line 73: `tl.dot(q, k)` with no accumulator: the zero `float32` accumulator
    let qk ← tl.dot cfg16 q k (tl.zeros [BLOCK_M, BLOCK_N] .f32)
    -- lines 74–81: a compile-time `if` on `STAGE`
    let (qk, m_ij) ← if STAGE = 2 then do
        -- line 75: `offs_m[:, None] >= start_n + offs_n[None, :]`, `int32`, signed, broadcast to
        -- `[BLOCK_M, BLOCK_N]`
        let mask := (start_n + offs_n.row BLOCK_M).le (offs_m.col BLOCK_N)
        -- line 76: `qk * qk_scale + tl.where(mask, 0, -1.0e6)`: an addition the product feeds
        -- (`tl.mul_add`); the values of `tl.where` are built in its `float32` dtype (`+0` and
        -- `float32(-1e6)`)
        let qk ← tl.mul_add qk (bc qk_scale)
          (Tensor.where_ mask (bc (FloatV.litF32 (FloatV.ofPat 0)))
            (bc (FloatV.litF32 (FloatV.ofPat 0xC12E848000000000))))
        -- line 77: the row maximum of the `float32` block (no widening), then `tl.maximum`
        let m_ij ← tl.maximum m_i (← tl.max1 true qk)
        -- line 78: `qk = qk - m_ij[:, None]`: no product feeds it (the IEEE `-`)
        let qk ← tl.sub qk (m_ij.col BLOCK_N)
        pure (qk, m_ij)
      else do
        -- line 80: the row maximum times the scalar (an IEEE product: it feeds `tl.maximum`)
        let m_ij ← tl.maximum m_i (← tl.mul (← tl.max1 true qk) (bc qk_scale))
        -- line 81: `qk * qk_scale - m_ij[:, None]`: a subtraction the product feeds (`tl.subc`)
        let qk ← tl.subc (← tl.mul qk (bc qk_scale)) (m_ij.col BLOCK_N)
        pure (qk, m_ij)
    -- line 82
    let p ← tl.exp2 qk
    -- line 84: the IEEE `-` (no product feeds it), then `tl.math.exp2`
    let alpha ← tl.exp2 (← tl.sub m_i m_ij)
    -- line 85: `tl.sum(p, 1)` of a block that is not a product: IEEE additions
    let l_ij ← tl.sum1 p
    -- lines 87–95: `not IS_HOPPER` is false (compile time): line 95, the IEEE product
    let acc ← tl.mul acc (alpha.col HEAD_DIM)
    -- lines 97–100: `dtype == tl.float8e5` is false: line 100, the `[BLOCK_N, HEAD_DIM]` block
    let v ← tl.desc_load (bs := [BLOCK_N, HEAD_DIM]) desc_v [offsetv_y, (IntV.ofInt 0 : I32)]
    -- line 101: `float32` to `float16`, rounded to nearest even
    let p : Tensor [BLOCK_M, BLOCK_N] F16 ← tl.cvt p
    -- line 103: `tl.dot(p, v, acc)`
    let acc ← tl.dot cfg16 p v acc
    -- line 106: `l_i * alpha + l_ij`: an addition the product feeds (`tl.mul_add`)
    let l_i ← tl.mul_add l_i alpha l_ij
    -- line 107
    let m_i := m_ij
    -- lines 108–109: `int32` additions of the constexpr (built in `int32`)
    let offsetk_y := offsetk_y + (IntV.ofNat BLOCK_N : I32)
    let offsetv_y := offsetv_y + (IntV.ofNat BLOCK_N : I32)
    pure (acc, l_i, m_i, offsetk_y, offsetv_y)
  -- line 110: the helper returns `(acc, l_i, m_i)` to the code after the call, here `k`
  k (acc, l_i, m_i)

/-- `attn_fwd_inner_k` with the trivial continuation: the helper as a program returning
`(acc, l_i, m_i)`. -/
def attn_fwd_inner {BLOCK_M HEAD_DIM BLOCK_N : Nat}
    (acc : Tensor [BLOCK_M, HEAD_DIM] F32) (l_i m_i : Tensor [BLOCK_M] F32)
    (q : Tensor [BLOCK_M, HEAD_DIM] F16) (desc_k desc_v : TensorDesc .f16)
    (offset_y start_m : I32) (qk_scale : F32) (STAGE : Int)
    (offs_m : Tensor [BLOCK_M] I32) (offs_n : Tensor [BLOCK_N] I32) (N_CTX : I32) :
    Prog (Tensor [BLOCK_M, HEAD_DIM] F32 × Tensor [BLOCK_M] F32 × Tensor [BLOCK_M] F32) :=
  attn_fwd_inner_k acc l_i m_i q desc_k desc_v offset_y start_m qk_scale STAGE offs_m offs_n N_CTX pure


set_option maxHeartbeats 2000000 in
/-- The translation's body is the program written out below. -/
theorem body_gen (sm_scale : F32) (M : Ptr .f32) (Z : I32) (H : I32) (desc_q : TensorDesc .f16) (desc_k : TensorDesc .f16) (desc_v : TensorDesc .f16) (desc_o : TensorDesc .f16) (N_CTX : I32) (HEAD_DIM : Nat) (BLOCK_M : Nat) (BLOCK_N : Nat) (STAGE : Nat)
    (ctx : Ctx) :
    (Translated.Claims.AttnFwd.attn_fwd sm_scale M Z H desc_q desc_k desc_v desc_o N_CTX HEAD_DIM BLOCK_M BLOCK_N STAGE).body ctx = (do
      -- line 187: `dtype = tl.float16` (compile time)
      -- line 188: `tl.static_assert(BLOCK_N <= HEAD_DIM)`, a guard (it holds on covered launches)
      tl.static_assert (decide (BLOCK_N ≤ HEAD_DIM))
      -- lines 189–190
      let start_m := tl.program_id ctx 0
      let off_hz := tl.program_id ctx 1
      -- lines 191–192: `int32` `//` and `%` (`tl.idiv`, `tl.irem`; undefined on a zero divisor)
      let off_z := (← tl.idiv (Tensor.scalar off_hz) (Tensor.scalar H)).item
      let off_h := (← tl.irem (Tensor.scalar off_hz) (Tensor.scalar H)).item
      -- line 194: `int32` products (wrapping)
      let y_dim := Z * H * N_CTX
      -- lines 195–206: the four calls, in the source's order (`FP8_OUTPUT` false: line 201)
      let desc_q ← maybe_make_tensor_desc desc_q [y_dim, (IntV.ofNat HEAD_DIM : I32)]
        [(IntV.ofNat HEAD_DIM : I64), (IntV.ofNat 1 : I64)] [BLOCK_M, HEAD_DIM]
      let desc_v ← maybe_make_tensor_desc desc_v [y_dim, (IntV.ofNat HEAD_DIM : I32)]
        [(IntV.ofNat HEAD_DIM : I64), (IntV.ofNat 1 : I64)] [BLOCK_N, HEAD_DIM]
      let desc_k ← maybe_make_tensor_desc desc_k [y_dim, (IntV.ofNat HEAD_DIM : I32)]
        [(IntV.ofNat HEAD_DIM : I64), (IntV.ofNat 1 : I64)] [BLOCK_N, HEAD_DIM]
      let desc_o ← maybe_make_tensor_desc desc_o [y_dim, (IntV.ofNat HEAD_DIM : I32)]
        [(IntV.ofNat HEAD_DIM : I64), (IntV.ofNat 1 : I64)] [BLOCK_M, HEAD_DIM]
      -- lines 208–209: `int32` arithmetic (the constexpr `BLOCK_M` built in `int32`)
      let offset_y := off_z * (N_CTX * H) + off_h * N_CTX
      let qo_offset_y := offset_y + start_m * (IntV.ofNat BLOCK_M : I32)
      -- lines 211–212
      let offs_m := start_m * (IntV.ofNat BLOCK_M : I32) + tl.arange 0 BLOCK_M
      let offs_n := tl.arange 0 BLOCK_N
      -- line 214: `float("inf")` is the Python `+∞`, built in `float32` as an operand of `-`
      let m_i ← tl.sub (tl.zeros [BLOCK_M] .f32) (bc (FloatV.litF32 (FloatV.ofPat 0x7FF0000000000000)))
      -- line 215: `1.0` built in `float32`
      let l_i ← tl.add (tl.zeros [BLOCK_M] .f32) (bc (FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)))
      -- line 216
      let acc := tl.zeros [BLOCK_M, HEAD_DIM] .f32
      -- line 218: the name holds the `float32` scalar
      let qk_scale := sm_scale
      -- line 219: `qk_scale * 1.44269504`, the constant built in `float32` (an IEEE product)
      let qk_scale := (← tl.mul (Tensor.scalar qk_scale)
        (Tensor.scalar (FloatV.litF32 (FloatV.ofPat 0x3FF7154764EE6C2F)))).item
      -- line 221: the `[BLOCK_M, HEAD_DIM]` block at `[qo_offset_y, 0]`
      let q ← tl.desc_load (bs := [BLOCK_M, HEAD_DIM]) desc_q [qo_offset_y, (IntV.ofInt 0 : I32)]
      -- lines 241–245, the code after both helper calls, as the continuation of the second call
      let after : Tensor [BLOCK_M, HEAD_DIM] F32 × Tensor [BLOCK_M] F32 × Tensor [BLOCK_M] F32 →
          Prog Unit := fun (acc, l_i, m_i) => do
        -- line 241: `m_i + tl.math.log2(l_i)`: no product feeds it (the IEEE `+`)
        let m_i ← tl.add m_i (← tl.log2 l_i)
        -- line 242: `float32 / float32`, the platform's division
        let acc ← tl.div acc (l_i.col HEAD_DIM)
        -- line 243: `(M + off_hz * N_CTX) + offs_m`, the `int32` product
        let m_ptrs := M + off_hz * N_CTX + offs_m
        -- line 244: `m_i` is already `float32`, the pointer's dtype
        tl.store m_ptrs m_i
        -- line 245: `acc.to(dtype)`, `float32` to `float16` rounded to nearest even, evaluated before
        -- the store; the block at `[qo_offset_y, 0]`
        let o16 : Tensor [BLOCK_M, HEAD_DIM] F16 ← tl.cvt acc
        tl.desc_store desc_o [qo_offset_y, (IntV.ofInt 0 : I32)] o16
      -- lines 233–239: `STAGE & 2`, the helper with `STAGE = 2`; the code after it is `after`
      let second : Tensor [BLOCK_M, HEAD_DIM] F32 × Tensor [BLOCK_M] F32 × Tensor [BLOCK_M] F32 →
          Prog Unit := fun (acc, l_i, m_i) =>
        if STAGE &&& 2 ≠ 0 then
          attn_fwd_inner_k acc l_i m_i q desc_k desc_v offset_y start_m qk_scale (2 : Int) offs_m offs_n
            N_CTX after
        else after (acc, l_i, m_i)
      -- lines 225–231: `STAGE & 1` is computed at compile time; the helper with `STAGE = 4 - STAGE`;
      -- the code after it is the second call
      if STAGE &&& 1 ≠ 0 then
        attn_fwd_inner_k acc l_i m_i q desc_k desc_v offset_y start_m qk_scale (4 - (STAGE : Int)) offs_m
          offs_n N_CTX second
      else second (acc, l_i, m_i)) := rfl

end Claims.AttnFwd
