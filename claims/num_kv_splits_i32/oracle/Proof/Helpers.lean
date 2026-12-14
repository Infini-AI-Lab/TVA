import Claim

/-!
# The helpers of the program's dtype-generic form, and the translation's body

`seq_lens` may be `int64` or `int32`. The proof reasons about one program of the dtype `dt`,
computing in the signed integer type of its width, `IntV true (wOf dt)`: for `int64` and `int32` that
type is `dt`'s own (`toW dt` and `ofW dt` are the identity there). `body_gen` says that the
translation (`Translated`, at each of its four signatures) is this program.
-/

namespace Claims.NumKvSplits

open TVA

/-! ## Helpers of the transcription

`seq_lens` may be `int64` or `int32`. The model is one function of the dtype `dt`, computing in
the signed integer type of its width, `IntV true (wOf dt)`: for `int64` and `int32` that type is
`dt`'s own (`toW dt` and `ofW dt` are the identity there), so each line computes in the dtype the
source computes in. `Inst.ok` restricts the dtype to these two. -/

/-- The width of the lengths' dtype: `64` for `int64`, `32` otherwise. -/
def wOf : DType → Nat
  | .i64 => 64
  | _ => 32

/-- An element of `seq_lens` as a signed integer of its width (the identity for `int64` and
`int32`; `0` for any other dtype, which no covered launch has). -/
def toW : (dt : DType) → dt.Val → IntV true (wOf dt)
  | .i64, x => x
  | .i32, x => x
  | _, _ => 0

/-- A signed integer of the lengths' width as an element of `seq_lens` (the identity for `int64`
and `int32`). -/
def ofW : (dt : DType) → IntV true (wOf dt) → dt.Val
  | .i64, x => x
  | .i32, x => x
  | dt, _ => dt.ofBits 0

/-- The start of the integer `tl.max` fold: the smallest value of the type, below every element,
so the fold is the maximum of the elements. -/
def wMin (dt : DType) : IntV true (wOf dt) := IntV.ofInt (-2 ^ (wOf dt - 1))

/-- The start of the integer `tl.min` fold: the largest value of the type. -/
def wMax (dt : DType) : IntV true (wOf dt) := IntV.ofInt (2 ^ (wOf dt - 1) - 1)

/-- The `float32` constant Triton builds for the Python float `64.0` (`litF32` of the double
`0x4050000000000000`). -/
def c64 : F32 := FloatV.litF32 (FloatV.ofPat 0x4050000000000000)

/-- The `float32` constant Triton builds for the Python float `1.0` (`litF32` of the double
`0x3FF0000000000000`). -/
def c1 : F32 := FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)

/-- `x.to(tl.int64)` of an `int32` for `int64` lengths (`IntV.cast`, sign-extending); nothing
(`x.to(tl.int32)` of an `int32`) for `int32` lengths (`0` for any other dtype, which no covered
launch has). -/
def ext : (dt : DType) → I32 → IntV true (wOf dt)
  | .i64, x => IntV.cast x
  | .i32, x => x
  | _, _ => 0

/-- `Tensor.castInt` of the lengths' block to `int32` (`.to(tl.int32)`) for `int64` lengths;
nothing for `int32` lengths (`0`s for any other dtype). -/
def narrow {n : Nat} : (dt : DType) → Tensor [n] (IntV true (wOf dt)) → Tensor [n] I32
  | .i64, x => Tensor.castInt x
  | .i32, x => x
  | _, _ => Tensor.full 0


/-- The translation's body at any covered signature (`dt`, with or without `uneven_batch`), as one
program of the dtype `dt`: each of the four translated signatures is this program. -/
theorem body_gen {dt : DType} (MAX_NUM_SEQ : Nat) (num_kv_splits_ptr : Ptr .i32)
    (seq_lens_ptr : Ptr dt) (num_seq num_group num_head num_kv_head max_kv_splits device_core_count : I32)
    (uneven_batch_ptr : Option (Ptr .i32))
    (ctx : Ctx) :
    Translated.Claims.NumKvSplits.get_num_kv_splits_triton_ok (dt := dt) MAX_NUM_SEQ
      num_kv_splits_ptr seq_lens_ptr num_seq num_group num_head num_kv_head max_kv_splits
      device_core_count uneven_batch_ptr →
    (Translated.Claims.NumKvSplits.get_num_kv_splits_triton (dt := dt) MAX_NUM_SEQ
        num_kv_splits_ptr seq_lens_ptr num_seq num_group num_head num_kv_head max_kv_splits
        device_core_count uneven_batch_ptr).body ctx = (do
      -- lines 70-71: the `int32` lanes and the signed mask `offs_seq < num_seq`
      let offs_seq := tl.arange 0 MAX_NUM_SEQ
      let mask_seq := offs_seq.ltS num_seq
      -- line 73: the masked load; `other=0` is an `int32` `0`, converted to the pointer's dtype
      let seq_lens0 ← tl.load (seq_lens_ptr + offs_seq) (some mask_seq)
        (some (Tensor.full (ofW dt (IntV.ofInt 0))))
      -- line 74: `tl.max` of an integer block (no widening at 32 and 64 bits) is the fold of the
      -- signed `IntV.max` over every lane, masked lanes (`0`) included
      let max_seq_len : IntV true (wOf dt) :=
        Tensor.foldAll IntV.max (wMin dt) (seq_lens0.map (toW dt))
      -- line 75: the same load, `other=max_seq_len` (a scalar of the pointer's dtype, broadcast)
      let seq_lens1 ← tl.load (seq_lens_ptr + offs_seq) (some mask_seq)
        (some (Tensor.full (ofW dt max_seq_len)))
      let seq_lens := seq_lens1.map (toW dt)
      -- line 76: `tl.min`, the fold of the signed `IntV.min`
      let min_seq_len : IntV true (wOf dt) := Tensor.foldAll IntV.min (wMax dt) seq_lens
      -- lines 77-78: a runtime `if`; the Python numbers `8` and `10` are built in the lengths'
      -- dtype (wrapping products), the comparison is signed; the assigned value is bound by `←`
      let min_seq_len : IntV true (wOf dt) ← (if (max_seq_len * IntV.ofInt 8).lt
          (min_seq_len * IntV.ofInt 10) then pure max_seq_len else pure min_seq_len)
      -- lines 79-80: `uneven_batch_ptr is not None` is a compile-time condition; the `int1`
      -- comparison `.to(tl.int32)`, stored to the scalar pointer
      let _ ← (match uneven_batch_ptr with
        | some p => do
          let u ← tl.convert .i1 .i32 (Tensor.scalar (min_seq_len.lt max_seq_len))
          tl.store1 p u.item
        | none => pure () : Prog Unit)
      -- line 81: `tl.cdiv` of two scalars of the lengths' dtype (`(x + (div - 1)) // div`), then
      -- `tl.minimum` with the `int32` `max_kv_splits` promoted (sign-extended) to that dtype
      let q1 ← tl.idiv (Tensor.scalar (max_seq_len + (min_seq_len - IntV.ofInt 1)))
        (Tensor.scalar min_seq_len)
      let max_kv_splits_1 : IntV true (wOf dt) :=
        (tl.iminimum q1 (Tensor.scalar (ext dt max_kv_splits))).item
      -- line 82
      let t6 ← tl.idiv (Tensor.scalar (max_seq_len + (max_kv_splits_1 - IntV.ofInt 1)))
        (Tensor.scalar max_kv_splits_1)
      let kv_chunk_size_1 : IntV true (wOf dt) := t6.item
      -- line 85: `tl.cast(max_seq_len, tl.float32)` (`tl.itof`), then the default `float32`
      -- division by the constant `64.0` built in `float32`
      let msl ← tl.itof (f := .binary32) (Tensor.scalar max_seq_len)
      let esl ← tl.div msl (Tensor.scalar c64)
      let ext_seq_len : F32 := esl.item
      -- lines 86-88: `tl.log2` (`tl.math .log2`); `tl.maximum` with the Python float `1.0` (a
      -- `float32` tensor of its own dtype); the `int32` `device_core_count` times the `float32`
      -- tensor computes in `float32` (`tl.itof`, then the IEEE product, which no addition
      -- follows); `tl.cast(…, tl.int32)` truncates (`tl.ftoi`)
      let lg ← tl.log2 (Tensor.scalar ext_seq_len)
      let mx ← tl.maximum lg (Tensor.scalar c1)
      let dcc ← tl.itof (f := .binary32) (Tensor.scalar device_core_count)
      let prod ← tl.mul dcc mx
      let ext_device_core_count : I32 := (← tl.ftoi (sg := true) (w := 32) prod).item
      -- line 89: a tuple assignment; `16` becomes an `int32` scalar tensor, `//` truncates
      let q0 ← tl.idiv (Tensor.scalar num_head) (Tensor.scalar num_kv_head)
      let block_h : I32 := IntV.ofInt 16
      let num_kv_group : I32 := q0.item
      -- lines 90-95: a runtime `if` (the Python `1` is an `int32`); both branches define
      -- `token_grid`, wrapping `int32` products; `block_h` is rebound in the `else` branch (the
      -- tuple is the state the `if` carries)
      let (token_grid, block_h) : I32 × I32 ← (if num_kv_group.eq (IntV.ofInt 1) then do
          let token_grid : I32 := (num_seq * num_group) * num_head
          pure (token_grid, block_h)
        else do
          let block_h : I32 := (tl.iminimum (Tensor.scalar block_h) (Tensor.scalar num_kv_group)).item
          let c ← tl.idiv (Tensor.scalar (num_head + (block_h - IntV.ofInt 1)))
            (Tensor.scalar block_h)
          let token_grid : I32 := (num_seq * num_group) * c.item
          pure (token_grid, block_h))
      -- lines 96-98: `int32` throughout
      let q2 ← tl.idiv (Tensor.scalar (ext_device_core_count + (token_grid - IntV.ofInt 1)))
        (Tensor.scalar token_grid)
      let max_kv_splits_2 : I32 := (tl.iminimum q2 (Tensor.scalar max_kv_splits)).item
      -- line 99: the `int32` `max_kv_splits_2 - 1` and `max_kv_splits_2` promoted to the lengths'
      -- dtype in `tl.cdiv`'s body `(x + (div - 1)) // div` (the difference is taken in `int32`)
      let t17 : IntV true (wOf dt) := ext dt (max_kv_splits_2 - IntV.ofInt 1)
      let t18 : IntV true (wOf dt) := ext dt max_kv_splits_2
      let t19 ← tl.idiv (Tensor.scalar (max_seq_len + t17)) (Tensor.scalar t18)
      let kv_chunk_size_2 : IntV true (wOf dt) := t19.item
      -- lines 101-103: `tl.cdiv` of the block (line 75's load) by the broadcast scalars, then the
      -- signed integer `tl.maximum`
      let n1 ← tl.idiv (seq_lens + Tensor.full (kv_chunk_size_1 - IntV.ofInt 1))
        (Tensor.full kv_chunk_size_1)
      let n2 ← tl.idiv (seq_lens + Tensor.full (kv_chunk_size_2 - IntV.ofInt 1))
        (Tensor.full kv_chunk_size_2)
      let num_kv_splits := tl.imaximum n1 n2
      -- lines 105-106: wrapping `int32` products, the signed mask
      let offs_token := offs_seq * Tensor.full num_group
      let mask_token := offs_token.lt (Tensor.full (num_seq * num_group))
      -- lines 107-108: `for i in range(0, num_group)`, `int32` bounds; the pointer
      -- `(num_kv_splits_ptr + i) + offs_token`; the values converted to the pointer's `int32`
      -- (`Tensor.castInt`, which wraps; nothing for `int32` lengths)
      tl.forRange (0 : I32) num_group (1 : I32) () fun i _ =>
        tl.store (num_kv_splits_ptr + i + offs_token) (narrow dt num_kv_splits) (some mask_token)
) := by
  intro hok
  unfold Translated.Claims.NumKvSplits.get_num_kv_splits_triton_ok at hok
  unfold Translated.Claims.NumKvSplits.get_num_kv_splits_triton
  split at hok <;> first | rfl | exact hok.elim

end Claims.NumKvSplits
