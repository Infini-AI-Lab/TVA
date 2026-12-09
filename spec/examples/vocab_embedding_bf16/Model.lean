
/-- `_vocab_parallel_embedding_kernel` (source lines 54-99). `input_ptr` is `*dI` (`int64` or
`int32` token ids), `weight_ptr` and `out_ptr` `*bfloat16`; the eight `tl.constexpr` scalars are
Lean parameters. The vocabulary values are `Int` (`added_offset`, line 85, may be negative). -/
def vocab_parallel_embedding_kernel {dI : DType} (input_ptr : Ptr dI) (weight_ptr : Ptr .bf16)
    (out_ptr : Ptr .bf16) (hidden_dim weight_stride0 : Nat)
    (org_vocab_start_index org_vocab_end_index num_org_vocab_padding
      added_vocab_start_index added_vocab_end_index : Int) (BLOCK_H : Nat) : Kernel where
  body ctx := do
    -- line 73: `row = tl.program_id(0).to(tl.int64)`
    let row := (← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id ctx 0))).item
    -- line 74
    let col_block := tl.program_id ctx 1
    -- line 75: the constexpr `BLOCK_H` is built in the product's dtype, `int32` (wrapping)
    let cols := col_block * (IntV.ofNat BLOCK_H : I32) + tl.arange 0 BLOCK_H
    -- line 76: a signed `int32` comparison with the constexpr `hidden_dim` (`< 2^31`, `Inst.ok`)
    let col_mask := cols.ltS (IntV.ofNat hidden_dim : I32)
    -- line 78: one token id, `.to(tl.int64)` (sign-extending an `int32` id; the identity on an
    -- `int64` one)
    let t0 ← tl.load1 (input_ptr + row)
    let token := (← tl.convert dI .i64 (Tensor.scalar t0)).item
    -- lines 79-82: each constexpr becomes a scalar tensor of its own type (`int32` or `int64`,
    -- a value in `[0, 2^63)`, `Inst.ok`) promoted to the comparison's dtype `int64` (exact): the
    -- model writes the promoted constants; `&` of two `int1` is `Tensor.and`
    let org_vocab_mask :=
      Tensor.and ((Tensor.scalar (IntV.ofInt org_vocab_start_index : I64)).le (Tensor.scalar token))
        ((Tensor.scalar token).lt (Tensor.scalar (IntV.ofInt org_vocab_end_index : I64)))
    let added_vocab_mask :=
      Tensor.and ((Tensor.scalar (IntV.ofInt added_vocab_start_index : I64)).le (Tensor.scalar token))
        ((Tensor.scalar token).lt (Tensor.scalar (IntV.ofInt added_vocab_end_index : I64)))
    -- line 83
    let valid := org_vocab_mask.or added_vocab_mask
    -- lines 85-89: every operand is a compile-time value, so Python's integer arithmetic; the
    -- name then holds a scalar tensor of the number's own type, promoted to `int64` at line 91
    -- (exact: `added_offset` is in `[-2^63, 2^63)`, `Inst.ok`), the constant the model builds
    let added_offset : Int :=
      added_vocab_start_index - (org_vocab_end_index - org_vocab_start_index) -
        num_org_vocab_padding
    -- lines 90-92: `int64` subtractions (wrapping) of the promoted constants, then `tl.where`
    let local_id :=
      tl.where org_vocab_mask (Tensor.scalar (token - (IntV.ofInt org_vocab_start_index : I64)))
        (Tensor.scalar (token - (IntV.ofInt added_offset : I64)))
    -- line 93: the Python `0` is built in `int64`, the other value's dtype
    let local_id := tl.where valid local_id (Tensor.scalar (IntV.ofInt 0 : I64))
    -- lines 94-98: `(weight_ptr + local_id * weight_stride0) + cols`, left to right: the
    -- constexpr stride is built in `int64` (the product's dtype), the scalar pointer is advanced by
    -- the `int64` product, then by each `int32` lane of `cols`; the mask `col_mask & valid`
    -- broadcasts the scalar `valid`; `other=0.0` is the `float32` `+0`, converted to the
    -- pointer's dtype
    let other ← tl.convert .f32 .bf16 (tl.full [BLOCK_H] (FloatV.litF32 (FloatV.ofPat 0)))
    let vals ← tl.load (weight_ptr + local_id.item * (IntV.ofNat weight_stride0 : I64) + cols)
      (some (Tensor.and col_mask (bc valid.item))) (some other)
    -- line 99: `(out_ptr + row * hidden_dim) + cols`: the `int64` product with the constexpr
    -- built in `int64`, then the `int32` lanes; `vals` already has the pointer's dtype
    tl.store (out_ptr + row * (IntV.ofNat hidden_dim : I64) + cols) vals (some col_mask)

