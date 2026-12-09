
set_option linter.unusedVariables false in
/-- `softmax_kernel` (source lines 84–109). The pointers are `*fp32` (the host passes `float32`
tensors). `input_row_stride`, `output_row_stride`, `n_rows` and `n_cols` are `int32`: each is an
integer argument in `[0, 2^31)`, a runtime `int32` except when it equals `1`, where Triton passes
the compile-time constant `1`, which each use makes an `int32` tensor first, so the model is the
same (`model`'s docstring). `BLOCK_SIZE` and `num_stages` are `tl.constexpr` parameters, Lean
parameters here; `num_stages` is used only as the scheduling keyword of `tl.range`, which changes no
outcome of a model with no conflict within a program (`TVA.Triton.Loop`), so the model does not
use it. -/
def softmax_kernel (output_ptr input_ptr : Ptr .f32)
    (input_row_stride output_row_stride n_rows n_cols : I32)
    (BLOCK_SIZE : Nat) (num_stages : Nat) : Kernel where
  body ctx := do
    let row_start := tl.program_id ctx 0
    let row_step := tl.num_programs ctx 0
    -- `tl.range(row_start, n_rows, row_step, num_stages=num_stages)`: the `int32` loop, no carried
    -- name (every name the body assigns is first defined there and not used after the loop)
    tl.forRange row_start n_rows row_step () fun row_idx _ => do
      -- `row_idx * input_row_stride`: two `int32` values, the wrapping `int32` product
      let row_start_ptr := input_ptr + row_idx * input_row_stride
      let col_offsets := tl.arange 0 BLOCK_SIZE
      let input_ptrs := row_start_ptr + col_offsets
      -- the `int32` tensor against the `int32` scalar `n_cols`, signed
      let mask := col_offsets.ltS n_cols
      -- `other=-float('inf')`: the Python `float` `-inf` (the double `0xFFF0000000000000`)
      -- becomes a `float32` tensor, `litF32` of it (`0xFF800000`), already the pointer's dtype
      let row ← tl.load input_ptrs (some mask) (some (bc (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000))))
      -- `row - tl.max(row, axis=0)`: the reduction of the `float32` block (no widening), then
      -- the scalar broadcast to every lane and the IEEE `-` (no product feeds it)
      let row_minus_max ← tl.sub row (bc (← tl.maxAll true row))
      let numerator ← tl.exp row_minus_max
      -- the input is `tl.exp`'s result, not a product: IEEE additions
      let denominator ← tl.sum numerator
      -- `float32 / float32`: the platform's division, the scalar broadcast to every lane
      let softmax_output ← tl.div numerator (bc denominator)
      let output_row_start_ptr := output_ptr + row_idx * output_row_stride
      let output_ptrs := output_row_start_ptr + col_offsets
      -- `softmax_output` is already `float32`, the pointer's dtype: no conversion
      tl.store output_ptrs softmax_output (some mask)

