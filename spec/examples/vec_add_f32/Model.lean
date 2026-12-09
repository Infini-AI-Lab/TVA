
/-- `add_kernel` (source lines 29–54). The pointers are `*fp32`, `n_elements` is an `int32` (an
integer argument in `[2, 2^31)`, or `0`; at `1` it is a compile-time constant, which gives the same
model, see `model`), and `BLOCK_SIZE : tl.constexpr` is a Lean parameter. -/
def add_kernel (x_ptr y_ptr output_ptr : Ptr .f32) (n_elements : I32) (BLOCK_SIZE : Nat) : Kernel where
  body ctx := do
    let pid := tl.program_id ctx 0
    -- `pid * BLOCK_SIZE`: the constexpr `BLOCK_SIZE` is built in the dtype the product computes
    -- in, `int32` (the tensor `pid`'s), and the product is `int32` (wrapping).
    let block_start := pid * (IntV.ofNat BLOCK_SIZE : I32)
    let offsets := block_start + tl.arange 0 BLOCK_SIZE
    -- the scalar `n_elements` (`int32`) is compared with every lane, signed
    let mask := offsets.ltS n_elements
    -- masked loads without `other`: the disabled lanes are unspecified
    let x ← tl.load (x_ptr + offsets) (some mask)
    let y ← tl.load (y_ptr + offsets) (some mask)
    -- `x + y`: both operands are loaded values, no product feeds the addition, so the IEEE `tl.add`
    let output ← tl.add x y
    -- `output` is already `float32`, the pointer's dtype: no conversion
    tl.store (output_ptr + offsets) output (some mask)

