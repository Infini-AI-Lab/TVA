# `vec_add_f32`: vector addition, Triton tutorial 01

Every covered launch ends normally, element `j < n` of `output` is the IEEE `float32` sum `x[j] + y[j]` (round to nearest even, up to NaN payload), and every other byte is unchanged.

The kernel is `add_kernel` of `source/01-vector-add.py` (lines 29-54); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.VecAdd.claim` in `Claim.lean`.

`Claim.lean` is generated from the spec below by TVA's spec tool (`tva-spec lean`; `spec/README.md` of
TVA) and is its meaning: where the spec and `Claim.lean` seem to disagree, `Claim.lean` is the claim. How the
one maps to the other:

- the model is the kernel's machine translation (`## The translation` in `Claim.lean`), at the signature the
  `launch` gives;
- each `param` and `tensor` is a field of `Inst` (a tensor is its storage, a `Buf`); element `t[i, j]` of a
  tensor is element `tIdx d i j` of its storage (strides as declared, contiguous by default);
- `Inst.ok` holds the spec's `require` clauses and the conditions every launch needs, marked "(auto)": each
  `int32`/`int64` param's range, each storage holding its tensor (`_fits`), distinct output elements at distinct
  storage elements (`_inj`), outputs sharing no byte with other tensors (`_disj`), the grid within CUDA's
  limits, Triton's block shapes (`blocks`), the translation's own side conditions (`translated`);
- `Pre`: every storage valid, and the `assume` clauses (`Assumes`) on the initial values;
- `Post`: the tensors' values, as functions (`x : Nat → Nat → F32`): an input's initial values, an output's
  final ones (an `inout`'s initial ones are `t_init`); they satisfy the `ensure` clauses (`Ensures`); every
  byte outside the elements the launch writes is unchanged;
- a comparison that uses a float element as a number holds only where that element is finite (`isFinite`
  conjuncts, and `<def>_ok` for a `def` whose value uses elements); `==` between float elements is
  `FloatV.NaNEq`, `identical` is equality of the bits; `a - b` of naturals is an integer subtraction;
- each `instance` is a covered launch (`inst_<name>`, `inst_<name>_ok`); `claim_satisfiable` shows the
  conditions can hold together (at the `witness` instance when the spec has an `assume`).

## The spec

```
spec vec_add_f32
  "Every covered launch ends normally, element `j < n` of `output` is the IEEE `float32` sum
   `x[j] + y[j]` (round to nearest even, up to NaN payload), and every other byte is unchanged."
title "vector addition, Triton tutorial 01"
namespace Claims.VecAdd
source "source/01-vector-add.py" lines "29-54"

param n : int32            "`n_elements` (the host passes `output.numel()`)"
param BLOCK_SIZE : const   "the host passes `1024`"

tensor x : f32[n] in       "`x_ptr`"
tensor y : f32[n] in       "`y_ptr`"
tensor output : f32[n] out "`output_ptr`"

launch add_kernel(x, y, output, n, BLOCK_SIZE)
  grid (cdiv(n, BLOCK_SIZE))
  blocks [[BLOCK_SIZE]]



ensure sum : forall j < n: output[j] == fadd(x[j], y[j])
  "the IEEE `float32` sum, round to nearest even, up to NaN payload"

instance test { n = 98432, BLOCK_SIZE = 1024 }  "the tutorial's test (source line 85)"
```
