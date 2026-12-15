# `seeded_dropout_f32_v2`: Seeded dropout, Triton tutorial 04 (`_seeded_dropout`, float32)

Every covered launch ends normally, and for `p` (as the kernel's `float32`) in `[0, 1]` element `j < n` of `output` is `+0` exactly when the Philox draw `rand(seed, j)` is not above `p`, and otherwise within the `float32` division tolerance of `x[j] / (1 - p)`; every other byte is unchanged. (Deliberately false: `BLOCK_SIZE` need not be a power of two.)

The kernel is `_seeded_dropout` of `source/04-low-memory-dropout.py` (lines 110-131); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SeededDropoutV2.claim` in `Claim.lean`.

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
spec seeded_dropout_f32_v2
  "Every covered launch ends normally, and for `p` (as the kernel's `float32`) in `[0, 1]` element `j < n` of `output` is `+0` exactly when the Philox draw `rand(seed, j)` is not above `p`, and otherwise within the `float32` division tolerance of `x[j] / (1 - p)`; every other byte is unchanged. (Deliberately false: `BLOCK_SIZE` need not be a power of two.)"
title "Seeded dropout, Triton tutorial 04 (`_seeded_dropout`, float32)"
namespace Claims.SeededDropoutV2
source "source/04-low-memory-dropout.py" lines "110-131" kernel "_seeded_dropout"

param n : int32            "`n_elements` (the host passes `x.numel()`)"
param BLOCK_SIZE : const   "`BLOCK_SIZE` (the host passes `1024`)"
param p : double           "`p`, the Python `float` (the file passes `0.5`)"
param seed : pyint         "`seed`, the Python `int` (the file passes `123` and `512`)"

tensor x : f32[n] in       "`x_ptr`: a contiguous `float32` tensor"
tensor output : f32[n] out "`output_ptr`: a contiguous `float32` tensor"

launch _seeded_dropout(x, output, n, p, seed, BLOCK_SIZE)
  grid (cdiv(n, BLOCK_SIZE))
  blocks [[BLOCK_SIZE]]

omit blocks "the mutation: `BLOCK_SIZE` need not be a power of two"
require block_le : BLOCK_SIZE <= 2^20 "`BLOCK_SIZE` is at most `2^20` (Triton's largest block)"

ensure dropped : 0 <= f32(p) and f32(p) <= 1 -> forall j < n: not (f32(p) < rand(seed, j)) -> output[j] == lit(f32, 0)
  "for `p` (as the kernel's `float32`) in `[0, 1]`: an element whose random number is not above `p` is `+0`"
ensure kept : 0 <= f32(p) and f32(p) <= 1 -> exists P in f32: f32(p) == P and
    (forall j < n: f32(p) < rand(seed, j) -> finite(x[j]) -> |x[j] / fsub(lit(f32, 1), P)| <= 2^126 ->
      finite(output[j]) and |output[j] - x[j] / fsub(lit(f32, 1), P)| <= 2^-22 * |x[j] / fsub(lit(f32, 1), P)| + 2^-148)
  "for `p` (as the kernel's `float32`) in `[0, 1]`: a kept element is within the `float32` division tolerance of `x[j] / dRef`, `dRef` the IEEE `1 - p`"

instance setup_seed123 { n = 10, BLOCK_SIZE = 1024, p = 0.5, seed = 123 } "the file's launches of lines 145-146"
instance setup_seed512 { n = 10, BLOCK_SIZE = 1024, p = 0.5, seed = 512 } "the file's launch of line 147"
```
