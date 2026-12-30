# `qo_indptr_i32`: SGLang `_qo_indptr_kernel`

Every covered launch ends normally; with `cum(j)` the exact sum of the first `j` verify lengths, `qo_indptr[0]` holds `0`, `qo_indptr[j + 1]` holds `cum(j + 1)` and `extend_start_loc[j]` holds `cum(j)` for every `j < bs`, each as the `int32` with the sum's low 32 bits (the sum itself whenever it fits `int32`), and every other byte is unchanged.

The kernel is `_qo_indptr_kernel` of `source/ragged_verify_kernels.py` (lines 64-79); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.QoIndptr.claim` in `Claim.lean`.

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
spec qo_indptr_i32
  "Every covered launch ends normally; with `cum(j)` the exact sum of the first `j` verify lengths,
   `qo_indptr[0]` holds `0`, `qo_indptr[j + 1]` holds `cum(j + 1)` and `extend_start_loc[j]` holds `cum(j)` for
   every `j < bs`, each as the `int32` with the sum's low 32 bits (the sum itself whenever it fits `int32`), and
   every other byte is unchanged."
title "SGLang `_qo_indptr_kernel`"
namespace Claims.QoIndptr
source "source/ragged_verify_kernels.py" lines "64-79" kernel "_qo_indptr_kernel"

param bs : int32     "`bs = verify_lens.shape[0]`, the requests of the verify batch"
param BLOCK : const  "`BLOCK`, the host's `triton.next_power_of_2(max(bs, 1))`"

tensor verify_lens : i32[bs] in              "`verify_lens`: each request's verified tokens"
tensor qo_indptr : i32[bs + 1] out           "`qo_indptr`: `0`, then the inclusive running sums"
tensor extend_start_loc : i32[bs] out        "`extend_start_loc`: the exclusive running sums"

launch qo_indptr_kernel(verify_lens, qo_indptr, extend_start_loc, bs, BLOCK)
  grid (1)
  blocks [[BLOCK]]

require fits : bs <= BLOCK
  "the block holds the batch (the host's `BLOCK` is the next power of two of `max(bs, 1)`)"

def cum(j : nat) : int := sum(k < j: verify_lens[k])
  "the exact sum of the first `j` lengths, request `j`'s first token in the packed batch"

ensure first : qo_indptr[0] == 0  "the batch starts at token `0`"
ensure incl : forall j < bs: qo_indptr[j + 1] == wrap(i32, cum(j + 1))
  "one past request `j`'s last token: the inclusive sum, as an `int32`"
ensure excl : forall j < bs: extend_start_loc[j] == wrap(i32, cum(j))
  "request `j`'s first token: the exclusive sum, as an `int32`"

gen verify_lens := "rng.integers(-2**31, 2**31, shape) if bs == 1000 else rng.integers(1, 9, shape)"
  "verify windows of 1 to 8 tokens; at `bs = 1000`, any `int32` values, so that the sums wrap"

instance setup_test_bs129 { bs = 129, BLOCK = 256 }  "the code base's test: 129 requests (straddles the block of 128)"
instance setup_test_bs3 { bs = 3, BLOCK = 4 }  "the code base's aliasing test, lengths `[3, 1, 5]`"
instance setup_one_request { bs = 1, BLOCK = 1 }  "one request (Triton specialises `bs = 1` to a constant)"
instance setup_tier_bs64 { bs = 64, BLOCK = 64 }  "a fixed-size tier of 64 slots"
instance setup_padded_bs160 { bs = 160, BLOCK = 256 }  "a tier of 160 slots, padded to the bucket"
instance setup_serving_bs1024 { bs = 1024, BLOCK = 1024 }  "a large verify batch"
instance setup_serving_bs8192 { bs = 8192, BLOCK = 8192 }  "the largest batch"
instance setup_wrap_bs1000 { bs = 1000, BLOCK = 1024 }  "any `int32` lengths: the running sums wrap"
instance setup_empty { bs = 0, BLOCK = 1 }  "an empty batch (the host accepts it; no caller makes it)"
```
