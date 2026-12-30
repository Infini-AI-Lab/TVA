# `ep_src2dst_i32_v2`: expert-parallel MoE src2dst map after sorting, SGLang

Every covered launch ends normally; for every sorted position `i < n`, element `reorder_ids[i]` of `src2dst` holds the `int32` `-1` when `sorted_topk_ids[i]` is negative and `i - nneg` otherwise (`nneg` the number of negative ids among the first `n` sorted ids); every byte outside those elements is unchanged.

The kernel is `compute_src2dst_triton_kernel` of `source/ep_src2dst.py` (lines 37-59); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.EpSrc2DstV2.claim` in `Claim.lean`.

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
spec ep_src2dst_i32_v2
  "Every covered launch ends normally; for every sorted position `i < n`, element `reorder_ids[i]` of `src2dst`
   holds the `int32` `-1` when `sorted_topk_ids[i]` is negative and `i - nneg` otherwise (`nneg` the number of
   negative ids among the first `n` sorted ids); every byte outside those elements is unchanged."
title "expert-parallel MoE src2dst map after sorting, SGLang"
namespace Claims.EpSrc2DstV2
source "source/ep_src2dst.py" lines "37-59" kernel "compute_src2dst_triton_kernel"

param n : int32   "`num_toks`: `topk_ids.numel()`, the number of routing slots"
param m : nat     "the number of elements of `src2dst` (the host: `n`)"

tensor sorted : i32[n] in      "`sorted_topk_ids`: the sorted flat ids"
tensor reorder : i64[n] in     "`reorder_ids`: the sort's indices"
tensor src2dst : i32[m] inout  "the output: written at the elements `reorder_ids[i]`"

launch compute_src2dst_triton_kernel(sorted, reorder, src2dst, n, 512)
  grid (cdiv(n, 512))
  blocks [[512]]

def nneg() : nat := sum(j < n: if sorted[j] < 0 then 1 else 0)
  "the number of negative ids among the first `n` sorted ids: the slots routed to no local expert"

assume neg_first : forall i < n, j < n: i <= j and sorted[j] < 0 -> sorted[i] < 0
  "the negative ids come first (an ascending sort has this)"
assume rid_range : forall i < n: 0 <= reorder[i] < n
  "`reorder_ids` names routing slots, each in `[0, n)`"
assume rid_inj : forall i < n, j < n: reorder[i] == reorder[j] -> i == j
  "the entries of `reorder_ids` are distinct (the host's permutation has this)"

writes src2dst[nat(reorder[i])] for i < n  "the element `reorder_ids[i]` for each sorted position `i`"

ensure packed : forall i < n:
    src2dst[nat(reorder[i])] == (if sorted[i] < 0 then -1 else i - nneg())
  "the slot's row among the slots routed to a local expert, in sorted order, or `-1`"

gen sorted := "np.sort(np.where(rng.random(shape) < rng.random(), rng.integers(-2**31, 0, shape), rng.integers(0, 160, shape)))"
  "an ascending sort of ids: a random share of them negative (any `int32` below `0`), the others expert ids"
gen reorder := "rng.permutation(shape[0])"  "the sort's permutation of `[0, n)`"

instance test_1x1 { n = 1, m = 1 }
instance test_7x8 { n = 56, m = 56 }
instance test_512x8 { n = 4096, m = 4096 }
instance test_1000x8 { n = 8000, m = 8000 }
instance test_300x4 { n = 1200, m = 1200 }
instance decode_1x8 { n = 8, m = 8 }

witness test_1x1
```
