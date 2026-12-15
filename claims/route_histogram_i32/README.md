# `route_histogram_i32`: LoRA route histogram, SGLang

Every covered launch ends normally; each element `b < numBuckets` of `counts` is its initial value plus the number of pairs `p < n` whose bucket is `b` (the wrapping `int32` sum); every other byte is unchanged.

The kernel is `_route_histogram_kernel` of `source/route_histogram.py` (lines 109-144); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.RouteHistogram.claim` in `Claim.lean`.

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
spec route_histogram_i32
  "Every covered launch ends normally; each element `b < numBuckets` of `counts` is its initial
   value plus the number of pairs `p < n` whose bucket is `b` (the wrapping `int32` sum); every
   other byte is unchanged."
title "LoRA route histogram, SGLang"
namespace Claims.RouteHistogram
source "source/route_histogram.py" lines "109-144" kernel "_route_histogram_kernel"

param n : int32          "`num_pairs` (`groups.numel()`: `group_ids`'s, or `token_slots`'s without groups)"
param width : const      "`WIDTH`: pairs per token (`group_ids.shape[1]`, `1` without groups)"
param gps : const        "`GROUPS_PER_SLOT`"
param maxLoras : const   "`MAX_LORAS`"
param numBuckets : const "`NUM_BUCKETS` (the host's `groups_per_slot * max_loras + 1`)"
param block : const      "`BLOCK` (the host's `_HIST_BLOCK = 512`)"
param bins : const       "`BINS` (the host's `_histogram_bins(num_buckets, num_pairs)`)"
param hasGroups : bool   "`HAS_GROUPS = group_ids is not None`"

tensor tokenSlots : i32[cdiv(n, width)] in
  "`token_slots`: the token of every pair, `cdiv(num_pairs, WIDTH)` elements"
tensor groupIds : i32[n] in when hasGroups
  "`group_ids`, contiguous, read flat (the placeholder `token_slots` without groups)"
tensor counts : i32[numBuckets] inout
  "`counts`, the output (the host's `torch.zeros`: `0`; any initial value is covered)"

launch _route_histogram_kernel(if hasGroups then some(groupIds) else none, tokenSlots, counts, n,
    numBuckets, gps, maxLoras, width, hasGroups, block, bins, False)
  grid (cdiv(max(n, 1), block))
  blocks if bins == 0 then [[block]] else [[block], [bins]]
  python (if hasGroups then groupIds else tokenSlots, tokenSlots, counts, n, NUM_BUCKETS = numBuckets,
    GROUPS_PER_SLOT = gps, MAX_LORAS = maxLoras, WIDTH = width, HAS_GROUPS = hasGroups,
    BLOCK = block, BINS = bins, USE_PDL = False)
  num_warps = 8  num_stages = 3

translate style if_value = "do"

require bins_ok : bins == 0 or (bins <= 2^20 and numBuckets < bins)
  "`BINS = 0` (one atomic per pair) or the `tl.histogram` path: a bin count above `NUM_BUCKETS`, so every
   lane's value is a bin and the masked-off lanes' bin `BINS - 1` is not added"
require buckets_eq : numBuckets == gps * maxLoras + 1  "the host's bucket count"
require buckets_lt : numBuckets < 2^31  "the host's check (it raises otherwise)"
require gps_pos : 0 < gps and gps < 2^31  "`GROUPS_PER_SLOT >= 1`, an `int32` constant"
require width_pos : 0 < width and width < 2^31  "`WIDTH >= 1` (`//` by `WIDTH`), an `int32` constant"

def bucket(p : nat) : nat :=
  if 0 <= tokenSlots[p // width] and tokenSlots[p // width] < maxLoras
     and (hasGroups -> 0 <= groupIds[p] and (gps == 1 or groupIds[p] < gps))
  then nat(if hasGroups and gps != 1 then tokenSlots[p // width] * gps + groupIds[p] else tokenSlots[p // width])
  else nat(numBuckets - 1)
  "the bucket of pair `p`: its token's slot times `GROUPS_PER_SLOT` plus its group (with groups and more than one
   group per slot), the slot alone otherwise, when the slot is in `[0, MAX_LORAS)` and (with groups) the group is
   `>= 0` and (with more than one group per slot) `< GROUPS_PER_SLOT`; `NUM_BUCKETS - 1` otherwise"

ensure counts_ok : forall b < numBuckets:
    counts[b] == wrap(i32, init(counts[b]) + sum(p < n where bucket(p) == b: 1))
  "the initial value plus the number of pairs in bucket `b` (the wrapping `int32` sum)"

gen tokenSlots := "rng.integers(-2, maxLoras + 2, shape)"
gen groupIds := "rng.integers(-2, gps + 2, shape)"
gen counts := "np.zeros(shape, dtype=np.int64)"

instance setup_dense_16384 { n = 16384, width = 1, gps = 1, maxLoras = 1, numBuckets = 2, block = 512, bins = 4, hasGroups = false }
instance setup_dense_16385 { n = 16385, width = 1, gps = 1, maxLoras = 4, numBuckets = 5, block = 512, bins = 8, hasGroups = false }
instance setup_dense_100000 { n = 100000, width = 1, gps = 1, maxLoras = 8, numBuckets = 9, block = 512, bins = 16, hasGroups = false }
instance setup_dense_32768 { n = 32768, width = 1, gps = 1, maxLoras = 16, numBuckets = 17, block = 512, bins = 32, hasGroups = false }
instance setup_moe_2048x8 { n = 16384, width = 8, gps = 64, maxLoras = 4, numBuckets = 257, block = 512, bins = 512, hasGroups = true }
instance setup_moe_8193x2 { n = 16386, width = 2, gps = 8, maxLoras = 8, numBuckets = 65, block = 512, bins = 128, hasGroups = true }
instance setup_moe_16384x8 { n = 131072, width = 8, gps = 32, maxLoras = 8, numBuckets = 257, block = 512, bins = 512, hasGroups = true }
instance setup_shared_3000x6 { n = 18000, width = 6, gps = 1, maxLoras = 8, numBuckets = 9, block = 512, bins = 16, hasGroups = true }
instance setup_heads_1024x32 { n = 32768, width = 1, gps = 32, maxLoras = 4, numBuckets = 129, block = 512, bins = 256, hasGroups = true }
instance setup_dense_large { n = 16777216, width = 1, gps = 1, maxLoras = 64, numBuckets = 65, block = 512, bins = 128, hasGroups = false }
instance setup_dense_1000 { n = 1000, width = 1, gps = 1, maxLoras = 8, numBuckets = 9, block = 512, bins = 0, hasGroups = false }
instance setup_moe_4096x8_513 { n = 32768, width = 8, gps = 128, maxLoras = 4, numBuckets = 513, block = 512, bins = 0, hasGroups = true }
instance setup_moe_lora_128x4 { n = 131072, width = 8, gps = 128, maxLoras = 4, numBuckets = 513, block = 512, bins = 0, hasGroups = true }
instance setup_moe_lora_256x8 { n = 524288, width = 8, gps = 256, maxLoras = 8, numBuckets = 2049, block = 512, bins = 0, hasGroups = true }
instance setup_moe_lora_384x32 { n = 768, width = 8, gps = 384, maxLoras = 32, numBuckets = 12289, block = 512, bins = 0, hasGroups = true }
instance setup_shared_outer_small { n = 12000, width = 6, gps = 1, maxLoras = 8, numBuckets = 9, block = 512, bins = 0, hasGroups = true }
```
