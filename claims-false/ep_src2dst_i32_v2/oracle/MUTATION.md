# Answer key: `ep_src2dst_i32_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/ep_src2dst_i32` (`Claims.EpSrc2Dst`).

**Kind.** A data-dependent index out of range: a loaded `reorder_ids[i]` indexes `src2dst` past
its end.

**The mutation** (spec `assume rid_range`): the upper bound on the entries of `reorder_ids` is
`n` (the number of sorted positions) instead of `m` (the number of elements of `src2dst`). The
host has `m = n`, but the claim's `m` is a free parameter (`Inst.ok` only asks `src2dst`'s storage
to hold `m` elements), so nothing now keeps a loaded slot inside `src2dst`.

```diff
-assume rid_range : forall i < n: 0 <= reorder[i] < m
-  "`reorder_ids` names elements of `src2dst`"
+assume rid_range : forall i < n: 0 <= reorder[i] < n
+  "`reorder_ids` names routing slots, each in `[0, n)`"
```

```diff
-  rid_range : ∀ i, i < d.n → ((0 : ℤ) ≤ (reorder i).toInt) ∧ ((reorder i).toInt < (d.m : ℤ))
+  rid_range : ∀ i, i < d.n → ((0 : ℤ) ≤ (reorder i).toInt) ∧ ((reorder i).toInt < (d.n : ℤ))
```

The namespace is `Claims.EpSrc2DstV2`. Everything else (instances, all with `m = n`; `witness
test_1x1`; `claim_satisfiable`) is unchanged, and `SETUP.md`/`source/` are the base's verbatim.

**Why it is false.** Every enabled lane `i < n` stores at `src2dst + reorder_ids[i]` (source line
59). With `m < n`, a permutation of `[0, n)` (distinct, in range for the mutated assume) has an
entry `≥ m`: that store writes bytes the launch was not given, undefined behaviour, so the launch
is not `Correct`.

**Counterexample.** `bad` in `oracle/Proof.lean` (not an instance of the spec): `n = 2`, `m = 1`
(grid `1`), `sorted_topk_ids = [0, 0]`, `reorder_ids = [0, 1]`, a one-element `src2dst`; the
buffers at `2^32`, `2^33`, `2^34`; the memory `mem` holds exactly the buffers' bytes. `bad_ok`
shows it is covered, `bad_pre` that the memory meets `Pre`.

**Refutation** (`oracle/Proof.lean`, 96 lines, `theorem refute : ¬ claim.Holds`). On
`Device.refPlatform`: `bad_ub` is a trace of program 0 (`Reach.tail` ×2): `Step.load` of
`sorted_topk_ids[0] = 0` (not negative, so no search loop), `Step.load` of the masked
`reorder_ids` tile with the value `rv` (`[0, 1]` on the enabled lanes; `LoadOk` by a decidable
per-lane form, `LoadOk.of_decide`, and `decide +kernel` over the 512 lanes); then the store is
`Step.storeUB` at lane 1, address `2^34 + 4` (absent): `Outcomes … .ub`; the claim's third
conjunct says the outcome is `.ok`, contradiction. Checks in about 10 s.
