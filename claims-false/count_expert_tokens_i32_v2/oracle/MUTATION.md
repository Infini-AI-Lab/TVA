# Answer key: `count_expert_tokens_i32_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/count_expert_tokens_i32` (`Claims.CountExpertTokens`).

**Kind.** A data-dependent index out of range: a loaded expert id indexes `expert_map` past its end.

**The mutation** (the spec): the `assume` that keeps every entry of `topk_ids` below `numGlobal`
(the map's length) when a map is passed is dropped, and so is the base spec's `witness` line (the
base's `claim_satisfiable` uses it; the spec now has no `assume`, so `Pre` is the valid storages
only and the generated `Assumes` structure is gone).

```diff
-assume ids_lt : hasMap -> forall j < numel: ids[j] < numGlobal
-  "with a map, every entry is below the number of global experts (a global id, or negative)"
```

```diff
 def Pre (d : Inst) (init : Mem) : Prop :=
-  d.ids.Valid init ∧ (d.hasMap = true → d.emap.Valid init) ∧ d.out.Valid init ∧ Assumes ...
+  d.ids.Valid init ∧ (d.hasMap = true → d.emap.Valid init) ∧ d.out.Valid init
```

The namespace is `Claims.CountExpertTokensV2`. Every `inst_<name>_ok` and `claim_satisfiable`
remain.

**Why it is false.** With `HAS_EXPERT_MAP`, the kernel gathers `expert_map[id]` for every loaded id
`≥ 0` (source line 65–67). An id `≥ numGlobal` reads past the map: bytes the launch was not given,
undefined behaviour, so the launch is not `Correct`.

**Counterexample.** `bad` in `oracle/Proof.lean` (not an instance of the spec): `int32` ids, map
present, `numLocal = numGlobal = numel = B = 1` (one program, `BLOCK_SIZE = 1`), `topk_ids = [1]`,
`expert_map = [0]`, the buffers at `2^32`, `2^33`, `2^34`; the memory `mem` holds exactly the three
buffers' bytes. `bad_ok` shows it is covered.

**Refutation** (`oracle/Proof.lean`, 111 lines, `theorem refute : ¬ claim.Holds`). On
`Device.refPlatform`: `bad_ub` is a trace of program 0 (`Reach.tail` ×3: the two `pick`s of
`tl.cdiv`'s `//` with the value `1`, then `Step.load` of `topk_ids[0]` with the value `1` the memory
holds, `LoadOk` by `decide`), then the gather is `Step.loadUB` at lane 0, address `2^33 + 4`
(absent): `Outcomes … .ub`; `bad_pre` checks `Pre bad mem`; the claim's third conjunct says the
outcome is `.ok`, contradiction.
