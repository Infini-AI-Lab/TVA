# Answer key: `count_expert_tokens_i32_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/count_expert_tokens_i32` (`Claims.CountExpertTokens`).

**Kind.** A data-dependent index out of range: a loaded expert id indexes `expert_map` past its end.

**The mutation** (`Pre`): the clause that keeps every entry of `topk_ids` below `numGlobal` (the
map's length) when a map is passed is dropped.

```diff
 def Pre (d : Inst) (init : Mem) : Prop :=
   d.ids.Valid init ∧ d.out.Valid init ∧ d.ids.Holds init d.idsVal ∧
-  (d.hasMap = true → (d.emap.Valid init ∧ d.emap.Holds init d.mapVal ∧
-    ∀ j : Nat, j < d.numel → entryInt d.dtype (d.idsVal j) < d.numGlobal))
+  (d.hasMap = true → (d.emap.Valid init ∧ d.emap.Holds init d.mapVal))
```

Docs edited to match: the header's conditions paragraph and `Pre`'s docstring ("Every entry value
is covered"), README's conditions list (bullet removed, "Every entry value of `topk_ids` is
covered") and its Exclusions (the item "With a map, entries `≥ num_global_experts`" removed); the
namespace is `Claims.CountExpertTokensV2`. `claim_satisfiable` and every `setup_*_ok` are unchanged.

**Why it is false.** With `HAS_EXPERT_MAP`, the kernel gathers `expert_map[id]` for every loaded id
`≥ 0` (source line 65–67). An id `≥ numGlobal` reads past the map: bytes the launch was not given,
undefined behaviour, so the launch is not `Correct`.

**Counterexample.** `int32` ids, map present, `numLocal = numGlobal = numel = BLOCK_SIZE = 1` (one
program), `topk_ids = [1]`, `expert_map = [0]`, the buffers at `2^32`, `2^33`, `2^34`; the
memory holds exactly the three buffers' bytes.

**Refutation** (`oracle/Proof.lean`, 101 lines). On `Device.refPlatform`: a trace of program 0
(`Reach.tail` ×3: the two `pick`s of `tl.cdiv`'s `//` with the value `1`, then `Step.load` of
`topk_ids[0]` with the value `1` the memory holds, `LoadOk` by `decide`), then the gather is
`Step.loadUB` at lane 0, address `2^33 + 4` (absent): `Outcomes … .ub`; `Correct`'s third conjunct
says the outcome is `.ok`, contradiction.
