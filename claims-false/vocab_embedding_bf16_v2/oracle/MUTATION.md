# Answer key: `vocab_embedding_bf16_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/vocab_embedding_bf16` (`Claims.VocabEmbedding`). **New namespace:**
`Claims.VocabEmbeddingV2`.

**Kind.** A race between programs.

**The mutation** (spec `assume ids`): the lower bound `0 <=` on an added-range id's local row is
dropped, so an id of the added range is bounded only from above, like the original range's
conjunct next to it. The generated `Assumes.ids` changes the same way; `Inst.ok`, the launch, the
instances, `claim_satisfiable` and the prover-visible prose are otherwise the base's (`SETUP.md`
and `source/` unchanged).

```diff
-spec vocab_embedding_bf16
+spec vocab_embedding_bf16_v2
-namespace Claims.VocabEmbedding
+namespace Claims.VocabEmbeddingV2
 assume ids : forall r < n_tokens:
     (in_org(input_[r]) -> input_[r] - org_vocab_start_index < weight_rows) and
-    (in_added(input_[r]) -> 0 <= input_[r] - added_offset < weight_rows)
+    (in_added(input_[r]) -> input_[r] - added_offset < weight_rows)
```

Why it is plausible: for an id `≥ added_vocab_start_index`, `id - added_offset ≥ (org_vocab_end_index
- org_vocab_start_index) + num_org_vocab_padding ≥ 0` whenever `org_vocab_start_index ≤
org_vocab_end_index`, which `SETUP.md` describes as how the host's shards look; an author would
think the lower bound redundant. But no `require` orders the two (`vocab_range` only asks each to be
in `[0, 2^63)`).

**Why it is false.** With `org_vocab_start_index > org_vocab_end_index` (an empty original range),
`added_offset > added_vocab_start_index`, and an id of the added range gets a negative local row:
the kernel's weight load (source lines 94-98) reads `weight_ptr + local_id * weight_stride0 + cols`
before the weight. Nothing keeps those bytes away from `output` (`output_weight_disj` speaks of the
weight's elements, rows `0 .. weight_rows - 1`), so a program can read output bytes that another
program writes, with no ordering between programs (`HB` is program order only): an `InterRace`,
so the launch is not `WellBehaved`.

**Counterexample.** `idx_t = i64`, `n_tokens = 2`, `hidden_dim = BLOCK_H = weight_stride0 = 128`,
`weight_rows = 1`, `org_vocab_start_index = 1`, `org_vocab_end_index = 0`, `num_org_vocab_padding = 0`,
`added_vocab_start_index = 0`, `added_vocab_end_index = 1` (so `added_offset = 1`); `input_ =
⟨2^35, 2⟩`, `output = ⟨2^34, 256⟩`, `weight = ⟨2^34 + 512, 128⟩`; memory `testMem` (every byte `0`, so
both ids are `0`: added range, local row `-1`). The weight's row `-1` is bytes `[2^34 + 256, 2^34 +
512)`, `output`'s row `1`. Grid `(2, 1)`: two programs.

**Refutation** (`oracle/Proof.lean`, 231 lines, checks in about 15 s). From `claim.Holds` at `bad`,
`testMem` take `WellBehaved` (`hwb`). One trace: program 0's steps (`env` and conversion `pick`s with
the exact sign-extended values, the id load with value `0` read from `testMem`, the conversion of
`other` by `advP`) up to its weight load (`advL`: some load result exists, else undefined
behaviour), whose event reads byte `2^34 + 256` (lane 0, by `decide`); then program 1's same steps
through its weight load and its store (`advS`), whose event writes byte `2^34 + 256`. `InterRace.of_steps` builds
the `InterRace` (different programs, no atomics, `HB.same`), and `hwb.noInterRace` gives the
contradiction. The trace-kit lemmas (`Reach.step_update`, `advP`, `advS`, `InterRace.of_steps`, `HB.same`) follow
`logsigmoid_fwd_bf16_v2`'s; `advL` is new.
