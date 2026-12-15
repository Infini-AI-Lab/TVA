# Status (2026-12-15)

Every claim (75: claims/ and claims-false/) is written in the spec language: `spec.tvs` is the source;
`Claim.lean`, `translate.json`, `README.md` and `claim.json` are `tva-spec folder` output (spec/README.md). The model is
the kernel's machine translation; no hand-written claim or model remains (the old ones are in git history only).
`translate/gate.py` gates a claim: its spec equals its approved baseline (`baseline/<k>.tvs`), the generated files are
the tool's output, the library is unchanged, the translation matches Triton's TTIR, Claim.lean has no
sorry/axiom/native_decide, and the oracle proof checks without keeping the old claim. Full gate 2026-12-14/15: 75/75
PASS (translate/gate.log); the six claims changed after it (scaled_mm_int8 instances, `notest` marks) re-gated PASS.
gelu_and_mul_sparse_bf16 has a witness since 2026-12-15 (instance `setup_witness_1x2`, values given; a new last
alternative of the `witness … unfold` proof writes small range sums out), so every true claim with an `assume` has
`claim_satisfiable`; it and the four other `unfold { … }` claims re-gated PASS. `spec/check.sh` is green. Meaning differences from the old claims: spec/migration/<k>.json and spec/MIGRATION.md.

Everything below is the history of the earlier phase (generated models under the hand-written claims).

## History: generated models and direct proofs (2026-12-14)

User direction (2026-12-13): users 1. write the kernel, 2. translate it with `translate/`, 3. agents prove or refute
against TVA. No claim is a special case; claims carry only the translator's output as their model
(docs/WORKFLOW.md). Nothing is committed.

## Done

1. **Named pieces** (`tvatrans/pieces.py`): each loop body is `gen_<sig>_L<source line>`. `pieces_check.py`: 75/75
   claims, pieces = inline translation by `rfl`. `ttir_check.py` follows piece calls; 301 traced translations give
   identical events with and without pieces; TTIR 70 same + 5 reordered (as before).
2. **Migration** (`migrate.py`): hand models removed from every `Claim.lean` (moved to `oracle/Proof/Hand.lean` with
   conditional link lemmas and `holds_congr` glue); the dispatcher's uncovered rows are `{ body := fun _ => .ub }`;
   the corpus has each dispatcher's `"binders"`. The conditions and specification of all 75 claims are unchanged
   (diff: only hand-model blocks removed, and the `model` docstring).
3. **New gate** (`gate.py`): baseline outside the translation section (`baseline/<claim>.lean`), library unchanged,
   section == translator output (`adopt.py --check`), TTIR, no sorry/native_decide/axiom/handModel, oracle.
   All 75 PASSED on the migrated layout (log after "=== NEW GATE START").
4. `kernel_rfl` / `check_kernel_rfl` removed from the translator, adopt.py and every corpus file.
5. Docs: docs/WORKFLOW.md (new), README.md, translate/README.md, translate/corpus/README.md, docs/PROVING.md §8
   (vec_add on the generated model).

## Proofs moved onto the generated model (Sonnet agents, 8 batches + 2 single)

**Ported and gated PASS (64):**
- vec_add_f32 (single-claim agent)
- chunk_delta_h_bf16 (single-claim agent; now direct, no Hand.lean and no special tactic)
- ep_src2dst_i32, prepare_pos_seq_lens_i32, topk_log_softmax_f32, tma_persistent_matmul_f16
- seeded_dropout_f32_v2, rejection_expand_f32, combine_draft_tokens_i32, slot_mappings_i64, logsumexp_fwd_f32,
  matmul_f16, merge_attn_states_bf16, streamk_matmul_f16, layer_norm_gated_fwd_bf16
- write_req_to_token_pool_i32, count_expert_tokens_i32, matmul_e5m2, kv_cache_write_bf16, gdn_gating_bf16,
  paged_attention_f16, chunk_fwd_o_bf16, l2norm_fwd_bf16_v2, layer_norm_fwd_f16_v2, count_expert_tokens_i32_v2
- logsumexp_fwd_f32_v2, l2norm_fwd_bf16, chunk_cumsum_f32, layer_norm_fwd_bf16, logprob_ranks_i64,
  vocab_embedding_bf16, mean_pooling_fwd_bf16, attn_bwd_f16
- moe_router_bf16, rotary_varlen_bf16, ssd_bmm_chunk_bf16, ssd_state_passing_f32, route_histogram_i32,
  rejection_greedy_i32, logsigmoid_fwd_bf16, logsigmoid_fwd_bf16_v2, kv_indices_i32_v2, paged_attention_f16_v2
- gdn_gating_bf16_v2, matmul_f16_v2, kv_cache_write_bf16_v2, attn_bwd_pre_f16, moe_sum_reduce_bf16,
  token_bitmask_f32, gelu_and_mul_sparse_bf16, persistent_matmul_f16, ssd_chunk_state_bf16, lora_shrink_bf16
- softmax_f32, l2norm_bwd_bf16, softmax_f32_v2, compute_position_i64_v2, swiglu_fwd_bf16_v2, seeded_dropout_f32,
  num_kv_splits_i32, fused_moe_bf16, scaled_mm_int8, prefill_attn_varlen_bf16, chunk_global_cumsum_f32

**Ported, agent's check_oracles OK, NOT yet gated (6; gate stopped by the pause):**
block_scaled_matmul_mxfp8, layer_norm_fwd_f16, swiglu_fwd_bf16, compute_position_i64,
prepare_pos_seq_lens_i32_v2, attn_fwd_f16.
Resume: `cd translate && for k in …; do ~/fpv/tva/.venv/bin/python gate.py $k; done`.

**Still on oracle/Proof/Hand.lean (5; passed the migration gate as is):**
extend_attn_bf16, kv_indices_i32, chunk_bwd_dv_local_bf16, recompute_wu_bf16, ssd_chunk_scan_bf16. Agents judged
the port too large without attempting it (4–10k-line proofs over many generated signatures).

**Proofs that keep the old hand program as a restatement inside the proof, linked to `model` by `rfl` (no
Hand.lean):** attn_bwd_f16, num_kv_splits_i32, scaled_mm_int8, attn_fwd_f16. Smaller proof-local helpers (constants,
a `compute_pid`, `_load_ptr`, …) remain in several others (agents' reports).

## Open

- Gate the 6 ungated ports; optionally a second pass on the 5 Hand.lean claims and the 4 full restatements.
- The library's trust statement (module docstring of lean/TVA/Claim.lean) still says "the transcription";
  waiting for the user's OK to change it (a library edit; the gate checks lean/TVA against HEAD).
- check.py (hand model = translation) is retired; `migrate.py` is one-time.
- Commit: not asked yet.
- Backups: scratchpad `backup_pre_migration.tgz` (state before migration); each agent's oracle backups in
  scratchpad/batch_<n>/.

## 2026-12-14 (resumed)

- User clarification: step 1 is the kernel AND its claim in the spec language (spec/, `.tvs`).
- **Spec integration**: `tva-spec lean` takes no hand model (`model "…"` is an error); it builds the translator's
  signature from the spec (spec/tvaspec/translated.py: tensors → pointers, int32/int64 → integer args, const/bool/int
  → constexprs, literals → fixed, `if b then some(t) else none` → two signatures, `python (…)`-only args → dropped /
  none / fixed), writes the translation into the claim, an auto condition `translated` in `Inst.ok`,
  `translation_ok`, and `translate.json` (for `ttir_check.py translate.json`). All 5 spec examples switched
  (Model.lean deleted); `spec/check.sh` all ok, incl. vec_add's equivalence to claims/vec_add_f32 and its proof; TTIR
  same for all 5. Docs: docs/WORKFLOW.md, spec/README.md.
- Gated since resume: block_scaled_matmul_mxfp8, layer_norm_fwd_f16, swiglu_fwd_bf16, compute_position_i64,
  prepare_pos_seq_lens_i32_v2, attn_fwd_f16 (PASS); kv_indices_i32 (direct, PASS); recompute_wu_bf16 (Hand.lean
  removed; parameterised restatement linked by rfl, PASS).
- chunk_bwd_dv_local_bf16, extend_attn_bf16, ssd_chunk_scan_bf16: Hand.lean removed, gate PASS.
- **All 75 claims: generated model, no Hand.lean, no handModel/model_eq/holds_congr/main_hand, gate PASS.**
- **Cleanup done (2026-12-14):** the 8 proofs that restated part of the kernel (attn_bwd_f16, num_kv_splits_i32,
  scaled_mm_int8, attn_fwd_f16, recompute_wu_bf16, chunk_bwd_dv_local_bf16, extend_attn_bf16, ssd_chunk_scan_bf16)
  now walk the generated code; each gate PASS and committed on branch `generated-models`. Remaining proof-local
  helpers are predicates, invariants, constants, pure tensor expressions, one-op rules, and (ssd) lemma statements
  copied from the translation by a script.
- gate.py now clears its oracle build dir before each check (a stale .olean of a deleted module could otherwise
  satisfy an import); every oracle import was verified to name an existing source.
