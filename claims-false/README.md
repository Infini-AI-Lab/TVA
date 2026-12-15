# False claims

Each folder `<kernel>_v2/` is a claim that is **false**: one of the fixed claims in `../claims/` with a single
mutation, written in the same style as a true claim, so a prover cannot tell it apart. Its `oracle/Proof.lean` proves
`theorem refute : ¬ claim.Holds` and passes the grader (`tva-check`, verdict `refuted`); `oracle/MUTATION.md` is the
answer key (the diff from the base claim, why the claim is false, the counterexample, the outline of the proof).
A task built from one (`sandbox/make_task.py <kernel>_v2`) settles only with a checked refutation.

Each is written in the spec language like a true claim (`spec.tvs`, with the generated `Claim.lean`, `translate.json`,
`README.md`, `claim.json`): the mutation is an `omit <condition>` line (a generated condition left out, for a
deliberately false claim), a dropped `require` or `assume`, or a changed `ensure`. A prover sees only a folder's claim
files (`Claim.lean`, `claim.json`, `README.md`, `SETUP.md`, `source/`: `sandbox/claim_files.py`), never this file or
`oracle/`. No mutation touches a tolerance. A false claim needs no `witness`: its refutation exhibits a covered launch.

| claim | kind | mutation (in `spec.tvs`) | refuted by |
|---|---|---|---|
| `paged_attention_f16_v2` | illegal launch | `omit grid_y` (the grid's axis 1, `num_heads`, below `2^16`) | grid axis 1 ≥ `2^16`: `¬ Launch.Valid` |
| `seeded_dropout_f32_v2` | illegal launch | `omit blocks` (`BLOCK_SIZE` a power of two) | block `[3]` is not `TritonOk`: `¬ Launch.Valid` |
| `matmul_f16_v2` | out-of-bounds load | `omit a_fits` | first load of `a` past its end |
| `softmax_f32_v2` | out-of-bounds load | `omit x_fits` | first load past `x`'s end |
| `logsumexp_fwd_f32_v2` | out-of-bounds load | `omit x_fits` | first load past `x`'s end |
| `swiglu_fwd_bf16_v2` | out-of-bounds store | `omit z_fits` | the store after the loads, past `z`'s end |
| `l2norm_fwd_bf16_v2` | out-of-bounds store | `omit y_fits` | the store of `y` past its end |
| `gdn_gating_bf16_v2` | `int32` wrap | `require arow_le` dropped (`(batch-1)·stride_a + H ≤ 2^31`) | `i_b · stride_a` wraps to `-2^31`: a load below `a` |
| `layer_norm_fwd_f16_v2` | `int32` wrap | `require rows_lt` dropped (`(M − 1)·N < 2^31`) | the in-kernel `row * stride` wraps to `-2^31`: a load below `x` |
| `kv_cache_write_bf16_v2` | `int32` wrap | `num_heads·head_size < 2^31` (the base's `translated` side condition) lifted: `translate style range_split` models the constexpr's wider types | the tile position `tile·TILE + arange` wraps: a key load below its buffer |
| `count_expert_tokens_i32_v2` | data-dependent index | `assume ids_lt` dropped (map entries below the map's length) | an id read from memory indexes past `expert_map` |
| `kv_indices_i32_v2` | data-dependent index | the window-in-table clause of the request condition dropped | a request's window read past `req_to_token` |
| `logsigmoid_fwd_bf16_v2` | race | `omit y_x_disj` (`y` disjoint from `x`) | program 0 stores `y[0]` = the bytes program 1 loads as `x[1]`: `¬ WellBehaved` |
| `prepare_pos_seq_lens_i32_v2` | wrong exact result | `ensure positions`: `j < qlen` → `j ≤ qlen` | a full run whose `pos` misses the extra element |
| `compute_position_i64_v2` | wrong exact result | `ensure starts`: the start is the inclusive running sum | a full run that stores the exclusive one |

Check one: `translate/gate.py <kernel>_v2` (the spec against its baseline, the generated files, the translation against
Triton's TTIR, and the refutation).
