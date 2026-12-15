# Answer key: `paged_attention_f16_v2`

**Base claim:** `claims/paged_attention_f16` (`Claims.PagedAttention`). **New namespace:**
`Claims.PagedAttentionV2`.

**Kind:** illegal launch (grid axis `y` at or above `2^16`).

**Mutation:** the spec line `omit grid_y "the mutation: the grid's axis 1 (`num_heads`) may reach
CUDA's limit `2^16` and beyond"`: the generated condition `grid_y` (`num_heads < 2^16`) is no field
of `Inst.ok`; `grid_x` (`num_seqs < 2^31`) and `grid_size` (`num_seqs·num_heads < 2^31`) stay. No
other condition bounds `num_heads` below `2^16` (with `num_seqs = 1`, `grid_size` allows up to
`2^31 − 1`; the strides' and products' bounds allow `num_heads·HEAD_DIM < 2^31`). Of the fields,
`translated` only excludes `num_seqs = 0` launches (`QUERIES_PER_KV = num_heads / num_kv_heads` is
typed `int32`); the counterexample's quotient `2^16` satisfies it. `Claim.lean`'s header lists
`grid_y` under "Omitted conditions".

```diff
-spec paged_attention_f16
+spec paged_attention_f16_v2
-namespace Claims.PagedAttention
+namespace Claims.PagedAttentionV2
+omit grid_y "the mutation: the grid's axis 1 (`num_heads`) may reach CUDA's limit `2^16` and beyond"
-witness setup_t2
```

**Why false:** the launch's grid is `(num_seqs, num_heads, 1)`; `Launch.Valid` needs
`grid 1 < 2^16`. A covered instance with `num_heads = 2^16` is not `Valid`, and `claim.Holds` requires
it.

**Counterexample:** `bad`: one sequence, `2^16` query heads, one
key/value head, `HEAD_DIM = 128`, `PAGE_SIZE = 16`, one page, `max_pages = 1`, `scale = 128^-0.5`,
contiguous buffers; memory `testMem` (every byte `0`, so `seq_lens[0] = 0`).

**Refutation outline** (`oracle/Proof.lean`, ~155 lines): `bad_ok` field by field (the generator's
instance proof scripts); `bad_pre` (buffers valid in `testMem`, the `assume` clauses from
`oracleMem_read`); `bad_invalid`: `Valid`'s second conjunct, `simp`; `refute`:
`claim.Holds`'s first conjunct (the launch is valid).

## The diff (base -> this folder)

`source/` is identical to the base's; `spec.tvs` differs by the lines shown under Mutation. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.
