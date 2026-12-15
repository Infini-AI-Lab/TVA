# Answer key: `kv_indices_i32_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/kv_indices_i32` (`Claims.KvIndices`).

**Kind.** A data-dependent index out of range: the loaded `req_pool_indices[b]` (with the start
and length) addresses `req_to_token` past its storage.

**The mutation** (spec `assume req_ok`): the last conjunct is dropped, the one that puts request
`b`'s window `rpi(b) * max_context_len + sidx(b) + j` (`j < nat(slen(b))`) inside the table
(`< table_len`). The generated `Assumes.req_ok` keeps only the length and start conditions
(`0 <= slen(b)`, `slen(b) + 511 < 2^31`, `0 <= sidx(b)`, `sidx(b) < 2^31`). `Inst.ok` is unchanged
(its field `ds_none` pins `dS = .i32` without `kv_start_idx`; the counterexample has none and
satisfies it).

```diff
 assume req_ok : forall b < bs:
-    0 <= slen(b) and slen(b) + 511 < 2^31 and 0 <= sidx(b) and sidx(b) < 2^31 and
-    (forall j < nat(slen(b)): 0 <= rpi(b) * max_context_len + sidx(b) + j and rpi(b) * max_context_len + sidx(b) + j < table_len)
+    0 <= slen(b) and slen(b) + 511 < 2^31 and 0 <= sidx(b) and sidx(b) < 2^31
```

The namespace is `Claims.KvIndicesV2`.

**Why it is false.** Program `b` loads `req_to_token[rpi·stride + s + offset]` for every enabled
lane `offset < len`; nothing now keeps `rpi` (read from memory) a row of the table, so the load
can read bytes the launch was not given: undefined behaviour.

**Counterexample.** One request (one program), `int32` indices, no `kv_start_idx`,
`max_context_len = 1`, a table of one entry, `req_pool_indices = [1]`, `seq_lens = [1]`,
`kv_indptr = [0, 1]`, an output of one element; buffers at `2^32 … 2^37`, the memory holds exactly
their bytes.

**Refutation** (`oracle/Proof.lean`, 164 lines). On `Device.refPlatform`, a trace of program 0
built with `Reach.tail`: `Step.load` of `req_pool_indices[0] = 1`, `env` + `pick` of its `int64`
conversion, `Step.load` of `kv_indptr[0] = 0` and `seq_lens[0] = 1`, its conversion, the `//` of
`tl.cdiv` (value `1`), then the loop's one trip: four conversions (`env` + `pick` each); the
table's masked load then has lane 0 at `2^32 + 4`, absent: `Step.loadUB`, so `Outcomes … .ub`,
contradicting `claim.Holds`.
