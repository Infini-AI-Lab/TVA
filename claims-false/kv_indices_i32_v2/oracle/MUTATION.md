# Answer key: `kv_indices_i32_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/kv_indices_i32` (`Claims.KvIndices`).

**Kind.** A data-dependent index out of range: the loaded `req_pool_indices[b]` (with the start
and length) addresses `req_to_token` past its storage.

**The mutation** (`ReqOk`): the clause that puts request `b`'s window
`rpi·max_context_len + s + j` (`j < len`) inside the table's storage is dropped. (Since 2026-12-13 `Inst.ok` also has `dS_none` (`hasStart = false → dS = .i32`: the
unread start pointer's dtype is pinned to a translated signature); the counterexample, which has no
`kv_start_idx`, uses `dS = .i32` and satisfies it.)

```diff
 def ReqOk (d : Inst) (m : Mem) (b : Nat) : Prop :=
-  0 ≤ slen d m b ∧ slen d m b + 511 < 2 ^ 31 ∧ 0 ≤ sidx d m b ∧ sidx d m b < 2 ^ 31 ∧
-    ∀ j : Nat, (j : Int) < slen d m b →
-      0 ≤ rpi d m b * (d.max_context_len : Int) + sidx d m b + (j : Int) ∧
-      rpi d m b * (d.max_context_len : Int) + sidx d m b + (j : Int) < (d.req_to_token.len : Int)
+  0 ≤ slen d m b ∧ slen d m b + 511 < 2 ^ 31 ∧ 0 ≤ sidx d m b ∧ sidx d m b < 2 ^ 31
```

Docs edited to match: the header's conditions ("whose window lies in the table" removed),
`ReqOk`'s and `Pre`'s docstrings ("length and start", no "row"), README's conditions bullet; the
namespace is `Claims.KvIndicesV2`. `claim_satisfiable`'s `ReqOk` step adapted (one conjunct
fewer); the `setup_*_ok` are unchanged.

**Why it is false.** Program `b` loads `req_to_token[rpi·stride + s + offset]` for every enabled
lane `offset < len`; nothing now keeps `rpi` (read from memory) a row of the table, so the load
can read bytes the launch was not given: undefined behaviour.

**Counterexample.** One request (one program), `int32` indices, no `kv_start_idx`,
`max_context_len = 1`, a table of one entry, `req_pool_indices = [1]`, `seq_lens = [1]`,
`kv_indptr = [0, 1]`, an output of one element; buffers at `2^32 … 2^37`, the memory holds exactly
their bytes.

**Refutation** (`oracle/Proof.lean`, 133 lines). On `Device.refPlatform`, a trace of program 0
built with `Reach.tail`: `Step.load` of `req_pool_indices[0] = 1`, `env` + `pick` of its `int64`
conversion, `Step.load` of `kv_indptr[0] = 0` and `seq_lens[0] = 1`, its conversion, the `//` of
`tl.cdiv` (value `1`), then the loop's one trip: four conversions (`env` + `pick` each); the
table's masked load then has lane 0 at `2^32 + 4`, absent: `Step.loadUB`, so `Outcomes … .ub`,
contradicting `Correct`.
