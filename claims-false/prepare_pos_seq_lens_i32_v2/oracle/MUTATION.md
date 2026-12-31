# Answer key: `prepare_pos_seq_lens_i32_v2`

**Base claim**: `claims/prepare_pos_seq_lens_i32` (`Claims.PreparePosSeqLens`), true and proved.

**Kind**: a wrong exact result (off-by-one in `Post`: `<` became `≤`).

**The mutation** (spec `ensure positions`, `j < nat(qlen(r))` becomes `j < nat(qlen(r)) + 1`; the
spec's header sentence says `j <= q_r`):

```diff
-ensure positions : forall r < N: forall j < nat(qlen(r)): pos[nat(qsl(r) + j)] == computed(r) + j
+ensure positions : forall r < N: forall j < nat(qlen(r)) + 1: pos[nat(qsl(r) + j)] == computed(r) + j
```

The generated `Ensures.positions` (and so `Post`) changes accordingly; `Inst.ok` and `Pre` are the base's.

**Why it is false**: request `r` writes `pos[s_r + j]` only for `j < q_r` (mask `block < query_len`).
The mutated `Post` also asks `pos[s_r + q_r] = c_r + q_r`, an element request `r` never writes (and
that `Post`'s own frame says is unchanged unless another request writes it).

**Counterexample**: `bad := inst_setup_one_request` (`N = M = C = 1`, `T = 16`: one request, `max_num_reqs = 1`, two programs), all bytes present and
`0` except `num_computed_tokens[0] = 1`: slot `0`, `c = 1`, `query_start_loc = [0, 0]` (`q = 0`).
`Post` (r = 0, j = 0) asks `pos[0] = 1`; `pos[0]` stays `0`.

**Refutation outline** (`Proof.lean`, 132 lines): `bad_pre` checks `Pre` (`Buf.valid_of_present`); `bad_run` builds the
run with the kit's `run_step` (one `LStep` then the rest, via `Reach.head`): program 0's four `Step.load`s
(`LoadOk` by `decide`) and the `store1` of `seq_lens[0]` (`Step.store`, order `enabled addrs`), its
position loop has no trip; program 1 (zeroing, `tl.range(1, 1, 1024)`) is `ret ()` from the start.
The final memory reads `0` at `pos[0]` (`decide`). `claim.Holds`'s third conjunct gives `Post` there, whose
second conjunct at `r = j = 0` asks `1`: contradiction.
