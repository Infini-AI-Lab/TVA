# Answer key: `prepare_pos_seq_lens_i32_v2`

**Base claim**: `claims/prepare_pos_seq_lens_i32` (`Claims.PreparePosSeqLens`), true and proved.

**Kind**: a wrong exact result (off-by-one in `Post`: `<` became `≤`).

**The mutation** (`Post`, second conjunct; the header and `Post`'s docstring say the same):

```diff
-    (∀ r : Nat, r < d.N → ∀ j : Nat, (j : Int) < qlen d init r → ∃ v : I64,
+    (∀ r : Nat, r < d.N → ∀ j : Nat, (j : Int) ≤ qlen d init r → ∃ v : I64,
       fin.read .i64 (d.pos.ptr (qsl d init r + (j : Int))).addr = some v ∧
       v.toInt = computed d init r + (j : Int)) ∧
```

Doc edits: README's bullet (`j < q_r` → `j ≤ q_r`), its race paragraph (`pos[s_r .. s_r + q_r)` →
"its tokens' elements of `pos`"), the `check_gpu.py` sentence of the README and SETUP's "Checked on
the H200" section removed (they asserted the GPU run matches `Post`).

**Why it is false**: request `r` writes `pos[s_r + j]` only for `j < q_r` (mask `block < query_len`).
The mutated `Post` also asks `pos[s_r + q_r] = c_r + q_r`, an element request `r` never writes (and
that `Post`'s own frame says is unchanged unless another request writes it).

**Counterexample**: `mk 1 1 16` (one request, `max_num_reqs = 1`, two programs), all bytes present and
`0` except `num_computed_tokens[0] = 1`: slot `0`, `c = 1`, `query_start_loc = [0, 0]` (`q = 0`).
`Post` (r = 0, j = 0) asks `pos[0] = 1`; `pos[0]` stays `0`.

**Refutation outline** (`Proof.lean`, 133 lines): `bad_pre` checks `Pre`; `bad_run` builds the run with
`run_step` (one `LStep` then the rest, via a `Reach.head` lemma): program 0's four `Step.load`s
(`LoadOk` by `decide`) and the `store1` of `seq_lens[0]` (`Step.store`, order `enabled addrs`), its
position loop has no trip; program 1 (zeroing, `tl.range(1, 1, 1024)`) is `ret ()` from the start.
The final memory reads `0` at `pos[0]` (`decide`). `Correct`'s third conjunct gives `Post` there, whose
second conjunct at `r = j = 0` asks `1`: contradiction.
