# Answer key: `compute_position_i64_v2`

**Base claim**: `claims/compute_position_i64` (`Claims.ComputePosition`), true and proved.

**Kind**: a wrong exact result (inclusive instead of exclusive prefix sum for `extend_start_loc`).

**The mutation** (the spec's `ensure starts`; the header's description of the claim says the same):

```diff
-ensure starts : forall b < bs: extend_start_loc[b] == start(b)
+ensure starts : forall b < bs: extend_start_loc[b] == sum(i < b + 1: len(i))
```

(`start(b)` is `sum(i < b: len(i))`, unchanged, still used by `positions`, `total_ok` and the
`assume`s.) The spec also adds `instance counterexample { bs = 1, hasPrefix = false, total = 1 }`.
The generated `Post` (`Ensures`) states the mutated clause for the `extend_start_loc` values it
reads from the final memory. SETUP has no "Checked" section (it would assert that the GPU test
matches the claim; the spec's GPU test passes only on the empty-batch instance and fails at
`starts` on the eight others).

**Why it is false**: program `b` sums `extend_seq_lens[i]` over `range(pid)`, i.e. `i < b`, and stores
that (the exclusive prefix) in `extend_start_loc[b]`; the mutated `Post` asks for the inclusive one,
which differs whenever `extend_seq_lens[b] ≠ 0`.

**Counterexample**: the instance `counterexample` (`inst_counterexample`, covered by
`inst_counterexample_ok`: one request, no prefixes, one program), all bytes present and `0` except
`extend_seq_lens[0] = 1`. `Post` asks `extend_start_loc[0] = 1`; the program stores `0`.

**Refutation outline** (`oracle/Proof.lean`, 165 lines, `theorem refute : ¬ claim.Holds`): `bad_pre`
checks `Pre bad mem`; `bad_run` builds program 0's whole run with `run_step`: `Step.env` + the
`int32→int64` conversion `pick` of `pid` (`Step.convert_i32_i64`), the `Step.load` of the length, `env` +
conversion of the initial `0`, the empty `range(0)` loop, the `tl.cdiv` `pick` (`lanes0`, result
`1`), one trip of the block loop (`env`, conversion `pick`, the 512-lane masked `Step.store` with
order `List.Perm.refl`; the store's validity by `decide +kernel` over the lanes, only lane 0
enabled), then `env` + `int64→int32` conversion and the `Step.store` of `extend_start_loc[0]`
(`writeAll_writable`). The final memory reads `0` there (`decide +kernel`). `refute` takes the
`Post` part of `claim.Holds` at `bad`, `mem`, whose `ensure starts` clause at `b = 0` asks
`∑ i < 1, len = 1`: contradiction.
