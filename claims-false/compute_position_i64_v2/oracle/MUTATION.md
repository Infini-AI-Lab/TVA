# Answer key: `compute_position_i64_v2`

**Base claim**: `claims/compute_position_i64` (`Claims.ComputePosition`), true and proved.

**Kind**: a wrong exact result (inclusive instead of exclusive prefix sum for `extend_start_loc`).

**The mutation** (`Post`, second conjunct; the header and `Post`'s docstring say the same):

```diff
     (∀ b : Nat, b < d.bs → ∃ v : I32,
       fin.read .i32 (d.extend_start_loc.ptr (b : Int)).addr = some v ∧
-      v.toInt = start d init b) ∧
+      v.toInt = ∑ i ∈ Finset.range (b + 1), len d init i) ∧
```

(`start d init b = ∑ i ∈ Finset.range b, len d init i`, unchanged, still used by `Pre`, `posOut` and the
positions conjunct.) Doc edits: README's bullet and kernel paragraph ("stores `start(b)`" → "stores the
running sum"), the README's `check_gpu.py` paragraph and SETUP's "Checked on the H200" section removed
(they asserted the GPU run matches `Post`, and SETUP listed "the inclusive running sum as the start"
among the wrong outputs).

**Why it is false**: program `b` sums `extend_seq_lens[i]` over `range(pid)`, i.e. `i < b`, and stores
that (the exclusive prefix) in `extend_start_loc[b]`; the mutated `Post` asks for the inclusive one,
which differs whenever `extend_seq_lens[b] ≠ 0`.

**Counterexample**: `mk 1 false 1` (one request, no prefixes, one program), all bytes present and `0`
except `extend_seq_lens[0] = 1`. `Post` asks `extend_start_loc[0] = 1`; the program stores `0`.

**Refutation outline** (`Proof.lean`, 160 lines): `bad_pre` checks `Pre`; `bad_run` builds program 0's
whole run with `run_step`: `Step.env` + the `int32→int64` conversion `pick` of `pid` (`conv_32_64`),
the `Step.load` of the length, `env` + conversion of the initial `0`, the empty `range(0)` loop, the
`tl.cdiv` `pick` (`lanes0`, result `1`), one trip of the block loop (`env`, conversion `pick`, the
512-lane masked `Step.store` with order `enabled addrs`; `StoreOk` by `decide +kernel` over the lanes,
only lane 0 enabled), then `env` + `int64→int32` conversion and the `store1` of `extend_start_loc[0]`
(`writeAll_writable`). The final memory reads `0` there (`decide +kernel`). `Correct`'s third conjunct
gives `Post`, whose second conjunct at `b = 0` asks `∑ i < 1, len = 1`: contradiction.
