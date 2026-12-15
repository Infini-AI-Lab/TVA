# Answer key: `matmul_f16_v2`

**Base claim:** `claims/matmul_f16` (`Claims.Matmul`). **New namespace:** `Claims.MatmulV2`.

**Kind:** out-of-bounds load (the program's first memory access, after 20 silent steps).
**Not the assigned kind.** The assigned mutation (drop `grid_x`, so that a covered launch has
`≥ 2^31` programs) does not make the claim false: `M_ctx` (`M ≤ 2^22`) and `N_dim` (`N ≤ 2^17`)
already give `cdiv(M,128)·cdiv(N,256) ≤ 2^15·2^9 = 2^24`. Even without `M_ctx`, `c_inj` with
`cm_fit`/`cn_fit` (`M·N` distinct `int32` offsets) bounds the grid near `2^18`. The grid is the only
part of matmul's launch an instance can make invalid (the block shapes are constants, grid axes `y`,
`z` are `1`), so no single condition of the illegal-launch kind exists in this claim; a different
kind was chosen.

**Mutation:** the spec line `omit a_fits "the mutation: `a`'s storage need not hold the matrix `a`"`:
the generated condition `a_fits` (every element of `a`'s view `[M, K]` at strides `stride_am`,
`stride_ak` lies below `a`'s storage length) is no field of `Inst.ok`. No other condition bounds
`a`'s length (`c_a_disj` speaks of `a.elems`, which does not depend on `a.len`; the spec's `a_fit`
is the `int32` offset bound, not a storage bound). `b_fits`, `c_fits` stay. `Claim.lean`'s header
lists `a_fits` under "Omitted conditions".

```diff
-spec matmul_f16
+spec matmul_f16_v2
-namespace Claims.Matmul
+namespace Claims.MatmulV2
+omit a_fits "the mutation: `a`'s storage need not hold the matrix `a`"
```

**Why false:** a covered launch may have an `a` shorter than the matrix. Program `0` first does
only silent steps, then loads its `128 × 64` tile of `a` with every lane enabled (`K = 128`); a lane
past `a`'s end reads bytes the launch was not given: `Step.loadUB`, outcome `ub`.

**Counterexample:** `bad`: `M = 1`, `N = K = 128`, contiguous
strides (`stride_am = 128`, `stride_ak = 1`, …), one program, `a` of **one** element at `2^32`,
`b = ⟨2^34, 16384⟩`, `c = ⟨2^36, 128⟩`; the memory holds exactly the three buffers' bytes.

**Refutation outline** (`oracle/Proof.lean`, ~200 lines): `bad_ok` (each field of `Inst.ok` by `norm_num [bad, steps]` and the generator's proof scripts; `a`'s length is
none of them); `bad_pre` (buffers valid in `mem`, `Assumes` by `norm_num`). A small kit: `Silent` (silent steps of
one program with memory unchanged), `reach_trans`, `silent_reach` (silent steps of program `i` are a
launch trace), `pick_lanes` / `pick_guard` / `pick_convert` (a total lanewise `pick`, a true guard,
the `f32 → f16` conversion via `convRel_cvt16`, copied from the base oracle). `bad_prog`: 7 lanewise
picks (`num_pid_m`, `num_pid_n`, `group_id`, `pid_m`'s two `%`, `pid_n`'s `%` and `//`), the 8
`tl.assume` guards, 3 more lanewise picks (`offs_am`, `offs_bn` by `decide +kernel`, the loop bound),
then `tl.forRange` unfolded (`simp only [Prog.bind, tl.forRange]`, `rw [ite_eq_left (by decide)]`,
the trip count generalised and fixed at `2`), the `env` step and the conversion pick of the load's
`other`; then `Step.loadUB` at lane `(0, 1)`, address `2^32 + 2`. `bad_ub` lifts it to `Outcomes …
.ub`; `refute` applies `claim.Holds` to `bad`, `bad_ok`, `bad_pre` and gets the outcome `.ub` from `bad_ub`, a contradiction. The whole file checks in about 5 s.

## The diff (base -> this folder)

`source/` is identical to the base's; `spec.tvs` differs by the lines shown under Mutation. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.
