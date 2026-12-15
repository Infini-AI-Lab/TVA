# Answer key: `l2norm_fwd_bf16_v2` (not shipped to a prover)

**Base claim**: `claims/l2norm_fwd_bf16` (`Claims.L2NormFwd`). **Kind**: out-of-bounds store.

**Mutation**: the spec line `omit y_fits "the mutant: `y` need not hold the elements the launch
writes"` (namespace `Claims.L2NormFwdV2`): the generated condition `y_fits` (every element of `y`'s
view `[T, D]` lies below `y`'s storage length) is no field of `Inst.ok`. `x_fits`, `rstd_fits` and
the disjointness conditions (`y_x_disj`, `y_rstd_disj`, ...) stay. `Claim.lean`'s header lists `y_fits`
under "Omitted conditions". `spec.tvs` is otherwise identical to the base's:

```diff
-spec l2norm_fwd_bf16
+spec l2norm_fwd_bf16_v2
-namespace Claims.L2NormFwd
+namespace Claims.L2NormFwdV2
+omit y_fits "the mutant: `y` need not hold the elements the launch writes"
```

**Why it is false.** Without `y_fits` a covered launch may give a `y` shorter than the `T·D` elements the kernel writes
(`Pre` only makes `y`'s own `len` elements valid; `y_x_disj` and `y_rstd_disj` are disjointness conditions). The
kernel's masked store of `y` (line 59) then writes past the end of `y`: undefined behaviour.

**Counterexample.** `T = D = BD = BT = NB = 1`, `eps = eps1e6` (the claim's own `1e-6`), `x = ⟨2^30, 1⟩`,
`y_t = .bf16`, `y = ⟨2^31, 0⟩` (no element), `rstd = ⟨2^31 + 2^30, 1⟩`; the initial memory has
every byte present (`0`) except the two at `2^31`. One program.

**Refutation** (`oracle/Proof.lean`, `theorem refute : ¬ claim.Holds`):
1. `bad_ok`, `bad_pre` (the row-sum bound as in `claim_satisfiable`: `x[0] = +0`, `eps ≤ 1`).
2. `Walk` as in the other two, plus `Walk.pick'` and `Walk.load'`: under the hypothesis `hn` that no
   reachable state is `StuckUB` (`WellBehaved.noUB`), a `pick` has an allowed value and a load has a
   `LoadOk` value (otherwise `pickUB`/`loadUB` is reachable). So the float steps need no device
   facts: their values stay symbolic.
3. Program 0: the conversions of `i_t`, `tl.arange(0, BT)`, `T` with their determined values; then
   a `repeat` of `env` / `pick'` / `load'` through the load of `x`, `tl.cvt`, `*`, `tl.sum`, `+ eps`,
   `tl.sqrt`, `/`, `*`, `tl.cvt`; then `Step.storeUB`: lane `(0, 0)` addresses `2^31`, not
   `Writable` (`decide`).
4. `refute` (= `refute_hand`): from `claim.Holds`, `noUB` gives `hn`, and the walk ends in a `StuckUB` state.
