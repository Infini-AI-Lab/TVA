# Answer key: `logsumexp_fwd_f32_v2` (not shipped to a prover)

**Base claim**: `claims/logsumexp_fwd_f32` (`Claims.LogsumexpFwd`). **Kind**: out-of-bounds load.

**Mutation**: the spec line `omit x_fits "the mutation: `x` need not hold the `N * D` elements the
launch reads"` (namespace `Claims.LogsumexpFwdV2`): the generated condition `x_fits` (every element
of `x`'s view `[N, D]` lies below `x`'s storage length) is no field of `Inst.ok`; `z_fits`,
`z_x_disj` and the rest stay. `Claim.lean`'s header lists `x_fits` under "Omitted conditions".

```diff
-spec logsumexp_fwd_f32
+spec logsumexp_fwd_f32_v2
-namespace Claims.LogsumexpFwd
+namespace Claims.LogsumexpFwdV2
+omit x_fits "the mutation: `x` need not hold the `N * D` elements the launch reads"
```

**Why it is false.** Without `x_fits` a covered launch may give an `x` shorter than the `N·D` elements the kernel reads.
`Pre` only asks `x` to be `Valid` (its own `len` elements present), and `z_x_disj` is a disjointness
condition about addresses, so nothing else bounds `x.len`. The masked load of line 83 then reads
past the end of `x`: undefined behaviour, so the launch is not `claim.Holds`.

**Counterexample.** `N = D = BD = 1`, no scale (`hasScale = false`, `scale` the pattern `0`), `x = ⟨2^34, 0⟩` (no
element), `z = ⟨2^35, 1⟩`; the initial memory holds exactly `z`'s four bytes. Grid `(1, 1, 1)`:
one program.

**Refutation** (`oracle/Proof.lean`, `theorem refute : ¬ claim.Holds`):
1. `bad_ok`, `bad_pre`: every condition holds (`decide`, and the disjointness by `omega`).
2. A small `Walk` relation (a trace from the start reaching memory `m` with program `i` at `p`),
   with `Walk.step` (append one `LStep`) and `Walk.ub` (a `Step … .ub` gives `StuckUB`).
3. Program 0: `env` + `pick` for the three `int32 → int64` conversions (`i_n`, `i_d`,
   `tl.arange`), each with its determined value `IntV.ofInt 0`, then `Step.loadUB` at lane 0,
   address `2^34` (`mem.read = none`, `decide`).
4. `refute`: `WellBehaved.noUB` of `claim.Holds` contradicts that trace.
