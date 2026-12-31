# Answer key: `logsigmoid_fwd_bf16_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/logsigmoid_fwd_bf16` (`Claims.LogsigmoidFwd`).

**Kind.** A race between programs.

**The mutation** (spec): the line `omit y_x_disj "the mutant: `y` may share bytes with the elements
of `x` the launch reads"`. The generated condition `y_x_disj` (the written elements of `y` share no
byte with the read elements of `x`) is no field of `Inst.ok`; `Claim.lean`'s header lists it under
"Omitted conditions". `spec.tvs` is otherwise the base's but for the name and namespace
(`Claims.LogsigmoidFwdV2`).

```diff
+omit y_x_disj "the mutant: `y` may share bytes with the elements of `x` the launch reads"
```

**Why it is false.** With `y` overlapping `x` shifted by one block, program `p`'s store of `y`'s
block `p` writes the bytes program `p + 1` loads as its block of `x`, with no ordering between
programs (`HB` is program order only): an `InterRace`, so the launch is not `WellBehaved`, hence
not `claim.Holds`. (`y = x` exactly would instead give an `IntraRace` in every program.)

**Counterexample.** `N = 2`, `D = 1`, `sx = 1`, `B = 1` (two programs), `temperature = 1.0`
(`t1`), `x = ⟨2^34, 2⟩`, `y = ⟨2^34 + 2, 2⟩` (`y[0]` = bytes of `x[1]`); memory: the six bytes from
`2^34`, all `0` (every input `+0`).

**Refutation** (`oracle/Proof.lean`, 189 lines; it is the race, not a `Post` failure). From
`claim.Holds` take `WellBehaved` (`hwb`). Build one trace: program 1's steps up to its load of `x[1]`
(integer conversions `env` + `pick` with the sign-extended values, `//` and `%` with explicit
values, `Step.load` with the value in memory), then program 0's integer steps, its load of `x[0]`,
every float `pick` and `env`, and its store. The float values are never computed: the kit's `Reach.pick` takes an
allowed value from `hwb.noUB` (a `pick` with none would be stuck on undefined behaviour), and
`Reach.store` gets `StoreOk` the same way. `Reach.step_update` keeps configurations as `⟨m, update ps i p⟩` (without
it the nested configurations blow up `isDefEq`). `InterRace.of_steps` then shows `InterRace` on
`(L ++ [load of x[1] by program 1]) ++ (M ++ [store of y[0] by program 0])` (byte `2^34 + 2` in
both, different programs, no atomics, `HB` relates only steps of one program, `HB.same`), and
`hwb.noInterRace` gives the contradiction.
