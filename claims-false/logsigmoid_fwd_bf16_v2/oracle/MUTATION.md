# Answer key: `logsigmoid_fwd_bf16_v2` (never shipped to a prover)

**Base claim.** `~/fpv/tva/claims/logsigmoid_fwd_bf16` (`Claims.LogsigmoidFwd`).

**Kind.** A race between programs.

**The mutation** (`Inst.ok`): the condition `y_x` (the written elements of `y` share no byte with
the read elements of `x`) is dropped. (Since 2026-12-13 `Inst.ok` also has `D_lt` (`D < 2^63`: Triton
rejects a larger constexpr `D`), the machine translation's range assumption; the counterexample's
`D = 1` satisfies it.)

```diff
   y_len : d.T ≤ d.y.len
-  /-- The elements of `y` the launch writes share no byte with the elements of `x` it reads (the
-  host allocates `y` fresh). -/
-  y_x : Disjoint (d.y.elems (ySet d)) (d.x.elems (xSet d))
   t_fin : d.temperature.isFinite = true
```

Edited to match: the header's conditions and `Inst.ok`'s docstring (the disjointness clause
removed), README's conditions bullet; `xSet` (used only by `y_x`), `bytes_disj` and `xIdx_lt`
(used only by `mk_ok`'s `y_x` step) removed so no orphan hints at disjointness; `mk_ok` adapted
(one field fewer). `claim_satisfiable` and every `setup_*_ok` unchanged. Namespace
`Claims.LogsigmoidFwdV2`. The host descriptions ("a fresh contiguous `y`") are kept: they
describe the host, not the conditions.

**Why it is false.** With `y` overlapping `x` shifted by one block, program `p`'s store of `y`'s
block `p` writes the bytes program `p + 1` loads as its block of `x`, with no ordering between
programs (`HB` is program order only): an `InterRace`, so the launch is not `WellBehaved`, hence
not `Correct`. (`y = x` exactly would instead give an `IntraRace` in every program.)

**Counterexample.** `N = 2`, `D = 1`, `sx = 1`, `B = 1` (two programs), `temperature = 1.0`
(`t1`), `x = ⟨2^34, 2⟩`, `y = ⟨2^34 + 2, 2⟩` (`y[0]` = bytes of `x[1]`); memory: the six bytes from
`2^34`, all `0` (every input `+0`).

**Refutation** (`oracle/Proof.lean`, 267 lines; it is the race, not a `Post` failure). From
`Correct` take `WellBehaved` (`hwb`). Build one trace: program 1's steps up to its load of `x[1]`
(integer conversions `env` + `pick` with the sign-extended values, `//` and `%` with explicit
values, `Step.load` with the value in memory), then program 0's integer steps, its load of `x[0]`,
every float `pick` and `env`, and its store. The float values are never computed: `advP` takes an
allowed value from `hwb.noUB` (a `pick` with none would be stuck on undefined behaviour), and
`advS` gets `StoreOk` the same way. `adv` keeps configurations as `⟨m, update ps i p⟩` (without
it the nested configurations blow up `isDefEq`). `race` then shows `InterRace` on
`(L ++ [load of x[1] by program 1]) ++ (M ++ [store of y[0] by program 0])` (byte `2^34 + 2` in
both, different programs, no atomics, `HB` relates only steps of one program, `HB.same`), and
`hwb.noInterRace` gives the contradiction.
