# Answer key: `token_bitmask_f32_v2` (never shipped to a prover)

**Base claim**: `claims/token_bitmask_f32` (`Claims.TokenBitmask`), true and proved. **New namespace**:
`Claims.TokenBitmaskV2`.

**Kind**: a wrong exact result (the bit order inside a bitmask word: most significant first instead of
least significant first).

**The mutation** (spec `def cleared`, used by `ensure masked` and by the `writes` clause; the header sentence
and the def's description say the same):

```diff
-def cleared(k : nat, c : nat) : prop := (bitmask[nat(row(k)), c // 32] // 2^(c % 32)) % 2 == 0
-  "... bit `c % 32` (the least significant is bit `0`) of the `int32` element `bitmask[row, c / 32]`"
+def cleared(k : nat, c : nat) : prop := (bitmask[nat(row(k)), c // 32] // 2^nat(31 - c % 32)) % 2 == 0
+  "... bit `31 - c % 32` (token `32 j` is the most significant bit, bit `31`) of the `int32` element `bitmask[row, c / 32]`"
```

The generated `cleared` (so `Ensures.masked`, `logitsWrites` and `Post`) changes accordingly; `Inst.ok`, `Pre`,
the model, the instances and `claim_satisfiable` are the base's. `SETUP.md` and `source/` are unchanged (they
never state the bit order).

**Why it is false**: the kernel computes `(packed >> arange(32)) & 1 == 0` and reshapes `[128, 32]` to `[4096]`,
so token `c` uses bit `c % 32` counted from the least significant end (xgrammar's layout). The claim reads bit
`31 - c % 32`; for a word whose two bits differ the kernel leaves a token the claim asks to be `-inf`.

**Counterexample**: `bad := inst_setup_bs1_v32000` (one row, vocabulary `32000`, `132` programs); every byte
`0` except the low byte of `bitmask[0, 0]`, which is `1` (word value `1`). Token `0`: the kernel reads bit `0`
= `1` and does not write `logits[0, 0]` (it stays `0.0`); `Post` reads bit `31` = `0` and asks
`logits[0, 0] = -inf`.

**Refutation outline** (`Proof.lean`, 139 lines, plus the base's walk `Proof/{Basic,Prog,Tail,Trip,Run}.lean`,
911 lines, copied with only the namespace changed): `frame_correct` reuses the base's `safe_program`,
`progElems_disjoint`, `correct_of_safe` to show every covered launch is `Correct` for the frame-only
post-condition "every byte outside every program's `W` is unchanged" (`W` = the cells whose true bit
`c % 32` is `0`). In `refute`: `claim.Holds` at `bad`/`mem` gives `WellBehaved`, so an outcome exists
(`WellBehaved.exists_outcome`); it is `.ok fin` with the mutated `Post` and with the frame. `not_W`: no byte of
`logits[0, 0]` is in any `W` (`cell` is injective for one row; bit `0` of word `1` is set, `decide +kernel`), so
`fin` reads at `logits[0, 0]` what `mem` does, which is not `-inf` (`lg0`, `decide +kernel`); the mutated
`masked` at `k = c = 0` (its `cleared` holds: `1 / 2^31 % 2 = 0`) asks `-inf`. Checked by
`translate/check_oracles_false.py` in about 30 s.
