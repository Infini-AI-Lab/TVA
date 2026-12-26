---
name: plan-proof
description: How to plan a TVA proof - footprints, post-conditions, loop invariants, the error budget computed at every corner of the covered instances before any bound is proved, the walk-first skeleton (the whole program walked in the first hours with one sorry per fact, so the invariant's missing facts show up early), the lemma list, modules, and /tmp/plan.md. Use after read-claim, and whenever a lemma turns out false or the plan needs to change.
---

# Planning the proof

A proof is a tree of lemmas whose root is `main`. Two mistakes cost the most hours, and both are found
late unless you look for them first:

- **an invariant that is missing facts**: the step cannot be proved because it needs a fact about the
  carried values that the invariant does not carry (the running max is exactly `-∞` at trip 0, a value stays
  below `2^11` so a subtraction cannot overflow, a lane is enabled). Found only when the step is walked.
- **an error budget that does not fit**: each one-step bound is proved with a loose constant, and the sum
  of the constants at the largest instance exceeds the claim's tolerance. Found only when the final
  inequality is composed.

So: **compute the budget before proving any bound (section 2), and walk the whole program with `sorry`s
before proving any fact (section 4)**. Start from `/tmp/claim-notes.md` (the `read-claim` skill).

## 1. Decide what is true (on paper, in /tmp/plan.md)

For program `i` (one program at a time; `/app/docs/PROVING.md` sections 1 and 3):

- **`R i`, `W i`**: the bytes it reads and writes, as unions of `b.elems S` (`Buf.elems`) of its tile of
  each buffer. Check: `W i` and `W j` disjoint for `i ≠ j`; `W i` disjoint from every `R j`; `R i` and `W i`
  disjoint. The claim's disjointness conditions (`Inst.ok`) are what make the last one true.
- **`Q i m`**: what program `i` leaves in memory `m` - each element of its output tile, as a value relation
  (equal up to NaN payload, or within a bound of a reference). `Post` must follow from the `Q i` of all
  programs plus "bytes no program writes are unchanged".
- **Each loop's invariant `I t st m` after `t` trips**: a first version, with the fields of the
  `loop-invariant` skill's checklist (exact value, error, finiteness and range of each carried value, the
  trip-0 values, memory). **The invariant at `t` may mention only what is known after `t` trips**: never a
  value the next trip will choose (the next running maximum, the next page). The walk-first skeleton
  (section 4) tells you which fields are missing.

## 2. The error budget, computed before any bound is proved

Write a `## Budget` section in `/tmp/plan.md`, and a script `/tmp/budget.py` that evaluates it:

1. **List every rounding** of one trip and of the epilogue, in the walk's order: each operation (product,
   sum tree of depth `k`, `exp`, subtraction, `alpha` rescaling, division, the final conversion), the error
   its device fact or library lemma gives (relative `ρ`, absolute `η`, as exact constants such as
   `3 * 2^-24`, with the lemma's name), and the value it applies to.
2. **Compose them** the way your lemmas will: the invariant's bound `B t` (how trip `t`'s error enters
   `B (t+1)`), then the final bound after the epilogue. Write each one-step constant you plan to prove as a
   number: these become the statements of the numeric lemmas, and a subagent proving one must not loosen it.
3. **Evaluate at every corner** of the covered instances (`claim-notes`: each size and data bound at its
   smallest and largest value: the number of trips `T`, the block sizes, the data bound `X`, ...) with
   `python3 /tmp/budget.py` (`fractions.Fraction` for exact powers of two), and print `final / tolerance` at
   each corner. The claim's README ("Tolerances") gives its author's own analysis and the worst corner: your
   composition must be at least as sharp there.
4. **Ratio above 1 at some corner**: the plan's constants are too loose. Tighten them now (a sharper
   lemma: a direct bound instead of a chain of triangle inequalities, the score error inside the exponent
   kept relative to `X` instead of a fixed bound, the exact closed form of the library kit), and re-run. If no
   composition fits, test whether the claim is false at that corner (`refute` skill).
5. **The side conditions**: every hypothesis the final inequality uses (a denominator bounded below, a ratio
   such as `A/L ≤ attnAbs`, room below the format's maximum) is listed with where it comes from (an invariant
   field, `Pre`, a library lemma). One that comes from nowhere is a hole in the plan.

Keep the ratios table in the plan. A proof whose budget was not computed first typically discovers, in its
last hours, that its constants do not fit, and runs out of time rewriting them.

## 3. The lemma list and the modules

One line per lemma in `/tmp/plan.md`: name, file, statement in words, status (`stated`, `proved`, `stuck:
why`, `delegated: agent`). A typical list:

| Lemma | What it gives |
|---|---|
| `body_eq` | the program body in the form you walk (`rfl`) |
| index lemmas | each offset's value as an `Int`, and that it does not wrap (`TVA.Proof.Int`) |
| `addrs_*` | lane `l` of each access addresses element `g l` of its buffer (`Buf.addrs_of_get`) |
| `safe_prefix` | the walk up to the loop: loads, index values; its post-condition lists what the loop needs |
| `trip_step` | one trip: from `I t` to `I (t+1)` (`Safe ... (I (t+1))`) |
| `safe_epilogue` | after the loop: from `I tripCount` to `Q i` (the final bound) |
| numeric lemmas | each one-step error bound in `ℝ`, with the budget's constants, independent of the walk |
| `safe_program` | `Safe ... (R i) (W i) (Q i)`: `safe_prefix`, `safe_forRange` with `trip_step`, `safe_epilogue` |
| `footprints`, `post_of_q`, `main` | the launch part: disjointness, `Post` from the `Q`s, `correct_of_safe` |

**Modules**: a few hundred lines each under `/app/claim/Proof/`, imported in a tree: `Proof/Defs.lean`
(R, W, Q, the invariant as a `structure` with one field per fact) <- `Proof/Index.lean`, `Proof/Numeric.lean`
<- `Proof/Prefix.lean`, `Proof/Trip.lean`, `Proof/Epilogue.lean` <- `Proof/Program.lean` <- `Proof.lean`.
`lake` rebuilds only what changed, and the walk's three parts in three files can be proved by three agents at
once: never put the whole walk in one file (a 1,700-line `Program.lean` builds slowly and only one agent can
own it).

## 4. The walk-first skeleton, within the first two hours

Before proving any fact, **walk the whole program to its last line**, with the real rules, and leave a
`sorry` for every fact a rule or the invariant asks for:

1. **The prefix** (`safe_prefix`): one rule per line (the `walk-program` skill); the address and index
   facts as `sorry`s.
2. **The trip** (`trip_step`): walk the loop body to its end. After each line that computes a carried or
   intermediate value, state its facts at once as `have`s with `sorry` proofs, **in the walk's order**:

   ```lean
   refine safe_sub fun m_diff hm_diff => ?_
   have hm_diff_fin : m_diff.isFinite = true := sorry      -- uses hm_old_fin, hm_new_fin, |m| ≤ 2^11
   have hm_diff_err : |m_diff.toReal - (mOld - mNew)| ≤ 3 * 2^-24 * ... := sorry
   ```

   Later lines need these facts (an `exp`'s result is finite only if its argument is; a sum tree is finite
   only if its leaves are), so they must exist before those lines, not be derived in the branch that needs
   them. At the end, prove `I (t+1)` with **one `sorry` per invariant field** (`refine ⟨?_, ?_, ...⟩`).
3. **The epilogue** (`safe_epilogue`): from `I tripCount`, walk to the store; the final bound as a `sorry`
   that cites the budget's composition (section 2).
4. **Build until it passes with only `sorry` warnings**, then **audit every `sorry`**: read its goal (the
   build prints it) and write in the plan, next to it, which hypotheses in its context prove it. A `sorry`
   whose proof needs a fact that is not in its context is a planning bug, found now instead of in hour five:
   - a fact about the old state that the invariant does not carry (trip 0's special value, a range bound,
     finiteness): **add the field to the invariant** now (it costs one more `sorry` in the step);
   - a fact derived later in the walk: **move the `have` earlier**;
   - a fact that is false (a masked lane, an overflow at a corner): change the statement, or the claim may
     be false (`refute`).

Use `sorry` for every open goal (not `fail`, `trace_state` or an unknown name): a skeleton that builds tells
you the statements fit together; one that does not build hides the errors after the first one. Then
`grep -c sorry` is your progress measure.

**Only then prove**, largest risk first: the numeric lemmas with the budget's constants and the invariant's
step fields, then the epilogue's final bound, then index arithmetic. The statements of the `sorry`s are now
fixed, so they can be delegated (the `subagents` skill): each part of the walk in its file, each numeric
lemma in its file. When a statement turns out false anyway, fix it, its callers and the plan at once.

## 5. Keep the plan current

Update `/tmp/plan.md` whenever a status changes and before each long build. After a compaction the harness
shows it to you again: it must say what is proved, what is open, what is delegated to which subagent, the
budget's ratios, and the approach that works (and the ones that failed, so you do not retry them).
