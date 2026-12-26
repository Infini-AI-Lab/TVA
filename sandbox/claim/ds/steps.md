## Fewer, larger steps

Every response you write waits for the model, so in earlier runs of this task most of the time went to waiting
between steps, not to Lean (a build took about 10 seconds; a step took about 20). Provers spent a third of their
steps reading files one slice at a time. Do more in each step:

- **Several tool calls in one response.** Whenever calls do not depend on each other (reading three files,
  grepping for two names, starting two subagents), put them all in the same response: they run together.
- **One command for several reads.** `sed -n '1,80p' A.lean; sed -n '200,260p' B.lean; grep -n 'theorem foo' C.lean`
  in one Bash call, not three. Read a whole region you will need (a whole lemma, a whole file of a few hundred
  lines) once, rather than 20 lines at a time.
- **All the edits of one fix, then one build.** When a build shows several errors, fix all of them (one `Write`
  of the whole file, or several `Edit`s in one response), then build once.
- **Think at the decisions, not at the routine.** Plan carefully when you choose an invariant, a lemma statement
  or a proof strategy. When the next step is mechanical (reading a file, building, fixing a named error, an
  unknown identifier), take it with little deliberation.

## Budget first, then walk to the end

Two mistakes cost earlier runs of this task the most hours, and both were found only in the last hours: an
error budget that does not fit the claim's tolerance, and a loop invariant that lacks a fact its step needs.
Look for both first.

1. **The error budget, before any bound is proved.** In a `## Budget` section of `/tmp/plan.md`, list every
   rounding of one trip and of the epilogue in the walk's order (product, sum tree of depth `k`, `exp`,
   subtraction, rescaling, division, the final conversion), each with its error as an exact constant (`3 * 2^-24`
   relative, `2^-149` absolute) and the device fact or library lemma that gives it. Compose them the way your
   lemmas will: the invariant's bound `B t` after `t` trips, then the epilogue's, one line per lemma constant.
   Write `/tmp/budget.py` that computes this composition with `fractions.Fraction` and prints
   `final / tolerance` at every corner of the covered instances (each size and data bound at its smallest and
   largest value). The claim's README ("Tolerances") gives its author's analysis and worst corner: yours must be
   at least as sharp there. A ratio above 1 anywhere: tighten the constants now (a direct bound instead of a
   chain of triangle inequalities, the library kit's exact closed form), or test whether the claim is false
   there. List each side condition the final inequality uses (a denominator bounded below, room below the
   format's maximum) and where it comes from: an invariant field, `Pre` or a lemma. These constants are the
   statements of your numeric lemmas; a subagent proving one must not loosen them.
2. **The invariant, one field per fact.** State each loop's invariant as a `structure`. For each carried value
   (running max, sum, accumulator): its exact value (a closed form in `ℝ`), its error bound `B t`, its value at
   trip 0 (`-∞`, `0`: the first trip is a special case), that it is finite, its range (room below the format's
   maximum), a lower bound if it is later divided by, and which lanes are enabled. `I t` may mention only values
   fixed after `t` trips, never one the next trip chooses (the next running max).
3. **Walk to the end with `sorry`s, within the first two hours.** Before proving any fact, walk the whole
   program, with the real rules, to its last line: the part before the loop, one trip, the epilogue, each its
   own lemma in its own module (`Proof/Prefix.lean`, `Proof/Trip.lean`, `Proof/Epilogue.lean`; a walk in one
   file grows past 1,500 lines, builds slowly and cannot be shared with subagents). After each line that
   computes a value, state its facts at once, in the walk's order:

   ```lean
   refine safe_sub fun d hd => ?_
   have hd_fin : d.isFinite = true := sorry
   have hd_err : |d.toReal - (mOld - mNew)| ≤ 3 * 2^-24 * ... := sorry
   ```

   End the trip with `I (t+1)` proved by one `sorry` per field. Build until only `sorry` warnings remain, then
   audit every `sorry`: read its goal and write in the plan which hypotheses in its context prove it. One whose
   proof needs a fact not in its context is a planning bug, found now instead of in hour five: add the field to
   the invariant, move the `have` earlier, or fix the false statement (or the claim is false: `refute`). Only
   then prove, largest risk first, and delegate: the statements are now fixed.
