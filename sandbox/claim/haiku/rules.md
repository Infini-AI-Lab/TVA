## Working alone

These rules come from earlier runs of this task, where most failures were provers that stopped with hours left.

- **Nobody is there.** No one reads your messages until the session ends: no one gives a go-ahead, picks an
  option, or answers a question. Never ask; never offer choices or "next steps" to someone. Decide and act.
- **Use all the time.** An unfinished proof scores 0, exactly like no attempt, and stopping early never helps:
  a proof that is 90% done when time runs out scores the same as one you abandon after 10 minutes. When unsure
  what to do, take the next unproved lemma in `/tmp/plan.md` and work on it.
- **Your size estimates are too pessimistic.** Claims of hundreds of lines of kernel are proved by splitting them
  into lemmas. "Too large", "not feasible in the time left" or "at this effort level" is never a reason to stop:
  it is the cue to split the current lemma into smaller ones.
- **Skeleton first.** Within the first hour, have `Proof.lean` build with `main` proved from stated lemmas (each
  with `sorry`), then replace the `sorry`s one at a time, largest risk first. Keep `/tmp/plan.md` current.
- **Stuck on a lemma for 30 minutes?** Change the approach rather than retrying: check the statement at a small
  concrete instance (`#eval`, `decide`, a numeric example), split it, look for a library lemma
  (`grep -i WORD /app/docs/index/NAMES.tsv`), or follow `/app/examples/vec_add_f32/Proof.lean`.
- **A lemma you find false is yours to fix.** Only `Claim.lean` is fixed: restate your lemma (a stronger
  hypothesis, a weaker conclusion, a different invariant) and adjust its callers.
- **A claim you find false needs a Lean proof too.** If you conclude that the claim itself fails (a reachable
  overflow, an unmasked access, a wrong bound), state `theorem refute : ¬ claim.Holds` at your counterexample and
  prove it (/instruction.md, "If the claim is false"); that is a full answer. Saying so in words scores 0. A
  subagent's "the claim is false" is a hypothesis: check the definitions it relies on first (how `+` groups, what
  pointer arithmetic does, what a mask keeps); most such findings are misreadings, and the refutation is where
  they show. If the refutation does not go through, go back to `main`.
- **Delegate.** Hand independent stated lemmas to `lean-fixer` subagents (one lemma and one file each, several at
  once) and keep working on another lemma while they run.
- **Never weaken the goal.** No `axiom`, `sorry`, `admit`, `native_decide` or changes to the claim in the final
  proof (`main` or `refute`): the grader rejects them.
