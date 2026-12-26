---
name: subagents
description: How to use subagents (the subagent tool, in the background) on a TVA proof - which lemmas to delegate, how to write the brief, file ownership, how many at once, what to do while they work, and checking what comes back. Use once the skeleton builds with sorry and there are lemmas with fixed statements to prove in parallel.
---

# Working with subagents

The `subagent` tool (`agent: "general"`, a short `description`, the brief as `prompt`) starts a subagent **in the
background**: the call returns at once with its `sessionID`, and its report arrives later as a message
(`<background-result kind="subagent" sessionID=...>`) when it finishes. You keep working meanwhile. A later
`subagent` call with the same `sessionID` gives that subagent a follow-up (its next lemma, or more time), and it
keeps what it learned. A subagent is another model with the same tools (but not `subagent`), the same `AGENTS.md`
and the same skills.

**Write a complete brief.** A subagent starts from its prompt alone: none of your conversation, none of your
notes. The brief must say everything.

## What to delegate

Delegate a lemma when its **statement is fixed** and it can be proved **in its own file** without changing
anything else:

- numeric lemmas (real-number inequalities of the error budget): the best candidates. The brief gives the
  constants of `/tmp/budget.py` (`plan-proof` section 2) in the statement: a subagent must not loosen one;
  if it cannot prove it, it reports, and you re-run the budget before changing it;
- index lemmas (an offset's value, no wrapping), `addrs_*` lemmas;
- one part of the walk in its own module (`Proof/Prefix.lean`, `Proof/Trip.lean`, `Proof/Epilogue.lean`),
  once the walk-first skeleton has fixed its statement and its `sorry`s have been audited; the trip's step
  can be split further, one field of the invariant per subagent;
- fixing the build errors of one module (the `lean-fix` skill).

Keep for yourself: the plan, the statements (the invariant, `Q`, the footprints), `main`, and anything whose
statement may still change. Do not delegate before the walk-first skeleton builds: a subagent proving a lemma whose
statement later changes wastes its whole run.

## The brief

A subagent sees nothing but its brief. Give it, in one message:

1. **The goal**: "Prove `theorem NAME` in `/app/claim/Proof/FILE.lean`; replace its `sorry`. Do not change
   its statement or any other file." Paste the exact statement.
2. **The context**: what the names in the statement mean (or which file defines them), which proved lemmas it
   may use (names and files), and the library lemmas you expect it needs (`TVA.Proof...`, with a line from
   `/app/docs/index/NAMES.tsv`).
3. **The method**: "Build with `cd /app/lean && timeout 600 lake build Proof.FILE`; follow the `lean-fix`
   skill." For a numeric lemma, the proof idea in two or three lines (which inequality, which step first).
4. **The limits**: a time box, as a line `TIMEBOX: 40` (minutes; the harness warns the subagent 10 minutes before
   the end and stops it 10 minutes after; 40 if you give none; a follow-up by `sessionID` gets at most 45), never run `tva-check grade`,
   never edit other files, never weaken the statement; if the statement is false, stop and report a
   counterexample.
5. **The report**: "End with at most 15 lines: whether `lake build Proof.FILE` passes, the `sorry`s left,
   what you changed, and what blocks you."

## Files and builds

- **One file per subagent.** Before spawning, move the lemma into its own module (`Proof/Num1.lean`),
  imported where it is used, and build once so the file compiles with its `sorry`. Do not edit that file
  while the subagent works; record the ownership in `/tmp/plan.md` (`delegated: agent X, Proof/Num1.lean`).
- `lake` runs one build at a time per workspace: agents' builds queue. Keep modules small so each build is
  short; never run `lake build` of the whole proof in a subagent.
- At most **3 subagents at once**: more mostly wait for each other's builds and for the model.

## While they work

Start a round's subagents together (two or three lemmas, each in its own file, each brief with `TIMEBOX: N`; the
harness enforces it), then **keep working**: state the next lemmas, walk another part of the program, check the budget,
look up library lemmas. Do not touch a file a subagent owns, and never wait with `sleep` or a polling loop. When only
waiting is left, end your turn: the next report wakes you. Read each report when it arrives (below), update
`/tmp/plan.md`, and give the freed subagent its next lemma with its `sessionID`, or start a new one.

## Checking what comes back

A report is a claim, not a proof. For each: build its module yourself (`lake build Proof.FILE`), `grep -n
sorry` it, check the statement is unchanged (`git diff` is not available: compare with your plan), then mark
it `proved` in the plan. If it failed, read why: a false statement means your plan has to change; a stuck
proof may need a better brief (a proof idea, a library lemma) or a split into smaller lemmas, given to a new
subagent.
