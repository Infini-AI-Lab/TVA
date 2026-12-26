---
name: subagents
description: How to use subagents (spawn_agent, wait_agent, followup_task, send_message, interrupt_agent) on a TVA proof - which lemmas to delegate, how to write the brief, file ownership, how many at once, waiting without ending your turn, and checking what comes back. Use once the skeleton builds with sorry and there are lemmas with fixed statements to prove in parallel.
---

# Working with subagents

You have the team tools: `spawn_agent` starts a subagent on a task (its brief); its final answer comes back to
you as a message when it ends. `wait_agent` blocks until a subagent reaches a final status (or a timeout);
`followup_task` gives an existing subagent a new task; `send_message` passes a running subagent information
without starting a new turn; `interrupt_agent` stops one; `list_agents` lists the live ones. A subagent is another
model with the same tools, the same `/AGENTS.md` and the same skills.

**Spawn with `fork_turns: "none"` and a complete brief.** With `"all"` (the default) the subagent starts from
your whole conversation: hundreds of thousands of tokens re-read, most of them irrelevant to its lemma, and
its context fills up soon. With `"none"` it knows only its brief, so the brief must say everything.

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
4. **The limits**: a time budget ("report within 40 minutes even if unfinished"), never run `tva-check grade`,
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

## Waiting

**Do not end your turn while subagents run**: in this harness the session ends with your turn, and running
subagents are stopped with it. Work on your own lemmas meanwhile: each subagent's final answer arrives as a
message. Call `wait_agent` (a timeout of several minutes) only when your next step needs a result, or when
nothing of your own is left to do. A subagent that has finished can take the next lemma with `followup_task`
(it keeps what it learned); `interrupt_agent` one that is off track or no longer needed.

## Checking what comes back

A report is a claim, not a proof. For each: build its module yourself (`lake build Proof.FILE`), `grep -n
sorry` it, check the statement is unchanged (`git diff` is not available: compare with your plan), then mark
it `proved` in the plan. If it failed, read why: a false statement means your plan has to change; a stuck
proof may need a better brief (a proof idea, a library lemma) or a split into smaller lemmas, given to a new
subagent.
