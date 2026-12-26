---
name: explore-approaches
description: How to try several proof approaches at once with subagents - when a step is uncertain (which invariant, which form of a bound, prove or refute, a lemma stuck for 30 minutes), give 2-3 subagents one approach each in scratch files under /tmp/try, time-boxed, then compare the evidence and keep the winner. Use at decision points, not for routine lemmas.
---

# Exploring several approaches

One approach at a time is slow when you do not know which will work: you find out only after it fails. At a
real decision point, try two or three at once, each in a subagent, and keep the one that gets furthest.

## When

- **The invariant or the shape of a bound** of a loop (two candidate invariants; exact closed form vs. a
  direct bound; one tolerance split vs. another).
- **A lemma stuck for ~30 minutes**: one subagent continues your approach, one tries another (a different
  induction, a library kit, a stronger lemma), one tests whether the statement is even true at a concrete
  instance.
- **Prove or refute**: one subagent builds the refutation while you or another proves `main`.
- Not for routine lemmas: one subagent per lemma (the `subagents` skill) is enough there.

## How

1. **Write the approaches down** in `/tmp/plan.md` under the decision: `A: ...`, `B: ...`, `C: ...`, one or two
   lines each: the statement it would use and the proof idea. They must differ in substance, not in tactics.
2. **Scratch files, not the proof.** Each approach goes in `/tmp/try/<name>.lean` (`mkdir -p /tmp/try`),
   which imports the built proof modules it needs (`import Proof.Defs`) and is checked with
   `timeout 600 lean-check /tmp/try/<name>.lean`. Files under `/tmp` are never graded and
   never block `lake build` for the others; files under `/app/claim/Proof/` are checked by the grader even
   when unused, so never put an attempt there.
3. **One subagent per approach** (`spawn_agent`, `fork_turns: "none"`), with the brief of the `subagents`
   skill plus: the approach to follow (and only that one), the scratch file, a time box ("report within 30
   minutes"), and the report: "how far it got: the statements proved, the goals left (paste them), and whether
   the approach can finish".
4. **Keep working** on what does not depend on the decision while they run; their answers arrive as
   messages (`wait_agent` when you are blocked on the decision).
5. **Choose on evidence**: a proved lemma beats a promising one; fewer and simpler goals left beat more; an
   approach that showed its statement false is out (and that finding is worth recording). Write the choice and
   the reasons in the plan, `interrupt_agent` the explorers still running, and move the winner's lemmas into
   the proof modules (`/app/claim/Proof/...`), then `lake build` them there. The winner can carry on with
   `followup_task`.

## Budget

At most three explorers at once, and only at decisions that matter: each is a full model working in
parallel. Record failed approaches in the plan (`B: failed, because ...`) so neither you nor a later
subagent retries them after a compaction.
