---
name: lean-fix
description: How to make one Lean module of the proof build, or prove one stated lemma in it, efficiently - build one module, fix the first error, check names before using them, small tactic steps, split slow files. Use when a build fails, when a sorry is to be replaced, and as a subagent's method.
---

# Fixing a module

1. **Build only the module**: `cd /app/lean && timeout 600 lake build Proof.Foo > /tmp/foo.log 2>&1; echo EXIT $?; tail -2 /tmp/foo.log; grep -E -A12 '^error' /tmp/foo.log | head -80` (it builds only when the log ends with `Build completed successfully`)
   (for `/app/claim/Proof/Foo.lean`). Read the rest from `/tmp/foo.log` rather than building again.
2. **Fix the first error first**; later errors are often its consequences. But make every edit you can see
   is needed in one patch, then build once.
3. **Never change a statement to make a proof go through** unless you own the plan (a subagent never does):
   statements are what the rest of the proof uses. Never add `sorry`, `axiom`, `admit`, `native_decide`, or a
   `set_option` other than `maxHeartbeats` / `maxRecDepth`.
4. **Check names before using them**: `grep -n "theorem NAME\|def NAME" -r /app/lean/TVA`, or
   `grep -i WORD /app/docs/index/NAMES.tsv`, or `#check @NAME` in `/tmp/T.lean` (`import TVA.Proof` or
   `import Proof.Foo`) with `lean-check /tmp/T.lean`. An "unknown identifier" is fixed by looking it up,
   not by guessing variants.
5. **Small steps**: `have h : ... := by ...`, `simp only [...]`, `omega`, `norm_num`, `linarith`,
   `nlinarith [...]`, `positivity`, `gcongr`, `exact`. Avoid bare `simp` on large goals and `decide` on large
   numbers (slow, and the grader has a time limit). For real-number bounds, prove the chain as named `have`s
   and combine with `linarith` / `calc`.
6. **See the goal**: put `trace_state` (then remove it) or leave `sorry` and read the build's message.
7. **Slow file?** If a build takes more than ~2 minutes, find the slow declaration (`set_option profiler
   true in`), and move the piece you are working on into a new small module imported by this one.
8. **Stuck for ~20 minutes on one goal?** Test the statement at a concrete instance (`example : ... := by
   norm_num`), split the goal into lemmas, or look for the library lemma that does it. If the statement is
   false, stop and say why, with the counterexample.

Never kill processes by name or pattern (`pkill`, `killall`): it can end the session (`/process_safety.md`).
Never run `lake clean`, `lake update`, or delete `.lake`.
