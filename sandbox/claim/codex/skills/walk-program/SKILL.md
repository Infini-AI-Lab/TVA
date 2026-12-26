---
name: walk-program
description: How to prove one program Safe by walking the model's do block line by line with the TVA.Proof rules - body_eq, which rule for which tl.* line, splitting the walk into lemmas with Safe.bind, seeing goals, and the last line. Use when proving safe_program or any part of a kernel's body.
---

# Walking a program

`Safe E R W Q m p`: program `p`, run alone from memory `m`, has no undefined behaviour, ends, reads only `R`,
writes only `W` (each byte once) and ends in a memory satisfying `Q`. You prove it by one rule per line of
the model's `do` block. `/app/docs/PROVING.md` section 2 has the table of rules (which rule for which `tl.*`
line); `/app/examples/vec_add_f32/Proof.lean` is a complete walk (its `safe_program`). Read both once.

## Walk to the end first, prove later

Walk the whole program, prefix, every loop trip and epilogue, to its last line before proving any fact:
apply the rule of each line, and for each fact a rule or the next part needs write `have h : ... := sorry`
right after the line that computes the value (finite, in range, its error), in the walk's order. Build, read
each `sorry`'s goal, and check its context holds what proves it (`plan-proof` section 4). A missing fact
(an invariant field, a fact derived too late) found now costs minutes; found while filling the `sorry`s in
the last hours, it costs a rewrite of the walk.

## Fix the form first

Prove `body_eq : (model d).body c = <the do block>` by `rfl` (or `simp only [model, ...]` once), and walk
`body_eq`'s right side. Unfolding the whole model inside a long proof is slow and its form shifts with each
`simp`.

## One rule per line

Every rule has the shape `Safe ... (op >>= k)` and ends with the continuation for every result:

```lean
refine safe_load_buf b hAddrs hin hv hR fun v hv' _ => ?_   -- a load of buffer elements
refine safe_mul fun r hr => ?_                              -- an arithmetic op; hr says what r is
refine safe_last ?_                                         -- before the do block's last line
refine safe_store_buf ... fun m' hm' _ _ => safe_ret ?_     -- the last store, then Q
```

- **Platform operations** (`tl.exp`, `/`, `tl.dot`, conversions) need a result to exist: `hP.mathTotal`,
  `hP.divTotal`, `hP.cvtTotal`, `hP.dotTotal` for `hP : Device P`. Their accuracy comes later, from the
  device facts (`hP.expF32`, `hP.divFull`, ...), in the numeric lemmas.
- **Exact operations** (`let x := ...`: index arithmetic, `tl.arange`, broadcasts) have no rule: compute their
  lanes with `simp` and the `get_*` lemmas of `TVA.Tensor`, and the integer lemmas of `TVA.Proof.Int` (track
  each value: `(a + b).toInt = x + y` from `ha`, `hb` and a bound; discharge bounds with `omega`).
- **Accesses**: prove once per access that lane `l` addresses element `g l` of its buffer
  (`Buf.addrs_of_get`); the patterns of `TVA.Proof.Pattern` do it for 1-D blocks and 2-D tiles.
- Carry forward only what the rule gives about a result (`hr`); masked-out lanes and reduction trees are
  universally quantified: nothing is known about them.

## Split the walk

A walk of more than ~30 lines in one proof is slow to elaborate and hard to fix. Split at natural points
(after the loads, the loop, the epilogue) with `Safe.bind` / `Safe.seq` (the parts' write footprints
disjoint), `Safe.bind_ro` (the first part writes nothing), and `Safe.mono` (weaken `Q`, enlarge `W`). Each
part is its own lemma with its own `R`, `W` and post-condition stating exactly what the next part needs
(the values computed so far, as relations). Put the parts in separate modules (`Proof/Prefix.lean`,
`Proof/Trip.lean`, `Proof/Epilogue.lean`): each builds alone, and each can be given to its own subagent once
its statement is fixed. A walk of a loop kernel in one file grows past 1,500 lines, builds slowly, and only
one agent can own it.

## Seeing the goal

Put `trace_state` (or `sorry` and read the build's goal) where you are stuck, build that module only, and read
the goal: the next line of the do block is at the head of it. `set_option maxHeartbeats 400000 in` before a
slow lemma while you work; find slow steps with `set_option profiler true in`. A step taking more than a few
seconds is usually a `simp` on a large goal: replace it with `simp only [...]` or a stated lemma.

## Loops

A loop is one line of the walk: `safe_forRange` (or `safe_forN`, `safe_forN_bind`, `safe_while`) with an
invariant. Prove the trip as its own lemma: see the `loop-invariant` skill.
