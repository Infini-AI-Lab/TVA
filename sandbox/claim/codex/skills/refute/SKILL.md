---
name: refute
description: How to settle a false claim with theorem refute (¬ claim.Holds) - confirm the failure against the definitions, pick a small covered counterexample, prove it is covered, and derive False from Correct. Use only after a concrete failure (an out-of-bounds lane, a wrapping index, a race, a too-small tolerance) has been checked against the semantics.
---

# Refuting a claim

A refutation is a full answer (reward 1) only when Lean checks it; a belief that the claim is false scores 0.
Most such beliefs come from a misreading. **Before building one, check the definitions it rests on**:
`#print` the operation (how `+` groups, what a pointer offset adds, which lanes a mask enables, how an
`int32` wraps), and `/app/docs/SEMANTICS.md`. If the failure survives that, a refutation is usually much
shorter than a proof.

The worked example is `/app/examples/vec_add_f32_short_x/Proof.lean` (94 lines): read it whole first.

## The steps

1. **The counterexample**: the smallest instance `bad : Inst` that is covered and fails: few programs, tiny
   blocks, buffers at far-apart addresses (`2^34`, `2·2^34`, ...) so disjointness is easy.
2. **Covered**: `bad_ok : bad.ok` (each field; `norm_num [bad]`, `decide`, and for disjointness
   `Set.disjoint_left` + `simp only [Buf.elems, Buf.ptr, Mem.span, ...]` + `omega`), and an initial memory
   `mem` with `Pre bad mem` (often: exactly the buffers' bytes present).
3. **The failure**, one part of `Correct` (`/app/lean/TVA/Launch/WellBehaved.lean`:
   `L.Valid ∧ WellBehaved ... ∧ ∀ o, Outcomes ... o → ∃ fin, o = .ok fin ∧ Post fin`):
   - undefined behaviour (an out-of-bounds load or store): an outcome `.ub`, as in the example
     (`Step.loadUB`, at the step where it happens);
   - a race: two programs touching the same byte, against `WellBehaved`;
   - a wrong result: a reachable final memory `fin` where `Post` fails (run the programs' steps to the end;
     harder: prefer a UB or race counterexample when there is one).
4. **`refute`**:

```lean
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  ...   -- derive False from hout at your outcome
```

## Explore it in parallel

While you are not sure, do not stop the proof: give the refutation to a subagent (`explore-approaches`
skill) in `/tmp/try/refute.lean`, and keep proving `main`. Whichever checks first settles the claim. Once
`refute` builds, delete every module of the abandoned `main` that holds a `sorry` (the check reads every file
under `/app/claim/Proof/`).
