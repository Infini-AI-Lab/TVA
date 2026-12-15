# From a kernel to a checked claim

1. **Write the kernel and its spec**: the Triton 3.8.0 `@triton.jit` kernel (a Python file, with the host code that
   launches it), and its claim in TVA's spec language: a short `spec.tvs` that says which launches it covers, what
   it may assume about its inputs, and what every covered launch must leave in memory (`spec/README.md`).
2. **Translate**: `tva-spec folder <dir>` (or `tva-spec lean spec.tvs`) writes the claim (`Claim.lean`). Its model is not written by anyone: the
   translator (`translate/`, `tvatrans`) generates it from the kernel's source at the signature the spec's `launch`
   gives, and `translate/ttir_check.py translate.json` checks it against Triton's own TTIR.
3. **Prove or refute**: an agent (or a person) proves `theorem main : claim.Holds` with TVA's library and proof
   kit, or `theorem refute : ¬ claim.Holds` when the claim is false (a covered launch that does not end with what
   the spec says: a problem in the kernel or in the spec). Lean checks either.

## 1. The kernel and its spec

The source file holds the `@triton.jit` kernel, the `@triton.jit` helpers it calls, and the host code that launches
it. The spec (`spec/README.md`, every claim's `claims/<k>/spec.tvs` is one) names the source and the kernel, the host's choices
(`param`: `int32` / `int64` arguments, `const` `tl.constexpr`s, `bool` flags, ...), the tensors (dtype, shape,
strides, role), the launch (`launch k(args…) grid (…) blocks […]`), the conditions (`require`), what the inputs
satisfy (`assume`), and what the launch leaves (`ensure`, `writes`), with `instance`s (launches the source makes,
each proved covered) and, for a spec with `assume`, a `witness`: an instance and input values at which the assumptions
hold together (`claim_satisfiable`; the all-zero memory, or values the spec gives). `tva-spec test` runs the kernel
on the GPU on the spec's instances and checks the same spec on what it leaves, before anyone proves anything.
`docs/EXCLUSIONS.md` lists the features no claim covers.

## 2. The claim and its model

```bash
cd spec
~/fpv/tva/.venv/bin/python -m tvaspec folder path/to/claim                          # Claim.lean, translate.json, README.md, claim.json
~/fpv/tva/.venv/bin/python -m tvaspec lean path/to/spec.tvs -o path/to/Claim.lean   # (only Claim.lean and translate.json)
~/fpv/tva/.venv/bin/python ../translate/ttir_check.py path/to/translate.json          # the model against TTIR
(cd ../lean && lake env lean path/to/Claim.lean)                                     # the claim builds
CUDA_VISIBLE_DEVICES=1 ~/fpv/tva/.venv/bin/python -m tvaspec test path/to/spec.tvs   # the kernel meets the spec
```

`Claim.lean` holds:

- the translation (`namespace Translated.<ns>`; never edited by hand): `gen_<sig>`, the kernel at one signature
  (`def … : Kernel where body ctx := do …`), each loop body its own definition `gen_<sig>_L<source line>` (the
  loop's carried names, induction variable and the names it reads are its arguments) so that a proof can be about one
  loop; `gen_<sig>_ok`, the translation's range assumptions there (each symbolic `tl.constexpr` integer fits the
  dtype Triton builds it in, `int32` / `uint32` / `int64`); and the dispatcher `<kernel>` / `<kernel>_ok` (the
  signature an instance's arguments select; the undefined program on arguments no signature covers);
- the spec's meaning: `Inst` (what the host chooses), `Inst.ok` (the launches covered: the spec's `require`s and the
  conditions the tool adds, among them `translated`, the translation's range assumptions, which Triton enforces by
  rejecting any other launch), `model` (the dispatcher at the instance's arguments), `launch`, `Pre`, `Post`,
  `claim`, and `translation_ok : Inst.ok d → modelOk d`.

What a reader trusts about the model is the translator (which follows Triton's front end, `code_generator.py`,
`semantic.py`) and its check against Triton's TTIR (every load, store, conversion, rounding operation, reduction and
dot, in order, with its dtypes and shapes), not a hand transcription.

Every claim in `claims/` and `claims-false/` is a spec folder made this way (`claims/README.md`). They were first
written in Lean, before the spec language and the translator, and then re-written as specs; what each spec says
differently from its old claim is in `spec/migration/<claim>.json` and `spec/MIGRATION.md`.

## 3. The proof

The prover gets the claim folder and proves `main : claim.Holds` (or `refute`) with the library (`import TVA`) and
the proof kit (`import TVA.Proof`); `docs/PROVING.md` is the guide, `docs/INDEX.md` the lemmas. The model is the
generated code: unfold `model`, the dispatcher and `gen_<sig>`; each loop is `tl.forRange … (gen_<sig>_L<line> …)`,
whose body a loop lemma (`docs/PROVING.md`, loops) takes one trip at a time. Under `Inst.ok`, `translation_ok` rules
out the dispatcher's uncovered rows.

A prover may restate part of the model in its own terms inside the proof (a named block, a parameterised step) and
prove it equal to the generated code; that restatement is part of the proof, not of the claim.

## The gate (the claims of `claims/`, `claims-false/`)

`translate/gate.py CLAIM` checks a claim end to end: its `spec.tvs` is its recorded baseline
(`translate/baseline/<claim>.tvs`; a changed spec is reviewed, its change of meaning logged in
`spec/migration/<claim>.json`, and then recorded with `gate.py --baseline`); `Claim.lean`, `translate.json`,
`README.md` and `claim.json` are what `tva-spec` writes from the spec now; the library is unchanged; the translation
matches the TTIR; `Claim.lean` has no `sorry`, `native_decide` or `axiom`; and the oracle proof checks with the
standard axioms only and keeps no old claim.

When the translator or the spec tool changes: `spec/check.sh` (every committed folder is still the tool's output; the
tool's tests), `translate/pieces_check.py` (the lifted loop bodies are the inline translation, by `rfl`),
`ttir_check.py` (all claims), then the gate of every claim whose generated files changed (`tva-spec folder` rewrites
them).
