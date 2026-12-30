"""`python -m tvaspec folder <dir>`: regenerate a claim folder from its `spec.tvs`.

Writes, beside the spec:
  Claim.lean, translate.json   as `tva-spec lean` (the claim, the spec's meaning; the translator's input)
  README.md                    the spec itself, verbatim, with how to read it against Claim.lean
  claim.json                   kernel, title, namespace, lean, source, source_sha256, spec, spec_sha256,
                               claim_sha256; the hand-kept provenance of an existing claim.json (kernel_lines,
                               host_lines, data) is kept, else kernel_lines is the spec's `source ... lines`.
SETUP.md (where the source comes from, the launches) and source/ are the author's and are not touched.
"""
from __future__ import annotations

import hashlib
import json
import re
import os

from .syntax import Spec

READING = """`Claim.lean` is generated from the spec below by TVA's spec tool (`tva-spec lean`; `spec/README.md` of
TVA) and is its meaning: where the spec and `Claim.lean` seem to disagree, `Claim.lean` is the claim. How the
one maps to the other:

- the model is the kernel's machine translation (`## The translation` in `Claim.lean`), at the signature the
  `launch` gives;
- each `param` and `tensor` is a field of `Inst` (a tensor is its storage, a `Buf`); element `t[i, j]` of a
  tensor is element `tIdx d i j` of its storage (strides as declared, contiguous by default);
- `Inst.ok` holds the spec's `require` clauses and the conditions every launch needs, marked "(auto)": each
  `int32`/`int64` param's range, each storage holding its tensor (`_fits`), distinct output elements at distinct
  storage elements (`_inj`), outputs sharing no byte with other tensors (`_disj`), the grid within CUDA's
  limits, Triton's block shapes (`blocks`), the translation's own side conditions (`translated`);
- `Pre`: every storage valid, and the `assume` clauses (`Assumes`) on the initial values;
- `Post`: the tensors' values, as functions (`x : Nat → Nat → F32`): an input's initial values, an output's
  final ones (an `inout`'s initial ones are `t_init`); they satisfy the `ensure` clauses (`Ensures`); every
  byte outside the elements the launch writes is unchanged;
- a comparison that uses a float element as a number holds only where that element is finite (`isFinite`
  conjuncts, and `<def>_ok` for a `def` whose value uses elements); `==` between float elements is
  `FloatV.NaNEq`, `identical` is equality of the bits; `a - b` of naturals is an integer subtraction;
- each `instance` is a covered launch (`inst_<name>`, `inst_<name>_ok`); `claim_satisfiable` shows the
  conditions can hold together (at the `witness` instance when the spec has an `assume`).
"""

KEPT = ("kernel_lines", "host_lines", "data")


def sha256(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def line_ranges(s: str) -> list[list[int]]:
    out = []
    for part in s.replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.replace("–", "-").partition("-")
        out.append([int(a), int(b or a)])
    return out


def public_text(text: str) -> str:
    """The spec as the README shows it: without its `omit` statements (each with its indented continuation lines). A
    claim of claims-false/ must read like any other claim; spec.tvs itself is not given to a prover."""
    out, skip = [], False
    for line in text.split("\n"):
        if re.match(r"omit\s", line):
            skip = True
            continue
        if skip and line[:1] in (" ", "\t") and line.strip():
            continue
        skip = False
        out.append(line)
    # an omit removed: no blank-line run left where it stood; otherwise the text exactly as written
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out)) if len(out) < len(text.split("\n")) else text


def readme(spec: Spec, text: str) -> str:
    kernel = spec.source_kernel or (spec.launch.kernel if spec.launch else "")
    where = f"`{kernel}` of `{spec.source}`" + (f" (lines {spec.source_lines})" if spec.source_lines else "")
    out = [f"# `{spec.name}`: {spec.title or spec.name}", ""]
    if spec.doc:
        out += [" ".join(spec.doc.split()), ""]
    out += [f"The kernel is {where}; `SETUP.md` tells where the source comes from and which launches its host makes. "
            f"The claim is `{spec.namespace}.claim` in `Claim.lean`.", "", READING,
            "## The spec", "", "```", public_text(text).rstrip(), "```", ""]
    return "\n".join(out)


def claim_json(spec: Spec, here: str, claim_text: str) -> str:
    cj_path = os.path.join(here, "claim.json")
    old = json.load(open(cj_path)) if os.path.exists(cj_path) else {}
    cj = {"kernel": spec.name, "title": spec.title or spec.name, "namespace": spec.namespace, "lean": "Claim.lean",
          "source": spec.source, "source_sha256": sha256(os.path.join(here, spec.source))}
    for k in KEPT:
        if k in old:
            cj[k] = old[k]
    if "kernel_lines" not in cj and spec.source_lines:
        cj["kernel_lines"] = line_ranges(spec.source_lines)
    cj["spec"] = "spec.tvs"
    cj["spec_sha256"] = sha256(os.path.join(here, "spec.tvs"))
    cj["claim_sha256"] = hashlib.sha256(claim_text.encode()).hexdigest()
    return json.dumps(cj, indent=2) + "\n"


def write_folder(spec: Spec, text: str, here: str, claim_text: str) -> None:
    open(os.path.join(here, "Claim.lean"), "w").write(claim_text)
    open(os.path.join(here, "README.md"), "w").write(readme(spec, text))
    cj = claim_json(spec, here, claim_text)          # reads the existing claim.json first
    open(os.path.join(here, "claim.json"), "w").write(cj)
