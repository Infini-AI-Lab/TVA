#!/usr/bin/env python3
"""The gate for a claim (run by the coordinator, not by proof agents):
  gate.py CLAIM...              gate each claim
  gate.py --baseline CLAIM...   record the claim's text outside its translation section as its baseline
                                (only for an approved change of meaning, logged in translate/meaning_changes.json)

1. the claim's meaning is unchanged: Claim.lean outside its translation section equals its baseline
   (translate/baseline/<claim>.lean);
2. the library is unchanged (git diff of lean/TVA, validation is empty);
3. the translation section is the translator's output now (adopt.translation_section: the same text);
4. the translation in its corpus forms matches Triton's TTIR (ttir_check.py: same / reordered);
5. Claim.lean has no sorry / admit / native_decide / axiom, and no hand-written model;
6. the oracle proof checks (`main : claim.Holds` / `refute : ¬ claim.Holds`, standard axioms).
A claim written in the spec language (claims*/<k>/spec.tvs) is gated instead by:
1. its spec is its baseline (translate/baseline/<claim>.tvs; recorded with --baseline after approval);
2. Claim.lean and translate.json are exactly what `tva-spec lean spec.tvs` writes now;
3.–6. as above (library unchanged; `ttir_check.py translate.json`; no sorry/axiom; the oracle proof).
Appends a line per claim to translate/gate.log."""
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TVA = os.path.dirname(HERE)
PY = os.path.join(TVA, ".venv/bin/python")
sys.path.insert(0, HERE)
from adopt import claim_dir, translation_section  # noqa: E402

BASE = os.path.join(HERE, "baseline")


def sh(args, **kw):
    r = subprocess.run(args, cwd=TVA, capture_output=True, text=True, **kw)
    return r.returncode, r.stdout + r.stderr


def split(text, ns):
    """(Claim.lean with its translation section replaced by a marker, the section)."""
    i = text.index("/-! ## The translation")
    i = text.rindex(f"end {ns}\n", 0, i)
    e = f"end Translated.{ns}\n"
    j = text.index(e, i) + len(e)
    return text[:i] + "<<translation>>\n" + text[j:], text[i:j]


def ns_of(k):
    import json
    return json.load(open(os.path.join(HERE, "corpus", k + ".json")))["namespace"]


def code_of(t):
    t = re.sub(r"/-.*?-/", "", t, flags=re.S)
    return re.sub(r"--[^\n]*", "", t)


def gate_spec(k, d):
    """The gate of a claim written in the spec language."""
    import tempfile
    spec = os.path.join(d, "spec.tvs")
    bp = os.path.join(BASE, k + ".tvs")
    if not os.path.exists(bp):
        return "FAIL no spec baseline (gate.py --baseline, after approval)"
    if open(spec).read() != open(bp).read():
        return "FAIL meaning changed (spec.tvs differs from its baseline)"
    tj = os.path.join(d, "translate.json")
    old_tj = open(tj).read() if os.path.exists(tj) else None
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "Claim.lean")
        r = subprocess.run([PY, "-m", "tvaspec", "lean", spec, "-o", out], cwd=os.path.join(TVA, "spec"),
                           capture_output=True, text=True)
        new_tj = open(tj).read() if os.path.exists(tj) else None
        if old_tj is not None and new_tj != old_tj:
            open(tj, "w").write(old_tj)
            return "FAIL translate.json is not what tva-spec writes now"
        if r.returncode != 0:
            return "FAIL tva-spec lean: " + (r.stdout + r.stderr)[-800:]
        if open(out).read() != open(os.path.join(d, "Claim.lean")).read():
            return "FAIL Claim.lean is not what tva-spec lean writes from spec.tvs"
    rc, out = sh(["git", "diff", "--stat", "HEAD", "--", "lean/TVA", "validation"])
    if out.strip():
        return "FAIL library/validation changed:\n" + out
    rc, out = sh([PY, "translate/ttir_check.py", tj], timeout=7200)
    first = out.strip().splitlines()[0] if out.strip() else ""
    if not re.search(r": (?:same|reordered) \d+$", first):
        return "FAIL ttir: " + first
    text = open(os.path.join(d, "Claim.lean")).read()
    code = code_of(text)
    if re.search(r"\b(sorry|admit|native_decide)\b", code) or re.search(r"^\s*axiom\b", code, re.M):
        return "FAIL sorry/admit/native_decide/axiom in Claim.lean"
    import glob
    for f in glob.glob(os.path.join(d, "oracle", "**", "*.lean"), recursive=True):
        m = re.search(r"^\s*(?:private\s+)?(?:noncomputable\s+)?(?:def|abbrev|structure)\s+(\S*(?:Old|old)\b\S*|Old\S*)",
                      code_of(open(f).read()), re.M)
        if m:
            return f"FAIL the proof keeps the old claim under another name ({os.path.relpath(f, d)}: {m.group(1)})"
    return oracle(k, d)


def oracle(k, d):
    false = "claims-false" in d
    od = os.path.join(HERE, "out_gate", k)
    import shutil
    shutil.rmtree(os.path.join(od, "or"), ignore_errors=True)  # no stale .olean of a deleted module may satisfy an import
    os.makedirs(od, exist_ok=True)
    chk = "translate/check_oracles_false.py" if false else "validation/check_oracles.py"
    rc, out = sh([PY, chk, os.path.join(od, "or"), k], timeout=14400, env=dict(os.environ, J="1"))
    if f"OK   {k}" not in out:
        errs = [l for l in out.splitlines() if ": error" in l]
        return "FAIL oracle:\n" + "\n".join(errs[:20] or [out[-1500:]])
    return "PASS"


def gate(k):
    d = claim_dir(k)
    if os.path.exists(os.path.join(d, "spec.tvs")):
        return gate_spec(k, d)
    path = os.path.join(d, "Claim.lean")
    false = "claims-false" in d
    text = open(path).read()
    outside, section = split(text, ns_of(k))
    bp = os.path.join(BASE, k + ".lean")
    if not os.path.exists(bp):
        return "FAIL no baseline (gate.py --baseline, after approval)"
    if outside != open(bp).read():
        return "FAIL meaning changed (Claim.lean outside its translation section differs from its baseline)"
    rc, out = sh(["git", "diff", "--stat", "HEAD", "--", "lean/TVA", "validation"])
    if out.strip():
        return "FAIL library/validation changed:\n" + out
    fresh, _ = translation_section(k, text)
    if fresh != section:
        return "FAIL the translation section is not the translator's output (adopt.py --regen)"
    rc, out = sh([PY, "translate/ttir_check.py", k], timeout=7200)
    first = out.strip().splitlines()[0] if out.strip() else ""
    if not re.search(rf"{re.escape(k)}: (?:same|reordered) \d+$", first):
        return "FAIL ttir: " + first
    code = code_of(text)
    if re.search(r"\b(sorry|admit|native_decide)\b", code) or re.search(r"^\s*axiom\b", code, re.M):
        return "FAIL sorry/admit/native_decide/axiom in Claim.lean"
    if re.search(r"\bhandModel\b", code):
        return "FAIL a hand-written model in Claim.lean"
    if "theorem translation_ok" not in text:
        return "FAIL no translation_ok (the translation's range assumptions on covered launches)"
    od = os.path.join(HERE, "out_gate", k)
    import shutil
    shutil.rmtree(os.path.join(od, "or"), ignore_errors=True)  # no stale .olean of a deleted module may satisfy an import
    os.makedirs(od, exist_ok=True)
    chk = "translate/check_oracles_false.py" if false else "validation/check_oracles.py"
    rc, out = sh([PY, chk, os.path.join(od, "or"), k], timeout=14400, env=dict(os.environ, J="1"))
    if f"OK   {k}" not in out:
        errs = [l for l in out.splitlines() if ": error" in l]
        return "FAIL oracle:\n" + "\n".join(errs[:20] or [out[-1500:]])
    return "PASS"


def main():
    if sys.argv[1:2] == ["--baseline"]:
        os.makedirs(BASE, exist_ok=True)
        for k in sys.argv[2:]:
            spec = os.path.join(claim_dir(k), "spec.tvs")
            if os.path.exists(spec):
                open(os.path.join(BASE, k + ".tvs"), "w").write(open(spec).read())
                print(f"{k}: spec baseline recorded")
                continue
            text = open(os.path.join(claim_dir(k), "Claim.lean")).read()
            open(os.path.join(BASE, k + ".lean"), "w").write(split(text, ns_of(k))[0])
            print(f"{k}: baseline recorded")
        return
    for k in sys.argv[1:]:
        t = time.time()
        res = gate(k)
        line = f"{time.strftime('%F %T')} {k}: {res.splitlines()[0]} ({int(time.time() - t)}s)"
        print(line)
        print(res if "\n" in res else "", end="")
        open(os.path.join(HERE, "gate.log"), "a").write(line + "\n")


if __name__ == "__main__":
    main()
