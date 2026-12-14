#!/usr/bin/env python3
"""The named pieces are the inline translation: for each corpus signature, `theorem` (by `rfl`, after cases on the
Bool constexprs) that the translation with its loop bodies lifted to definitions (`pieces.lift_kernel`, the default)
is the translation with them inline (style `"pieces": false`). A check of the lifting itself, run when the translator
changes.

  pieces_check.py [CLAIM...] [-j N] [--out DIR]
"""
import argparse
import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tvatrans import Translator, TranslateError  # noqa: E402
from check import claim_dir, lean_type, model_section, LAKE, TVA  # noqa: E402
from adopt import unadopt_claim  # noqa: E402


def build(k):
    cfg = json.load(open(os.path.join(HERE, "corpus", k + ".json")))
    d = claim_dir(k)
    tr = Translator(os.path.join(d, cfg["source"]), [os.path.join(d, x) for x in cfg.get("extra_sources", [])])
    defs, thms, n = [], [], 0
    for kern in cfg["kernels"]:
        for sp in kern["specs"]:
            params = [tuple(p) for p in sp["params"]]
            style = dict(cfg.get("style", {}), **sp.get("style", {}))
            try:
                a = tr.kernel(kern["py"], params, f"p_{sp['def']}", sp.get("facts"), style=dict(style, pieces=True))
                b = tr.kernel(kern["py"], params, f"i_{sp['def']}", sp.get("facts"), style=dict(style, pieces=False))
            except TranslateError as e:
                return k, None, f"untranslated {sp['def']}: {e}"
            n += a.count("\ndef ") + a.startswith("def ") - 1
            defs += [a, b]
            bnd = " ".join(f"({p[1]} : {lean_type(p[2])})" for p in params if lean_type(p[2]))
            facts = sp.get("facts") or {}
            args = " ".join(f"({p[1]} + {facts[p[1]]})" if facts.get(p[1]) else p[1]
                            for p in params if lean_type(p[2]))
            bools = [p[1] for p in params if p[2].split()[0] == "bool"]
            proof = "by " + "".join(f"cases {b} <;> " for b in bools) + "rfl" if bools else "rfl"
            thms.append(f"theorem pc_{sp['def']} {bnd} :\n    Gen.p_{sp['def']} {args} = Gen.i_{sp['def']} {args} := "
                        f"{proof}\n#print axioms pc_{sp['def']}\n")
    head = model_section(unadopt_claim(open(os.path.join(d, "Claim.lean")).read()))
    text = (f"import TVA\nset_option maxHeartbeats 2000000\nset_option maxRecDepth 100000\n"
            f"set_option linter.unusedVariables false\n\n{head}\n\nnamespace Gen\nopen TVA\n\n" + "\n".join(defs)
            + "\nend Gen\n\nopen TVA in\nsection\n" + "\n".join(thms) + "end\n")
    return k, text, n


def run(k, out):
    k, text, n = build(k)
    if text is None:
        return k, "untranslated", n
    path = os.path.join(out, f"P_{k}.lean")
    open(path, "w").write(text)
    r = subprocess.run([LAKE, "env", "lean", path], cwd=os.path.join(TVA, "lean"), capture_output=True, text=True,
                       timeout=7200)
    o = r.stdout + r.stderr
    open(os.path.join(out, f"P_{k}.out"), "w").write(o)
    names = re.findall(r"^theorem (pc_\S+)", text, re.M)
    clean = {m.group(1) for m in re.finditer(r"'(pc_\S+)' (?:depends on axioms: \[([^\]]*)\]|does not depend)", o)
             if "sorryAx" not in (m.group(2) or "")}
    errs = [l for l in o.splitlines() if ": error" in l]
    ok = r.returncode == 0 and not errs and set(names) <= clean
    return k, "same" if ok else "DIFFERS", f"{n} pieces" if ok else (errs[:3] or o[-500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("claims", nargs="*")
    ap.add_argument("-j", type=int, default=6)
    ap.add_argument("--out", default=os.path.join(HERE, "out_pieces"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ks = a.claims or sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "corpus")) if f.endswith(".json"))
    bad = 0
    with ThreadPoolExecutor(a.j) as ex:
        for k, st, msg in ex.map(lambda k: run(k, a.out), ks):
            bad += st != "same"
            print(f"{st:12} {k}  {msg}", flush=True)
    print(f"{len(ks) - bad}/{len(ks)} same")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
