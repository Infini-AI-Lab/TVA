#!/usr/bin/env python3
"""Translate each claim's kernel(s) with tvatrans and check the translation against the claim's hand-written model:
for each signature in translate/corpus/<claim>.json, `theorem chk_<def> : <hand model at that signature> =
<translation> := rfl`, in a Lean file with the claim's model section (Claim.lean up to `## The conditions`).

  check.py [CLAIM...] [-j N] [--out DIR] [--keep]

Prints one line per claim: `rfl` (every signature is definitionally the hand model), `differs` (Lean's error
names the first signature that is not), or `untranslated` (the translator stopped, with its reason).
"""
import argparse
import concurrent.futures as cf
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TVA = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tvatrans import Translator, TranslateError  # noqa: E402
from tvatrans.translator import lean_name  # noqa: E402
from tvatrans import dtypes as D  # noqa: E402

LAKE = os.path.expanduser("~/.elan/bin/lake")
ALWAYS_DIFF = True  # #tva_diff on each claim's first signature in every run
HEARTBEATS = 200000
DIFF = {}  # claim -> the spec whose first difference #tva_diff reports (pass 2)
# alternative representations of one conversion (Translator.STYLE): each is a form SEMANTICS.md allows
VARIANTS = {"intcast": {"int_conv": "cast"}, "fconvert": {"float_conv": "convert"}, "othercvt": {"other_conv": "cvt"}, "otherfold": {"other_conv": "fold"},
            "itofconvert": {"itof": "convert"}, "sameconvert": {"same_dtype": "convert"},
            "looporder": {"loop_order": "assign"},
            "ifdo": {"if_value": "do"}}


NO_VARIANTS = False

def claim_dir(k):
    for top in ("claims", "claims-false"):
        d = os.path.join(TVA, top, k)
        if os.path.isdir(d):
            return d
    raise SystemExit(f"no claim {k}")


def model_section(lean):
    """The claim file up to its conditions: the imports dropped, the namespace closed."""
    i = lean.find("/-! ## The conditions")
    if i < 0:
        i = lean.find("structure Inst")
    head = lean[:i]
    head = re.sub(r"^import .*$", "", head, flags=re.M)
    # close the namespaces still open where the head stops (the claim's own model namespaces close themselves)
    open_ns = []
    for m in re.finditer(r"^(namespace|end) (\S+)\s*$", head, re.M):
        if m.group(1) == "namespace":
            open_ns.append(m.group(2))
        elif open_ns and open_ns[-1] == m.group(2):
            open_ns.pop()
    return head + "".join(f"\nend {n}\n" for n in reversed(open_ns))


def lean_type(spec):
    s = spec.split()
    if s[0] == "ptr":
        return f"Ptr {D.ctor(s[1])}"
    if s[0] in D.TABLE:
        return D.val(s[0])
    if s[0] == "proof":
        return spec.split(None, 1)[1]
    if s[0] == "desc":
        return f"TensorDesc {D.ctor(s[1])}"
    return {"nat": "Nat", "int": "Int", "bool": "Bool"}.get(s[0])


def translate_claim(k):
    """(lean text of the generated defs and checks, [(def, error)]) for claim k."""
    cfg = json.load(open(os.path.join(HERE, "corpus", k + ".json")))
    d = claim_dir(k)
    src = os.path.join(d, cfg["source"])
    extra = [os.path.join(d, x) for x in cfg.get("extra_sources", [])]
    tr = Translator(src, extra)
    defs, checks, errs = [], [], []
    for kern in cfg["kernels"]:
        for sp in kern["specs"]:
            params = [tuple(p) for p in sp["params"]]
            if any("TODO" in p[2] for p in params) or "TODO" in kern["py"]:
                errs.append((sp["def"], "signature TODO in the corpus file"))
                continue
            name = "gen_" + sp["def"]
            try:
                base = dict(cfg.get("style", {}), **sp.get("style", {}))
                default = tr.kernel(kern["py"], params, name, sp.get("facts"), style=base)
                defs.append(default)
            except TranslateError as e:
                errs.append((sp["def"], str(e)))
                continue
            except RecursionError:
                errs.append((sp["def"], "recursion"))
                continue
            bnd = " ".join(f"({p[1]} : {lean_type(p[2])})" for p in params if lean_type(p[2]))
            facts = sp.get("facts") or {}
            args = " ".join(f"({p[1]} + {facts[p[1]]})" if facts.get(p[1]) else p[1]
                            for p in params if lean_type(p[2]))
            bools = [p[1] for p in params if p[2].split()[0] == "bool"]
            proof = "by " + "".join(f"cases {b} <;> " for b in bools) + "rfl" if bools else "rfl"
            import itertools
            text = ""
            text += (f"theorem chk_{sp['def']} {bnd} :\n    {sp['hand_call']} = Gen.{name} {args} := {proof}\n"
                     f"#print axioms chk_{sp['def']}\n\n")
            combos = list(itertools.product([True, False], repeat=len(bools))) if len(bools) <= 3 else \
                [tuple([True] * len(bools)), tuple([False] * len(bools))]
            first_spec = sp is kern["specs"][0] and kern is cfg["kernels"][0]
            for combo in (combos[:1] if DIFF.get(k) == sp["def"] or (ALWAYS_DIFF and first_spec) else []):
                sub = dict(zip(bools, ["true" if v else "false" for v in combo]))
                ps = [p for p in params if lean_type(p[2]) and p[1] not in sub]
                b2 = " ".join(f"({p[1]} : {lean_type(p[2])})" for p in ps)
                lets = "".join(f"let {k} := {v}; " for k, v in sub.items())
                hc = sp['hand_call']
                text += (f"#tva_diff (fun {b2} (ctx : Ctx) => {lets}({hc}).body ctx)\n"
                         f"  (fun {b2} (ctx : Ctx) => {lets}(Gen.{name} {args}).body ctx)\n")
            checks.append(text)
            for vn, st in ({} if NO_VARIANTS else VARIANTS).items():
                try:
                    alt = tr.kernel(kern["py"], params, f"{name}__{vn}", sp.get("facts"), style=dict(base, **st))
                except TranslateError:
                    continue
                if alt.replace(f"{name}__{vn}", name) == default:
                    continue
                defs.append(alt)
                checks.append(f"theorem chkv_{sp['def']}__{vn} {bnd} :\n    {sp['hand_call']} = "
                              f"Gen.{name}__{vn} {args} := {proof}\n#print axioms chkv_{sp['def']}__{vn}\n")
    return cfg, defs, checks, errs


def lean_file(k, cfg, defs, checks):
    d = claim_dir(k)
    head = model_section(open(os.path.join(d, "Claim.lean")).read())
    gen = "\n".join(defs)
    diff = open(os.path.join(HERE, "Diff.lean")).read().replace("import TVA\n", "")
    return (f"import TVA\n{diff}\nset_option maxHeartbeats {HEARTBEATS}\nset_option maxRecDepth 100000\n"
            f"set_option linter.unusedVariables false\n\n{head}\n\nnamespace Gen\nopen TVA\n\n{gen}\nend Gen\n\n"
            f"open TVA in\nsection\n" + "\n".join(checks) + "end\n")


def run(k, outdir, lean=True):
    try:
        cfg, defs, checks, errs = translate_claim(k)
    except Exception as e:  # a translator crash is a result too
        return k, "crash", f"{type(e).__name__}: {e}", []
    path = os.path.abspath(os.path.join(outdir, f"Check_{k}.lean"))
    with open(path, "w") as f:
        f.write(lean_file(k, cfg, defs, checks))
    if not checks:
        return k, "untranslated", "; ".join(f"{a}: {b}" for a, b in errs), errs
    if not lean:
        return k, "translated" if not errs else "partial", "; ".join(f"{a}: {b}" for a, b in errs), errs
    r = subprocess.run([LAKE, "env", "lean", path], cwd=os.path.join(TVA, "lean"), capture_output=True, text=True,
                       timeout=int(os.environ.get("TVA_LEAN_TIMEOUT", "3600")))
    out = (r.stdout + r.stderr).strip()
    with open(os.path.join(outdir, f"{k}.out"), "w") as f:
        f.write(out + "\n")
    text = open(path).read().split("\n")
    starts = [(i + 1, re.match(r"theorem (chkv?_\S+)", l).group(1)) for i, l in enumerate(text)
              if re.match(r"theorem chkv?_", l)]
    # a `#tva_diff` report is a diagnostic, not part of the theorem above it: its errors (e.g. its own heartbeat
    # budget) say nothing about that theorem, which is judged by its `#print axioms` evidence
    diag = [(i + 1, None) for i, l in enumerate(text) if l.startswith("#tva_diff")]
    starts = sorted(starts + diag)
    def owner(line):
        o = None
        for st, nm in starts:
            if st <= line:
                o = nm
        return o
    bad = set()
    for m in re.finditer(r"\.lean:(\d+):\d+: error", out):
        bad.add(owner(int(m.group(1))))
    # positive evidence: a theorem is rfl only if `#print axioms` reported it without `sorryAx` (Lean stops
    # reporting after ~100 errors, so a theorem with no reported error may never have been checked)
    clean = {m.group(1) for m in re.finditer(r"'(?:\S+\.)?(chkv?_\S+?)' (?:depends on axioms: \[([^\]]*)\]|does not "
                                             r"depend on any axioms)", out) if "sorryAx" not in (m.group(2) or "")}
    for _, nm in starts:
        if nm is not None and nm not in clean:
            bad.add(nm)
    bad.discard(None)
    specs = {}
    for _, nm in [x for x in starts if x[1] is not None]:
        base, _, var = nm.rpartition("__") if "__" in nm.split("_", 1)[1].lstrip("_") else (nm, "", "")
        base = base.replace("chkv_", "chk_")
        specs.setdefault(base, [])
        if nm not in bad:
            specs[base].append(var or "")
    verdict = {b: ("rfl" if "" in v else f"rfl:{v[0]}" if v else "differs") for b, v in specs.items()}
    with open(os.path.join(outdir, f"{k}.verdict.json"), "w") as f:
        json.dump(verdict, f, indent=1)
    errors = [l for l in out.splitlines() if ": error" in l and owner(int(re.search(r"\.lean:(\d+)", l).group(1)) or 0)
              not in {n for n in bad if n and "__" in n}]
    if verdict and all(v.startswith("rfl") for v in verdict.values()) and r.returncode == 0 or \
            (verdict and all(v.startswith("rfl") for v in verdict.values())):
        mods = sorted({v.split(":")[1] for v in verdict.values() if ":" in v})
        status = "rfl" if not mods else "rfl-modulo"
        return k, status if not errs else "partial", ", ".join(mods) + ("; " if errs else "") + \
            "; ".join(f"{a}: {b}" for a, b in errs), errs
    diffs = re.findall(r"tva_diff: (after .*?)(?=\n\S+\.lean:\d+:\d+:|\Z)", out, re.S)
    if errors and diffs:
        return k, "differs", "\n".join(diffs)[:4000], errs
    if r.returncode != 0 and not errors:
        errors = [out[:300] or f"lean exited {r.returncode}"]
    if not errors:
        status = "rfl" if not errs else "partial"
        return k, status, "; ".join(f"{a}: {b}" for a, b in errs), errs
    return k, "differs", out[:3000], errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("claims", nargs="*")
    ap.add_argument("-j", type=int, default=8)
    ap.add_argument("--out", default=os.path.join(HERE, "out"))
    ap.add_argument("--no-lean", action="store_true", help="translate only: report translator errors, run no Lean")
    ap.add_argument("--diff", action="store_true", help="pass 2: for each claim given, rerun with #tva_diff on its "
                    "first differing signature (from the verdict file of a previous run in --out)")
    ap.add_argument("--heartbeats", type=int, default=200000)
    ap.add_argument("--no-variants", action="store_true", help="check the corpus forms only (no style variants)")
    a = ap.parse_args()
    global HEARTBEATS
    HEARTBEATS = a.heartbeats
    global NO_VARIANTS
    NO_VARIANTS = a.no_variants
    os.makedirs(a.out, exist_ok=True)
    ks = a.claims or sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "corpus")) if f.endswith(".json"))
    if a.diff:
        for k in ks:
            vp = os.path.join(a.out, f"{k}.verdict.json")
            if os.path.exists(vp):
                bad = [b for b, v in json.load(open(vp)).items() if v == "differs"]
                if bad:
                    DIFF[k] = bad[0].replace("chk_", "", 1)
    res = {}
    with cf.ThreadPoolExecutor(a.j) as ex:
        for k, status, msg, errs in ex.map(lambda k: run(k, a.out, not a.no_lean), ks):
            res[k] = (status, msg)
            first = msg.splitlines()[0][:160] if msg else ""
            print(f"{status:12s} {k}  {first}", flush=True)
    json.dump(res, open(os.path.join(a.out, "results.json"), "w"), indent=1)
    from collections import Counter
    print(Counter(s for s, _ in res.values()))


if __name__ == "__main__":
    main()
