#!/usr/bin/env python3
"""The translator's target language: a closed, checked list of the Lean constructs a model may use.

  dsl_check.py            check: every library name in a translation is registered (tvatrans/dsl.py), and every
                          registered name exists in the Lean library; writes DSL.md (name, Lean type, docstring)
  dsl_check.py --observe  print the library names the translations use (to review before registering new ones)

The translations checked: every claim's translate.json (claims/, claims-false/), every rule test
(rule_tests/*/translate.json), and the TritonBench-G kernels of TVA_TB_RECORDS (optional, a static-pass jsonl with
its source directory in TVA_TB_SRC). A name is registered by hand in tvatrans/dsl.py: a new construct in a model is a
deliberate change, reviewed with the Lean definition it names.
"""
import glob
import json
import os
import re
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
TVA = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from tvatrans.translator import Translator  # noqa: E402
from tvatrans.values import TranslateError  # noqa: E402
from tvatrans import dsl  # noqa: E402

NAME = re.compile(r"(?<![\w.'])((?:tl|Tensor|IntV|FloatV|Shape|Operand|DType|Ptr|Idx|TensorDesc|Format)"
                  r"\.[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*)")


def names_in(text):
    out = set()
    for line in text.splitlines():
        code = line.split(" --", 1)[0]  # not comments
        out.update(m.group(1) for m in NAME.finditer(code))
    return out


def translations():
    """(label, Lean text) of every translation the check covers."""
    cfgs = sorted(glob.glob(os.path.join(TVA, "claims", "*", "translate.json")) +
                  glob.glob(os.path.join(TVA, "claims-false", "*", "translate.json")) +
                  glob.glob(os.path.join(HERE, "rule_tests", "*", "translate.json")))
    for c in cfgs:
        cfg = json.load(open(c))
        d = os.path.dirname(c)
        src = os.path.join(d, cfg["source"])
        extra = [os.path.join(d, x) for x in cfg.get("extra_sources", [])]
        tr = Translator(src, extra)
        for k in cfg["kernels"]:
            for sp in k["specs"]:
                style = dict(cfg.get("style", {}), **sp.get("style", {}))
                try:
                    yield f"{os.path.relpath(c, TVA)}:{sp['def']}", tr.kernel(
                        k["py"], [tuple(p) for p in sp["params"]], sp["def"], sp.get("facts"), style=style or None)
                except TranslateError:
                    pass
    recs, srcdir = os.environ.get("TVA_TB_RECORDS"), os.environ.get("TVA_TB_SRC")
    if recs and srcdir:
        for line in open(recs):
            r = json.loads(line)
            if "params" not in r:
                continue
            try:
                yield f"tb:{r['file']}:{r['kernel']}", Translator(os.path.join(srcdir, r["file"]), []).kernel(
                    r["kernel"], [tuple(p) for p in r["params"]], "t")
            except Exception:
                pass


def lean_info(names):
    """name -> (Lean type, first docstring paragraph), or None when the library has no such constant."""
    lines = ["import TVA", "open Lean Elab Command", ""]
    lines.append("run_cmd do")
    lines.append("  let env ← getEnv")
    lines.append("  for n in [" + ", ".join(f"`TVA.{n}, `{n}" for n in sorted(names)) + "] do")
    lines.append("    match env.find? n with")
    lines.append("    | some ci =>")
    lines.append("      let doc := ((← findDocString? env n).getD \"\").replace \"\\n\" \" \"")
    lines.append('      logInfo m!"@@{n}@@{ci.type}@@{doc}"')
    lines.append("    | none => pure ()")
    path = os.path.join(HERE, "out_tmp", "dsl_names.lean")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    open(path, "w").write("\n".join(lines) + "\n")
    out = subprocess.run(["lake", "env", "lean", path], cwd=os.environ.get("TVA_LEAN_DIR", os.path.join(TVA, "lean")), capture_output=True,
                         text=True).stdout
    info = {}
    for m in re.finditer(r"@@([^@]+)@@(.*?)@@(.*?)(?=\n\S|\Z)", out, re.S):
        full, ty, doc = m.group(1), " ".join(m.group(2).split()), " ".join(m.group(3).split())
        short = full[4:] if full.startswith("TVA.") else full
        info.setdefault(short, (ty, doc))
    return info


def main():
    seen = {}
    for label, text in translations():
        for n in names_in(text):
            seen.setdefault(n, label)
    if "--observe" in sys.argv:
        for n in sorted(seen):
            print(n, "" if n in dsl.NAMES else "  (unregistered)", seen[n])
        return 0
    bad = 0
    unreg = sorted(n for n in seen if n not in dsl.NAMES)
    for n in unreg:
        print(f"UNREGISTERED {n} (first in {seen[n]})")
        bad += 1
    info = lean_info(dsl.NAMES)
    for n in sorted(dsl.NAMES):
        if n not in info:
            print(f"MISSING IN LEAN {n}")
            bad += 1
    with open(os.path.join(HERE, "DSL.md"), "w") as f:
        f.write("# The translator's target language\n\n"
                "Generated by `dsl_check.py` from `tvatrans/dsl.py` and the Lean library: every construct a "
                "translation may use, its Lean type, and its docstring (which cites the Triton source it models). "
                f"{len(dsl.NAMES)} constructs; {len(seen)} used by the current translations.\n\n")
        for group, members in dsl.GROUPS:
            f.write(f"## {group}\n\n| construct | used | Lean type | meaning |\n|---|---|---|---|\n")
            for n in members:
                ty, doc = info.get(n, ("MISSING", ""))
                doc = doc.split(". ")[0][:220].replace("|", "\\|")
                f.write(f"| `{n}` | {'yes' if n in seen else ''} | `{ty[:160].replace('|', '/')}` | {doc} |\n")
            f.write("\n")
    print(f"dsl: {len(dsl.NAMES)} registered, {len(seen)} used, {bad} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
