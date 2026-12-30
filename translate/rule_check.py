#!/usr/bin/env python3
"""The translator as rules: every Triton construct it accepts is one rule (a `tl_*` handler for a Triton function, an
`ev_*`/`exec_*` handler for Python syntax). This runs the rule tests and writes RULES.md.

  rule_check.py [--no-lean]

Positive tests (rule_tests/<t>/translate.json, kernels written for this): each signature's translation matches
Triton's TTIR (ttir_check: same events, or the same up to named reorderings of pure operations), and the
translations with symbolic sizes elaborate in Lean. Negative tests (rule_tests/neg/cases.json): kernels Triton 3.8.0
rejects; the translator must reject each too. The translator is instrumented while the tests run, so RULES.md shows,
per rule, the tests that exercise it, the Triton rejections it mirrors and the negative tests that hit them.
"""
import ast
import collections
import glob
import inspect
import json
import os
import subprocess
import sys
import warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
TVA = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import ttir_check  # noqa: E402
from tvatrans.translator import Translator  # noqa: E402
from tvatrans.values import TranslateError  # noqa: E402

RULE_PREFIX = ("tl_", "ev_", "exec_")
current = [None]
hits = collections.defaultdict(set)      # rule -> positive tests that ran it
neg_hits = collections.defaultdict(set)  # rule -> negative tests it rejected


def instrument():
    for name in list(vars(Translator)):
        f = vars(Translator)[name]
        if not name.startswith(RULE_PREFIX) or not callable(f):
            continue

        def wrap(f=f, name=name):
            def g(self, *a, **k):
                if current[0]:
                    hits[name].add(current[0])
                try:
                    return f(self, *a, **k)
                except TranslateError as e:
                    if current[0] and current[0].startswith("neg:") and not getattr(e, "_rule", None):
                        e._rule = name
                        neg_hits[name].add(current[0][4:])
                    raise
            g.__wrapped_rule__ = f
            return g
        setattr(Translator, name, wrap())


def positive(lean=True):
    out = []
    for cfgp in sorted(glob.glob(os.path.join(HERE, "rule_tests", "*", "translate.json"))):
        t = os.path.basename(os.path.dirname(cfgp))
        cfg = json.load(open(cfgp))
        current[0] = None
        for k in cfg["kernels"]:
            for sp in k["specs"]:
                current[0] = f"{t}/{sp['def']}"
                one = dict(cfg, kernels=[dict(k, specs=[sp])])
                tmp = os.path.join(HERE, "out_tmp", f"rule_{t}_{sp['def']}.json")
                os.makedirs(os.path.dirname(tmp), exist_ok=True)
                one["source"] = os.path.join(os.path.dirname(cfgp), cfg["source"])
                json.dump(one, open(tmp, "w"))
                res = ttir_check.check_claim(tmp)
                ok = all(r[1] in ("same", "reordered") for r in res)
                out.append((current[0], "ttir", ok, "; ".join(f"{r[1]}" + ("" if r[1] in ("same", "reordered")
                                                                          else f": {r[2][:200]}") for r in res)))
        current[0] = None
        if lean:
            d = os.path.dirname(cfgp)
            src = os.path.join(d, cfg["source"])
            tr = Translator(src, [])
            texts = []
            for k in cfg["kernels"]:
                for sp in k["specs"]:
                    texts.append(tr.kernel(k["py"], [tuple(p) for p in sp["params"]], sp["def"], sp.get("facts")))
            gen = os.path.join(HERE, "out_tmp", f"rule_{t}_Gen.lean")
            ns = "RuleTests." + "".join(w.capitalize() for w in t.split("_"))
            open(gen, "w").write("import TVA\nopen TVA\nset_option linter.unusedVariables false\n"
                                 f"namespace {ns}\n" + "\n".join(texts) + f"\nend {ns}\n")
            p = subprocess.run(["lake", "env", "lean", gen], cwd=os.environ.get("TVA_LEAN_DIR", os.path.join(TVA, "lean")),
                               capture_output=True, text=True)
            errs = [l for l in (p.stdout + p.stderr).splitlines() if "error" in l]
            out.append((t, "lean", p.returncode == 0 and not errs, "; ".join(errs[:3])))
    return out


def negative():
    out = []
    cfg = json.load(open(os.path.join(HERE, "rule_tests", "neg", "cases.json")))
    src = os.path.join(HERE, "rule_tests", "neg", cfg["source"])
    mod = ttir_check.load_jit(src, [])
    for c in cfg["cases"]:
        import triton.language as tl
        cex = {k: (getattr(tl, v[8:-2]) if isinstance(v, str) and v.startswith("__dtype_") else v)
               for k, v in c["constexprs"].items()}  # "__dtype_float32__": the dtype tl.float32
        try:
            ttir_check.ttir(getattr(mod, c["kernel"]), c["signature"], cex)
            tri = "accepts"
        except Exception:
            tri = "rejects"
        current[0] = "neg:" + c["kernel"]
        try:
            Translator(src, []).kernel(c["kernel"], [tuple(p) for p in c["params"]], "t")
            tr, msg = "accepts", ""
        except TranslateError as e:
            tr, msg = "rejects", str(e).split(" [line")[0]
        current[0] = None
        # "both-reject" (default): Triton rejects the kernel and so does the translator; "unmodelled": Triton accepts
        # a construct the library does not model, and the translator refuses it with its reason (not a model)
        expect = c.get("expect", "both-reject")
        ok = tr == "rejects" and tri == ("rejects" if expect == "both-reject" else "accepts")
        out.append((f"neg/{c['kernel']}", "negative" if expect == "both-reject" else "unmodelled", ok,
                    f"Triton {tri}; translator {tr}: {msg}"))
    return out


# the helpers whose rejections belong to a rule (a rule delegating part of its construct)
RULE_HELPERS = {"exec_for": ("static_range", "static_fold")}


def rejections(name):
    """The `Triton rejects ...` messages a rule's own code (and its RULE_HELPERS') raises."""
    msgs = []
    for h in (name,) + RULE_HELPERS.get(name, ()):
        msgs += [m for m in _rejections(h) if m not in msgs]
    return msgs


def _rejections(name):
    f = vars(Translator)[name]
    f = getattr(f, "__wrapped_rule__", f)
    try:
        tree = ast.parse(inspect.getsource(f).replace("\n    ", "\n")[4:] if False else
                         "\n".join(l[4:] for l in inspect.getsource(f).splitlines()))
    except Exception:
        return []
    msgs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "TranslateError" \
                and node.args:
            s = ast.unparse(node.args[0]).strip("f'\"")
            if s.startswith("Triton rejects"):
                msgs.append(s)
    return msgs


def triton_sig(name):
    import triton.language as tl
    nm = name[3:]
    for mod in (tl, tl.math, getattr(tl, "random", None), getattr(tl, "standard", None)):
        if mod is not None and hasattr(mod, nm):
            f = getattr(mod, nm)
            f = getattr(f, "fn", f)
            try:
                return f"tl.{nm}({', '.join(p for p in inspect.signature(f).parameters if not p.startswith('_'))})"
            except Exception:
                return f"tl.{nm}"
    return f"tl.{nm.replace('_', '.', 1) if nm.startswith('math_') else nm}"


def main():
    instrument()
    res = positive(lean="--no-lean" not in sys.argv) + negative()
    bad = [r for r in res if not r[2]]
    rules = sorted(n for n in vars(Translator) if n.startswith(RULE_PREFIX) and callable(vars(Translator)[n]))
    with open(os.path.join(HERE, "RULES.md"), "w") as f:
        f.write("# The translator's rules\n\nGenerated by `rule_check.py`. A rule is one handler: `tl_*` for a "
                "Triton function, `ev_*`/`exec_*` for Python syntax (Triton's `code_generator.visit_*`). Tests: "
                "`rule_tests/` (positive: TTIR match and Lean elaboration; negative: Triton and the translator both "
                "reject).\n\n")
        f.write(f"Tests: {sum(r[2] for r in res)}/{len(res)} pass. Rules: {len(rules)}, "
                f"{sum(1 for n in rules if hits[n])} exercised by a positive test.\n\n")
        for title, pred in (("Triton functions", lambda n: n.startswith("tl_")),
                            ("Python syntax", lambda n: not n.startswith("tl_"))):
            f.write(f"## {title}\n\n| rule | Triton | positive tests | Triton rejections mirrored | negative tests |\n"
                    "|---|---|---|---|---|\n")
            for n in rules:
                if not pred(n):
                    continue
                tri = triton_sig(n) if n.startswith("tl_") else f"`visit_{n.split('_', 1)[1]}`"
                pos = sorted(hits[n])
                rej = rejections(n)
                f.write(f"| `{n}` | `{tri}` | {len(pos)}{' (' + ', '.join(pos[:3]) + (', …' if len(pos) > 3 else '') + ')' if pos else ' **untested**'} "
                        f"| {'; '.join(r[:70] for r in rej) or ''} | {', '.join(sorted(neg_hits[n])) or ''} |\n")
            f.write("\n")
        f.write("## Test results\n\n")
        for r in res:
            f.write(f"- {'PASS' if r[2] else '**FAIL**'} {r[0]} ({r[1]}){': ' + r[3] if r[3] else ''}\n")
    for r in bad:
        print("FAIL", r[0], r[1], r[3][:300])
    print(f"rules: {len(rules)}, exercised {sum(1 for n in rules if hits[n])}; tests {len(res) - len(bad)}/{len(res)} pass")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
