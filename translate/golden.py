#!/usr/bin/env python3
"""A refactoring gate: the exact text of every translation the checks cover.

  golden.py dump DIR      write each translation (or its rejection message) to DIR
  golden.py compare DIR   translate again and report every difference from DIR

Covers dsl_check.translations()'s inputs (claims, rule tests, the TritonBench-G kernels of TVA_TB_RECORDS) and the
corpus configurations (corpus/*.json, symbolic block sizes) with
the trace on and off (the trace carries the TTIR check's events)."""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dsl_check  # noqa: E402
from tvatrans.translator import Translator  # noqa: E402
from tvatrans.values import TranslateError  # noqa: E402


def jobs():
    import glob
    cfgs = sorted(glob.glob(os.path.join(dsl_check.TVA, "claims", "*", "translate.json")) +
                  glob.glob(os.path.join(dsl_check.TVA, "claims-false", "*", "translate.json")) +
                  glob.glob(os.path.join(HERE, "rule_tests", "*", "translate.json")))
    for c in cfgs:
        cfg = json.load(open(c))
        d = os.path.dirname(c)
        src = os.path.join(d, cfg["source"])
        extra = [os.path.join(d, x) for x in cfg.get("extra_sources", [])]
        for k in cfg["kernels"]:
            for sp in k["specs"]:
                style = dict(cfg.get("style", {}), **sp.get("style", {})) or None
                yield (f"{os.path.relpath(c, dsl_check.TVA)}:{sp['def']}", src, extra, k["py"],
                       [tuple(p) for p in sp["params"]], sp["def"], sp.get("facts"), style)
    # the corpus configurations (symbolic block sizes: what the TTIR and pieces checks translate)
    from check import claim_dir
    for c in sorted(glob.glob(os.path.join(HERE, "corpus", "*.json"))):
        cfg = json.load(open(c))
        d = claim_dir(os.path.basename(c)[:-5])
        src = os.path.join(d, cfg["source"])
        extra = [os.path.join(d, x) for x in cfg.get("extra_sources", [])]
        for k in cfg["kernels"]:
            for sp in k["specs"]:
                style = dict(cfg.get("style", {}), **sp.get("style", {})) or None
                yield (f"corpus/{os.path.basename(c)}:{sp['def']}", src, extra, k["py"],
                       [tuple(p) for p in sp["params"]], sp["def"], sp.get("facts"), style)
    recs, srcdir = os.environ.get("TVA_TB_RECORDS"), os.environ.get("TVA_TB_SRC")
    if recs and srcdir:
        for line in open(recs):
            r = json.loads(line)
            if "params" in r:
                yield (f"tb:{r['file']}:{r['kernel']}", os.path.join(srcdir, r["file"]), [], r["kernel"],
                       [tuple(p) for p in r["params"]], "t", None, None)


def run():
    out = {}
    for label, src, extra, py, params, defname, facts, style in jobs():
        for trace in (False, True):
            try:
                text = Translator(src, extra).kernel(py, params, defname, facts, style=style, trace=trace)
            except TranslateError as e:
                text = "REJECT " + str(e)
            except Exception as e:
                text = f"CRASH {type(e).__name__}: {e}"
            out[f"{label}|{'trace' if trace else 'plain'}"] = text
    return out


def main():
    mode, d = sys.argv[1], sys.argv[2]
    res = run()
    if mode == "dump":
        os.makedirs(d, exist_ok=True)
        json.dump(res, open(os.path.join(d, "golden.json"), "w"))
        print(f"golden: {len(res)} translations dumped")
        return 0
    old = json.load(open(os.path.join(d, "golden.json")))
    diff = [k for k in sorted(set(old) | set(res)) if old.get(k) != res.get(k)]
    for k in diff[:20]:
        a, b = old.get(k, ""), res.get(k, "")
        i = next((j for j in range(min(len(a), len(b))) if a[j] != b[j]), min(len(a), len(b)))
        print(f"DIFF {k}\n  old: {a[max(0, i - 80):i + 120]!r}\n  new: {b[max(0, i - 80):i + 120]!r}")
    # every differing key (the report above shows the first 20)
    open(os.path.join(HERE, "out_tmp", "golden_diff.txt"), "w").write("".join(k + "\n" for k in diff))
    print(f"golden: {len(res)} translations, {len(diff)} differ (all keys: out_tmp/golden_diff.txt)")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
