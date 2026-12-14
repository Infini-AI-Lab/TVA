#!/usr/bin/env python3
"""Write the machine translation of every claim's kernel: models/<claim>.lean, one Lean file per claim holding the
model of its kernel at each signature of corpus/<claim>.json (namespace `Translated.<claim namespace>`), each
definition preceded by the signature it was translated at.

  translate_all.py [CLAIM...]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check import claim_dir  # noqa: E402
from tvatrans import Translator, TranslateError  # noqa: E402


def main(only):
    out = os.path.join(HERE, "models")
    os.makedirs(out, exist_ok=True)
    ok = bad = 0
    for f in sorted(os.listdir(os.path.join(HERE, "corpus"))):
        if not f.endswith(".json"):
            continue
        k = f[:-5]
        if only and k not in only:
            continue
        cfg = json.load(open(os.path.join(HERE, "corpus", f)))
        d = claim_dir(k)
        tr = Translator(os.path.join(d, cfg["source"]), [os.path.join(d, x) for x in cfg.get("extra_sources", [])])
        parts = [f"import TVA\n\n/-! The model of `{k}`'s kernel, translated from `{cfg['source']}` by tvatrans "
                 f"(translate/README.md),\nat each signature of translate/corpus/{k}.json. Generated: do not edit. -/\n\n"
                 f"set_option linter.unusedVariables false\n\nnamespace Translated.{cfg['namespace']}\nopen TVA\n"]
        for kern in cfg["kernels"]:
            for sp in kern["specs"]:
                sig = ", ".join(f"{p[0]}: {p[2]}" for p in sp["params"])
                try:
                    body = tr.kernel(kern["py"], [tuple(p) for p in sp["params"]], sp["def"], sp.get("facts"))
                    parts.append(f"/-- `{kern['py']}` at {sig}. -/\n{body}")
                    ok += 1
                except TranslateError as e:
                    parts.append(f"-- `{kern['py']}` at {sig}: not translated: {e}\n")
                    bad += 1
        parts.append(f"end Translated.{cfg['namespace']}\n")
        open(os.path.join(out, k + ".lean"), "w").write("\n".join(parts))
    print(f"{ok} signatures translated, {bad} not")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
