#!/usr/bin/env python3
"""Combine check runs into one table: for each claim, its signatures' verdicts from the latest run that checked
it (later directories win), whether Lean ran out of heartbeats, and #tva_diff's first difference.

  summarize.py OUT_DIR... > SUMMARY.md
"""
import json, os, re, sys, collections

runs = sys.argv[1:]
best = {}
for d in runs:
    for f in sorted(os.listdir(d)):
        if f.endswith(".verdict.json"):
            k = f[:-len(".verdict.json")]
            out = os.path.join(d, k + ".out")
            text = open(out).read() if os.path.exists(out) else ""
            best[k] = (json.load(open(os.path.join(d, f))), text, d)

def status(v):
    vals = list(v.values())
    if all(x == "rfl" for x in vals):
        return "rfl"
    if all(x.startswith("rfl") for x in vals):
        return "rfl-modulo"
    if any(x.startswith("rfl") for x in vals):
        return "partly"
    return "differs"

rows, count = [], collections.Counter()
for k in sorted(best):
    v, text, d = best[k]
    st = status(v)
    count[st] += 1
    n_ok = sum(x.startswith("rfl") for x in v.values())
    timeout = "timeout" if "maximum number of heartbeats" in text else ""
    m = re.search(r"tva_diff: (after \[[^\]]*\]|no difference)", text)
    diff = m.group(1) if m else ""
    if len(diff) > 70:
        diff = "after [… " + diff[-50:]
    mods = sorted({x.split(":", 1)[1] for x in v.values() if ":" in x})
    rows.append(f"| {k} | {st} | {n_ok}/{len(v)} | {', '.join(mods)} | {timeout} | `{diff}` |")
print(f"Claims: {sum(count.values())}; " + ", ".join(f"{s}: {n}" for s, n in sorted(count.items())) + "\n")
print("| claim | status | signatures rfl | variants | Lean | first difference (#tva_diff, first signature) |")
print("|---|---|---|---|---|---|")
print("\n".join(rows))
