#!/usr/bin/env python3
"""Elaborate every translated model (models/<claim>.lean) in Lean: each translation must type-check.
  elaborate_models.py [-j N] > out_models.log"""
import concurrent.futures as cf, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
LAKE = os.path.expanduser("~/.elan/bin/lake")
j = int(sys.argv[sys.argv.index("-j") + 1]) if "-j" in sys.argv else 12
files = sorted(f for f in os.listdir(os.path.join(HERE, "models")) if f.endswith(".lean"))
def run(f):
    r = subprocess.run([LAKE, "env", "lean", os.path.join(HERE, "models", f)], cwd=os.path.join(HERE, "..", "lean"),
                       capture_output=True, text=True, timeout=3600)
    errs = [l for l in (r.stdout + r.stderr).splitlines() if ": error" in l]
    return f, r.returncode == 0 and not errs, errs[:3]
bad = 0
with cf.ThreadPoolExecutor(j) as ex:
    for f, ok, errs in ex.map(run, files):
        bad += not ok
        print(("ok    " if ok else "FAIL  ") + f + ("" if ok else "  " + " | ".join(errs)[:400]), flush=True)
print(f"{len(files) - bad}/{len(files)} models elaborate")
