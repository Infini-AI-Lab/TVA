"""Assemble an equivalence check: a hand-written claim, the claim a spec generates, and a proof
that they are equivalent, in one Lean file (claims are single files, not a library).

Usage: python3 assemble.py ORIG_Claim.lean GEN_Claim.lean Proof.lean -o Equiv.lean
"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("orig")
ap.add_argument("gen")
ap.add_argument("proof", nargs="+")
ap.add_argument("-o", "--out", required=True)
a = ap.parse_args()


def body(path):
    lines = open(path).read().split("\n")
    return "\n".join(l for l in lines if not l.startswith("import ")
                     and not l.startswith("set_option linter.unusedVariables"))


heads = set()
for p in [a.orig, a.gen] + a.proof:
    for l in open(p).read().split("\n"):
        if l.startswith("import ") and l.strip() != "import Claim":   # the claim is in this file
            heads.add(l)
out = "\n".join(sorted(heads)) + "\n\nset_option linter.unusedVariables false\nset_option linter.unnecessarySeqFocus false\n\n"
out += "-- ===== the hand-written claim: " + a.orig + "\n" + body(a.orig)
out += "\n-- ===== the claim the spec generates: " + a.gen + "\n" + body(a.gen)
for p in a.proof:
    out += "\n-- ===== " + p + "\n" + body(p)
open(a.out, "w").write(out)
