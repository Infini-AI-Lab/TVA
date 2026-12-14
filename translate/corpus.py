#!/usr/bin/env python3
"""Bootstrap translate/corpus/<claim>.json from each claim's hand-written model: the kernel(s), the Lean
definition's binders mapped to translator signatures. A binder whose type is not a plain dtype is left as
`"TODO"` for a person to fill in. Run once; the corpus files are then edited by hand.

  corpus.py [CLAIM...]
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TVA = os.path.dirname(HERE)
SIMPLE = {"I8": "i8", "I16": "i16", "I32": "i32", "I64": "i64", "U8": "u8", "U16": "u16", "U32": "u32", "U64": "u64",
          "F16": "f16", "BF16": "bf16", "F32": "f32", "F64": "f64", "Nat": "nat", "ℕ": "nat", "Bool": "bool",
          "Int": "int"}


def claim_dirs():
    for top in ("claims", "claims-false"):
        for k in sorted(os.listdir(os.path.join(TVA, top))):
            if os.path.isfile(os.path.join(TVA, top, k, "Claim.lean")):
                yield k, os.path.join(TVA, top, k)


def binders(s):
    """[(names, type, explicit)] of a Lean binder list."""
    out = []
    i = 0
    while i < len(s):
        if s[i] in "({[":
            close = {"(": ")", "{": "}", "[": "]"}[s[i]]
            d, j = 0, i
            while True:
                if s[j] in "({[":
                    d += 1
                elif s[j] in ")}]":
                    d -= 1
                    if d == 0:
                        break
                j += 1
            inner = s[i + 1:j]
            if ":" in inner:
                ns, t = inner.split(":", 1)
                out.append((ns.split(), t.strip(), s[i] == "("))
            i = j + 1
        else:
            i += 1
    return out


def jit_name(py, cj, hand):
    """The @triton.jit function in the claim's kernel lines (the first one), or TODO."""
    lines = py.split("\n")
    names = []
    for a, b in cj.get("kernel_lines", []):
        for i in range(a - 1, min(b, len(lines))):
            m = re.match(r"def (\w+)\(", lines[i])
            if m and i > 0 and any("jit" in lines[j] for j in range(max(0, i - 3), i)):
                names.append(m.group(1))
    for n in names:
        if n.strip("_").lower().replace("_", "") in hand.lower().replace("_", "") or \
                hand.lower().replace("_", "") in n.strip("_").lower().replace("_", ""):
            return n
    return names[-1] if names else "TODO"


def spec_of(t):
    t = " ".join(t.split())
    if t in SIMPLE:
        return SIMPLE[t]
    m = re.fullmatch(r"Ptr \.(\w+)", t)
    if m:
        return "ptr " + m.group(1)
    return "TODO " + t


def main(only):
    os.makedirs(os.path.join(HERE, "corpus"), exist_ok=True)
    for k, d in claim_dirs():
        if only and k not in only:
            continue
        out = os.path.join(HERE, "corpus", k + ".json")
        if os.path.exists(out):
            continue
        cj = json.load(open(os.path.join(d, "claim.json")))
        lean = open(os.path.join(d, "Claim.lean")).read()
        ns = cj["namespace"]
        src = os.path.join(d, cj["source"])
        py = open(src).read()
        kernels = []
        for m in re.finditer(r"^def (\S+)((?:(?!^def ).)*?):\s*Kernel\s*(?:where|:=)", lean, re.M | re.S):
            name, bs = m.group(1), m.group(2)
            if re.search(r"\(\w+ : Inst\)", bs):
                continue
            pyname = name if re.search(rf"^def {re.escape(name)}\(", py, re.M) else jit_name(py, cj, name)
            params, call = [], [f"{ns}.{name}"]
            implicit = []
            for names, t, explicit in binders(bs):
                for n in names:
                    if not explicit:
                        implicit.append(n)
                        continue
                    pn = n if re.search(rf"\b{re.escape(n)}\b", py) else n.rstrip("_")
                    params.append([pn, n, spec_of(t)])
                    call.append(n)
            kernels.append({"py": pyname, "hand": name, "specs": [{"def": name, "params": params,
                                                                     "hand_call": " ".join(call)}],
                            **({"implicit": implicit} if implicit else {})})
        json.dump({"claim": k, "source": cj["source"], "namespace": ns, "kernels": kernels},
                  open(out, "w"), indent=1)
        todo = json.dumps(kernels).count("TODO")
        print(f"{k}: {len(kernels)} kernel(s){', ' + str(todo) + ' TODO' if todo else ''}")


if __name__ == "__main__":
    main(set(sys.argv[1:]))
