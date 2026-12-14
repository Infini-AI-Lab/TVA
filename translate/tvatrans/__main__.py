"""python -m tvatrans SOURCE KERNEL 'name:spec' ... [--def NAME]: print the model of KERNEL at one signature."""
import argparse
import sys

from .translator import Translator, TranslateError


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("kernel")
    ap.add_argument("params", nargs="*", help="python_name[=lean_name]:spec, in the Lean definition's order")
    ap.add_argument("--def", dest="defname")
    ap.add_argument("--fact", action="append", default=[], help="NAME>=K: a lower bound of a Nat constexpr")
    a = ap.parse_args()
    params = []
    for p in a.params:
        n, spec = p.split(":", 1)
        py, _, ln = n.partition("=")
        params.append((py or None, ln or py, spec))
    facts = {f.split(">=")[0]: int(f.split(">=")[1]) for f in a.fact}
    try:
        print(Translator(a.source).kernel(a.kernel, params, a.defname or a.kernel, facts))
    except TranslateError as e:
        sys.exit(f"tvatrans: {e}")


if __name__ == "__main__":
    main()
