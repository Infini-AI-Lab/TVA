"""`python -m tvaspec lean <spec.tvs> [-o Claim.lean]`: the Lean claim a spec stands for.
`python -m tvaspec folder <dir>`: regenerate a claim folder's Claim.lean, translate.json, README.md and claim.json
from its spec.tvs (folder.py). `python -m tvaspec test <spec.tvs>`: the GPU test.

The model is the kernel's translation (`translate/`), at the signature the spec's `launch` gives; its input is
written next to the spec (`translate.json`, for `translate/ttir_check.py translate.json`).
"""
from __future__ import annotations

import argparse
import os
import sys

from .syntax import SpecError, parse


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="tva-spec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("lean", help="write the Lean claim of a spec")
    a.add_argument("spec")
    a.add_argument("-o", "--out")
    f = sub.add_parser("folder", help="regenerate a claim folder (Claim.lean, translate.json, README.md, claim.json)")
    f.add_argument("dir")
    t = sub.add_parser("test", help="run the kernel on the GPU and check the spec on its results")
    t.add_argument("spec")
    t.add_argument("--instance", action="append", help="only these instances")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--trials", type=int, default=1, help="random inputs per instance")
    t.add_argument("--max-elems", type=int, default=None,
                   help="an instance whose check makes an array past this many elements is not tested "
                        "(default 2^28; 0: no limit)")
    t.add_argument("--max-seconds", type=float, default=None,
                   help="an instance whose check takes longer is not tested (default 600; 0: no limit)")
    t.add_argument("--mem-limit-gb", type=float, default=0,
                   help="run each instance in a process of its own under this memory limit (systemd-run --user); "
                        "one stopped past it is not tested (default: off)")
    args = ap.parse_args(argv)
    try:
        path = os.path.join(args.dir, "spec.tvs") if args.cmd == "folder" else args.spec
        src = open(path).read()
        spec = parse(src)
        here = os.path.dirname(os.path.abspath(path))
        if args.cmd in ("lean", "folder"):
            from .lean import emit
            if spec.model:
                raise SpecError("`model`: the model is the kernel's translation (docs/WORKFLOW.md); a spec does "
                                "not name a hand-written model")
            import json
            from .translated import Translated
            model, tr = "", Translated(spec, here)
            json.dump(tr.cfg, open(os.path.join(here, "translate.json"), "w"), indent=1)
            text = emit(spec, model, os.path.basename(path), tr)
            if args.cmd == "folder":
                from .folder import write_folder
                write_folder(spec, src, here, text)
            elif args.out:
                open(args.out, "w").write(text)
            else:
                sys.stdout.write(text)
            return 0
        if args.cmd == "test":
            from .lean import emit
            emit(spec, "")          # the same checks as `lean`: names, types, conditions
            from .gpu import run_tests
            from .gpu import MAX_ELEMS, MAX_SECONDS
            return run_tests(spec, here, args.instance, args.seed, args.trials,
                             MAX_ELEMS if args.max_elems is None else args.max_elems,
                             MAX_SECONDS if args.max_seconds is None else args.max_seconds,
                             args.mem_limit_gb, os.path.abspath(path))
    except SpecError as e:
        print(f"{getattr(args, 'spec', None) or args.dir}: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
