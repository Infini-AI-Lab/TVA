"""The model of a spec, by machine: the kernel's translation (`translate/`, docs/WORKFLOW.md).

A spec without a `model "…"` file gets its model from the translator. Its signature comes from the spec itself:
the `launch` statement's arguments, in the order of the kernel's Python parameters, typed by the spec (a tensor is a
pointer of its dtype; an `int32` / `int64` param an integer argument of that width; a `const` param a symbolic
`tl.constexpr`; a `bool` param a symbolic Bool; an `int` param a symbolic integer; a scalar of a float dtype that
dtype; `some(t)` an optional pointer; `if flag then some(t) else none` one signature with the pointer and one with
`None`). The translation section (`namespace Translated.<ns>`) is written into the claim, and the translator's input
next to the spec (`translate.json`), so that `translate/ttir_check.py translate.json` checks the same translation
against Triton's TTIR.
"""
from __future__ import annotations

import ast
import itertools
import os
import sys

from .syntax import Call, If, Name, Num, Spec, SpecError

TVA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRANSLATE = os.path.join(TVA, "translate")

PARAM_SPEC = {"int32": "i32", "int64": "i64", "const": "nat", "nat": "nat", "int": "int", "bool": "bool"}


def kernel_params(path: str, name: str) -> list[str]:
    """The Python parameter names of the `@triton.jit` function `name` in `path`."""
    mod = ast.parse(open(path).read())
    for n in ast.walk(mod):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return [a.arg for a in n.args.args]
    raise SpecError(f"no function {name} in {path}")


class Translated:
    """The translator's input for a spec, and the Lean text the claim needs from it."""

    def __init__(self, spec: Spec, here: str):
        if sys.path[:1] != [TRANSLATE] and TRANSLATE not in sys.path:
            sys.path.insert(0, TRANSLATE)
        self.spec, self.here = spec, here
        L = spec.launch
        self.py = spec.source_kernel or L.kernel
        self.kernel = L.kernel
        names = kernel_params(os.path.join(here, spec.source), self.py)
        if len(L.args) > len(names):
            raise SpecError(f"`launch` passes {len(L.args)} arguments; {self.py} takes {len(names)}")
        tensors = {t.name: t for t in spec.tensors}
        params = {p.name: p for p in spec.params}
        binders, alts, self.model_pos = [], [], []   # alts: per argument, [(param spec, hand-call text)]
        for i, (a, py) in enumerate(zip(L.args, names)):
            if isinstance(a, Name) and a.id == "none":
                alts.append([((py, py, "none"), None)])
                continue
            if isinstance(a, Num):  # a literal: a fixed constexpr, not an argument of the model
                if a.value.denominator != 1:
                    raise SpecError(f"launch argument {i + 1} ({py}): a non-integer literal")
                alts.append([((py, py, f"= {int(a.value)}"), None)])
                continue
            self.model_pos.append(i)
            if isinstance(a, Name) and a.id in tensors:
                dt = tensors[a.id].dtype
                binders.append(f"({py} : Ptr .{dt})")
                alts.append([((py, py, f"ptr {dt}"), py)])
            elif isinstance(a, Name) and a.id in params:
                t = params[a.id].type
                sp = PARAM_SPEC.get(t, t)
                from check import lean_type
                lt = lean_type(sp)
                if lt is None:
                    raise SpecError(f"`{a.id} : {t}` cannot be a kernel argument")
                binders.append(f"({py} : {lt})")
                alts.append([((py, py, sp), py)])
            elif isinstance(a, Call) and a.fn in ("int32", "int64"):
                sp = "i32" if a.fn == "int32" else "i64"
                binders.append(f"({py} : {'I32' if sp == 'i32' else 'I64'})")
                alts.append([((py, py, sp), py)])
            elif isinstance(a, Call) and a.fn == "some" and len(a.args) == 1 and \
                    isinstance(a.args[0], Name) and a.args[0].id in tensors:
                dt = tensors[a.args[0].id].dtype
                binders.append(f"({py} : Option (Ptr .{dt}))")
                alts.append([((py, py, f"ptr {dt}"), f"(some {py})")])
            elif isinstance(a, If) and isinstance(a.then, Call) and a.then.fn == "some" and \
                    isinstance(a.other, Name) and a.other.id == "none" and \
                    isinstance(a.then.args[0], Name) and a.then.args[0].id in tensors:
                dt = tensors[a.then.args[0].id].dtype
                binders.append(f"({py} : Option (Ptr .{dt}))")
                alts.append([((py, py, f"ptr {dt}"), f"(some {py})"), ((py, py, "none"), "none")])
            else:
                raise SpecError(f"launch argument {i + 1} ({py}): the translator takes a tensor, a param, "
                                "`int32(…)`/`int64(…)`, `none`, `some(t)` or `if flag then some(t) else none`")
        # the kernel's other parameters, as the Python call passes them (`python (…)`, then constexpr options);
        # a parameter passed nowhere takes its Python default (the translator evaluates it)
        rest = {}
        if L.py_args is not None:
            pos = [v for k, v in L.py_args if k is None]
            for j, v in enumerate(pos[len(L.args):]):
                if len(L.args) + j < len(names):
                    rest[names[len(L.args) + j]] = v
            for k, v in L.py_args:
                if k is not None:
                    rest[k] = v
        for k, v in L.options.items():
            if k in names and k not in rest:
                rest[k] = ("str", v) if isinstance(v, str) else ("expr", v)
        for py in names[len(L.args):]:
            if py not in rest:
                continue
            kind, v = rest[py]
            if kind == "lit":
                sp = "none" if v == "None" else f"= {v}"
            elif kind == "str":
                sp = f"= {v!r}"
            elif isinstance(v, Num) and v.value.denominator == 1:
                sp = f"= {int(v.value)}"
            elif isinstance(v, Name):
                # a tensor (or value) the Python call passes and the model does not take: the translation stops if
                # the kernel reads it
                sp = "dropped"
            else:
                raise SpecError(f"{py}: the Python call's argument is not one the translator takes")
            alts.append([((py, py, sp), None)])
        specs = []
        for k, combo in enumerate(itertools.product(*alts)):
            suffix = "" if all(len(x) == 1 for x in alts) else "_" + "_".join(
                ("none" if p[2] == "none" else "some") for (p, _), choices in zip(combo, alts) if len(choices) > 1)
            call = " ".join(c for (_, c) in combo if c is not None)
            specs.append({"def": self.kernel + suffix, "params": [list(p) for (p, _) in combo],
                          "hand_call": f"{spec.namespace}.{self.kernel} {call}"})
        self.cfg = {"claim": spec.name, "source": spec.source, "namespace": spec.namespace,
                    "kernels": [{"py": self.py, "hand": self.kernel, "binders": " ".join(binders), "specs": specs}]}

    def section(self) -> str:
        """The translation section (outside the claim's namespace)."""
        from adopt import translation_parts, SECTION_DOC, GEN_NOTE
        gen, disp, _ = translation_parts(self.cfg, self.here, "")
        ns = self.spec.namespace
        note = GEN_NOTE.replace("translate/adopt.py", "tva-spec lean (translate/)")
        return (f"/-! ## The translation\n\n{SECTION_DOC.format(note=note)} -/\n\n"
                f"namespace Translated.{ns}\n\nopen TVA\n\nset_option linter.unusedVariables false\n\n"
                + "\n".join(g.replace("\nend ", "\n-- end ") for g in gen) + "\n"
                + "\n".join(x.replace("translate/adopt.py", "tva-spec lean (translate/)") for x in disp)
                + f"\nend Translated.{ns}\n")

    def ok_names(self) -> list[str]:
        ns = self.spec.namespace
        return [f"Translated.{ns}.{self.kernel}_ok"] + [f"Translated.{ns}.gen_{sp['def']}_ok"
                                                       for sp in self.cfg["kernels"][0]["specs"]]
