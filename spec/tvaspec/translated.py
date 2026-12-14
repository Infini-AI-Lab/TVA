"""The model of a spec, by machine: the kernel's translation (`translate/`, docs/WORKFLOW.md).

A spec without a `model "…"` file gets its model from the translator. Its signature comes from the spec itself:
the `launch` statement's arguments, in the order of the kernel's Python parameters, typed by the spec (a tensor is a
pointer of its dtype (or, for a tensor of a `dtype` param, one signature per listed dtype, all tensors of the param agreeing);
an `int32` / `int64` / `sint32` / `sint64` param an integer argument of that width; a `pyint` param two signatures
(`int32` / `int64`: the dispatcher takes a `Sum I32 I64`, chosen by Triton's rule on the value); a `double` param a
`float32` argument (`f32`); a `const` param a symbolic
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
import re
import sys

from .syntax import DTYPES, Bin, Call, If, Name, Num, Spec, SpecError, Un

TVA = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRANSLATE = os.path.join(TVA, "translate")

PARAM_SPEC = {"int32": "i32", "int64": "i64", "const": "nat", "nat": "nat", "int": "int", "bool": "bool",
              "sint32": "i32", "sint64": "i64", "double": "f32"}


STYLE_VALUES = {"int_conv": ("convert", "cast"), "float_conv": ("cvt", "convert"),
                "other_conv": ("convert", "cvt", "fold"), "itof": ("itof", "convert"),
                "same_dtype": ("skip", "convert"), "loop_order": ("def", "assign"), "if_value": ("term", "do"),
                "pieces": (True, False)}


def check_style(style: dict) -> dict:
    """`translate style ...`: only options the translator has, with values it accepts (`translate/corpus/README.md`)."""
    from tvatrans import Translator
    for k, v in style.items():
        if k not in Translator.STYLE:
            raise SpecError(f"translate style: no option {k!r} (the translator's: {', '.join(Translator.STYLE)})")
        if k == "range_split":
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise SpecError("translate style: range_split is a list of strings (Lean expressions)")
        elif v not in STYLE_VALUES[k]:
            raise SpecError(f"translate style: {k} is one of {', '.join(map(str, STYLE_VALUES[k]))}, not {v!r}")
    return dict(style)


def kernel_params(path: str, name: str) -> list[str]:
    """The Python parameter names of the `@triton.jit` function `name` in `path`."""
    mod = ast.parse(open(path).read())
    for n in ast.walk(mod):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return [a.arg for a in n.args.args]
    raise SpecError(f"no function {name} in {path}")


LEAN_KEYWORDS = ("do", "at", "end", "fun", "from", "in", "open", "show", "have", "let", "match", "by", "with", "where",
                  "return", "mut", "calc", "deriving", "extends", "theorem", "def", "section", "namespace", "variable",
                  "universe", "example", "instance", "class", "structure", "inductive", "import", "local", "set_option")


def lean_name(py: str) -> str:
    """A kernel parameter's name in the generated Lean (a keyword gets a trailing `_`)."""
    return py + "_" if py in LEAN_KEYWORDS else py


def kernel_constexprs(path: str, name: str) -> set:
    """The parameters of the `@triton.jit` function `name` annotated `tl.constexpr`."""
    mod = ast.parse(open(path).read())
    for n in ast.walk(mod):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return {a.arg for a in n.args.args if a.annotation is not None and "constexpr" in ast.unparse(a.annotation)}
    return set()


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
        cexprs = kernel_constexprs(os.path.join(here, spec.source), self.py)
        if len(L.args) > len(names):
            raise SpecError(f"`launch` passes {len(L.args)} arguments; {self.py} takes {len(names)}")
        tensors = {t.name: t for t in spec.tensors}
        params = {p.name: p for p in spec.params}
        # `alts`: per argument, its choices: {"param": the translator's (python name, lean name, spec), "hand": the
        # dispatcher call's text for it (None: not an argument of the model), "label": how the signature is named,
        # "sel": {dtype param: dtype} the choice fixes (choices that fix the same dtype param must agree)}
        binders, alts, self.model_pos = [], [], []
        implicit: list[str] = []      # the dtype params the signatures vary over: `{dt_<p> : DType}` binders

        def choice(py, sp, hand, label=None, sel=None):
            return {"param": (py, lean_name(py), sp), "hand": hand, "label": label, "sel": sel or {}}

        def ptr_choices(t, py, option=False):
            """The pointer argument of tensor `t`: one choice per dtype, if its dtype is a parameter."""
            wrap = (lambda h: f"(some {h})") if option else (lambda h: h)
            if t.dtype in DTYPES:
                return f"Ptr .{t.dtype}", [choice(py, f"ptr {t.dtype}", wrap(py))]
            p = params[t.dtype]
            if p.name not in implicit:
                implicit.append(p.name)
            return f"Ptr dt_{p.name}", [choice(py, f"ptr {c}", wrap(py), c, {p.name: c}) for c in p.choices]

        # a `bool` param that decides whether an optional pointer is passed (`if c then some(t) else none`) is
        # fixed per signature (`= True` / `= False`): a symbolic flag would translate the branch that reads a `none`
        flags = {a.cond.id for a in L.args if isinstance(a, If) and isinstance(a.cond, Name) and
                 a.cond.id in params and params[a.cond.id].type == "bool"}

        pyname = {a.id: py for a, py in zip(L.args, names) if isinstance(a, Name) and a.id in params}

        def ckey(e):
            """The selector a condition is: a `bool` param by its name, any other condition by its text."""
            if isinstance(e, Name) and e.id in params and params[e.id].type == "bool":
                return e.id
            return "?" + re.sub(r"line=\d+", "", repr(e))

        def selkey(e):
            """(selector, its value when `e` holds, its value when `e` does not): `not c` is `c` with the values swapped."""
            if isinstance(e, Un) and e.op == "not":
                k, t_, f_ = selkey(e.a)
                return k, f_, t_
            return ckey(e), "true", "false"

        def rest_spec(kind, v, py):
            if kind == "lit":
                return "none" if v == "None" else f"= {v}"
            if kind == "str":
                return f"= {v!r}"
            if isinstance(v, Num) and v.value.denominator == 1:
                return f"= {int(v.value)}"
            if isinstance(v, Name):
                return "dropped"
            raise SpecError(f"{py}: the Python call's argument is not one the translator takes")

        def py_leaf(x):
            """A branch of `python (K = if c then X else Y)`: a literal, a number, a string or a dropped name."""
            if isinstance(x, Name) and x.id in ("True", "False", "None"):
                return ("lit", x.id)
            return ("expr", x)

        def dt_cond(c):
            """`p == i64` / `p != i64` for a dtype param `p`: (p, the condition as a function of p's dtype), else None."""
            if isinstance(c, Bin) and c.op in ("==", "!=") and isinstance(c.a, Name) and c.a.id in params and \
                    params[c.a.id].type == "dtype" and isinstance(c.b, Name) and c.b.id in DTYPES:
                return c.a.id, (lambda d, c=c: (d == c.b.id) == (c.op == "=="))
            return None

        def if_choices(py, v):
            """`if c then X else Y` for a constexpr (X, Y literals): one choice per value of the selector `c`."""
            dc = dt_cond(v.cond)
            if dc is not None:
                p, fn = dc
                if p not in implicit:
                    implicit.append(p)
                return [choice(py, rest_spec(*py_leaf(v.then if fn(d) else v.other), py), None, None, {p: d})
                        for d in params[p].choices]
            ck, tv, fv = selkey(v.cond)
            return [choice(py, rest_spec(*py_leaf(v.then), py), None, "some", {ck: tv}),
                    choice(py, rest_spec(*py_leaf(v.other), py), None, "none", {ck: fv})]

        def block_text(x):
            """A block dimension of a `tdesc`, as the translator's Lean shape expression (kernel parameter names)."""
            if isinstance(x, Num) and x.value.denominator == 1:
                return str(int(x.value))
            if isinstance(x, Name) and x.id in pyname:
                return pyname[x.id]
            if isinstance(x, Bin) and x.op in ("+", "-", "*", "/", "//"):
                return f"({block_text(x.a)} {'/' if x.op == '//' else x.op} {block_text(x.b)})"
            raise SpecError("a `tdesc` block dimension is a number, a param passed to the kernel, or `+ - * //` of them",
                            getattr(x, "line", None))

        for i, (a, py) in enumerate(zip(L.args, names)):
            if isinstance(a, Name) and a.id == "none":
                alts.append([choice(py, "none", None)])
                continue
            if isinstance(a, If) and all(isinstance(z, (Name, Num)) and not (isinstance(z, Name) and z.id == "none")
                                         and (not isinstance(z, Name) or z.id in ("True", "False"))
                                         for z in (a.then, a.other)):
                alts.append(if_choices(py, a))        # a constexpr that depends on a selector
                continue
            if isinstance(a, Name) and a.id in ("True", "False"):     # a Python bool literal: a fixed constexpr
                alts.append([choice(py, f"= {a.id}", None)])
                continue
            if isinstance(a, Num) and a.is_float and py not in cexprs:     # a Python float literal: a `float32` argument
                self.model_pos.append(i)
                binders.append(f"({lean_name(py)} : F32)")
                alts.append([choice(py, "f32", py)])
                continue
            if isinstance(a, Call) and a.fn == "tdesc":
                t = tensors[a.args[0].id]
                self.model_pos.append(i)
                binders.append(f"({lean_name(py)} : TensorDesc .{t.dtype})")
                alts.append([choice(py, f"desc {t.dtype} [{', '.join(block_text(x) for x in a.args[1].args)}]", py)])
                continue
            if isinstance(a, Num):  # a literal: a fixed constexpr, not an argument of the model
                if a.is_float:       # a Python float constexpr
                    alts.append([choice(py, f"= {float(a.value)!r}", None)])
                    continue
                if a.value.denominator != 1:
                    raise SpecError(f"launch argument {i + 1} ({py}): a non-integer literal")
                alts.append([choice(py, f"= {int(a.value)}", None)])
                continue
            if isinstance(a, Name) and a.id in params and params[a.id].type == "dtype":
                # a dtype the kernel takes as a `tl.constexpr` (`tl.float32`): fixed per signature
                p = params[a.id]
                if p.name not in implicit:
                    implicit.append(p.name)
                alts.append([choice(py, f"dtype {c}", None, c, {p.name: c}) for c in p.choices])
                continue
            self.model_pos.append(i)
            if isinstance(a, Name) and a.id in tensors:
                bt, ch = ptr_choices(tensors[a.id], py)
                binders.append(f"({lean_name(py)} : {bt})")
                alts.append(ch)
            elif isinstance(a, Name) and a.id in params:
                t = params[a.id].type
                if t == "pyint":
                    # Triton passes a Python int as an `int32` when -2^31 <= v < 2^31, else an `int64`
                    binders.append(f"({lean_name(py)} : Sum I32 I64)")
                    alts.append([choice(py, "i32", f"(.inl {py})", "i32"), choice(py, "i64", f"(.inr {py})", "i64")])
                    continue
                if t == "bool":        # a boolean `tl.constexpr`: one signature per value (Triton compiles one program each)
                    binders.append(f"({lean_name(py)} : Bool)")
                    # (named by the flag, unless the flag only decides an optional pointer: that choice names it)
                    alts.append([choice(py, "= True", "true", None if a.id in flags else a.id, {a.id: "true"}),
                                 choice(py, "= False", "false", None if a.id in flags else f"no_{a.id}", {a.id: "false"})])
                    continue
                sp = PARAM_SPEC.get(t, t)
                from check import lean_type
                lt = lean_type(sp)
                if lt is None:
                    raise SpecError(f"`{a.id} : {t}` cannot be a kernel argument")
                binders.append(f"({lean_name(py)} : {lt})")
                alts.append([choice(py, sp, py)])
            elif isinstance(a, Call) and a.fn in ("int32", "int64"):
                sp = "i32" if a.fn == "int32" else "i64"
                binders.append(f"({lean_name(py)} : {'I32' if sp == 'i32' else 'I64'})")
                alts.append([choice(py, sp, py)])
            elif isinstance(a, Call) and a.fn == "some" and len(a.args) == 1 and \
                    isinstance(a.args[0], Name) and a.args[0].id in tensors:
                bt, ch = ptr_choices(tensors[a.args[0].id], py, option=True)
                binders.append(f"({lean_name(py)} : Option ({bt}))")
                alts.append(ch)
            elif isinstance(a, If) and isinstance(a.then, Call) and a.then.fn == "some" and \
                    isinstance(a.other, Name) and a.other.id == "none" and \
                    isinstance(a.then.args[0], Name) and a.then.args[0].id in tensors:
                bt, ch = ptr_choices(tensors[a.then.args[0].id], py, option=True)
                binders.append(f"({lean_name(py)} : Option ({bt}))")
                fl, tv, fv = selkey(a.cond)
                for c in ch:
                    c["label"] = c["label"] or "some"
                    c["sel"] = {**c["sel"], fl: tv}
                alts.append(ch + [choice(py, "none", "none", "none", {fl: fv})])
            else:
                raise SpecError(f"launch argument {i + 1} ({py}): the translator takes a tensor, a param, "
                                "`int32(…)`/`int64(…)`, `none`, `some(t)` or `if flag then some(t) else none`")
        self.implicit = implicit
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
            if kind == "expr" and isinstance(v, If):
                alts.append(if_choices(py, v))
                continue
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
            alts.append([choice(py, sp, None)])
        specs = []
        for combo in itertools.product(*alts):
            sel: dict[str, str] = {}
            for c in combo:
                for k, v in c["sel"].items():
                    if sel.setdefault(k, v) != v:     # two arguments of one dtype parameter agree
                        sel = None
                        break
                if sel is None:
                    break
            if sel is None:
                continue
            if any(all(n in sel for n in names_) and tuple(sel[n] for n in names_) not in rows_
                   for names_, rows_, _ in spec.only):
                continue          # a dtype combination `only` excludes
            labels, seen = [], set()
            for c, choices in zip(combo, alts):
                key = tuple(sorted(c["sel"])) if c["sel"] else id(choices)
                if len(choices) > 1 and c["label"] and key not in seen:
                    seen.add(key)
                    labels.append(c["label"])
            suffix = "_" + "_".join(labels) if labels else ""
            call = " ".join([f"(dt_{p} := .{sel[p]})" for p in implicit if p in sel] +
                            [c["hand"] for c in combo if c["hand"] is not None])
            specs.append({"def": self.kernel + suffix, "params": [list(c["param"]) for c in combo],
                          "hand_call": f"{spec.namespace}.{self.kernel} {call}"})
        binders = [f"{{dt_{p} : DType}}" for p in implicit] + binders
        self.cfg = {"claim": spec.name, "source": spec.source, "namespace": spec.namespace,
                    "kernels": [{"py": self.py, "hand": self.kernel, "binders": " ".join(binders), "specs": specs}]}
        if spec.translate_style:
            self.cfg["style"] = check_style(spec.translate_style)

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
