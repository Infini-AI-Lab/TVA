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

import os

import ast
import itertools
import os
import re
import sys

from .syntax import DTYPES, Bin, Call, Family, If, Name, Num, Read, Spec, SpecError, Str, Un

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


def _ident(text: str) -> str:
    """A string as a Lean name part (`"swish"`, `"log-sigmoid"` -> `log_sigmoid`)."""
    return re.sub(r"\W+", "_", text).strip("_") or "s"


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

        def choice(py, sp, hand, label=None, sel=None, facts=None):
            return {"param": (py, lean_name(py), sp), "hand": hand, "label": label, "sel": sel or {}, "facts": facts or {}}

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

        def lit_num(v):
            """A number literal, negated or not, as the translator's `= <number>` (a float literal: its Python repr)."""
            neg = isinstance(v, Un) and v.op == "-"
            x = v.a if neg else v
            if isinstance(x, Num):
                n = int(x.value) if x.value.denominator == 1 and not x.is_float else float(x.value)
                return f"= {-n if neg else n!r}"
            return None

        def rest_spec(kind, v, py):
            if kind == "lit":
                return "none" if v == "None" else f"= {v}"
            if kind == "str":
                return f"= {v!r}"
            if lit_num(v) is not None:
                return lit_num(v)
            if isinstance(v, Name):
                return "dropped"
            raise SpecError(f"{py}: the Python call's argument is not one the translator takes")

        def py_leaf(x):
            """A branch of `python (K = if c then X else Y)`: a literal, a number, a string or a dropped name."""
            if isinstance(x, Name) and x.id in ("True", "False", "None"):
                return ("lit", x.id)
            if isinstance(x, Str):
                return ("str", x.value)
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
            # a string constexpr (`ACTIVATION = if swish then "swish" else "sigmoid"`): each signature is named by its string
            lt, lf = ((x.value if isinstance(x, Str) else None) for x in (v.then, v.other))
            if lt is not None and lf is not None:
                return [choice(py, rest_spec(*py_leaf(v.then), py), None, _ident(lt), {ck: tv}),
                        choice(py, rest_spec(*py_leaf(v.other), py), None, _ident(lf), {ck: fv})]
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
            if isinstance(a, If) and isinstance(a.then, Num) and not a.then.is_float and a.then.value.denominator == 1 and \
                    isinstance(a.other, Name) and a.other.id in params and params[a.other.id].type in ("nat", "const") \
                    and not params[a.other.id].choices and py in spec.translate_facts:
                # `K = if c then 1 else S` with `translate facts K >= 2`: one signature with the constant, one with `K` symbolic
                # under the fact (the model's argument is the param itself; ttir_check samples it)
                self.model_pos.append(i)
                binders.append(f"({lean_name(py)} : Nat)")
                ck, tv, fv = selkey(a.cond)
                lo = spec.translate_facts[py]
                alts.append([choice(py, f"= {int(a.then.value)}", str(int(a.then.value)), "one", {ck: tv}),
                             choice(py, "nat", f"({lean_name(py)} + {lo})", "sym", {ck: fv}, {lean_name(py): lo})])
                continue
            if isinstance(a, If) and all(isinstance(z, (Name, Num, Str)) and not (isinstance(z, Name) and z.id == "none")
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
                blk = ', '.join(block_text(x) for x in a.args[1].args)
                if t.dtype in DTYPES:
                    binders.append(f"({lean_name(py)} : TensorDesc .{t.dtype})")
                    alts.append([choice(py, f"desc {t.dtype} [{blk}]", py)])
                else:       # a tensor of a `dtype` param: one signature per listed dtype, as for a pointer
                    p = params[t.dtype]
                    if p.name not in implicit:
                        implicit.append(p.name)
                    binders.append(f"({lean_name(py)} : TensorDesc dt_{p.name})")
                    alts.append([choice(py, f"desc {c} [{blk}]", py, c, {p.name: c}) for c in p.choices])
                continue
            if isinstance(a, Un) and a.op == "-" and isinstance(a.a, Num) and not a.a.is_float and a.a.value.denominator == 1:
                alts.append([choice(py, lit_num(a), None)])      # a negative integer literal (`-1`), as a positive one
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
            elif isinstance(a, If) and isinstance(a.then, Name) and a.then.id in tensors and (
                    isinstance(a.other, Name) and a.other.id in params and params[a.other.id].type in ("int32", "sint32", "int64", "sint64")
                    or isinstance(a.other, Name) and a.other.id in tensors
                    or isinstance(a.other, Read) and isinstance(tensors.get(a.other.tensor), Family)):
                # `if c then <tensor> else <int param | tensor | f[e]>`: one signature per value of `c` (and per dtype of a tensor
                # of a dtype param), the argument a `Sum`; a constexpr that follows `c` (the same selector) agrees by `sel`
                bt, ch = ptr_choices(tensors[a.then.id], py)
                fl, tv, fv = selkey(a.cond)
                if isinstance(a.other, Name) and a.other.id in params:
                    w = "i32" if params[a.other.id].type in ("int32", "sint32") else "i64"
                    bt2, ch2 = w.upper(), [choice(py, w, f"(.inr {py})", "int", {fl: fv})]
                else:
                    o = tensors[a.other.id if isinstance(a.other, Name) else a.other.tensor]
                    bt2, ch2 = ptr_choices(o, py)
                    ch2 = [choice(py, c["param"][2], f"(.inr {py})", "alt" + ("_" + c["label"] if c["label"] else ""),
                                  {**c["sel"], fl: fv}) for c in ch2]
                binders.append(f"({lean_name(py)} : Sum ({bt}) ({bt2}))" if bt2 not in ("I32", "I64") else
                               f"({lean_name(py)} : Sum ({bt}) {bt2})")
                alts.append([choice(py, c["param"][2], f"(.inl {py})", "ptr" + ("_" + c["label"] if c["label"] else ""),
                                    {**c["sel"], fl: tv}) for c in ch] + ch2)
            elif isinstance(a, Read) and isinstance(tensors.get(a.tensor), Family) and len(a.index) == 1:
                # `f[e]`: a pointer to member `e`'s storage (a family's member, as the kernel's argument)
                bt, ch = ptr_choices(tensors[a.tensor], py)
                binders.append(f"({lean_name(py)} : {bt})")
                alts.append(ch)
            elif isinstance(a, Name) and a.id in params:
                t = params[a.id].type
                if t == "pyint":
                    # Triton passes a Python int as an `int32` when -2^31 <= v < 2^31, else an `int64`
                    binders.append(f"({lean_name(py)} : Sum I32 I64)")
                    alts.append([choice(py, "i32", f"(.inl {py})", "i32"), choice(py, "i64", f"(.inr {py})", "i64")])
                    continue
                if t == "upyint":      # as `pyint`, and a `uint64` from `2^63` on
                    binders.append(f"({lean_name(py)} : Sum I32 (Sum I64 U64))")
                    alts.append([choice(py, "i32", f"(.inl {py})", "i32"), choice(py, "i64", f"(.inr (.inl {py}))", "i64"),
                                 choice(py, "u64", f"(.inr (.inr {py}))", "u64")])
                    continue
                if t == "bool":        # a boolean `tl.constexpr`: one signature per value (Triton compiles one program each)
                    binders.append(f"({lean_name(py)} : Bool)")
                    # (named by the flag, unless the flag only decides an optional pointer: that choice names it)
                    alts.append([choice(py, "= True", "true", None if a.id in flags else a.id, {a.id: "true"}),
                                 choice(py, "= False", "false", None if a.id in flags else f"no_{a.id}", {a.id: "false"})])
                    continue
                if t == "const" and params[a.id].choices:      # a constexpr from a finite set: one signature per value
                    binders.append(f"({lean_name(py)} : Nat)")
                    alts.append([choice(py, f"= {v}", v, v, {a.id: v}) for v in params[a.id].choices])
                    continue
                sp = PARAM_SPEC.get(t, t)
                if py in spec.translate_facts and sp == "nat":      # a symbolic constexpr under `translate facts`
                    lo = spec.translate_facts[py]
                    binders.append(f"({lean_name(py)} : Nat)")
                    alts.append([choice(py, "nat", f"({lean_name(py)} + {lo})", None, None, {lean_name(py): lo})])
                    continue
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
            elif lit_num(v) is not None:
                sp = lit_num(v)
            elif isinstance(v, Name):
                # a tensor (or value) the Python call passes and the model does not take: the translation stops if
                # the kernel reads it
                sp = "dropped"
            else:
                raise SpecError(f"{py}: the Python call's argument is not one the translator takes")
            alts.append([choice(py, sp, None)])
        # a `bool` param that only selects a constexpr (`python (ACTIVATION = if swish then "swish" else "sigmoid")`)
        # is not seen by the dispatcher through any argument: the dispatcher takes it as one more `Bool` argument
        visible = {k for alt in alts for c in alt if c["hand"] is not None for k in c["sel"]}
        extra_bools: list[str] = []
        for alt in alts:
            for c in alt:
                for k in c["sel"]:
                    if k in params and params[k].type == "bool" and k not in visible and k not in extra_bools:
                        extra_bools.append(k)
        self.extra_bools = extra_bools
        binders += [f"({lean_name(k)} : Bool)" for k in extra_bools]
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
                            [c["hand"] for c in combo if c["hand"] is not None] +
                            [sel.get(k, "true") for k in extra_bools])
            facts = {k: v for c in combo for k, v in c["facts"].items()}
            specs.append({"def": self.kernel + suffix, "params": [list(c["param"]) for c in combo],
                          "hand_call": f"{spec.namespace}.{self.kernel} {call}",
                          **({"facts": facts} if facts else {}),
                          **({"ttir": {k: self.ttir_value(k, v, sel) for k, v in spec.translate_ttir.items()}}
                             if spec.translate_ttir else {})})
        binders = [f"{{dt_{p} : DType}}" for p in implicit] + binders
        self.cfg = {"claim": spec.name, "source": spec.source, "namespace": spec.namespace,
                    "kernels": [{"py": self.py, "hand": self.kernel, "binders": " ".join(binders), "specs": specs}]}
        if spec.translate_style:
            self.cfg["style"] = check_style(spec.translate_style)

    def ttir_value(self, key, v, sel) -> int:
        """`translate ttir K = v` at one signature: `v` an integer, or an expression of the signature's selectors (a `dtype`
        param is the dtype the signature fixes, a `bool` param `true` / `false`): `if bdt == u8 then 2 else 1`."""
        if isinstance(v, int):
            return v
        params = {p.name: p for p in self.spec.params}

        def ev(e):
            if isinstance(e, Num) and e.value.denominator == 1:
                return int(e.value)
            if isinstance(e, Name):
                if e.id in DTYPES:
                    return e.id
                if e.id in params and params[e.id].type in ("dtype", "bool"):
                    if e.id not in sel:
                        raise SpecError(f"`translate ttir {key}`: {e.id!r} is not fixed by this signature", e.line)
                    return sel[e.id] == "true" if params[e.id].type == "bool" else sel[e.id]
                if e.id in ("true", "false"):
                    return e.id == "true"
            if isinstance(e, Un) and e.op == "not":
                return not ev(e.a)
            if isinstance(e, Bin) and e.op in ("==", "!=", "and", "or"):
                a, b = ev(e.a), ev(e.b)
                return {"==": lambda: a == b, "!=": lambda: a != b, "and": lambda: a and b, "or": lambda: a or b}[e.op]()
            if isinstance(e, If):
                return ev(e.then) if ev(e.cond) else ev(e.other)
            raise SpecError(f"`translate ttir {key}`: an integer, or `if`/`==`/`and`/`or` of dtype and bool params", getattr(e, "line", None))
        r = ev(v)
        if isinstance(r, bool) or not isinstance(r, int):
            raise SpecError(f"`translate ttir {key}`: the value is not an integer", getattr(v, "line", None))
        return r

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
                + self.row_lemmas(disp)
                + f"\nend Translated.{ns}\n")

    # more signatures than any committed spec has (32): the instance proofs of `translated` unfold the dispatcher first, and
    # each signature gets a `<dispatcher>_eq_gen_<sig>` lemma. TVASPEC_MANY_SIGNATURES lowers it (tests/instances is built both ways).
    MANY_SIGNATURES = int(os.environ.get("TVASPEC_MANY_SIGNATURES", "32"))

    def row_lemmas(self, disp: list[str]) -> str:
        """With more than `MANY_SIGNATURES` signatures: for each signature, `<dispatcher> args = gen_<sig> args` at that
        signature's selector values (proved by `rfl`: the dispatcher is a `match` whose row for the signature this is), for the
        model and for its `_ok`. A proof about one instance then rewrites with the lemma instead of unfolding the `match`
        over every signature."""
        if len(self.cfg["kernels"][0]["specs"]) <= self.MANY_SIGNATURES:
            return ""
        import re

        def split_top(t: str, sep: str = ",") -> list[str]:
            out, d, cur = [], 0, ""
            for ch in t:
                d += ch in "([{"
                d -= ch in ")]}"
                if ch == sep and d == 0:
                    out.append(cur.strip())
                    cur = ""
                else:
                    cur += ch
            return out + [cur.strip()]
        res = []
        defs = []
        for text in disp:
            for part in re.split(r"(?m)^(?=def )", text):
                if part.startswith("def "):
                    defs.append(part)
        for text in defs:
            lines = text.strip("\n").split("\n")
            head = lines[0]
            m = re.match(r"def (\w+) (.*) : \w+ :=$", head)
            if not m:
                continue
            name, rest = m.groups()
            params = []      # (name, type, implicit)
            for bm in re.finditer(r"([({])(\w+) : ((?:[^(){}]|\([^()]*(?:\([^()]*\)[^()]*)*\))*)[)}]", rest):
                params.append((bm.group(2), bm.group(3), bm.group(1) == "{"))
            discs = [x.strip() for x in lines[1].strip()[len("match "):-len(" with")].split(",")]
            pnames = [p[0] for p in params]
            for ln in lines[2:]:
                rm = re.match(r"\s*\| (.*) => (\S+) (.*)$", ln)
                if not rm or rm.group(1).startswith("_"):
                    continue
                cells, gen, gargs = split_top(rm.group(1)), rm.group(2), rm.group(3)
                row = dict(zip(discs, cells))
                lits = {d: c for d, c in row.items() if c not in (d, f"some {d}")}
                binders, call = [], []
                for pn, pt, imp in params:
                    c = row.get(pn, pn)
                    ty = pt
                    for d, lit in lits.items():
                        if re.fullmatch(r"\.\w+", lit) and d.startswith("dt_"):
                            ty = re.sub(rf"\b{d}\b", lit, ty)
                    if c == pn:
                        binders.append(f"{{{pn} : {pt}}}" if imp else f"({pn} : {ty})")
                        if imp:      # named, so that it is known when every argument typed by it is `none`
                            call.insert(0, f"({pn} := {pn})")
                        else:
                            call.append(pn)
                    elif re.fullmatch(r"(\(?\.(inl|inr) )+" + re.escape(pn) + r"\)*", c):
                        # a `Sum` constructor pattern: the binder has the payload's type
                        for ctor in re.findall(r"\.(inl|inr)", c):
                            sm = re.fullmatch(r"Sum (\(.*\)|\S+) (\(.*\)|\S+)", ty)
                            if not sm:
                                raise SpecError(f"tva-spec lean: cannot read the Sum type {ty!r} of {pn}")
                            ty = sm.group(1 if ctor == "inl" else 2)
                            if ty.startswith("(") and ty.endswith(")"):
                                ty = ty[1:-1]
                        binders.append(f"({pn} : {ty})")
                        call.append(f"({c})")
                    elif c == f"some {pn}":
                        om = re.fullmatch(r"Option (.*)", ty)
                        binders.append(f"({pn} : {om.group(1) if om else ty})")
                        call.append(f"(some {pn})")
                    elif imp:
                        call.insert(0, f"({pn} := {c})")
                    else:
                        call.append(f"({c})" if " " in c else c)
                # a dtype the signature leaves open (its row names the variable): the `match` reduces once it is cased
                opens = [pn for pn, pt, imp in params if imp and row.get(pn, pn) == pn]
                pf = "rfl" if not opens else "by first | rfl | (" + " <;> ".join([f"cases {o}" for o in opens] + ["rfl"]) + ")"
                lname = f"{name}_eq_{gen}"
                res.append(("set_option linter.unusedTactic false in\n" if opens else "") + f"theorem {lname} {' '.join(binders)} :\n    {name} {' '.join(call)} = {gen} {gargs} := {pf}\n")
        return "\n" + "\n".join(res) if res else ""

    def ok_names(self) -> list[str]:
        ns = self.spec.namespace
        return [f"Translated.{ns}.{self.kernel}_ok"] + [f"Translated.{ns}.gen_{sp['def']}_ok"
                                                       for sp in self.cfg["kernels"][0]["specs"]]
