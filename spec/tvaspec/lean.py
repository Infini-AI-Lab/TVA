"""The meaning of a spec: the Lean claim it stands for.

`emit(spec, model_text)` returns the text of a `Claim.lean` in TVA's form (`docs/DESIGN.md`):
`structure Inst`, `structure Inst.ok`, `model`, `launch`, `Pre`, `Post`, `claim`, and the
non-vacuity theorem. Every construct of the language has one translation, listed in `spec/README.md`
("What each construct means"); this module is that table, executed.

Types of expressions: `nat`, `int`, `real`, `prop`, and `("val", dtype)` for a tensor element.
Coercions go one way only: `nat -> int -> real`; a float element used as a number is its exact
value (`FloatV.toReal`), an integer element is its integer (`IntV.toInt`). An `int` is never made a
`nat` silently: write `nat(e)` (`Int.toNat`, which is `0` below `0`).

Finiteness. A float element used as a number must be finite: each comparison whose operands use
float elements as numbers is read as "those elements are finite, and the comparison holds"
(`guards`). The elements under a `sum`, `max` or `min` are quantified over its range, and those in
a branch of `if` only when that branch is taken. A `def` of type `real` that uses float elements
comes with `<name>_ok`, the finiteness its value needs, which each comparison using it includes.
"""
from __future__ import annotations

import dataclasses
import re
import sys
from dataclasses import dataclass, field
from fractions import Fraction

from .ext import CMP_OPS, DEVICE_CONSTS, DEVICE_FUNS, DYN_OPS, FMT_ELEMS, nodes, used_calls
from .syntax import (BlocksIf, DTYPES, Instance, FLOAT_DTYPES, INT_PARAMS, Bin, Binder, Call, Clause, Def, Expr, If, Inf, Let,
                     Family, Host, HostFn, Name, Num, Param, Quant, Read, Spec, SpecError, Str, Tensor, Un, Writes)

NAT, INT, REAL, PROP = "nat", "int", "real", "prop"
NUMERIC = (NAT, INT, REAL)
LEAN_TY = {NAT: "Nat", INT: "ℤ", REAL: "ℝ", PROP: "Prop"}
VAL_TY = {"i1": "Bool", "i8": "I8", "i16": "I16", "i32": "I32", "i64": "I64", "u8": "U8",
          "u16": "U16", "u32": "U32", "u64": "U64", "f16": "F16", "bf16": "BF16", "f32": "F32",
          "f64": "F64", "f8e5": "F8E5", "f8e4nv": "F8E4"}
INT_WIDTH = {"int32": 31, "int64": 63}
SIGNED_WIDTH = {"sint32": 31, "sint64": 63}      # a runtime integer of this width, negative values included
WRAP_BITS = {"i8": (8, True), "i16": (16, True), "i32": (32, True), "i64": (64, True),
             "u8": (8, False), "u16": (16, False), "u32": (32, False), "u64": (64, False)}
FORMAT_NAME = {"f16": "binary16", "bf16": "bfloat16", "f32": "binary32", "f64": "binary64",
               "f8e5": "e5m2", "f8e4nv": "e4m3"}
DTYPE_BYTES = {"i1": 1, "i8": 1, "u8": 1, "f8e5": 1, "f8e4nv": 1, "i16": 2, "u16": 2, "f16": 2,
               "bf16": 2, "i32": 4, "u32": 4, "f32": 4, "i64": 8, "u64": 8, "f64": 8}      # an argument of this type lies in [0, 2^w)
ARITH_FUNS = {"exp": "Real.exp", "log": "Real.log", "sqrt": "Real.sqrt", "tanh": "Real.tanh",
              "log2": "Real.logb 2", "exp2": "Real.rpow 2"}
NAT_FUNS = {"clog2": "Nat.clog 2", "flog2": "Nat.log 2"}     # natural number -> natural number
DT = ("dtype", None)       # the type of a dtype: a `param ... : dtype {...}`, or a dtype name (`i64`)
# The dtype parameters of the spec being elaborated: name -> "int" | "float" (which numbers its elements read
# as). `numeric` consults it, so an element of a dtype-valued tensor is an integer or a real like a fixed one.
DYN: dict[str, str] = {}
FLOAT_OPS = {"fadd": ("FloatV.add", 2), "fsub": ("FloatV.sub", 2), "fmul": ("FloatV.mul", 2),
             "fdiv": ("FloatV.div", 2), "ffma": ("FloatV.fma", 3), "fneg": ("FloatV.neg", 1)}


def fn_parts(dtype: str):
    """`fn:real`, `fn2:f32` (a function binder's dtype) -> (arity, result type as an expression type)."""
    head, ty = dtype.split(":", 1)
    return int(head[2:] or 1), {"real": REAL, "int": INT, "nat": NAT}.get(ty) or ("val", ty)


def fn_arg_parts(at: str):
    """`nat->real`, `nat->nat->f32` (a def argument's type) -> (arity, result type)."""
    parts = at.split("->")
    return len(parts) - 1, {"real": REAL, "int": INT, "nat": NAT}.get(parts[-1]) or ("val", parts[-1])


def fn_lean(arity: int, ty) -> str:
    """`ℕ → ℕ → F32`: the Lean type of a function from `arity` naturals."""
    return "ℕ → " * arity + (LEAN_TY[ty] if ty in LEAN_TY else VAL_TY[ty[1]])


def is_val(t) -> bool:
    return isinstance(t, tuple) and t[0] == "val"


def is_fval(t) -> bool:
    return is_val(t) and t[1] in FLOAT_DTYPES


def join(a, b):
    """The numeric type both operands are read at."""
    order = {NAT: 0, INT: 1, REAL: 2}
    return a if order[a] >= order[b] else b


def numeric(t):
    """The number type a value of type `t` is read as."""
    if t in NUMERIC:
        return t
    if isinstance(t, tuple) and t[0] == "fn":
        return None
    if is_fval(t) or is_val(t) and DYN.get(t[1]) in ("float", "mixed"):
        return REAL
    if is_val(t):
        return INT
    return None


def is_dyn(t) -> bool:
    """An element of a tensor whose dtype is a parameter."""
    return is_val(t) and t[1] in DYN


def cast(s: str, frm: str, to: str) -> str:
    """The value of `s` (of type `frm`) as a `to`. A compound `s` is first fixed at its own type:
    `(e : ℝ)` would make Lean elaborate `e`'s operators in `ℝ` (`(a / b : ℝ)` is a real
    division), while `((a / b : ℕ) : ℝ)` casts the natural-number quotient."""
    if _atomic(s) or _application(s):
        return f"({s} : {to})"
    return f"(({s} : {frm}) : {to})"


def _application(s: str) -> bool:
    """`f a b` with atomic arguments (a projection, a def applied, a value function read)."""
    parts = s.split(" ")
    return len(parts) > 1 and all(_atomic(p) for p in parts) and not any(
        p in ("+", "-", "*", "/", "%", "^") for p in parts)


def paren(s: str) -> str:
    return s if _atomic(s) else f"({s})"


def _atomic(s: str) -> bool:
    if s.startswith("(") and s.endswith(")"):
        depth = 0
        for i, ch in enumerate(s):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i < len(s) - 1:
                return False
        return True
    return all(ch.isalnum() or ch in "._'₀" for ch in s)


def cmp_side(s: str) -> str:
    """An operand of `=`, `≤`, ...: parenthesized unless it binds tighter than any comparison
    (an `if`, a big operator or a quantifier would otherwise swallow the comparison)."""
    if any(x in s for x in ("if ", "∑", "⨆", "⨅", "fun ", "∀", "∃", " ∧ ", " ∨ ", " → ")):
        return paren(s)
    return s


def conj(parts: list[str]) -> str:
    parts = [p for p in parts if p]
    if not parts:
        return "True"
    loose = (" ∨ ", " → ", " ↔ ", "∀", "∃", "if ", "∑", "⨆", "⨅", "fun ", " ∧ ")
    return " ∧ ".join(paren(p) if any(x in p for x in loose) else p for p in parts)


@dataclass
class Scope:
    """What names mean where an expression is emitted."""
    vars: dict[str, str] = field(default_factory=dict)         # bound variable -> type
    tensors: bool = False                                      # tensor elements may be read
    params_via: str = "d"                                      # the instance's name


@dataclass
class DefInfo:
    name: str
    type: str
    args: list[tuple[str, str]]
    tensors: list[str]        # value functions it takes ("t" or "t_init"), in order
    has_ok: bool
    is_let: bool              # a `let`: a function of the instance only


class Elab:
    def __init__(self, spec: Spec):
        self.spec = spec
        self.params = {p.name: p for p in spec.params}
        self.tensors = {t.name: t for t in spec.tensors}
        self.hosts = {h.name: h for h in spec.hosts}
        self.defs: dict[str, DefInfo] = {}
        self.guards: list[list[str]] = []
        for h in spec.hosts:
            if h.name in self.params or h.name in self.tensors:
                raise SpecError(f"{h.name!r} is a host function and also a parameter or tensor", h.line)
        for t in spec.tensors:
            if isinstance(t, Family):
                via = self.tensors.get(t.via)
                if via is None or isinstance(via, Family) or t.via == t.name:
                    raise SpecError(f"family {t.name}: `via {t.via}` is a tensor (the table of the members' addresses)", t.line)
                if via.dtype not in ("u64", "i64") or len(via.shape) != 1:
                    raise SpecError(f"family {t.name}: the table {t.via} is a one-dimensional `u64` (or `i64`) tensor", t.line)
                if via.role != "in":
                    raise SpecError(f"family {t.name}: the table {t.via} is an input", t.line)
                if t.dtype not in DTYPES:
                    raise SpecError(f"family {t.name}: a dtype, not a dtype param", t.line)
        for p in spec.params:
            if p.name in self.tensors:
                raise SpecError(f"{p.name!r} is both a parameter and a tensor", p.line)
        # a tensor whose dtype is a `dtype` parameter: its elements read as integers or as reals
        DYN.clear()
        for t in spec.tensors:
            p = self.params.get(t.dtype)
            if p is not None:
                if p.type != "dtype":
                    raise SpecError(f"{t.name}: {t.dtype!r} is not a dtype parameter", t.line)
                kinds = {"float" if c in FLOAT_DTYPES else "bool" if c == "i1" else "int" for c in p.choices}
                if "bool" in kinds:
                    raise SpecError(f"{p.name}: a dtype parameter that a tensor uses does not list `i1`", p.line)
                DYN[p.name] = kinds.pop() if len(kinds) == 1 else "mixed"
            elif t.dtype not in DTYPES:
                raise SpecError(f"{t.name}: unknown dtype {t.dtype!r}", t.line)

    # ------------------------------------------------------------------ types
    def param_type(self, name: str):
        p = self.params[name]
        if p.type in ("int32", "int64", "nat", "const"):
            return NAT
        if p.type in INT_PARAMS:
            return INT
        if p.type == "double":
            return REAL
        if p.type == "dtype":
            return DT
        if p.type == "bool":
            return ("val", "i1")
        return ("val", p.type)

    def infer(self, e: Expr, sc: Scope):
        if isinstance(e, Num):
            if e.value.denominator != 1:
                return REAL
            return NAT if e.value >= 0 else INT
        if isinstance(e, Inf):
            return ("inf", None)
        if isinstance(e, Name):
            if e.id in sc.vars:
                if isinstance(sc.vars[e.id], tuple) and sc.vars[e.id][0] == "fn":
                    return sc.vars[e.id]
                return sc.vars[e.id]
            if e.id.startswith("device."):
                if e.id[7:] not in DEVICE_CONSTS:
                    raise SpecError(f"unknown device fact {e.id!r}", e.line)
                return REAL
            if e.id in self.params:
                return self.param_type(e.id)
            if e.id in self.defs and self.defs[e.id].is_let:
                return self.defs[e.id].type
            if e.id in DTYPES:
                return DT
            if e.id in self.tensors:
                raise SpecError(f"tensor {e.id!r} needs an index: `{e.id}[...]`", e.line)
            raise SpecError(f"unknown name {e.id!r}", e.line)
        if isinstance(e, Read):
            t = self.tensor(e)
            return ("val", t.dtype)
        if isinstance(e, Call):
            return self.infer_call(e, sc)
        if isinstance(e, Un):
            if e.op == "not":
                return PROP
            t = self.infer(e.a, sc)
            n = numeric(t)
            if n is None:
                raise SpecError(f"`{e.op}` needs a number", e.line)
            if e.op == "-":
                return INT if n == NAT else n
            return n   # abs
        if isinstance(e, Bin):
            if e.op in ("and", "or", "->", "<->", "==", "!=", "<", "<=", ">", ">="):
                return PROP
            ta, tb = self.infer(e.a, sc), self.infer(e.b, sc)
            if e.op == "^":
                na = numeric(ta)
                if isinstance(e.b, Num) and e.b.value.denominator == 1 and e.b.value >= 0:
                    return na
                if isinstance(e.b, (Num, Un)) and self.const_int(e.b) is not None:
                    return REAL
                if numeric(tb) == NAT:
                    return na
                if numeric(tb) == INT:
                    return REAL
                raise SpecError("an exponent is a natural number or an integer", e.line)
            na, nb = numeric(ta), numeric(tb)
            if na is None or nb is None:
                raise SpecError(f"`{e.op}` needs numbers", e.line)
            if e.op == "/":
                return REAL
            if e.op in ("//", "%"):
                j = join(na, nb)
                if j == REAL:
                    raise SpecError(f"`{e.op}` is integer division: its operands are integers", e.line)
                return j
            j = join(na, nb)
            if e.op == "-" and j == NAT:
                return INT
            return j
        if isinstance(e, If):
            ta, tb = self.infer(e.then, sc), self.infer(e.other, sc)
            if ta == PROP or tb == PROP:
                return PROP
            if is_val(ta) and ta == tb:
                return ta
            return join(numeric(ta), numeric(tb))
        if isinstance(e, Quant):
            if e.kind in ("forall", "exists"):
                return PROP
            inner = self.bind(e.binders, sc)
            t = numeric(self.infer(e.body, inner))
            return REAL if e.kind in ("max", "min") else t
        raise SpecError(f"cannot type {e}", getattr(e, "line", None))

    def const_int(self, e: Expr):
        if isinstance(e, Num) and e.value.denominator == 1:
            return int(e.value)
        if isinstance(e, Un) and e.op == "-" and isinstance(e.a, Num) and e.a.value.denominator == 1:
            return -int(e.a.value)
        return None

    def infer_call(self, e: Call, sc: Scope):
        f = e.fn
        if f in sc.vars and isinstance(sc.vars[f], tuple) and sc.vars[f][0] == "fn":
            self.nargs(e, sc.vars[f][2] if len(sc.vars[f]) > 2 else 1)
            return sc.vars[f][1]
        if f in self.hosts:
            self.nargs(e, 1)
            return NAT if self.hosts[f].type == "nat" else INT
        if f == "specnorm":
            self.spec_matrix(e, sc)
            return REAL
        if f.startswith("device."):
            name = f[7:]
            if name not in DEVICE_FUNS:
                raise SpecError(f"unknown device fact {f!r} (one of: {', '.join('device.' + k for k in list(DEVICE_FUNS) + list(DEVICE_CONSTS))})", e.line)
            _, n, _, res = DEVICE_FUNS[name]
            self.nargs(e, n)
            return PROP if res == "prop" else REAL
        if f == "bits":
            self.nargs(e, 1)
            if not is_val(self.infer(e.args[0], sc)):
                raise SpecError("`bits(x)` takes a tensor element", e.line)
            return NAT
        if f in ("fval", "ffin"):
            self.nargs(e, 2)
            if not isinstance(e.args[0], Name) or e.args[0].id not in FMT_ELEMS:
                raise SpecError(f"`{f}(fmt, n)`: the first argument is a float format (e2m1, e4m3, e5m2, f16, ...)", e.line)
            return REAL if f == "fval" else PROP
        if f == "rand":
            self.nargs(e, 2)
            return ("val", "f32")
        if f in CMP_OPS:
            self.nargs(e, 2)
            return PROP
        if f in ARITH_FUNS:
            self.nargs(e, 1)
            return REAL
        if f == "pow":
            self.nargs(e, 2)
            return REAL
        if f in NAT_FUNS:
            self.nargs(e, 1)
            return NAT
        if f == "base":
            self.nargs(e, 1)
            a = e.args[0]
            if isinstance(a, Read) and isinstance(self.tensors.get(a.tensor), Family) and len(a.index) == 1:
                return INT              # `base(f[g])`: member `g`'s base address
            if not isinstance(a, Name) or a.id not in self.tensors:
                raise SpecError("`base(t)`: the argument is a tensor (or `f[g]`, a family's member)", e.line)
            return INT
        if f == "f32" and f not in self.defs:
            self.nargs(e, 1)
            self.host_double(e)
            return REAL
        if f in ("min", "max"):
            self.nargs(e, 2)
            ts = [self.infer(a, sc) for a in e.args]
            if all(is_val(t) for t in ts):
                raise SpecError(f"`{f}` of two elements: write it on numbers (`real(...)`)", e.line)
            return join(numeric(ts[0]), numeric(ts[1]))
        if f == "cdiv":
            self.nargs(e, 2)
            return join(numeric(self.infer(e.args[0], sc)), numeric(self.infer(e.args[1], sc)))
        if f in ("finite", "isnan", "isinf", "pow2"):
            self.nargs(e, 1)
            return PROP
        if f == "real":
            self.nargs(e, 1)
            return REAL
        if f == "int":
            self.nargs(e, 1)
            return INT
        if f == "nat":
            self.nargs(e, 1)
            return NAT
        if f in FLOAT_OPS:
            _, n = FLOAT_OPS[f]
            self.nargs(e, n)
            ts = [self.infer(a, sc) for a in e.args]
            if all(is_dyn(t) and DYN[t[1]] == "float" for t in ts) and len({t[1] for t in ts}) == 1:
                return ts[0]
            if not all(is_fval(t) for t in ts) or len({t[1] for t in ts}) != 1:
                raise SpecError(f"`{f}` takes float elements of one dtype", e.line)
            return ts[0]
        if f in ("cvt", "cvtsat"):
            self.nargs(e, 2)
            a0 = e.args[0]
            if isinstance(a0, Name) and a0.id in self.params and self.params[a0.id].type == "dtype":
                if DYN.get(a0.id) != "float":
                    raise SpecError(f"`{f}({a0.id}, x)`: {a0.id!r} must be a dtype parameter of float dtypes, used by a tensor", e.line)
                return ("val", a0.id)
            if not isinstance(a0, Name) or a0.id not in FLOAT_DTYPES:
                raise SpecError(f"`{f}(dtype, x)`: the first argument is a float dtype (or a float dtype parameter)", e.line)
            return ("val", a0.id)
        if f in ("int32", "int64"):
            self.nargs(e, 1)
            return NAT
        if f == "lit":
            self.nargs(e, 2)
            if not isinstance(e.args[0], Name) or e.args[0].id not in FLOAT_DTYPES:
                raise SpecError("`lit(dtype, number)`: the first argument is a float dtype", e.line)
            return ("val", e.args[0].id)
        if f == "identical":
            self.nargs(e, 2)
            return PROP
        if f == "wrap":
            self.nargs(e, 2)
            if not isinstance(e.args[0], Name) or e.args[0].id not in WRAP_BITS:
                raise SpecError("`wrap(dtype, x)`: an integer dtype (i8, i16, i32, i64, u8, ...)", e.line)
            return INT
        if f in ("liftmag", "maxval"):
            self.nargs(e, 2 if f == "liftmag" else 1)
            if not isinstance(e.args[0], Name) or e.args[0].id not in FLOAT_DTYPES:
                raise SpecError(f"`{f}(dtype, ...)`: the first argument is a float dtype", e.line)
            return REAL
        if f in self.defs:
            info = self.defs[f]
            if info.is_let:
                raise SpecError(f"{f!r} is a `let`: write it without arguments", e.line)
            self.nargs(e, len(info.args))
            return info.type
        raise SpecError(f"unknown function {f!r}", e.line)

    def spec_matrix(self, e: Call, sc: Scope):
        """`specnorm(A, m, n)`: `A` a def of `nat` arguments returning a real, named alone (two arguments) or applied to the
        leading ones (`kmat(n, hv, t)`, the last two left free); `m`, `n` natural numbers. Returns (def, leading args)."""
        self.nargs(e, 3)
        a = e.args[0]
        fn, lead = (a.id, []) if isinstance(a, Name) else (a.fn, a.args) if isinstance(a, Call) else (None, [])
        info = self.defs.get(fn)
        if info is None or info.is_let or info.type != REAL or any(t != NAT for _, t in info.args):
            raise SpecError("`specnorm(A, m, n)`: `A` is a def of `nat` arguments returning a `real` (alone, or applied to "
                            "its leading arguments, the last two being the matrix's row and column)", e.line)
        if len(info.args) != len(lead) + 2:
            raise SpecError(f"`specnorm`: `{fn}` takes {len(info.args)} arguments, so `{fn}(...)` gives {len(info.args) - 2}", e.line)
        for x in lead + e.args[1:]:
            if numeric(self.infer(x, sc)) not in (NAT,):
                raise SpecError("`specnorm`: the sizes and the leading arguments are natural numbers", e.line)
        return info, lead

    def host_double(self, e: Call) -> Param:
        """`f32(p)`: `p` is a `double` param (what Triton passes for a Python float)."""
        a = e.args[0]
        p = self.params.get(a.id) if isinstance(a, Name) else None
        if p is None or p.type != "double":
            raise SpecError("`f32(p)` converts a `double` param (a Python float) to the `float32` Triton passes",
                            e.line)
        return p

    def nargs(self, e: Call, n: int):
        if len(e.args) != n:
            raise SpecError(f"`{e.fn}` takes {n} argument(s)", e.line)

    def tensor(self, e: Read) -> Tensor:
        t = self.tensors.get(e.tensor)
        if t is None:
            raise SpecError(f"unknown tensor {e.tensor!r}", e.line)
        if isinstance(t, Family):
            if e.group != 1 or len(e.index) != len(t.shape):
                raise SpecError(f"{t.name} is a family: write `{t.name}[{t.var}][{', '.join('i' * (len(t.shape) > 1) or '')}...]` "
                                f"(the member, then {len(t.shape) - 1} index(es))", e.line)
        elif e.group is not None:
            raise SpecError(f"{t.name} is not a family: write `{t.name}[i, j]`", e.line)
        if len(e.index) != len(t.shape):
            raise SpecError(f"{t.name} has {len(t.shape)} dimension(s), indexed with {len(e.index)}",
                            e.line)
        if e.initial and t.role == "in":
            raise SpecError(f"init(...) is for an output; {t.name} is an input (always its initial "
                            "value)", e.line)
        return t

    def bind(self, binders: list[Binder], sc: Scope) -> Scope:
        inner = Scope(dict(sc.vars), sc.tensors, sc.params_via)
        for b in binders:
            if b.var in self.params or b.var in self.tensors or b.var in self.defs:
                raise SpecError(f"bound variable {b.var!r} hides a parameter, tensor or def", b.line)
            inner.vars[b.var] = NAT if b.bound is not None else (
                REAL if b.dtype == "real" else INT if b.dtype == "int" else
                ("fn", fn_parts(b.dtype)[1], fn_parts(b.dtype)[0]) if b.dtype.startswith("fn") else
                ("val", b.dtype))
        return inner

    # ------------------------------------------------------------------ emission
    def val_fn(self, tensor: str, initial: bool) -> str:
        t = self.tensors[tensor]
        if t.role == "inout" and initial:
            return f"{tensor}_init"
        return tensor

    def coerce(self, s: str, frm, to, line: int) -> str:
        if frm == to:
            return s
        if to == PROP:
            raise SpecError("expected a proposition", line)
        if is_dyn(frm):
            kind = DYN[frm[1]]
            if kind == "int":
                base = f"{frm[1]}Int {paren(s)}"
                return base if to == INT else f"({base} : ℝ)"
            if to != REAL:
                raise SpecError("a float element is used where an integer is expected", line)
            if self.guards:
                self.guards[-1].append(f"{frm[1]}Fin {paren(s)} = true")
            return f"{frm[1]}Real {paren(s)}"
        if is_fval(frm):
            if to != REAL:
                raise SpecError("a float element is used where an integer is expected", line)
            if self.guards:
                self.guards[-1].append(f"{paren(s)}.isFinite = true")
            return f"{paren(s)}.toReal"
        if frm == ("val", "i1"):
            base = f"(if {s} then (1 : ℤ) else 0)"
            return base if to == INT else f"({base} : ℝ)"
        if is_val(frm):
            base = f"{paren(s)}.toInt"
            return base if to == INT else f"({base} : ℝ)"
        if frm == NAT and to in (INT, REAL):
            return cast(s, "ℕ", LEAN_TY[to])
        if frm == INT and to == REAL:
            return cast(s, "ℤ", "ℝ")
        if frm == INT and to == NAT:
            raise SpecError("an integer is used where a natural number is expected: write nat(...)",
                            line)
        if frm == REAL:
            raise SpecError(f"a real number is used where {to} is expected", line)
        raise SpecError(f"cannot use {frm} as {to}", line)

    def emit(self, e: Expr, want, sc: Scope) -> str:
        """`e` as a Lean term of type `want` (a type, or None for its own type)."""
        t = self.infer(e, sc)
        if want is None:
            want = t
        if want == PROP:
            return self.emit_prop(e, sc)
        if isinstance(e, Num):
            v = e.value
            if want in NUMERIC:
                if v.denominator != 1:
                    if want != REAL:
                        raise SpecError("a fraction where an integer is expected", e.line)
                    return f"(({v.numerator} : ℝ) / {v.denominator})"
                if v < 0 and want == NAT:
                    raise SpecError("a negative number where a natural number is expected", e.line)
                return str(int(v)) if want == NAT or v >= 0 and want == NAT else f"({int(v)} : {LEAN_TY[want]})"
            raise SpecError("a number where an element is expected", e.line)
        if isinstance(e, Name):
            if e.id in sc.vars:
                return self.coerce(e.id, t, want, e.line) if not (isinstance(t, tuple) and t[0] == "fn") else e.id
            if e.id.startswith("device."):
                return self.coerce(f"(({DEVICE_CONSTS[e.id[7:]]} : ℚ) : ℝ)", REAL, want, e.line)
            if e.id in self.params:
                if self.params[e.id].type == "double":
                    if self.guards:
                        self.guards[-1].append(f"{sc.params_via}.{e.id}.isFinite = true")
                    return self.coerce(f"{sc.params_via}.{e.id}.toReal", REAL, want, e.line)
                return self.coerce(f"{sc.params_via}.{e.id}", t, want, e.line)
            if e.id in DTYPES and e.id not in self.defs:
                return f"DType.{e.id}"
            info = self.defs[e.id]
            if info.has_ok and self.guards:
                self.guards[-1].append(f"{e.id}_ok {sc.params_via}")
            return self.coerce(f"{e.id} {sc.params_via}", t, want, e.line)
        if isinstance(e, Read):
            if not sc.tensors:
                raise SpecError("tensor elements cannot be read here (a `require` is about the "
                                "instance only; use `assume` for the initial values)", e.line)
            args = " ".join(paren(self.emit(i, NAT, sc)) for i in e.index)
            s = f"{self.val_fn(e.tensor, e.initial)} {args}".strip()
            return self.coerce(s, t, want, e.line)
        if isinstance(e, Un):
            if e.op == "-":
                inner = self.emit(e.a, want if want in NUMERIC else t, sc)
                return f"-{paren(inner)}"
            if e.op == "abs":
                n = want if want in NUMERIC else t
                if n == NAT:
                    n = INT
                return self.coerce(f"|{self.emit(e.a, n, sc)}|", n, want, e.line)
        if isinstance(e, Bin):
            if e.op == "^":
                k = self.const_int(e.b)
                if t == REAL and k is not None:
                    base = self.emit(e.a, REAL, sc)
                    return self.coerce(f"{paren(base)} ^ ({k} : ℤ)", REAL, want, e.line)
                if t == REAL and numeric(self.infer(e.b, sc)) == INT:
                    base = self.emit(e.a, REAL, sc)
                    return self.coerce(f"{paren(base)} ^ {paren(self.emit(e.b, INT, sc))}", REAL, want, e.line)
                base = self.emit(e.a, t, sc)
                ex = self.emit(e.b, NAT, sc)
                return self.coerce(f"{paren(base)} ^ {paren(ex)}", t, want, e.line)
            at = t if t in NUMERIC else want
            if e.op == "/":
                s = f"{paren(self.emit(e.a, REAL, sc))} / {paren(self.emit(e.b, REAL, sc))}"
                return self.coerce(s, REAL, want, e.line)
            op = {"//": "/", "%": "%", "+": "+", "-": "-", "*": "*"}[e.op]
            s = f"{paren(self.emit(e.a, at, sc))} {op} {paren(self.emit(e.b, at, sc))}"
            return self.coerce(s, at, want, e.line)
        if isinstance(e, If):
            c = self.emit_prop(e.cond, sc)
            g = self.guards[-1] if self.guards else None
            if g is not None:
                self.guards.append([])
            a = self.emit(e.then, want, sc)
            if g is not None:
                ga = self.guards.pop()
                self.guards.append([])
            b = self.emit(e.other, want, sc)
            if g is not None:
                gb = self.guards.pop()
                if ga:
                    g.append(f"{paren(c)} → {paren(conj(ga))}")
                if gb:
                    g.append(f"¬{paren(c)} → {paren(conj(gb))}")
            return f"if {c} then {a} else {b}"
        if isinstance(e, Quant):
            return self.emit_reduce(e, want, sc)
        if isinstance(e, Call):
            return self.emit_call(e, t, want, sc)
        raise SpecError(f"cannot emit {e}", getattr(e, "line", None))

    def emit_reduce(self, e: Quant, want, sc: Scope) -> str:
        inner = self.bind(e.binders, sc)
        t = numeric(self.infer(e.body, inner))
        n = want if want in NUMERIC else t
        if e.kind in ("max", "min") and n != REAL:
            n = REAL
        g = self.guards[-1] if self.guards else None
        if g is not None:
            self.guards.append([])
        body = self.emit(e.body, n, inner)
        bound_g = self.guards.pop() if g is not None else []
        s = body
        conds = {}
        for b in e.binders:
            if b.cond is not None:
                conds[b.var] = self.emit_prop(b.cond, inner)
        for k, b in reversed(list(enumerate(e.binders))):
            sck = self.bind(e.binders[:k], sc) if k else sc      # a bound may use the binders before it
            hi = self.emit(b.bound, NAT, sck)
            lo = self.emit(b.lo, NAT, sck) if b.lo is not None else None
            if e.kind in ("sum", "prod"):
                op = "∑" if e.kind == "sum" else "∏"
                rng = f"Finset.range {paren(hi)}" if lo is None else f"Finset.Ico {paren(lo)} {paren(hi)}"
                if b.var in conds:
                    rng = f"({rng}).filter (fun {b.var} => {conds[b.var]})"
                s = f"{op} {b.var} ∈ {rng}, {paren(s)}"
            else:
                op = "⨆" if e.kind == "max" else "⨅"
                if b.var in conds:
                    inrange = f"{b.var} < {paren(hi)}" if lo is None else f"{paren(lo)} ≤ {b.var} ∧ {b.var} < {paren(hi)}"
                    s = (f"{op} {b.var}_ : {{{b.var} : Nat // {inrange} ∧ {paren(conds[b.var])}}}, "
                         f"(fun {b.var} : Nat => {paren(s)}) {b.var}_.val")
                elif lo is None:
                    s = f"{op} {b.var}_ : Fin {paren(hi)}, (fun {b.var} : Nat => {paren(s)}) {b.var}_.val"
                else:
                    s = (f"{op} {b.var}_ : Fin ({paren(hi)} - {paren(lo)}), "
                         f"(fun {b.var} : Nat => {paren(s)}) ({paren(lo)} + {b.var}_.val)")
        if bound_g:
            gs = conj(bound_g)
            for k, b in reversed(list(enumerate(e.binders))):
                if b.var in conds:
                    gs = f"{paren(conds[b.var])} → {paren(gs)}"
                gs = f"∀ {b.var}, {self.range_of(b, self.bind(e.binders[:k], sc) if k else sc)} → {paren(gs)}"
            g.append(gs)
        return self.coerce(s, n, want, e.line)

    def range_of(self, b: Binder, sc: Scope, arrow: str = "→") -> str:
        """`k < hi`, or `lo ≤ k → k < hi` (`lo ≤ k ∧ k < hi`) for a range binder."""
        hi = paren(self.emit(b.bound, NAT, sc))
        if b.lo is None:
            return f"{b.var} < {hi}"
        return f"{paren(self.emit(b.lo, NAT, sc))} ≤ {b.var} {arrow} {b.var} < {hi}"

    def dyn_of(self, t):
        return t[1] if is_dyn(t) else None

    def emit_call(self, e: Call, t, want, sc: Scope) -> str:
        f = e.fn
        if f in sc.vars and isinstance(sc.vars[f], tuple) and sc.vars[f][0] == "fn":
            return self.coerce(f"{f} " + " ".join(paren(self.emit(x, NAT, sc)) for x in e.args), sc.vars[f][1], want, e.line)
        if f in self.hosts:
            return self.coerce(f"{sc.params_via}.{f} {paren(self.emit(e.args[0], NAT, sc))}", t, want, e.line)
        if f == "specnorm":
            info, lead = self.spec_matrix(e, sc)
            m, n = (paren(self.emit(x, NAT, sc)) for x in e.args[1:])
            largs = [paren(self.emit(x, NAT, sc)) for x in lead]
            term = " ".join([info.name, sc.params_via] + info.tensors + largs)
            if info.has_ok and self.guards:
                self.guards[-1].append(f"∀ a_, a_ < {m} → ∀ b_, b_ < {n} → " + " ".join(
                    [info.name + "_ok", sc.params_via] + info.tensors + largs + ["a_", "b_"]))
            return self.coerce(f"specNorm {m} {n} ({term})", REAL, want, e.line)
        if f.startswith("device."):
            tmpl, n, ak, res = DEVICE_FUNS[f[7:]]
            a = e.args[0]
            if ak == "fmt":
                if not isinstance(a, Name) or a.id not in FORMAT_NAME:
                    raise SpecError(f"`{f}(fmt)`: a float dtype", e.line)
                term = tmpl.format(fmt=FORMAT_NAME[a.id])
            elif ak == "nat":
                term = f"{tmpl} {paren(self.emit(a, NAT, sc))}"
            else:
                term = f"∃ q_dev : ℚ, (q_dev : ℝ) = {self.emit(a, REAL, sc)} ∧ {tmpl} q_dev"
            if res == "prop":
                return term
            return self.coerce(f"(({term} : ℚ) : ℝ)", REAL, want, e.line)
        if f == "bits":
            ta = self.infer(e.args[0], sc)
            x = paren(self.emit(e.args[0], ta, sc))
            if is_dyn(ta):
                return self.coerce(f"{ta[1]}Bits {x}", NAT, want, e.line)
            return self.coerce(f"{x}.bits.toNat" if ta != ("val", "i1") else f"(if {x} then 1 else 0)", NAT, want, e.line)
        if f == "fval":
            n = paren(self.emit(e.args[1], NAT, sc))
            return self.coerce(f"((Format.{FMT_ELEMS[e.args[0].id]}.toRat {n} : ℚ) : ℝ)", REAL, want, e.line)
        if f == "rand":
            return self.coerce(f"(randF32 {paren(self.emit(e.args[0], INT, sc))} {paren(self.emit(e.args[1], NAT, sc))})",
                               t, want, e.line)
        if f in ARITH_FUNS:
            return self.coerce(f"{ARITH_FUNS[f]} {paren(self.emit(e.args[0], REAL, sc))}", REAL,
                               want, e.line)
        if f == "pow":
            x, y = (paren(self.emit(a, REAL, sc)) for a in e.args)
            return self.coerce(f"Real.rpow {x} {y}", REAL, want, e.line)
        if f in NAT_FUNS:
            return self.coerce(f"{NAT_FUNS[f]} {paren(self.emit(e.args[0], NAT, sc))}", NAT, want, e.line)
        if f == "base":
            a = e.args[0]
            if isinstance(a, Read):
                return self.coerce(f"({sc.params_via}.{a.tensor} {paren(self.emit(a.index[0], NAT, sc))}).base", INT, want, e.line)
            return self.coerce(f"{sc.params_via}.{a.id}.base", INT, want, e.line)
        if f == "f32" and f not in self.defs:
            p = self.host_double(e)
            h = f"(FloatV.hostF32 {sc.params_via}.{p.name})"
            if self.guards:
                self.guards[-1].append(f"{h}.isFinite = true")
            return self.coerce(f"{h}.toReal", REAL, want, e.line)
        if f in ("min", "max"):
            n = want if want in NUMERIC else t
            a, b = (paren(self.emit(x, n, sc)) for x in e.args)
            return self.coerce(f"{f} {a} {b}", n, want, e.line)
        if f == "cdiv":
            n = want if want in (NAT, INT) else t
            a, b = (paren(self.emit(x, n, sc)) for x in e.args)
            return self.coerce(f"({a} + {b} - 1) / {b}", n, want, e.line)
        if f in ("real", "int"):
            return self.emit(e.args[0], want, sc) if want == t else self.coerce(
                self.emit(e.args[0], t, sc), t, want, e.line)
        if f == "nat":
            s = f"Int.toNat {paren(self.emit(e.args[0], INT, sc))}"
            return self.coerce(s, NAT, want, e.line)
        if f in ("int32", "int64"):
            return self.coerce(self.emit(e.args[0], NAT, sc), NAT, want, e.line)
        if f in FLOAT_OPS:
            fn, _ = FLOAT_OPS[f]
            args = " ".join(paren(self.emit(a, t, sc)) for a in e.args)
            if is_dyn(t):
                fn = f"{t[1]}{DYN_OPS[f][0]}"
            return self.coerce(f"{fn} {args}", t, want, e.line)
        if f == "lit" and isinstance(e.args[1], Inf):
            return self.coerce(f"(FloatV.{'negInf' if e.args[1].neg else 'posInf'} : {VAL_TY[t[1]]})", t, want, e.line)
        if f == "lit":
            q = self.emit(e.args[1], REAL, Scope())
            if not isinstance(e.args[1], (Num, Un)):
                raise SpecError("`lit(dtype, number)` takes a number literal", e.line)
            v = e.args[1].value if isinstance(e.args[1], Num) else -e.args[1].a.value
            return self.coerce(f"(FloatV.ofRat ({v.numerator} / {v.denominator} : ℚ) : {VAL_TY[t[1]]})"
                               if v.denominator != 1 else f"(FloatV.ofRat ({int(v)} : ℚ) : {VAL_TY[t[1]]})",
                               t, want, e.line)
        if f == "wrap":
            bits, signed = WRAP_BITS[e.args[0].id]
            x = paren(self.emit(e.args[1], INT, sc))
            r = f"Int.bmod {x} (2 ^ {bits})" if signed else f"{x} % (2 ^ {bits})"
            return self.coerce(r, INT, want, e.line)
        if f == "liftmag":
            x = e.args[1]
            tx = self.infer(x, sc)
            if not is_fval(tx):
                raise SpecError("`liftmag(dtype, x)` takes a float element", e.line)
            xs = self.emit(x, tx, sc)
            if self.guards:
                self.guards[-1].append(f"{paren(xs)}.isFinite = true")
            return self.coerce(f"((Device.liftMag .{e.args[0].id} {paren(xs)}.toRat : ℚ) : ℝ)", REAL,
                               want, e.line)
        if f == "maxval":
            return self.coerce(f"((Format.{FORMAT_NAME[e.args[0].id]}.maxVal : ℚ) : ℝ)", REAL, want,
                               e.line)
        if f == "cvt" and self.infer(e.args[1], sc) in (NAT, INT) and isinstance(e.args[0], Name) and e.args[0].id in FLOAT_DTYPES:
            # an integer to a float: the nearest value of the format (round to nearest even), as `.to(tl.float32)` of an integer
            x = self.emit(e.args[1], INT, sc)
            return self.coerce(f"(FloatV.ofRat (({paren(x)} : ℤ) : ℚ) : {VAL_TY[t[1]]})", t, want, e.line)
        if f in ("cvt", "cvtsat"):
            x = self.emit(e.args[1], None, sc)
            tx = self.infer(e.args[1], sc)
            if is_dyn(tx) and DYN[tx[1]] == "float" and not is_dyn(t):
                return self.coerce(f"({tx[1]}To{'Sat' if f == 'cvtsat' else ''}{VAL_TY[t[1]]} {paren(x)})", t, want, e.line)
            if not is_fval(tx):
                raise SpecError(f"`{f}` converts a float element", e.line)
            if is_dyn(t):
                return self.coerce(f"({t[1]}{'Cvt' if f == 'cvt' else 'CvtSat'} {sc.params_via}.{t[1]} {paren(x)})", t, want, e.line)
            if f == "cvtsat":
                return self.coerce(f"(FloatV.cvtSat .rn {paren(x)} : {VAL_TY[t[1]]})", t, want, e.line)
            return self.coerce(f"({paren(x)}.cvt : {VAL_TY[t[1]]})", t, want, e.line)
        info = self.defs[f]
        args = []
        for a, (_, aty) in zip(e.args, info.args):
            if aty.startswith("nat->"):
                if not isinstance(a, Name) or not (isinstance(sc.vars.get(a.id), tuple) and sc.vars[a.id][0] == "fn"):
                    raise SpecError("a function argument is a bound function variable (`exists C : nat -> real`)", e.line)
                args.append(a.id)
                continue
            args.append(paren(self.emit(a, aty if aty in NUMERIC else None, sc)))
        call = " ".join([f, sc.params_via] + info.tensors + args)
        if info.has_ok and self.guards:
            self.guards[-1].append(" ".join([f + "_ok", sc.params_via] + info.tensors + args))
        return self.coerce(call, info.type, want, e.line)

    # ------------------------------------------------------------------ propositions
    def emit_prop(self, e: Expr, sc: Scope) -> str:
        if isinstance(e, Bin) and e.op in ("and", "or", "->", "<->"):
            a, b = self.emit_prop(e.a, sc), self.emit_prop(e.b, sc)
            op = {"and": "∧", "or": "∨", "->": "→", "<->": "↔"}[e.op]
            return f"{paren(a)} {op} {paren(b)}"
        if isinstance(e, Un) and e.op == "not":
            return f"¬{paren(self.emit_prop(e.a, sc))}"
        if isinstance(e, Quant) and e.kind in ("forall", "exists"):
            inner = self.bind(e.binders, sc)
            body = self.emit_prop(e.body, inner)
            for k, b in reversed(list(enumerate(e.binders))):
                sck = self.bind(e.binders[:k], sc) if k else sc      # a bound may use the binders before it
                if b.bound is None:
                    ty = ("ℝ" if b.dtype == "real" else "ℤ" if b.dtype == "int" else
                          fn_lean(*fn_parts(b.dtype)) if b.dtype.startswith("fn")
                          else VAL_TY[b.dtype])
                    body = f"{'∀' if e.kind == 'forall' else '∃'} {b.var} : {ty}, {body}"
                    continue
                if e.kind == "forall":
                    body = f"∀ {b.var}, {self.range_of(b, sck)} → {body}"
                else:
                    body = f"∃ {b.var}, {self.range_of(b, sck, '∧')} ∧ {paren(body)}"
            return body
        if isinstance(e, If):
            c = self.emit_prop(e.cond, sc)
            return f"if {c} then {self.emit_prop(e.then, sc)} else {self.emit_prop(e.other, sc)}"
        # an atom: its float elements used as numbers must be finite
        self.guards.append([])
        s = self.emit_atom(e, sc)
        g = self.guards.pop()
        # keep each guard once, in order
        seen, gs = set(), []
        for x in g:
            if x not in seen:
                seen.add(x)
                gs.append(x)
        return conj(gs + [s]) if gs else s

    def emit_atom(self, e: Expr, sc: Scope) -> str:
        if isinstance(e, Bin) and e.op in ("==", "!=", "<", "<=", ">", ">="):
            ta, tb = self.infer(e.a, sc), self.infer(e.b, sc)
            if ta == DT and tb == DT and e.op in ("==", "!="):
                op = "=" if e.op == "==" else "≠"
                return f"{self.emit(e.a, DT, sc)} {op} {self.emit(e.b, DT, sc)}"
            if e.op in ("==", "!=") and (isinstance(e.a, Inf) or isinstance(e.b, Inf)):
                x, inf = (e.a, e.b) if isinstance(e.b, Inf) else (e.b, e.a)
                tx = self.infer(x, sc)
                if not is_fval(tx):
                    raise SpecError("`inf` is compared with a float element", e.line)
                s = f"{cmp_side(self.emit(x, tx, sc))} = FloatV.{'negInf' if inf.neg else 'posInf'}"
                return s if e.op == "==" else f"¬({s})"
            if e.op in ("==", "!=") and is_fval(ta) and is_fval(tb):
                if ta != tb:
                    raise SpecError("comparing float elements of different dtypes", e.line)
                s = f"FloatV.NaNEq {paren(self.emit(e.a, ta, sc))} {paren(self.emit(e.b, tb, sc))}"
                return s if e.op == "==" else f"¬({s})"
            if e.op in ("==", "!=") and is_dyn(ta) and ta == tb and DYN[ta[1]] in ("float", "mixed"):
                raise SpecError(f"`{e.op}` of two elements of the float dtype parameter {ta[1]!r}: write "
                                "`identical(x, y)` (bit for bit) or compare their values", e.line)
            if e.op in ("==", "!=") and is_val(ta) and ta == tb:
                op = "=" if e.op == "==" else "≠"
                return f"{cmp_side(self.emit(e.a, ta, sc))} {op} {cmp_side(self.emit(e.b, tb, sc))}"
            na, nb = numeric(ta), numeric(tb)
            if na is None or nb is None:
                raise SpecError(f"`{e.op}` compares numbers", e.line)
            j = join(na, nb)
            op = {"==": "=", "!=": "≠", "<": "<", "<=": "≤", ">": ">", ">=": "≥"}[e.op]
            return f"{cmp_side(self.emit(e.a, j, sc))} {op} {cmp_side(self.emit(e.b, j, sc))}"
        if isinstance(e, Call) and (e.fn in CMP_OPS or e.fn == "ffin" or
                                    e.fn.startswith("device.") and DEVICE_FUNS.get(e.fn[7:], (0, 0, 0, ""))[3] == "prop"):
            f = e.fn
            if f == "ffin":
                return f"Format.{FMT_ELEMS[e.args[0].id]}.isFinite {paren(self.emit(e.args[1], NAT, sc))} = true"
            if f.startswith("device."):
                return self.emit_call(e, PROP, PROP, sc)
            a, b = e.args
            if f in ("fgt", "fge"):
                a, b = b, a
            ta, tb = self.infer(a, sc), self.infer(b, sc)
            ref = tb if ta == ("inf", None) else ta
            if not (is_val(ref) and (ref[1] in FLOAT_DTYPES or DYN.get(ref[1]) == "float")):
                raise SpecError(f"`{f}` compares float elements of one dtype (or a float dtype parameter)", e.line)
            def operand(x, tx):
                if isinstance(x, Inf):
                    if is_dyn(ref):
                        return f"({ref[1]}Inf {sc.params_via}.{ref[1]} {'true' if x.neg else 'false'})"
                    return f"FloatV.{'negInf' if x.neg else 'posInf'}"
                if tx != ref:
                    raise SpecError(f"`{f}` compares float elements of one dtype", e.line)
                return paren(self.emit(x, tx, sc))
            xs, ys = operand(a, ta), operand(b, tb)
            op = CMP_OPS[f] if not is_dyn(ref) else f"{ref[1]}{DYN_OPS['flt' if f in ('fgt',) else 'fle' if f == 'fge' else f][0]}"
            return f"{op} {xs} {ys} = true"
        if isinstance(e, Call):
            f = e.fn
            if f in ("finite", "isnan", "isinf") and isinstance(e.args[0], Name) and e.args[0].id in self.params \
                    and self.params[e.args[0].id].type == "double":
                s = f"{sc.params_via}.{e.args[0].id}"
                return {"finite": f"{s}.isFinite = true", "isnan": f"{s}.isNaN = true",
                        "isinf": f"({s} = FloatV.posInf ∨ {s} = FloatV.negInf)"}[f]
            if f in ("finite", "isnan", "isinf"):
                x = e.args[0]
                tx = self.infer(x, sc)
                if f == "finite" and is_dyn(tx) and DYN[tx[1]] in ("float", "mixed"):
                    return f"{tx[1]}Fin {paren(self.emit(x, tx, sc))} = true"
                if not is_fval(tx):
                    raise SpecError(f"`{f}` takes a float element", e.line)
                s = paren(self.emit(x, tx, sc))
                return {"finite": f"{s}.isFinite = true", "isnan": f"{s}.isNaN = true",
                        "isinf": f"({s} = FloatV.posInf ∨ {s} = FloatV.negInf)"}[f]
            if f == "pow2":
                return f"∃ e, {self.emit(e.args[0], NAT, sc)} = 2 ^ e"
            if f == "identical":
                ta, tb = (self.infer(x, sc) for x in e.args)
                if not (is_val(ta) and ta == tb):
                    raise SpecError("`identical` compares two elements of one dtype, bit for bit", e.line)
                return f"{cmp_side(self.emit(e.args[0], ta, sc))} = {cmp_side(self.emit(e.args[1], tb, sc))}"
            if f in self.defs and self.defs[f].type == PROP:
                return self.emit_call(e, PROP, PROP, sc)
        if isinstance(e, Name) and e.id in self.defs and self.defs[e.id].type == PROP:
            return f"{e.id} {sc.params_via}"
        if self.infer(e, sc) == ("val", "i1"):        # a `bool` element as a condition
            return f"{paren(self.emit(e, ('val', 'i1'), sc))} = true"
        raise SpecError("expected a proposition", getattr(e, "line", None))


# ---------------------------------------------------------------------------------------------
# The whole claim

def tensors_used(e, el: Elab, acc: list[str]):
    """The value functions an expression reads (`t`, or `t_init` for an output's initial value),
    through the defs it calls."""
    def walk(x):
        if isinstance(x, Read):
            n = el.val_fn(x.tensor, x.initial)
            if n not in acc:
                acc.append(n)
            for i in x.index:
                walk(i)
        elif isinstance(x, Call):
            if x.fn in el.defs:
                for n in el.defs[x.fn].tensors:
                    if n not in acc:
                        acc.append(n)
            for a in x.args:
                walk(a)
        elif isinstance(x, Name):
            if x.id in el.defs:
                for n in el.defs[x.id].tensors:
                    if n not in acc:
                        acc.append(n)
        elif isinstance(x, (Bin,)):
            walk(x.a)
            walk(x.b)
        elif isinstance(x, Un):
            walk(x.a)
        elif isinstance(x, If):
            walk(x.cond)
            walk(x.then)
            walk(x.other)
        elif isinstance(x, Quant):
            for b in x.binders:
                if b.bound is not None:
                    walk(b.bound)
                if b.lo is not None:
                    walk(b.lo)
                if b.cond is not None:
                    walk(b.cond)
            walk(x.body)
    walk(e)
    return acc


def decl_order(names: list[str], el: "Elab") -> list[str]:
    """Value functions in the order their tensors are declared (an output's initial values just
    after its final ones)."""
    order = {t: k for k, t in enumerate(el.tensors)}
    def key(n):
        base = n[:-5] if n.endswith("_init") and n[:-5] in order else n
        return (order[base], n != base)
    return sorted(names, key=key)


def doc(s: str, indent: str = "") -> str:
    s = s.strip()
    if not s:
        return ""
    return f"{indent}/-- {s} -/"


def default_strides(t: Tensor) -> list[Expr]:
    """Row-major strides: the product of the later dimensions."""
    out: list[Expr] = []
    for k in range(len(t.shape)):
        later = t.shape[k + 1:]
        if not later:
            out.append(Num(Fraction(1)))
        else:
            s = later[0]
            for x in later[1:]:
                s = Bin("*", s, x)
            out.append(s)
    return out


class Emitter:
    def __init__(self, spec: Spec, model_text: str, spec_file: str = "spec.tvs", translated=None):
        self.spec = spec
        self.model_text = model_text
        self.translated = translated    # a `translated.Translated`: the model is the kernel's translation
        self.spec_file = spec_file
        self.el = Elab(spec)
        self.out: list[str] = []
        self.auto: list[tuple[str, str, str]] = []     # (name, statement, doc) of Inst.ok
        self.f32_ok: dict = {}
        # lets used in a tensor's shape or strides, and the lists of `host` functions and families: the index proofs unfold them
        self.shape_lets = [x.name for x in spec.lets if isinstance(x, Let) and any(
            isinstance(y, Name) and y.id == x.name for t in spec.tensors for y in nodes([t.shape, t.strides or []]))]
        self.has_lists = bool(spec.hosts) or any(isinstance(t, Family) for t in spec.tensors)
        # `nat(sx)` of a signed param in a shape or stride: the instance leaves `Int.toNat <literal>` for `omega`
        # an `if` on an ordering in a shape or stride (`if sw > 0 then NW else 0`; not a flag param): the condition on a literal is decided before `omega`
        self.ite_shape = any(isinstance(y, If) and isinstance(y.cond, Bin) and y.cond.op in ("<", "<=", ">", ">=") for t in spec.tensors for y in nodes([t.shape, t.strides or []]))
        self.red_tonat = any(isinstance(x, Call) and x.fn == "nat" for t in spec.tensors
                             for x in nodes(t.strides or []))

    ITE_SIMPS = ", Nat.reduceGT, Nat.reduceLT, Int.reduceGT, Int.reduceLT, Nat.reduceEqDiff, Nat.reduceBEq, Nat.reduceBNe"

    def w(self, s: str = ""):
        self.out.append(s)

    # -- tensors passed only `when` a condition holds
    def when_prop(self, t: Tensor) -> str:
        c = self.el.emit_prop(t.when, Scope())
        return f"({c})" if any(x in c for x in (" ∨ ", " → ", " ↔ ", "∀", "∃", "if ")) else c

    def guard_when(self, t: Tensor, stmt: str) -> str:
        """A statement about a tensor passed only `when` a condition holds: it holds when the condition does."""
        return f"{self.when_prop(t)} → {stmt}" if t.when else stmt

    def when_set(self, t: Tensor, st: str) -> str:
        """The bytes `st` of a tensor passed only `when` a condition holds: none otherwise."""
        return f"(if {self.when_prop(t)} then {st} else ∅)" if t.when else st

    def dt_ref(self, t: Tensor) -> str:
        """The tensor's dtype as a Lean term: `.f32`, or `d.<p>` for a dtype parameter."""
        return f".{t.dtype}" if t.dtype in DTYPES else f"d.{t.dtype}"

    # -- sections
    def run(self) -> str:
        s, el = self.spec, self.el
        if s.launch is None:
            raise SpecError("a spec needs a `launch` statement")
        written = self.written_tensors()
        self.header()
        if self.translated:
            self.w(self.translated.section())
        self.w(f"namespace {s.namespace}\n\nopen TVA Classical\n")
        if not self.translated:
            self.w("/-! ## The model -/\n")
            self.w(self.model_text.strip() + "\n")
        self.w("/-! ## The instance -/\n")
        self.inst()
        self.lets()
        self.layouts()
        self.w("/-! ## The conditions -/\n")
        self.ok(written)
        self.model_launch()
        self.pre()
        self.w("/-! ## The specification -/\n")
        self.post(written)
        self.w("/-! ## The claim -/\n")
        self.w(doc(f"**The claim**: every covered launch of `{s.launch.kernel}` ends normally with "
                   "`Post`."))
        self.w("def claim : TVA.Claim where\n  Inst := Inst\n  ok := Inst.ok\n  kernel := model\n"
               "  launch := launch\n  Pre := Pre\n  Post := Post\n")
        self.instances()
        self.w(f"end {s.namespace}")
        return "\n".join(self.out) + "\n"

    def header(self):
        s = self.spec
        self.w("import TVA\n")
        self.w("set_option linter.unusedVariables false\nset_option linter.unusedSimpArgs false\n")
        body = [f"# `{s.name}`: {s.title}" if s.title else f"# `{s.name}`", ""]
        if s.doc:
            body += [s.doc, ""]
        src = f"`{s.source}`" + (f" (lines {s.source_lines})" if s.source_lines else "")
        if s.source:
            body += [f"The kernel is `{s.launch.kernel}` of {src}."]
        # an `omit` is not mentioned: a claim of claims-false/ must read like any other claim (its answer key is
        # oracle/MUTATION.md, which no prover sees)
        body += ["", f"This file is generated by `tva-spec lean` from `{self.spec_file}`; the spec is "
                 "the source, and this file is its meaning (`spec/README.md`)."]
        self.w("/-!\n" + "\n".join(body) + "\n-/\n")

    def inst(self):
        s = self.spec
        self.dyn_helpers()
        self.w(doc(f"What the host chooses: one launch of `{s.launch.kernel}`."))
        self.w("structure Inst where")
        for p in s.params:
            ty = ("Nat" if p.type in ("int32", "int64", "nat", "const") else
                  "ℤ" if p.type in INT_PARAMS else "Bool" if p.type == "bool" else
                  "F64" if p.type == "double" else "DType" if p.type == "dtype" else VAL_TY[p.type])
            what = {"int32": "an `int32` argument", "int64": "an `int64` argument",
                    "const": "a `tl.constexpr`", "nat": "a natural number",
                    "int": "an integer (a `tl.constexpr` that may be negative)",
                    "pyint": "a Python `int` argument (Triton passes an `int32` below `2^31`, else an `int64`)",
                    "upyint": "a Python `int` argument (Triton passes an `int32` below `2^31`, an `int64` below `2^63`, else a `uint64`)",
                    "sint32": "a signed `int32` argument", "sint64": "a signed `int64` argument",
                    "double": "a Python `float` (a double; the kernel gets `FloatV.hostF32` of it)",
                    "dtype": "a dtype (" + ", ".join(p.choices) + ")",
                    "bool": "a flag (a `tl.constexpr` or the host's choice of an optional argument)"}.get(p.type, f"a `{p.type}` scalar")
            self.w(doc(f"`{p.name}`, {what}" + (f": {p.doc}" if p.doc else "."), "  ").rstrip("\n"))
            self.w(f"  {p.name} : {ty}")
        for h in s.hosts:
            self.w(doc(f"`{h.name}`, a function the host holds ({'a natural number' if h.type == 'nat' else 'an integer'} "
                       f"for each natural number; not a kernel argument)" + (f": {h.doc}" if h.doc else "."), "  ").rstrip("\n"))
            self.w(f"  {h.name} : Nat → {'Nat' if h.type == 'nat' else 'ℤ'}")
        for t in s.tensors:
            if isinstance(t, Family):
                self.w(doc(f"The storage of member `{t.var}` of the family `{t.name}` (`{t.dtype}`, input; `{t.via}[{t.var}]` "
                           f"holds its base address)" + (f": {t.doc}" if t.doc else "."), "  ").rstrip("\n"))
                self.w(f"  {t.name} : Nat → Buf .{t.dtype}")
                continue
            role = {"in": "input", "out": "output", "inout": "input and output"}[t.role]
            what = f"`{t.dtype}`" if t.dtype in DTYPES else f"dtype `{t.dtype}`"
            self.w(doc(f"The storage of `{t.name}` ({what}, {role})" +
                       (f": {t.doc}" if t.doc else "."), "  ").rstrip("\n"))
            self.w(f"  {t.name} : Buf {'.' + t.dtype if t.dtype in DTYPES else t.dtype}")
        self.w("")

    def dyn_helpers(self):
        """For a dtype parameter that tensors use: the number an element of any of its dtypes reads as."""
        used = used_calls(self.spec)
        if "rand" in used:
            self.w(doc("`tl.rand(seed, j)` (`TVA.Triton.Random`): the first word of Philox 4x32-10 on the counter `(j, 0, 0, 0)` "
                       "and the key `(seed mod 2^32, (seed mod 2^64) / 2^32)`, made non-negative (`uint_to_uniform_float`), rounded "
                       "to `float32` and multiplied by `Philox.scale32` (one IEEE product): in `[0, 1)`."))
            self.w("def randF32 (seed : ℤ) (j : ℕ) : F32 :=\n"
                   "  let r := (Philox.impl 10 (BitVec.ofNat 32 j) 0 0 0 (BitVec.ofInt 32 seed)\n"
                   "    (BitVec.ofNat 32 ((seed % 2 ^ 64).toNat / 2 ^ 32))).1.toNat\n"
                   "  FloatV.mul (FloatV.ofRat ((if r < 2 ^ 31 then r else 2 ^ 32 - 1 - r : ℕ) : ℚ)) Philox.scale32\n")
        if "specnorm" in used:
            self.w(doc("The Euclidean norm of the first `n` entries of `x`."))
            self.w("noncomputable def colNorm (n : Nat) (x : Nat → ℝ) : ℝ := Real.sqrt (∑ i ∈ Finset.range n, x i ^ 2)\n")
            self.w(doc("The spectral norm of the `m × n` matrix `A` (the largest singular value): the least `c ≥ 0` with "
                       "`colNorm m (A x) ≤ c · colNorm n x` for every `x`."))
            self.w("noncomputable def specNorm (m n : Nat) (A : Nat → Nat → ℝ) : ℝ :=\n"
                   "  sInf {c : ℝ | 0 ≤ c ∧ ∀ x : Nat → ℝ,\n"
                   "    colNorm m (fun a => ∑ b ∈ Finset.range n, A a b * x b) ≤ c * colNorm n x}\n")
        for name, kind in DYN.items():
            p = self.el.params[name]
            if kind == "mixed":
                rows = "".join(f"\n  | .{c}, y => " + ("y.toReal" if c in FLOAT_DTYPES else "((y.toInt : ℤ) : ℝ)") for c in p.choices)
                self.w(doc(f"The number an element of dtype `{name}` ({', '.join(p.choices)}) reads as: the exact value of a float "
                           "(meaningful for a finite element), the value of an integer."))
                self.w(f"noncomputable def {name}Real {{dt : DType}} (x : dt.Val) : ℝ :=\n  match dt, x with{rows}\n  | _, _ => 0\n")
                rows = "".join(f"\n  | .{c}, y => " + ("y.isFinite" if c in FLOAT_DTYPES else "true") for c in p.choices)
                self.w(doc(f"Whether an element of dtype `{name}` is finite (an integer is)."))
                self.w(f"def {name}Fin {{dt : DType}} (x : dt.Val) : Bool :=\n  match dt, x with{rows}\n  | _, _ => false\n")
            if "bits" in used:
                rows = "".join(f"\n  | .{c}, y => " + ("y.bits.toNat" if c != "i1" else "0") for c in p.choices)
                self.w(doc(f"The bit pattern of an element of dtype `{name}`, as a natural number."))
                self.w(f"def {name}Bits {{dt : DType}} (x : dt.Val) : ℕ :=\n  match dt, x with{rows}\n  | _, _ => 0\n")
            if kind != "float":
                continue
            for fn, (suf, op, ar, res) in DYN_OPS.items():
                if fn not in used and not (fn in ("flt", "fle") and ("fgt" in used or "fge" in used)):
                    continue
                vs = " ".join(["x", "y", "z"][:ar])
                rows = "".join(f"\n  | .{c}, {', '.join(['x', 'y', 'z'][:ar])} => {op} {vs}" for c in p.choices)
                dflt = "false" if res == "bool" else "x"
                ty = "Bool" if res == "bool" else "dt.Val"
                self.w(doc(f"`{fn}` on two elements of dtype `{name}` ({', '.join(p.choices)}): the operation of the dtype it is."
                           .replace("two elements", "elements")))
                self.w(f"def {name}{suf} {{dt : DType}} ({vs} : dt.Val) : {ty} :=\n  match dt, {', '.join(['x', 'y', 'z'][:ar])} with{rows}\n"
                       f"  | _, {', '.join(['x', 'y', 'z'][:ar])} => {dflt}\n")
            for fn in ("cvt", "cvtsat"):
                if fn not in used:
                    continue
                for tgt in sorted({n.args[0].id for n in nodes(self.spec) if isinstance(n, Call) and n.fn == fn
                                   and isinstance(n.args[0], Name) and n.args[0].id in FLOAT_DTYPES}):
                    ex = "y.cvt" if fn == "cvt" or tgt not in ("f8e5", "f8e4nv") else "FloatV.cvtSat .rn y"
                    rows = "".join(f"\n  | .{c}, y => ({ex} : {VAL_TY[tgt]})" for c in p.choices)
                    self.w(doc(f"`{fn}` of an element of dtype `{name}` into `{tgt}`."))
                    self.w(f"def {name}To{'Sat' if fn == 'cvtsat' else ''}{VAL_TY[tgt]} {{dt : DType}} (x : dt.Val) : {VAL_TY[tgt]} :=\n"
                           f"  match dt, x with{rows}\n  | _, _ => FloatV.ofPat 0\n")
            for fn, suf, ex in (("cvt", "Cvt", "x.cvt"), ("cvtsat", "CvtSat", "FloatV.cvtSat .rn x")):
                if fn in used:
                    rows = "".join(f"\n  | .{c} => ({ex if (fn == 'cvt' or c in ('f8e5', 'f8e4nv')) else 'x.cvt'} : {VAL_TY[c]})" for c in p.choices)
                    self.w(doc(f"`{fn}(x)` into dtype `{name}`" + (" (saturating into an fp8 dtype, `cvt` otherwise)" if fn == "cvtsat" else "") + "."))
                    self.w(f"def {name}{suf} (dt : DType) {{f : Format}} (x : FloatV f) : dt.Val :=\n  match dt with{rows}\n"
                           f"  | dt' => DType.ofBits dt' 0\n")
            if "flt" in used or "fle" in used or "feq" in used or "fgt" in used or "fge" in used:
                rows = "".join(f"\n  | .{c} => (if neg then FloatV.negInf else FloatV.posInf : {VAL_TY[c]})" for c in p.choices)
                self.w(doc(f"The infinity of dtype `{name}`."))
                self.w(f"def {name}Inf (dt : DType) (neg : Bool) : dt.Val :=\n  match dt with{rows}\n  | dt' => DType.ofBits dt' 0\n")
        for name, kind in DYN.items():
            p = self.el.params[name]
            if kind == "mixed":
                continue
            if kind == "int":
                rows = "".join(f"\n  | .{c}, y => y.toInt" for c in p.choices)
                self.w(doc(f"The integer an element of dtype `{name}` ({', '.join(p.choices)}) reads as (`0` for "
                           "another dtype, which no covered launch has)."))
                self.w(f"def {name}Int {{dt : DType}} (x : dt.Val) : ℤ :=\n  match dt, x with{rows}\n  | _, _ => 0\n")
            else:
                rows = "".join(f"\n  | .{c}, y => y.toReal" for c in p.choices)
                self.w(doc(f"The exact value of an element of dtype `{name}` ({', '.join(p.choices)}): meaningful "
                           "for a finite element."))
                self.w(f"noncomputable def {name}Real {{dt : DType}} (x : dt.Val) : ℝ :=\n  match dt, x with{rows}\n"
                       "  | _, _ => 0\n")
                rows = "".join(f"\n  | .{c}, y => y.isFinite" for c in p.choices)
                self.w(doc(f"Whether an element of dtype `{name}` is finite."))
                self.w(f"def {name}Fin {{dt : DType}} (x : dt.Val) : Bool :=\n  match dt, x with{rows}\n"
                       "  | _, _ => false\n")

    def lets(self):
        el = self.el
        sc = Scope()
        for item in self.spec.lets:
            if isinstance(item, Let):
                t = el.infer(item.value, sc)
                if t not in NUMERIC and t != PROP:
                    raise SpecError("a `let` is a number or a proposition about the instance", item.line)
                if item.type and item.type != t:
                    t = item.type
                el.guards.append([])
                val = el.emit(item.value, t, sc)
                g = list(dict.fromkeys(el.guards.pop()))
                el.defs[item.name] = DefInfo(item.name, t, [], [], bool(g), True)
                nc = "noncomputable " if t == REAL else ""
                self.w(doc(item.doc or f"`{item.name}`."))
                self.w(f"{nc}def {item.name} (d : Inst) : {LEAN_TY[t]} := {val}\n")
                if g:
                    self.w(doc(f"The finiteness `{item.name}` needs: the floats it uses as numbers are finite."))
                    self.w(f"def {item.name}_ok (d : Inst) : Prop :=\n  {conj(g)}\n")
            else:
                self.emit_def(item)

    def emit_rec_def(self, item: Def):
        """`def f(n : nat, ...) : T := if n == 0 then A else B(f(n - 1))`: structural recursion on `n`,
        `match n with | 0 => A | n' + 1 => B` (`n` in `B` is `n' + 1`, `f(n - 1)` is `f n'`)."""
        el = self.el
        b = item.body
        if not (isinstance(b, If) and isinstance(b.cond, Bin) and b.cond.op == "==" and isinstance(b.cond.a, Name)
                and isinstance(b.cond.b, Num) and b.cond.b.value == 0
                and any(a == b.cond.a.id and t == NAT for a, t in item.args)):
            raise SpecError(f"recursive def {item.name}: the body is `if n == 0 then base else step`, `n` a `nat` argument",
                            item.line)
        n, pn = b.cond.a.id, b.cond.a.id + "'"
        def sub(x, to_zero):
            if isinstance(x, Name) and x.id == n:
                return Num(Fraction(0), line=x.line) if to_zero else Bin("+", Name(pn, line=x.line), Num(Fraction(1)), line=x.line)
            if isinstance(x, Call) and x.fn == item.name and not to_zero:
                args = []
                for a in x.args:
                    if isinstance(a, Bin) and a.op == "-" and isinstance(a.a, Name) and a.a.id == n and \
                            isinstance(a.b, Num) and a.b.value == 1:
                        args.append(Name(pn, line=a.line))
                    else:
                        args.append(sub(a, to_zero))
                return Call(x.fn, args, line=x.line)
            if dataclasses.is_dataclass(x) and isinstance(x, Expr):
                ch = {}
                for f in dataclasses.fields(x):
                    v = getattr(x, f.name)
                    if isinstance(v, Expr):
                        ch[f.name] = sub(v, to_zero)
                    elif isinstance(v, list):
                        ch[f.name] = [sub(i, to_zero) if isinstance(i, Expr) else (
                            dataclasses.replace(i, **{g.name: sub(getattr(i, g.name), to_zero)
                                                      for g in dataclasses.fields(i)
                                                      if isinstance(getattr(i, g.name), Expr)})
                            if dataclasses.is_dataclass(i) else i) for i in v]
                return dataclasses.replace(x, **ch)
            return x
        base, step = sub(b.other, True) if False else sub(b.then, True), sub(b.other, False)
        tens = decl_order(tensors_used(item.body, el, []), el)
        nc = "noncomputable " if item.type == REAL else ""
        binders = ["(d : Inst)"] + [f"({t} : {self.val_fn_type(t)})" for t in tens] + \
                  [f"({a} : {LEAN_TY[at]})" for a, at in item.args]
        def go(has_ok):
            el.defs[item.name] = DefInfo(item.name, item.type, item.args, tens, has_ok, False)
            sa = Scope({a: at for a, at in item.args if a != n}, tensors=True)
            sb = Scope({**{a: at for a, at in item.args if a != n}, pn: NAT}, tensors=True)
            el.guards.append([])
            ea = el.emit(base, item.type, sa)
            ga = el.guards.pop()
            el.guards.append([])
            eb = el.emit(step, item.type, sb)
            gb = el.guards.pop()
            return ea, eb, ga, gb
        ea, eb, ga, gb = go(False)
        has_ok = bool(ga or gb)
        if has_ok:
            ea, eb, ga, gb = go(True)
        self.w(doc(item.doc or f"`{item.name}`."))
        self.w(f"{nc}def {item.name} {' '.join(binders)} : {LEAN_TY[item.type]} :=\n  match {n} with\n"
               f"  | 0 => {ea}\n  | {pn} + 1 => {eb}\n")
        if has_ok:
            dedup = lambda g: conj(list(dict.fromkeys(g)))
            self.w(doc(f"The finiteness `{item.name}` needs: the float elements it uses as numbers are finite."))
            self.w(f"def {item.name}_ok {' '.join(binders)} : Prop :=\n  match {n} with\n"
                   f"  | 0 => {dedup(ga)}\n  | {pn} + 1 => {dedup(gb)}\n")

    def uses_sum(self, body) -> bool:
        """Whether an expression (through the lets and defs it names) has a big operator: its instance is decided by the kernel."""
        seen, todo = set(), [body]
        while todo:
            for y in nodes(todo.pop()):
                if isinstance(y, Quant) and y.kind in ("sum", "prod"):
                    return True
                n = y.fn if isinstance(y, Call) else y.id if isinstance(y, Name) else None
                if n in self.el.defs and n not in seen:
                    seen.add(n)
                    d = next((i for i in self.spec.lets if i.name == n), None)
                    if d is not None:
                        todo.append(d.value if isinstance(d, Let) else d.body)
        return False

    def classical_if(self, body) -> bool:
        """An `if` on a proposition that is a def, a quantifier or a float comparison needs `Classical.propDecidable`: the def is
        noncomputable."""
        for x in nodes(body):
            if isinstance(x, If):
                for y in nodes(x.cond):
                    if isinstance(y, Quant) or (isinstance(y, Call) and y.fn in self.el.defs and self.el.defs[y.fn].type == PROP) \
                            or (isinstance(y, Name) and y.id in self.el.defs and self.el.defs[y.id].type == PROP):
                        return True
        return False

    def emit_def(self, item: Def):
        el = self.el
        if item.type not in (NAT, INT, REAL, PROP):
            raise SpecError("a def returns nat, int, real or prop", item.line)
        for a, at in item.args:
            if at not in (NAT, INT, REAL) and not (at.startswith("nat->") and (
                    at.split("->")[-1] in ("real", "int", "nat") or at.split("->")[-1] in FLOAT_DTYPES)):
                raise SpecError("a def's arguments are nat, int, real or a function `nat -> real`", item.line)
        if any(isinstance(x, Call) and x.fn == item.name for x in nodes(item.body)):
            return self.emit_rec_def(item)
        sc = Scope({a: (at if "->" not in at else ("fn", fn_arg_parts(at)[1], fn_arg_parts(at)[0]))
                    for a, at in item.args}, tensors=True)
        tens = decl_order(tensors_used(item.body, el, []), el)
        # emit the body, collecting the finiteness it needs
        el.guards.append([])
        body = el.emit(item.body, item.type, sc)
        g = el.guards.pop()
        el.defs[item.name] = DefInfo(item.name, item.type, item.args, tens, bool(g), False)
        binders = ["(d : Inst)"] + [f"({n} : {self.val_fn_type(n)})" for n in tens] + \
                  [f"({a} : {LEAN_TY.get(at) or fn_lean(*fn_arg_parts(at))})"
                   for a, at in item.args]
        nc = "noncomputable " if item.type == REAL or self.classical_if(item.body) else ""
        self.w(doc(item.doc or f"`{item.name}`."))
        self.w(f"{nc}def {item.name} {' '.join(binders)} : {LEAN_TY[item.type]} :=\n  {body}\n")
        if g:
            seen = []
            for x in g:
                if x not in seen:
                    seen.append(x)
            self.w(doc(f"The finiteness `{item.name}` needs: the float elements it uses as numbers "
                       "are finite."))
            self.w(f"def {item.name}_ok {' '.join(binders)} : Prop :=\n  {conj(seen)}\n")

    def val_fn_type(self, n: str) -> str:
        t = self.el.tensors[n[:-5] if n.endswith("_init") and n[:-5] in self.el.tensors else n]
        vt = VAL_TY[t.dtype] if t.dtype in DTYPES else f"d.{t.dtype}.Val"
        return " → ".join(["Nat"] * len(t.shape) + [vt])

    def strides(self, t: Tensor) -> list[Expr]:
        if isinstance(t, Family) and t.strides is None:      # the member's row-major strides; the member index has none
            return [Num(Fraction(0))] + default_strides(Tensor(t.name, t.dtype, t.shape[1:], None, "in", "", t.line))
        return t.strides if t.strides is not None else default_strides(t)

    def layouts(self):
        el, sc = self.el, Scope()
        for t in self.spec.tensors:
            if isinstance(t, Family):
                self.family_layout(t)
                continue
            ivars = [f"i{k}" for k in range(len(t.shape))]
            terms = []
            for v, st in zip(ivars, self.strides(t)):
                s = el.emit(st, NAT, sc)
                terms.append(v if s == "1" else f"{v} * {paren(s)}")
            idx = " + ".join(terms) if terms else "0"
            self.w(doc(f"Element `{t.name}[{', '.join(ivars)}]` is element `{idx}` of `{t.name}`'s storage."))
            args = f" ({' '.join(ivars)} : Nat)" if ivars else ""
            self.w(f"def {t.name}Idx (d : Inst){args} : Nat := {idx}\n")
            self.w(doc(f"The elements of `{t.name}`'s storage that make up the tensor `{t.name}`."))
            self.w(f"def {t.name}Elems (d : Inst) : Set Nat :=\n  {{e | {self.exists_index(t, 'e = ' + self.idx_call(t, ivars))}}}\n")

    def ivars(self, t: Tensor) -> list[str]:
        """The index variables of a tensor in the generated Lean: `i0 ...`; a family's first is the user's member variable."""
        v = [f"i{k}" for k in range(len(t.shape))]
        if isinstance(t, Family):
            v[0] = t.var
        return v

    def fsc(self, t: Tensor) -> Scope:
        """The scope of a family's dims, strides and `when`: the member variable is a natural number."""
        return Scope({t.var: NAT})

    def fwhen_prop(self, t: Family, gv: str | None = None) -> str:
        return self.el.emit_prop(t.fwhen, self.fsc(t)) if t.fwhen is not None else ""

    def family_layout(self, t: Family):
        el, sc = self.el, self.fsc(t)
        iv = self.ivars(t)[1:]
        terms = []
        for v, st in zip(iv, self.strides(t)[1:]):
            x = el.emit(st, NAT, sc)
            terms.append(v if x == "1" else f"{v} * {paren(x)}")
        idx = " + ".join(terms) if terms else "0"
        self.w(doc(f"Element `{t.name}[{t.var}][{', '.join(iv)}]` is element `{idx}` of the storage of member `{t.var}` of `{t.name}`."))
        self.w(f"def {t.name}Idx (d : Inst) ({' '.join([t.var] + iv)} : Nat) : Nat := {idx}\n")
        bounds = [f"{v} < {paren(el.emit(n, NAT, sc))}" for v, n in zip(iv, t.shape[1:])]
        ex = f"∃ {' '.join(iv)}, {conj(bounds + [f'e = {t.name}Idx d {t.var} ' + ' '.join(iv)])}" if iv else f"e = {t.name}Idx d {t.var}"
        self.w(doc(f"The elements of member `{t.var}`'s storage that make up the member of `{t.name}`."))
        self.w(f"def {t.name}Elems (d : Inst) ({t.var} : Nat) : Set Nat :=\n  {{e | {ex}}}\n")

    def idx_call(self, t: Tensor, ivars: list[str]) -> str:
        return " ".join([f"{t.name}Idx d"] + ivars)

    def bounds(self, t: Tensor, ivars: list[str]) -> list[str]:
        if isinstance(t, Family):
            sc = self.fsc(t)
            out = [f"{v} < {paren(self.el.emit(n, NAT, sc if k else Scope()))}" for k, (v, n) in enumerate(zip(ivars, t.shape))]
            if t.fwhen is not None:          # the member exists only where `when` holds
                out.insert(1, self.fwhen_prop(t))
            return out
        sc = Scope()
        return [f"{v} < {paren(self.el.emit(n, NAT, sc))}" for v, n in zip(ivars, t.shape)]

    def exists_index(self, t: Tensor, body: str) -> str:
        ivars = self.ivars(t)
        if not ivars:
            return body
        return f"∃ {' '.join(ivars)}, {conj(self.bounds(t, ivars) + [body])}"

    def forall_index(self, t: Tensor, body: str, ivars: list[str] | None = None) -> str:
        ivars = ivars or self.ivars(t)
        if not ivars:
            return body
        return f"∀ {' '.join(ivars)}, " + " → ".join(self.bounds(t, ivars) + [body])

    def written_tensors(self) -> list[Tensor]:
        out = [t for t in self.spec.tensors if t.role in ("out", "inout")]
        for wr in self.spec.writes:
            t = self.el.tensors.get(wr.tensor)
            if t is None or t.role == "in":
                raise SpecError(f"`writes` names an output tensor, not {wr.tensor!r}", wr.line)
        return out

    def ok(self, written: list[Tensor]):
        s, el = self.spec, self.el
        sc = Scope()
        fields: list[tuple[str, str, str]] = []
        kinds: dict[str, tuple] = {}
        self.ok_kinds = kinds
        for p in s.params:
            n = p.name
            start = len(fields)
            if p.type in INT_WIDTH:
                fields.append((f"{n}_{p.type}", f"d.{n} < 2 ^ {INT_WIDTH[p.type]}",
                               f"`{n}` is an `{p.type}` argument (auto)."))
                kinds[fields[-1][0]] = ("arith",)
            elif p.type in SIGNED_WIDTH or p.type in ("pyint", "upyint"):
                w = SIGNED_WIDTH.get(p.type, 63)
                what = f"an `{p.type}` argument" if p.type not in ("pyint", "upyint") else (
                    "a Python `int` Triton passes as an `int64` at most" if p.type == "pyint" else
                    "a Python `int` Triton passes as an `int64`, or a `uint64` from `2^63`")
                hi = w + 1 if p.type == "upyint" else w
                fields.append((f"{n}_{p.type}", f"-(2 ^ {w} : ℤ) ≤ d.{n} ∧ d.{n} < 2 ^ {hi}",
                               f"`{n}` is {what}: in `[-2^{w}, 2^{hi})` (auto)."))
                kinds[fields[-1][0]] = ("arith",)
            elif p.type == "const" and p.choices:
                fields.append((f"{n}_const", " ∨ ".join(f"d.{n} = {c}" for c in p.choices),
                               f"`{n}` is one of {', '.join(p.choices)} (auto)."))
                kinds[fields[-1][0]] = ("arith",)
            elif p.type == "dtype":
                fields.append((f"{n}_dtype", " ∨ ".join(f"d.{n} = DType.{c}" for c in p.choices),
                               f"`{n}` is one of {', '.join(p.choices)} (auto)."))
                kinds[fields[-1][0]] = ("decide",)
            if p.when is not None:
                c = el.emit_prop(p.when, sc)
                for k in range(start, len(fields)):
                    fields[k] = (fields[k][0], f"{paren(c)} → {paren(fields[k][2 - 1])}", fields[k][2] + f" Only when `{p.name}`'s `when` holds.")
                    kinds[fields[k][0]] = ("when_" + kinds[fields[k][0]][0],) + kinds[fields[k][0]][1:]
        for c in s.clauses:
            if c.kind == "require":
                fields.append((c.name, el.emit_prop(c.body, sc), c.doc))
                dbl = {q.name for q in s.params if q.type == "double"}
                calls_def = any((isinstance(y, Call) and y.fn in el.defs or isinstance(y, Name) and y.id in el.defs)
                                and any(isinstance(z, Name) and z.id in dbl for z in nodes(
                                    next(i.body for i in s.lets if isinstance(i, Def) and i.name == (y.fn if isinstance(y, Call) else y.id))))
                                for y in nodes(c.body) if (y.fn if isinstance(y, Call) else getattr(y, "id", None)) in
                                {i.name for i in s.lets if isinstance(i, Def)})     # a def's own guards (`finite(eps)`): decided too
                kinds[c.name] = ("arith", "∃ e, " in fields[-1][1], "∀" in fields[-1][1] or ".filter" in fields[-1][1] or self.uses_sum(c.body),
                                 ".isFinite = true" in fields[-1][1] or calls_def,
                                 bool(DYN) and any(isinstance(y, Call) and y.fn == "base" for y in nodes(c.body)),
                                 self.quant_plan(c.body))
        if self.translated:
            fields.append(("translated", f"{self.translated.ok_names()[0]} {' '.join(self.model_args())}",
                           "Triton compiles the kernel at this launch's signature: the translation's range "
                           "assumptions hold (each symbolic `tl.constexpr` integer fits the dtype Triton builds it "
                           "in; Triton rejects the launch otherwise) (auto)."))
            kinds["translated"] = ("translated",)
        for t in s.tensors:
            ivars = self.ivars(t)
            member = f"d.{t.name} {t.var}" if isinstance(t, Family) else f"d.{t.name}"
            fields.append((f"{t.name}_fits",
                           self.guard_when(t, self.forall_index(t, f"{self.idx_call(t, ivars)} < ({member}).len" if isinstance(t, Family)
                                                                else f"{self.idx_call(t, ivars)} < d.{t.name}.len")),
                           f"`{t.name}`'s storage holds every element of the tensor (auto)."))
            kinds[fields[-1][0]] = ("index", len(t.shape), [t.name]) + ((t.var, " ".join(ivars)) if isinstance(t, Family) else ())
            if isinstance(t, Family):      # the table holds an entry for every member
                via = el.tensors[t.via]
                fields.append((f"{t.name}_table", self.guard_when(via, f"{el.emit(t.shape[0], NAT, sc)} ≤ {el.emit(via.shape[0], NAT, sc)}"),
                               f"The table `{t.via}` has an entry for every member of the family `{t.name}` (auto)."))
                kinds[fields[-1][0]] = ("when_arith",) if via.when else ("arith",)
        for t in written:
            if t.strides is not None and len(t.shape) > 1:
                iv = [f"i{k}" for k in range(len(t.shape))]
                jv = [f"j{k}" for k in range(len(t.shape))]
                body = " → ".join(self.bounds(t, iv) + self.bounds(t, jv) + [
                    f"{self.idx_call(t, iv)} = {self.idx_call(t, jv)}",
                    conj([f"{a} = {b}" for a, b in zip(iv, jv)])])
                fields.append((f"{t.name}_inj", self.guard_when(t, f"∀ {' '.join(iv + jv)}, {body}"),
                               f"Distinct elements of the output `{t.name}` are distinct elements of "
                               "its storage (auto)."))
                kinds[fields[-1][0]] = ("index", 2 * len(t.shape) + 1, [t.name])
        names = [t.name for t in s.tensors]
        done = set()
        for t in written:
            for u in s.tensors:
                if u.name == t.name or (u.name, t.name) in done:
                    continue
                done.add((t.name, u.name))
                if isinstance(u, Family):
                    fields.append((f"{t.name}_{u.name}_disj", self.guard_when(t, "∀ " + u.var + ", " + " → ".join(
                        self.bounds(u, self.ivars(u))[:1 + (u.fwhen is not None)] +
                        [f"Disjoint (d.{t.name}.elems ({t.name}Elems d)) ((d.{u.name} {u.var}).elems ({u.name}Elems d {u.var}))"])),
                        f"The output `{t.name}` shares no byte with any member of the family `{u.name}` (auto)."))
                    kinds[fields[-1][0]] = ("disj", t, u)
                    continue
                fields.append((f"{t.name}_{u.name}_disj",
                               self.guard_when(t, self.guard_when(u, f"Disjoint (d.{t.name}.elems ({t.name}Elems d)) (d.{u.name}.elems ({u.name}Elems d))")),
                               f"The output `{t.name}` shares no byte with `{u.name}` (auto)."))
                kinds[fields[-1][0]] = ("disj", t, u)
        del names
        g = [el.emit(x, NAT, sc) for x in s.launch.grid] + ["1"] * (3 - len(s.launch.grid))
        fields.append(("grid_x", f"{g[0]} < 2 ^ 31", "The grid's `x` is below CUDA's `2^31` (auto)."))
        for gname in ("grid_x", "grid_y", "grid_size", "grid_z"):
            kinds[gname] = ("arith",)
        if len(s.launch.grid) > 1:
            fields.append(("grid_y", f"{g[1]} < 2 ^ 16", "The grid's `y` is below CUDA's `2^16` (auto)."))
            fields.append(("grid_size", f"{paren(g[0])} * {paren(g[1])} * {paren(g[2])} < 2 ^ 31",
                           "The grid has fewer than `2^31` programs (auto)."))
        if len(s.launch.grid) > 2:
            fields.append(("grid_z", f"{g[2]} < 2 ^ 16", "The grid's `z` is below CUDA's `2^16` (auto)."))
        for k, (names, rows, line) in enumerate(s.only):
            for n in names:
                if n not in el.params or el.params[n].type != "dtype":
                    raise SpecError(f"`only`: {n!r} is not a dtype parameter", line)
            alts = " ∨ ".join("(" + " ∧ ".join(f"d.{n} = DType.{c}" for n, c in zip(names, row)) + ")" for row in rows)
            fields.append(("dtypes" if k == 0 else f"dtypes{k + 1}", alts,
                           f"`({', '.join(names)})` is one of the listed combinations (auto)."))
            kinds[fields[-1][0]] = ("decide",)
        for t in s.tensors:
            pass
        descs = [a for a in s.launch.args if isinstance(a, Call) and a.fn == "tdesc"]
        for k, a in enumerate(descs):
            nm = a.args[0].id
            fname = f"{nm}_desc" + (str(sum(1 for b in descs[:k] if b.args[0].id == nm) + 1) if any(b.args[0].id == nm for b in descs[:k]) else "")
            fields.append((fname, f"TensorDesc.Valid {self.tdesc_term(a)}",
                           f"The host's `TensorDescriptor` of `{nm}` is valid: rank, positive `int32` shape, 16-byte-aligned base and strides, "
                           "a last stride of `1` (`TensorDesc.Valid`; the host asserts it) (auto)."))
            kinds[fname] = ("desc",)
        fields.append(("blocks", "∀ s ∈ blockShapes d, s.TritonOk",
                       "Every block shape is a power of two in each dimension, with at most `2^20` "
                       "elements (Triton's rule; auto)."))
        kinds["blocks"] = ("blocks", len(s.launch.blocks)) if not isinstance(s.launch.blocks, BlocksIf) else ("blocks_if",)
        seen = set()
        for n, _, _ in fields:
            if n in seen:
                raise SpecError(f"two conditions are named {n!r}")
            seen.add(n)
        for om in s.omits:
            if om.name not in seen:
                raise SpecError(f"omit {om.name!r}: no generated condition of that name (the generated ones: "
                                + ", ".join(n for n, _, _ in fields if n not in
                                            {c.name for c in s.clauses if c.kind == "require"}) + ")", om.line)
            if om.name in {c.name for c in s.clauses if c.kind == "require"}:
                raise SpecError(f"omit {om.name!r}: a `require` is not generated; delete it", om.line)
            if om.name == "translated":
                raise SpecError("omit translated: the translation's range assumptions hold on every launch Triton "
                                "accepts; they cannot be left out", om.line)
            fields = [f for f in fields if f[0] != om.name]
            seen.discard(om.name)
            print(f"warning: omit {om.name}: the claim covers launches that violate this condition "
                  "(for a deliberately false claim)", file=sys.stderr)
        self.ok_fields = fields
        # blockShapes before Inst.ok, which mentions it
        def render(bl):
            if isinstance(bl, BlocksIf):
                return f"(if {el.emit_prop(bl.cond, sc)} then {render(bl.then)} else {render(bl.other)})"
            return "[" + ", ".join("[" + ", ".join(el.emit(x, NAT, sc) for x in b) + "]" for b in bl) + "]"
        self.w(doc("The shapes of the source's block values (`tl.arange`, loaded tiles, "
                   "accumulators, ...)."))
        self.w(f"def blockShapes (d : Inst) : List Shape := {render(s.launch.blocks).removeprefix('(').removesuffix(')') if isinstance(s.launch.blocks, BlocksIf) else render(s.launch.blocks)}\n")
        self.w(doc("The instances covered."))
        self.w("structure Inst.ok (d : Inst) : Prop where")
        for n, stmt, dc in fields:
            if dc:
                self.w(doc(dc, "  ").rstrip("\n"))
            self.w(f"  {n} : {stmt}")
        self.w("")

    def model_launch(self):
        s, el, sc = self.spec, self.el, Scope()
        L = s.launch
        args = self.model_args()
        if self.translated:
            ns, k = s.namespace, L.kernel
            self.w(doc("The model on an instance: the kernel's translation (`Translated`) at the launch's "
                       "arguments (each tensor a pointer to its storage's element `0`, each `int32`/`int64` "
                       "argument the integer of that width, each `tl.constexpr` the number)."))
            self.w(f"def model (d : Inst) : Kernel :=\n  Translated.{ns}.{k} {' '.join(args)}\n")
            self.w(doc("Where the model is Triton's program: the translation's range assumptions at the "
                       "instance's arguments."))
            self.w(f"def modelOk (d : Inst) : Prop :=\n  Translated.{ns}.{k}_ok {' '.join(args)}\n")
            self.w(doc("**The translation is Triton's program on every covered launch** (`Inst.ok`'s "
                       "`translated`)."))
            self.w("theorem translation_ok (d : Inst) (h : Inst.ok d) : modelOk d := h.translated\n")
        else:
            self.w(doc("The model on an instance: each tensor argument is a pointer to its storage's "
                       "element `0`, each `int32`/`int64` argument the integer of that width, each "
                       "`tl.constexpr` the number."))
            self.w(f"def model (d : Inst) : Kernel :=\n  {L.kernel} {' '.join(args)}\n")
        self.launch_def()

    def model_args(self) -> list[str]:
        """The Lean arguments of the model at an instance `d`, in the launch's order (a translated model: without
        the literal `none`s, which select a signature)."""
        s, el, sc = self.spec, self.el, Scope()
        L = s.launch
        args = self._args_of(L.args)
        if self.translated:
            args = [a for i, a in enumerate(args) if i in self.translated.model_pos]
            # the bool params only a string constexpr follows (`python (ACTIVATION = if swish then ...)`) and the dtype
            # parameters the signatures vary over: the dispatcher's own arguments
            args += [f"d.{k}" for k in self.translated.extra_bools]
            args += [f"(dt_{p} := d.{p})" for p in self.translated.implicit]
        return args

    def _args_of(self, arglist) -> list[str]:
        s, el, sc = self.spec, self.el, Scope()
        args = []
        for a in arglist:
            if isinstance(a, If) and isinstance(a.then, Name) and a.then.id in el.tensors and \
                    (isinstance(a.other, Name) and (a.other.id in el.params or a.other.id in el.tensors) or
                     isinstance(a.other, Read) and isinstance(el.tensors.get(a.other.tensor), Family)):
                # `if c then <tensor> else <int param>`: a pointer or a scalar, as one sum-typed argument
                c = f"d.{a.cond.id}" if isinstance(a.cond, Name) and a.cond.id in el.params else el.emit_prop(a.cond, sc)
                args.append(f"(if {c} then Sum.inl (d.{a.then.id}.ptr 0) else Sum.inr {self._args_of([a.other])[0]})")
            elif isinstance(a, If) and isinstance(a.then, Call) and a.then.fn == "some" and \
                    isinstance(a.other, Name) and a.other.id == "none":
                if isinstance(a.cond, Name) and a.cond.id in el.params:
                    c = f"d.{a.cond.id}"
                else:
                    c = el.emit_prop(a.cond, sc)
                args.append(f"(if {c} then some (d.{a.then.args[0].id}.ptr 0) else none)")
            elif isinstance(a, Name) and a.id == "none":
                args.append("none")
            elif isinstance(a, Call) and a.fn == "some" and len(a.args) == 1 and \
                    isinstance(a.args[0], Name) and a.args[0].id in el.tensors:
                args.append(f"(some (d.{a.args[0].id}.ptr 0))")
            elif isinstance(a, Name) and a.id in el.tensors:
                args.append(f"(d.{a.id}.ptr 0)")
            elif isinstance(a, Read) and isinstance(el.tensors.get(a.tensor), Family) and len(a.index) == 1:
                args.append(f"((d.{a.tensor} {paren(el.emit(a.index[0], NAT, sc))}).ptr 0)")
            elif isinstance(a, Name) and a.id in el.params:
                p = el.params[a.id]
                n = p.name
                if p.type in INT_WIDTH:
                    args.append(f"(IntV.ofNat d.{n})")
                elif p.type in SIGNED_WIDTH:
                    args.append(f"(IntV.ofInt d.{n})")
                elif p.type == "pyint":
                    args.append(f"(if -(2 ^ 31 : ℤ) ≤ d.{n} ∧ d.{n} < 2 ^ 31 then Sum.inl (IntV.ofInt d.{n}) "
                                f"else Sum.inr (IntV.ofInt d.{n}))")
                elif p.type == "upyint":
                    args.append(f"(if -(2 ^ 31 : ℤ) ≤ d.{n} ∧ d.{n} < 2 ^ 31 then Sum.inl (IntV.ofInt d.{n}) "
                                f"else if d.{n} < 2 ^ 63 then Sum.inr (Sum.inl (IntV.ofInt d.{n})) "
                                f"else Sum.inr (Sum.inr (IntV.ofInt d.{n})))")
                elif p.type == "double":
                    args.append(f"(FloatV.hostF32 d.{n})")
                else:
                    args.append(f"d.{n}")
            elif isinstance(a, Call) and a.fn in ("int32", "int64"):
                args.append(f"(IntV.ofNat {paren(el.emit(a.args[0], NAT, sc))})")
            elif isinstance(a, Name) and a.id in ("True", "False") or (
                    isinstance(a, If) and all(isinstance(z, (Num, Str)) or isinstance(z, Name) and z.id in ("True", "False")
                                              for z in (a.then, a.other))):
                args.append("true")
            elif isinstance(a, Num) and a.is_float:
                args.append(f"(FloatV.hostF32 ({lean_value(Param('_', 'double', '', 0), float(a.value))}))")
            elif isinstance(a, Call) and a.fn == "tdesc":
                args.append(self.tdesc_term(a))
            else:
                args.append(paren(el.emit(a, None, sc)))
        return args

    def tdesc_term(self, a: Call) -> str:
        """`tdesc(t, block=[...])`: the host's `TensorDescriptor` of tensor `t` (its storage's element `0`, its shape and
        strides, the block shape, the padding)."""
        el, sc = self.el, Scope()
        t = el.tensors.get(a.args[0].id)
        if t is None:
            raise SpecError(f"tdesc: unknown tensor {a.args[0].id!r}", a.line)
        lst = lambda xs: "[" + ", ".join(el.emit(x, NAT, sc) for x in xs) + "]"
        return (f"(⟨d.{t.name}.ptr 0, {lst(t.shape)}, {lst(self.strides(t))}, {lst(a.args[1].args)}, "
                f".{a.args[2].id}⟩ : TensorDesc {('.' + t.dtype) if t.dtype in DTYPES else 'd.' + t.dtype})")

    def launch_def(self):
        s, el, sc = self.spec, self.el, Scope()
        L = s.launch
        g = [el.emit(x, NAT, sc) for x in L.grid]
        fus = "true" if L.fusion else "false"
        self.w(doc(f"The host's launch: the grid `({', '.join(g)})`, the block shapes "
                   f"`blockShapes`, `enable_fp_fusion = {fus}`."))
        if len(g) == 1:
            self.w(f"def launch (d : Inst) : Launch :=\n  Launch.grid1 {paren(g[0])} (blockShapes d) (fusion := {fus})\n")
        else:
            g3 = g + ["1"] * (3 - len(g))
            self.w(f"def launch (d : Inst) : Launch :=\n  {{ grid := ![{', '.join(g3)}], fusion := {fus}, blocks := blockShapes d }}\n")

    def reads(self, names: list[str], mem: str) -> list[str]:
        out = []
        for n in names:
            base = n[:-5] if n.endswith("_init") and n[:-5] in self.el.tensors else n
            t = self.el.tensors[base]
            m = "init" if (t.role == "in" or n.endswith("_init") and base != n) else mem
            ivars = self.ivars(t)
            app = " ".join([n] + ivars)
            member = f"(d.{t.name} {t.var})" if isinstance(t, Family) else f"d.{t.name}"
            body = f"{m}.read {self.dt_ref(t)} ({member}.ptr ({self.idx_call(t, ivars)})).addr = some ({app})"
            out.append(self.guard_when(t, self.forall_index(t, body)))
        return out

    def binders(self, names: list[str]) -> str:
        return " ".join(f"({n} : {self.val_fn_type(n)})" for n in names)

    def clause_struct(self, kind: str, sname: str, clauses, names: list[str], what: str):
        el = self.el
        sc = Scope(tensors=True)
        self.w(doc(what))
        self.w(f"structure {sname} (d : Inst) {self.binders(names)} : Prop where".replace("  ", " "))
        for c in clauses:
            if c.doc:
                self.w(doc(c.doc, "  ").rstrip("\n"))
            self.w(f"  {c.name} : {el.emit_prop(c.body, sc)}")
        self.w("")

    def pre(self):
        s, el = self.spec, self.el
        assumes = [c for c in s.clauses if c.kind == "assume"]
        valid = [paren(self.guard_when(t, f"d.{t.name}.Valid init")) if t.when else f"d.{t.name}.Valid init"
                 for t in s.tensors if not isinstance(t, Family)]
        for t in s.tensors:
            if isinstance(t, Family):
                # every member is a valid buffer, and its base address is in the table (as far as the table is passed)
                head = " → ".join(self.bounds(t, self.ivars(t))[:1 + (t.fwhen is not None)])
                via = el.tensors[t.via]
                pin = (f"init.read {self.dt_ref(via)} (d.{via.name}.ptr ({via.name}Idx d {t.var})).addr = "
                       f"some (IntV.ofInt (d.{t.name} {t.var}).base)")
                valid.append(f"(∀ {t.var}, {head} → (d.{t.name} {t.var}).Valid init)")
                valid.append(f"(∀ {t.var}, {head} → {self.guard_when(via, pin)})")
        if assumes:
            names: list[str] = []
            for c in assumes:
                tensors_used(c.body, el, names)
            self.clause_struct("assume", "Assumes", assumes, names,
                               "What the initial values satisfy (the spec's `assume` clauses).")
            ex = f"∃ {self.binders(names)},\n      " + " ∧\n      ".join(
                [paren(r) for r in self.reads(names, "init")] + [f"Assumes d {' '.join(names)}"]) if names else "Assumes d"
            valid.append(ex)
        self.w(doc("The inputs covered: every storage is valid (aligned, inside `[0, 2^64)`, every "
                   "byte present)" + (", and the initial values satisfy `Assumes`." if assumes else ".")))
        self.w("def Pre (d : Inst) (init : Mem) : Prop :=\n  " + " ∧\n    ".join(valid) + "\n")

    def written_set(self, written: list[Tensor]) -> tuple[list[str], list[str]]:
        """The frame: the bytes the launch may write, and the value functions it depends on."""
        el = self.el
        parts, deps = [], []
        by_tensor: dict[str, list[Writes]] = {}
        for wr in self.spec.writes:
            by_tensor.setdefault(wr.tensor, []).append(wr)
        for t in written:
            if t.name not in by_tensor:
                parts.append(self.when_set(t, f"d.{t.name}.elems ({t.name}Elems d)"))
                continue
            sets = []
            for k, wr in enumerate(by_tensor[t.name]):
                sc = el.bind(wr.binders, Scope(tensors=True))
                use = tensors_used(Call("_", wr.index + ([wr.cond] if wr.cond else [])), el, [])
                use = [u for u in use]
                for u in use:
                    if u not in deps:
                        deps.append(u)
                idx = " ".join(paren(el.emit(i, NAT, sc)) for i in wr.index)
                conds = [f"{b.var} < {paren(el.emit(b.bound, NAT, el.bind(wr.binders[:k], Scope())))}"
                         for k, b in enumerate(wr.binders)]
                if wr.cond is not None:
                    conds.append(el.emit_prop(wr.cond, sc))
                vs = " ".join(b.var for b in wr.binders)
                sets.append((wr, use, f"{{e | ∃ {vs}, {conj(conds + [f'e = {t.name}Idx d {idx}'])}}}"))
            name = f"{t.name}Writes"
            use_all: list[str] = []
            for _, u, _ in sets:
                for x in u:
                    if x not in use_all:
                        use_all.append(x)
            body = " ∪ ".join(s_ for _, _, s_ in sets)
            self.w(doc(f"The elements of `{t.name}` the launch writes ({'; '.join(w.doc for w, _, _ in sets if w.doc) or 'the `writes` clauses'})."))
            self.w(f"def {name} (d : Inst) {self.binders(use_all)} : Set Nat :=\n  {body}\n".replace("  :", " :"))
            parts.append(self.when_set(t, f"d.{t.name}.elems ({' '.join([name, 'd'] + use_all)})"))
        return parts, deps

    def post(self, written: list[Tensor]):
        s, el = self.spec, self.el
        ensures = [c for c in s.clauses if c.kind == "ensure"]
        parts, deps = self.written_set(written)
        names: list[str] = []
        for c in ensures:
            tensors_used(c.body, el, names)
        for n in deps:
            if n not in names:
                names.append(n)
        for t in written:
            if t.name not in names:
                names.append(t.name)
        order = {t.name: k for k, t in enumerate(s.tensors)}
        names.sort(key=lambda n: (order[n[:-5]] if n.endswith("_init") and n[:-5] in order else order[n],
                                  n.endswith("_init") is False))
        self.clause_struct("ensure", "Ensures", ensures, names,
                           "What the launch leaves (the spec's `ensure` clauses), about the initial "
                           "values of the inputs and the final values of the outputs.")
        frame = "∀ z, z ∉ " + " ∪ ".join(parts) + " → fin z = init z" if parts else "fin = init"
        reads = [paren(r) for r in self.reads(names, "fin")]
        self.w(doc("What the launch leaves: the tensors hold values (the inputs' initial ones, the "
                   "outputs' final ones) that satisfy `Ensures`, and every byte outside the elements "
                   "the launch writes is unchanged."))
        self.w(f"def Post (d : Inst) (init fin : Mem) : Prop :=\n  ∃ {self.binders(names)},\n    " +
               " ∧\n    ".join(reads + [f"Ensures d {' '.join(names)}", paren(frame)]) + "\n")

    def instances(self):
        s = self.spec
        if not s.instances:
            self.w("-- No `instance` in the spec: `claim_satisfiable` is not generated.\n")
            return
        from .evalnp import instance_params
        self.w("/-! ## Covered launches -/\n")
        self.w(doc("A memory in which every byte is present (and `0`)."))
        self.w("def testMem : Mem := fun _ => some 0\n")
        if any(k[0] == "arith" and len(k) > 1 and k[1] for k in self.ok_kinds.values()):
          self.w(doc("A number below `2^64` is a power of two exactly when it is `2^e` for some `e < 64` (decidable)."))
          self.w("theorem pow2_small {k : Nat} (hk : k < 2 ^ 64) : (∃ e, k = 2 ^ e) ↔ ∃ e, e < 64 ∧ k = 2 ^ e :=\n"
               "  ⟨fun ⟨e, he⟩ => ⟨e, by\n    by_contra h\n    have : 2 ^ 64 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)\n    omega, he⟩,\n"
                 "   fun ⟨e, _, he⟩ => ⟨e, he⟩⟩\n")
        self.w(doc("A dimension that is `2^e` for some `e < 64` is a power of two."))
        self.w("theorem pow2_of_lt {k : Nat} (h : ∃ e, e < 64 ∧ k = 2 ^ e) : ∃ e, k = 2 ^ e :=\n"
               "  let ⟨e, _, he⟩ := h; ⟨e, he⟩\n")
        self.w(doc("A shape whose dimensions are each `2^e` (`e < 64`) with at most `2^20` elements is "
                   "one Triton accepts."))
        self.w("theorem tritonOk_of {s : Shape} (h : ∀ k ∈ s, ∃ e, e < 64 ∧ k = 2 ^ e) "
               "(h2 : s.prod ≤ 2 ^ 20) :\n    s.TritonOk :=\n  ⟨fun k hk => pow2_of_lt (h k hk), h2⟩\n")
        # the proofs of a `pow2` condition and of a dispatch on a dtype or a Python int try tactics that, for some
        # instances, have nothing left to do
        self.w("set_option linter.unusedTactic false\nset_option linter.unnecessarySeqFocus false\n"
               "set_option linter.unreachableTactic false\n" +
               ("set_option maxHeartbeats 8000000\n" if self.translated and len(self.translated.cfg["kernels"][0]["specs"]) > 24 else ""))
        for k, ins in enumerate(s.instances):
            from .evalnp import lets_env
            env = lets_env(s, instance_params(s, ins))
            self.cur_env = env
            fields = []
            foff = 0
            # each storage at its own multiple of `2^shift`: `2^34` bytes apart, or wider for an instance with a larger storage
            big = max([tensor_len(t, self.strides(t), env) * DTYPE_BYTES[env.get(t.dtype, t.dtype)]
                       for t in s.tensors if not isinstance(t, Family)] + [0])
            self.shift = max(34, big.bit_length())
            for j, t in enumerate(s.tensors):
                if isinstance(t, Family):
                    from .evalnp import const_eval as _ce
                    fields.append(self.family_instance(t, env, len(s.tensors) + 1 + foff))
                    foff += _ce(t.shape[0], env)
                    continue
                n = tensor_len(t, self.strides(t), env)
                if (len(s.tensors) + 2 + foff) * 2 ** self.shift >= 2 ** 63:
                    raise SpecError(f"instance {ins.name}: the storages do not fit below 2^63 bytes", ins.line)
                fields.append(f"  {t.name} := ⟨{j + 1} * 2 ^ {self.shift}, {n}⟩")
            pf = [f"  {p.name} := {lean_value(p, env[p.name])}" for p in s.params]
            for h in s.hosts:
                vals = env[h.name]
                ty = "Nat" if h.type == "nat" else "ℤ"
                if isinstance(ins.values[h.name], HostFn):      # a formula: `fun i => <body>`, the instance's params as numerals
                    pf.append(f"  {h.name} := fun i => ({host_formula_lean(ins.values[h.name], h, env, ins)} : {ty})")
                    continue
                pf.append(f"  {h.name} := fun i => (({', '.join(f'({v})' if v < 0 else str(v) for v in vals).join('[]')} : List {ty}).getD i 0)")
            iname = f"inst_{ins.name}"
            self.w(doc((ins.doc + ": " if ins.doc else f"The launch `{ins.name}`: ") +
                       "each storage at its own address, holding exactly its tensor."))
            self.w(f"def {iname} : Inst where\n" + "\n".join(pf + fields) + "\n")
            for p in s.params:
                if p.type == "double":
                    from fractions import Fraction as Fr
                    q = Fr(env[p.name])
                    pat = lean_value(p, env[p.name])
                    self.w(doc(f"The value of the double `{p.name}` of `{iname}`, exactly."))
                    self.w(f"theorem {iname}_{p.name}_toReal : (({pat} : F64).toReal : ℝ) = ({q.numerator} : ℝ) / "
                           f"{q.denominator} := by\n  have h : ({pat} : F64).toRat = ({q.numerator} : ℚ) / {q.denominator} "
                           ":= by decide +kernel\n  rw [FloatV.toReal, h]; norm_num\n")
                    if "f32" in used_calls(s) and "f32" not in self.el.defs:
                        # `f32(p)` in a `require`: the `float32` Triton passes, a real the kernel cannot compare: its exact value
                        import numpy as np
                        r32 = np.float32(env[p.name])
                        self.f32_ok[(iname, p.name)] = bool(np.isfinite(r32))
                        if np.isfinite(r32):
                            q32 = Fr(float(r32))
                            self.w(doc(f"The value of the `float32` Triton passes for the double `{p.name}` of `{iname}`, exactly "
                                       "(`FloatV.hostF32`, round to nearest even)."))
                            self.w(f"theorem {iname}_{p.name}_f32_toReal : ((FloatV.hostF32 ({pat} : F64)).toReal : ℝ) = "
                                   f"({q32.numerator} : ℝ) / {q32.denominator} := by\n  have h : (FloatV.hostF32 ({pat} : F64)).toRat = "
                                   f"({q32.numerator} : ℚ) / {q32.denominator} := by decide +kernel\n  rw [FloatV.toReal, h]; norm_num\n")
                            self.w(f"theorem {iname}_{p.name}_f32_fin : (FloatV.hostF32 ({pat} : F64)).isFinite = true := by decide +kernel\n")
            self.cur_big = self.big_instance(env)
            if self.cur_big:      # a large instance: the proof of each field is longer than the default limits allow
                self.w("set_option maxRecDepth 100000 in\nset_option maxHeartbeats 8000000 in")
            self.w(doc(f"`{iname}` is covered."))
            self.w(f"theorem {iname}_ok : {iname}.ok where")
            for name, _, _ in self.ok_fields:
                self.w(f"  {name} := {self.ok_proof(iname, self.ok_kinds[name])}")
            self.w("")
        first = f"inst_{s.instances[0].name}"
        assumes = [c for c in s.clauses if c.kind == "assume"]
        if s.witness is not None:
            if not assumes:
                raise SpecError("`witness`: the spec has no `assume`, so `claim_satisfiable` is generated without it", s.witness[1])
            if s.witness[0] not in {i.name for i in s.instances}:
                raise SpecError(f"`witness {s.witness[0]}`: no such instance", s.witness[1])
            if s.witness[3] is not None or any(isinstance(t, Family) for t in s.tensors):
                self.witness_values(f"inst_{s.witness[0]}", assumes)
            else:
                self.witness_zero(f"inst_{s.witness[0]}", assumes)
            return
        if assumes:
            self.w("-- The spec has `assume` clauses: `claim_satisfiable` needs initial values that\n"
                   "-- meet them, which `tva-spec` does not construct.\n")
            return
        valid = ("⟨by norm_num [{i}], by norm_num [{i}, DType.bytes], by norm_num [{i}, DType.bytes],\n"
                 "      fun _ _ => by simp [testMem]⟩").format(i=first)
        if DYN:      # a storage whose dtype is a parameter: unfold the instance first (the type depends on a field)
            valid = ("⟨by dsimp only [{i}]; norm_num [{i}, DType.bytes], by dsimp only [{i}]; norm_num [{i}, DType.bytes],\n"
                     "      by dsimp only [{i}]; norm_num [{i}, DType.bytes], fun _ _ => by simp [testMem]⟩").format(i=first)
        parts = " ".join(["?_"] * len(s.tensors))
        self.w(doc("**Not vacuous**: the claim covers a launch."))
        self.w(f"theorem claim_satisfiable : claim.Satisfiable := by\n"
               f"  refine ⟨{first}, testMem, {first}_ok, {'⟨' + ', '.join(['?_'] * len(s.tensors)) + '⟩' if len(s.tensors) > 1 else '?_'}⟩\n"
               + (f"  all_goals first | exact {valid} | exact fun _ => {valid}\n" if any(t.when for t in s.tensors)
                  else f"  all_goals exact {valid}\n"))
        del parts

    def unfold_names(self, more: bool = False, fmt: bool = True) -> list[str]:
        """The names `witness <inst> unfold` hands to `simp`: the spec's own defs (with their `_ok` guards), `Finset.sum_const_zero`
        and the float formats' limits."""
        import re as _re
        dn: list[str] = []
        for chunk in self.out:
            for m in _re.finditer(r"^(?:noncomputable )?def (\w+) \(d : Inst\)", chunk, _re.M):
                n = m.group(1)
                if not n.startswith("gen_") and n not in dn:
                    dn.append(n)
        if more:         # `witness <inst> unfold { ... }`: every def of the spec, the device's scale facts, and the zero element's facts
            dn = []
            on = False
            for chunk in self.out:
                if chunk.startswith("structure Inst where"):
                    on = True
                if chunk.startswith("def Pre ") or chunk.startswith("structure Assumes"):
                    break
                for m in _re.finditer(r"^(?:noncomputable )?def (\w+)\b", chunk, _re.M):
                    if on and m.group(1) not in dn and not m.group(1).startswith("gen_"):
                        dn.append(m.group(1))
            for name, kind in DYN.items():       # the helper defs of a tensor whose dtype is a param
                dn += [f"{name}Int"] if kind == "int" else [f"{name}Real", f"{name}Fin"]
                dn += [f"{name}Bits"] if "bits" in used_calls(self.spec) else []
            dn += ["Device.liftMag", "Device.e8m0Dom", "Device.scaledDomBF16", "Device.relDot16", "Device.absDot16", "IntV.ofNat", "BitVec.toNat_ofNat",
                   "FloatV.ofPat", "IntV.toInt", "wz_toRat"] + [f"wz_fin_{k}" for k in FORMAT_NAME.values()]
        return dn + ["Finset.sum_const_zero"] + (["Format.maxVal", "Format.topSig", "Format.topExp", "Format.bias", "Format.pow2",
                     "Format.binary16", "Format.bfloat16", "Format.binary32", "Format.binary64", "Format.e5m2", "Format.e4m3"] if fmt else [])

    def witness_zero(self, inst: str, assumes):
        """`witness <instance>`: `claim_satisfiable` of a spec with `assume`, at the all-zero memory (`testMem`): every
        input element is `DType.ofBits dt 0`, and the `assume` clauses must hold of those values (a Lean error otherwise)."""
        s, el = self.spec, self.el
        if any(isinstance(t, Family) for t in s.tensors):
            raise SpecError("`witness`: the all-zero memory cannot hold a family's pointer table", s.witness[1])
        names: list[str] = []
        for c in assumes:
            tensors_used(c.body, el, names)
        self.w(doc("Reading an all-zero memory: every byte is `0`, so an aligned read of any dtype is `DType.ofBits d 0`."))
        self.w("theorem testMem_readBytes : ∀ (n : Nat) (a : Int), testMem.readBytes a n = some (List.replicate n 0) := by\n"
               "  intro n\n  induction n with\n  | zero => intro a; rfl\n  | succ n ih =>\n    intro a\n"
               "    show (match testMem a, testMem.readBytes (a + 1) n with\n      | some b, some bs => some (b :: bs)\n"
               "      | _, _ => none) = _\n    rw [ih (a + 1)]\n    rfl\n")
        self.w("theorem testMem_read {d : DType} {a : Int} (h : Mem.Aligned d a) :\n"
               "    testMem.read d a = some (DType.ofBits d 0) := by\n"
               "  simp only [Mem.read, h, ↓reduceIte, testMem_readBytes, Option.map_some]\n"
               "  have hlv : ∀ n : Nat, Bytes.leValue (List.replicate n 0) = 0 := by\n    intro n\n    induction n with\n"
               "    | zero => rfl\n    | succ n ih => simp only [List.replicate, Bytes.leValue, ih]; norm_num\n  rw [hlv]\n")
        # the value of a zero float element: the instance's float dtypes (a dtype param: the instance's value)
        from .evalnp import instance_params
        ins = next(i for i in s.instances if f"inst_{i.name}" == inst)
        penv = instance_params(s, ins)
        zdts = []
        for n in names:
            t = el.tensors[n[:-5] if n.endswith("_init") and n[:-5] in el.tensors else n]
            dt = t.dtype if t.dtype in DTYPES else penv.get(t.dtype)
            if dt in FLOAT_DTYPES and dt not in zdts:
                zdts.append(dt)
        for dt in zdts:
            self.w(doc(f"`+0` of `{dt}` is finite and has the real value `0`."))
            self.w(f"theorem wz_isFinite_{dt} : (FloatV.ofPat 0 : {VAL_TY[dt]}).isFinite = true := by decide\n"
                   f"theorem wz_toReal_{dt} : (FloatV.ofPat 0 : {VAL_TY[dt]}).toReal = 0 := by\n"
                   f"  have h : (FloatV.ofPat 0 : {VAL_TY[dt]}).toRat = 0 := by decide +kernel\n"
                   f"  simp [FloatV.toReal, h]\n")
            if s.witness[2]:
                self.w(f"theorem wz_toRat_{dt} : (FloatV.ofPat 0 : {VAL_TY[dt]}).toRat = 0 := by decide +kernel\n")
        for p in s.params:       # a finite host double (`finite(eps)` in an `assume`): its pattern is a finite float64
            if p.type == "double":
                import numpy as _np
                if _np.isfinite(float(penv[p.name])):
                    self.w(f"theorem {inst}_{p.name}_isFinite : (({lean_value(p, penv[p.name])} : F64)).isFinite = true := by decide +kernel\n")
        zl = [f"{inst}_{p.name}_isFinite" for p in s.params if p.type == "double" and
              __import__("numpy").isfinite(float(penv[p.name]))] + [f"wz_isFinite_{dt}" for dt in zdts] + [f"wz_toReal_{dt}" for dt in zdts] + \
             [f"{inst}_{p.name}_toReal" for p in s.params if p.type == "double"]
        for name, kind in DYN.items():       # the helper defs of a tensor whose dtype is a param
            zl += [f"{name}Int"] if kind == "int" else [f"{name}Real", f"{name}Fin"]
            zl += [f"{name}Bits"] if "bits" in used_calls(s) else []
        dyn = bool(DYN)
        valid = ("⟨by dsimp only [{i}]; norm_num [{i}, DType.bytes], by dsimp only [{i}]; norm_num [{i}, DType.bytes],\n"
                 "      by dsimp only [{i}]; norm_num [{i}, DType.bytes], fun _ _ => by simp [testMem]⟩" if dyn else
                 "⟨by norm_num [{i}], by norm_num [{i}, DType.bytes], by norm_num [{i}, DType.bytes],\n"
                 "      fun _ _ => by simp [testMem]⟩").format(i=inst)
        self.w(doc("**Not vacuous**: the claim covers a launch, at the all-zero memory " + f"(`witness {s.witness[0]}`)."))
        lines = [f"theorem claim_satisfiable : claim.Satisfiable := by"]
        for t in s.tensors:
            lines.append(f"  have hv_{t.name} : {inst}.{t.name}.Valid testMem := {valid}")
        refs = [f"(fun _ => hv_{t.name})" if t.when else f"hv_{t.name}" for t in s.tensors]
        vals = []
        for n in names:
            base = n[:-5] if n.endswith("_init") and n[:-5] in el.tensors else n
            t = el.tensors[base]
            vals.append("(fun " + " ".join(["_"] * len(t.shape)) + (" " if t.shape else "") +
                        f"=> DType.ofBits ({self.dt_ref(t).replace('d.', inst + '.')}) 0)")
        reads = []
        for n in names:
            base = n[:-5] if n.endswith("_init") and n[:-5] in el.tensors else n
            t = el.tensors[base]
            iv = self.ivars(t)
            hs = [f"h{k}" for k in range(len(self.bounds(t, iv)))]
            hw = ["hw"] if t.when else []
            args = " ".join(hw + iv + hs)
            fits = f"hok.{t.name}_fits {args}"
            reads.append(f"(fun {args} => testMem_read (Buf.aligned _ hv_{t.name} ({fits})))".replace("(fun  =>", "(fun =>"))
        ac = ", ".join(["?_"] * len(assumes))
        lines.append(f"  have hok := {inst}_ok")
        lines.append(f"  refine ⟨{inst}, testMem, hok, {', '.join(refs + vals + reads)}, ⟨{ac}⟩⟩")
        sl = ", ".join([inst, "DType.ofBits"] + zl)
        if s.witness[2]:         # `witness <inst> unfold`: the spec's own defs and `_ok` guards are unfolded as well (after the plain forms)
            dn = self.unfold_names()
            alts = ["decide +kernel"]
            ex_ = ["Device.liftMag"] + [f"wz_toRat_{dt}" for dt in zdts]
            for lst in (sl, ", ".join([sl] + ex_ + self.unfold_names(False, False)), ", ".join([sl] + ex_ + dn)):
                alts += [f"(intros; (try dsimp only [{inst}]); simp_all [{lst}]; done)",
                         f"(intros; (try dsimp only [{inst}]); simp_all [{lst}]; norm_num; done)",
                         f"(intros; (try dsimp only [{inst}]); norm_num [{lst}]; done)"]
            lines.append("  all_goals first | " + " | ".join(alts))
            self.w("\n".join(lines) + "\n")
            return
        lines.append(f"  all_goals first | decide +kernel | (intros; (try dsimp only [{inst}]); simp_all [{sl}]; done) | "
                     f"(intros; (try dsimp only [{inst}]); simp_all [{sl}]; norm_num; done) | (intros; (try dsimp only [{inst}]); norm_num [{sl}]; done)")
        self.w("\n".join(lines) + "\n")

    def witness_values(self, inst: str, assumes):
        """`witness <instance> { tensor = value, ... }` (and a spec with a `family`): `claim_satisfiable` at a memory built from
        the given element values (`wMem`: every byte of a listed tensor's storage is a byte of its elements' patterns, every
        other byte is `0`; a family's table holds its members' base addresses). The memory construction is proved in Lean
        (`wReadBytes`, `wRead`, `wMem_read_<tensor>`), with no axiom."""
        from .evalnp import instance_params
        from . import witnessvals as wv
        s, el = self.spec, self.el
        ins = next(i for i in s.instances if f"inst_{i.name}" == inst)
        penv = instance_params(s, ins)
        vals = dict(s.witness[3] or {})
        line = s.witness[1]
        for k in vals:
            if k not in el.tensors or isinstance(el.tensors[k], Family):
                raise SpecError(f"`witness`: `{k}` is not a tensor of the spec", line)
            if el.tensors[k].role == "out":
                raise SpecError(f"`witness`: `{k}` is an output: its initial contents are not covered", line)
        names: list[str] = []
        for c in assumes:
            tensors_used(c.body, el, names)
        fams = [t for t in s.tensors if isinstance(t, Family)]
        reg: list[str] = []          # the tensors whose storage the memory fills (spec order)
        base_of = lambda n: n[:-5] if n.endswith("_init") and n[:-5] in el.tensors else n
        want = {base_of(n) for n in names} | set(vals) | {f.via for f in fams}
        for t in s.tensors:
            if t.name in want and not isinstance(t, Family):
                reg.append(t.name)
        self.w(doc("The byte `k` of the pattern `v` (least significant first)."))
        self.w("def wByte (v k : Nat) : Bytes.Byte := ⟨v / 256 ^ k % 256, Nat.mod_lt _ (by norm_num)⟩\n")
        self.w("theorem wByte_succ (v k : Nat) : wByte (v / 256) k = wByte v (k + 1) := by\n"
               "  simp only [wByte, Nat.div_div_eq_div_mul, pow_succ, mul_comm]\n")
        self.w(doc("The `n` bytes at `a` are the bytes of the pattern `v` when the memory holds them."))
        self.w("theorem wReadBytes (m : Mem) : ∀ (n : Nat) (a : Int) (v : Nat),\n"
               "    (∀ k : Nat, k < n → m (a + k) = some (wByte v k)) → m.readBytes a n = some (Bytes.leBytes n v) := by\n"
               "  intro n\n  induction n with\n  | zero => intro a v _; rfl\n  | succ n ih =>\n    intro a v h\n"
               "    have h0 : m a = some (wByte v 0) := by simpa using h 0 (by omega)\n"
               "    have h1 := ih (a + 1) (v / 256) (fun k hk => by\n"
               "      have := h (k + 1) (by omega)\n"
               "      rw [wByte_succ, show a + 1 + (k : Int) = a + ((k + 1 : Nat) : Int) by push_cast; ring]; exact this)\n"
               "    show (match m a, m.readBytes (a + 1) n with\n      | some b, some bs => some (b :: bs)\n"
               "      | _, _ => none) = _\n    rw [h0, h1]\n    simp only [Bytes.leBytes, wByte, pow_zero, Nat.div_one]\n")
        self.w(doc("An aligned read of an element whose bytes the memory holds is the element of that pattern."))
        self.w("theorem wRead (m : Mem) (d : DType) (a : Int) (v : Nat) (hal : Mem.Aligned d a) (hv : v < 256 ^ d.bytes)\n"
               "    (h : ∀ k : Nat, k < d.bytes → m (a + k) = some (wByte v k)) : m.read d a = some (DType.ofBits d v) := by\n"
               "  simp only [Mem.read, hal, ↓reduceIte, wReadBytes m d.bytes a v h, Option.map_some, Bytes.leValue_leBytes,\n"
               "    Nat.mod_eq_of_lt hv]\n")
        if s.witness[2]:
            self.w(doc("`+0` has the value `0` in every format."))
            self.w("theorem wz_toRat (f : Format) : f.toRat 0 = 0 := by\n  simp [Format.toRat, Format.sign, Format.mag, Format.magVal, Format.signBit]\n")
            for k, fm in FORMAT_NAME.items():
                e_, m_, nan_ = wv.FMT[k]
                self.w(f"theorem wz_fin_{fm} : ({{ e := {e_}, m := {m_}, specials := Format.Specials.{'nanOnly' if nan_ else 'ieee'} }} : Format).isFinite 0 = true := by decide")
            self.w("")
        # element values
        pats: dict[str, set] = {}
        wfs: list[str] = []
        info: dict[str, tuple] = {}
        for n in reg:
            t = el.tensors[n]
            dt = t.dtype if t.dtype in DTYPES else penv.get(t.dtype)
            w = DTYPE_BYTES.get(dt, 1)
            dtl = self.dt_ref(t).replace("d.", inst + ".")
            info[n] = (dt, w, dtl)
            ft = next((f for f in fams if f.via == n), None)
            if ft is not None:       # a family's table: member `j`'s base address
                if n in vals:
                    raise SpecError(f"`witness`: `{n}` is the table of the family `{ft.name}`: its entries are the members' base addresses", line)
                body, bind, ps = f"(({inst}.{ft.name} j).base).toNat", "j", []
            elif n in vals:
                body, bind, ps = wv.wf_body(dt, vals[n], penv, line)
            else:
                body, bind, ps = "0", "j", []
            for q in ps:
                pats.setdefault(dt, set()).add(q)
            self.w(doc(f"The pattern of element `j` of `{n}` in the witness memory."))
            self.w(f"def wf_{n} ({bind} : Nat) : Nat := {body} % 256 ^ {w}\n")
            wfs.append(f"wf_{n}")
        zdts = []            # the float dtypes of the elements that hold `+0` (a tensor with no given value, a family's members)
        for n in names:
            t = el.tensors[base_of(n)]
            dt = t.dtype if t.dtype in DTYPES else penv.get(t.dtype)
            if dt in FLOAT_DTYPES and dt not in zdts and (isinstance(t, Family) or base_of(n) not in vals):
                zdts.append(dt)
        for dt in zdts:
            self.w(doc(f"`+0` of `{dt}` is finite and has the real value `0`."))
            self.w(f"theorem wz_isFinite_{dt} : (FloatV.ofPat 0 : {VAL_TY[dt]}).isFinite = true := by decide\n"
                   f"theorem wz_toReal_{dt} : (FloatV.ofPat 0 : {VAL_TY[dt]}).toReal = 0 := by\n"
                   f"  have h : (FloatV.ofPat 0 : {VAL_TY[dt]}).toRat = 0 := by decide +kernel\n"
                   f"  simp [FloatV.toReal, h]\n")
            wfs += [f"wz_isFinite_{dt}", f"wz_toReal_{dt}"]
        for dt, ps in pats.items():
            for q in sorted(ps):
                v = wv.decode(dt, q)
                if v is None:
                    raise SpecError(f"`witness`: pattern {q} of `{dt}` is not finite", line)
                self.w(f"theorem wv_isFinite_{dt}_{q} : (FloatV.ofPat {q} : {VAL_TY[dt]}).isFinite = true := by decide")
                self.w(f"theorem wv_toReal_{dt}_{q} : (FloatV.ofPat {q} : {VAL_TY[dt]}).toReal = ({v.numerator} : ℝ) / {v.denominator} := by\n"
                       f"  have h : (FloatV.ofPat {q} : {VAL_TY[dt]}).toRat = ({v.numerator} : ℚ) / {v.denominator} := by decide +kernel\n"
                       f"  rw [FloatV.toReal, h]; norm_num\n")
                wfs += [f"wv_isFinite_{dt}_{q}", f"wv_toReal_{dt}_{q}"]
        conds = []
        for n in reg:
            dt, w, dtl = info[n]
            b = f"{inst}.{n}.base"
            conds.append(f"if ({b} ≤ a ∧ a < {b} + ({inst}.{n}.len : Int) * {w}) then\n"
                         f"      wByte (wf_{n} ((a - {b}).toNat / {w})) ((a - {b}).toNat % {w})")
        self.w(doc("The witness memory: every byte is present; the bytes of each listed tensor's storage are the bytes of its elements' patterns "
                   "(`wf_<tensor>`), every other byte is `0`."))
        self.w("def wMem : Mem := fun a => some (\n    " + "\n    else ".join(conds + ["wByte 0 0"]) + ")\n")
        for n in reg:
            dt, w, dtl = info[n]
            b = f"{inst}.{n}.base"
            self.w(doc(f"Element `j` of `{n}` reads as its pattern `wf_{n} j`."))
            self.w(f"theorem wMem_read_{n} (j : Nat) (hj : j < {inst}.{n}.len) (hal : Mem.Aligned {dtl} ({inst}.{n}.ptr (j : Int)).addr) :\n"
                   f"    wMem.read {dtl} ({inst}.{n}.ptr (j : Int)).addr = some (DType.ofBits {dtl} (wf_{n} j)) := by\n"
                   f"  refine wRead _ _ _ _ hal (Nat.mod_lt _ (by positivity)) ?_\n"
                   f"  intro k hk\n"
                   f"  have hw : DType.bytes {dtl} = {w} := by first | rfl | (dsimp only [{inst}]; rfl)\n"
                   f"  rw [hw] at hk\n"
                   f"  simp only [Buf.ptr_addr, hw]\n"
                   f"  have e1 : (({inst}.{n}.base + (j : Int) * (({w} : Nat) : Int) + k - {inst}.{n}.base).toNat / {w} = j) := by omega\n"
                   f"  have e2 : (({inst}.{n}.base + (j : Int) * (({w} : Nat) : Int) + k - {inst}.{n}.base).toNat % {w} = k) := by omega\n"
                   f"  simp only [wMem]\n"
                   f"  split_ifs <;> first | (simp only [e1, e2]; done) | (exfalso; dsimp only [{inst}] at *; omega)\n")
        self.w("")
        # the proof
        zl = []
        for n in reg:
            zl.append(f"wf_{n}")
        valid = ("⟨by dsimp only [{i}]; norm_num [{i}, DType.bytes], by dsimp only [{i}]; norm_num [{i}, DType.bytes],\n"
                 "      by dsimp only [{i}]; norm_num [{i}, DType.bytes], fun _ _ => by simp [wMem]⟩").format(i=inst)
        for t in fams:
            if t.name in names or any(base_of(n) == t.name for n in names):
                dtl = self.dt_ref(t).replace("d.", inst + ".")
                w = DTYPE_BYTES.get(t.dtype if t.dtype in DTYPES else penv.get(t.dtype), 1)
                cnt = re.sub(r"\bd\.", inst + ".", self.el.emit(t.shape[0], NAT, Scope()))
                self.w(doc(f"Every element of a member of the family `{t.name}` reads as `0` (nothing else is in its storage)."))
                self.w(f"theorem wMem_read_fam_{t.name} (g j : Nat) (hg : g < {cnt}) (hv : ({inst}.{t.name} g).Valid wMem) (hj : j < ({inst}.{t.name} g).len) :\n"
                       f"    wMem.read {dtl} (({inst}.{t.name} g).ptr (j : Int)).addr = some (DType.ofBits {dtl} 0) := by\n"
                       f"  refine wRead _ _ _ _ (Buf.aligned _ hv hj) (by positivity) ?_\n"
                       f"  intro k hk\n"
                       f"  have hw : DType.bytes {dtl} = {w} := by first | rfl | (dsimp only [{inst}]; rfl)\n"
                       f"  rw [hw] at hk\n"
                       f"  simp only [Buf.ptr_addr, hw, wMem]\n"
                       f"  split_ifs <;> first | (simp [wByte]; done) | (exfalso; dsimp only [{inst}] at *; interval_cases g <;> omega)\n")
        dc = doc("**Not vacuous**: the claim covers a launch, at a memory holding the given values " + f"(`witness {s.witness[0]}`).")
        lines = ["set_option maxHeartbeats 4000000 in\nset_option maxRecDepth 100000 in\n" + dc.rstrip("\n") +
                 "\ntheorem claim_satisfiable : claim.Satisfiable := by"]
        for t in s.tensors:
            if not isinstance(t, Family):
                lines.append(f"  have hv_{t.name} : {inst}.{t.name}.Valid wMem := {valid}")
        refs = [f"(fun _ => hv_{t.name})" if t.when else f"hv_{t.name}" for t in s.tensors if not isinstance(t, Family)]
        for t in fams:
            via = el.tensors[t.via]
            hb = ["g", "hb0"] + (["hf"] if t.fwhen is not None else [])
            absent = "(exfalso; (try dsimp only [{i}] at hf); omega) | ".format(i=inst) if t.fwhen is not None else ""
            one = ("by (try dsimp only [{i}] at hb0 ⊢); first | " + absent + "(interval_cases g <;> norm_num [{i}, DType.bytes]) | "
                   "(simp [DType.bytes]; omega)").format(i=inst)
            mem_ok = ("fun " + " ".join(hb) + " => ⟨" + one + ",\n      " + one + ",\n      " + one +
                      ",\n      fun _ _ => by simp [wMem]⟩")
            head = " → ".join(self.bounds(t, self.ivars(t))[:1 + (t.fwhen is not None)])
            head = re.sub(r"\bd\.", inst + ".", head)
            lines.append(f"  have hm_{t.name} : ∀ {t.var}, {head} → ({inst}.{t.name} {t.var}).Valid wMem := {mem_ok}")
            hp = hb + (["hw"] if via.when else [])
            fits = f"hok.{via.name}_fits " + ("hw " if via.when else "") + "g hb0"
            pin = (f"(fun {' '.join(hp)} => (wMem_read_{via.name} _ ({fits}) (Buf.aligned _ hv_{via.name} ({fits}))).trans (by\n"
                   f"      (try dsimp only [{inst}] at hb0); interval_cases g <;> decide +kernel))")
            refs += [f"hm_{t.name}", pin]
        vals_t, reads = [], []
        for n in names:
            base = base_of(n)
            t = el.tensors[base]
            if isinstance(t, Family):      # a family's members hold `0` (their elements are `DType.ofBits dt 0`)
                dtl = self.dt_ref(t).replace("d.", inst + ".")
                iv = self.ivars(t)
                hs = [f"h{k}" for k in range(len(self.bounds(t, iv)))]
                vals_t.append("(fun " + " ".join(iv) + f" => DType.ofBits ({dtl}) 0)")
                fits = f"hok.{t.name}_fits {' '.join(iv + hs)}"
                reads.append(f"(fun {' '.join(iv + hs)} => wMem_read_fam_{t.name} {iv[0]} _ h0 (hm_{t.name} {iv[0]} {' '.join(hs[:1 + (t.fwhen is not None)])}) ({fits}))")
                continue
            dt, w, dtl = info[base]
            iv = self.ivars(t)
            hs = [f"h{k}" for k in range(len(self.bounds(t, iv)))]
            hw_ = ["hw"] if t.when else []
            args = " ".join(hw_ + iv + hs)
            idx = f"({base}Idx {inst} {' '.join(iv)})" if iv else f"({base}Idx {inst})"
            vals_t.append("(fun " + " ".join(iv) + (" " if iv else "") + f"=> DType.ofBits ({dtl}) (wf_{base} {idx}))")
            fits = f"hok.{t.name}_fits {args}"
            reads.append(f"(fun {args} => wMem_read_{base} _ ({fits}) (Buf.aligned _ hv_{t.name} ({fits})))".replace("(fun  =>", "(fun =>"))
        ac = ", ".join(["?_"] * len(assumes))
        lines.append(f"  have hok := {inst}_ok")
        lines.append(f"  refine ⟨{inst}, wMem, hok, {', '.join(refs + vals_t + reads)}, ⟨{ac}⟩⟩")
        sl = ", ".join([inst, "DType.ofBits"] + wfs)
        tacs = ["decide +kernel"]
        for lst in ([sl] + ([", ".join([sl] + self.unfold_names(True, False)), ", ".join([sl] + self.unfold_names(True))] if s.witness[2] else [])):
            tacs += [f"(intros; (try dsimp only [{inst}]); simp_all [{lst}]; done)",
                     f"(intros; (try dsimp only [{inst}]); simp_all [{lst}]; norm_num; done)",
                     f"(intros; (try dsimp only [{inst}]); norm_num [{lst}]; done)"]
        if s.witness[2]:     # a few small bounded quantifiers (a table with one entry per request): case split on the indices
            for k in (1, 2, 3):
                bs = " ".join(f"b{i} h{i}" for i in range(1, k + 1))
                hs = " ".join(f"h{i}" for i in range(1, k + 1))
                cs = " <;> ".join(f"interval_cases b{i}" for i in range(1, k + 1))
                su_ = ", ".join([sl] + self.unfold_names(True))
                tacs.append(f"(intro {bs}; (try dsimp only [{inst}] at {hs}); {cs} <;> (intros; first | (simp_all [{su_}]; done) | "
                            f"(simp_all [{su_}]; decide) | decide +kernel))")
            # a sum over a small range (a row's mean and deviation at the given values): the same case split, then the spec's defs
            # unfolded and each `Finset.range` sum written out term by term, the values by `norm_num`, what is left by `decide`
            sd = ", ".join([sl] + self.unfold_names(False, False) + ["Finset.sum_range_succ", "Finset.sum_range_zero"])
            for k in (1, 2, 3):
                bs = " ".join(f"b{i} h{i}" for i in range(1, k + 1))
                hs = " ".join(f"h{i}" for i in range(1, k + 1))
                cs = " <;> ".join(f"interval_cases b{i}" for i in range(1, k + 1))
                tacs.append(f"(intro {bs}; (try dsimp only [{inst}] at {hs}); {cs} <;> (intros; simp only [{sd}]; "
                            f"all_goals (try norm_num [{sl}]); all_goals decide))")
        lines.append("  all_goals first | " + " | ".join(tacs))
        self.w("\n".join(lines) + "\n")

    def family_instance(self, t: Family, env: dict, slot0: int) -> str:
        """An instance's family: member `g` at its own address (`slot0 + g` times `2^34`), holding exactly its tensor."""
        from .evalnp import const_eval
        count = const_eval(t.shape[0], env)
        lens = []
        for g in range(count):
            e2 = {**env, t.var: g}
            n = tensor_len(Tensor(t.name, t.dtype, t.shape[1:], None, "in", "", t.line), self.strides(t)[1:], e2)
            if n * DTYPE_BYTES[t.dtype] >= 2 ** self.shift:
                raise SpecError(f"{t.name}[{g}] needs 2^{self.shift} bytes or more", t.line)
            lens.append(n)
        if len(set(lens)) <= 1:
            ln = str(lens[0] if lens else 0)
        else:
            ln = f"([{', '.join(map(str, lens))}] : List Nat).getD {t.var} 0"
        return f"  {t.name} := fun {t.var} => ⟨({slot0} + {t.var}) * 2 ^ {self.shift}, {ln}⟩"

    def chosen_blocks(self, bl):
        from .evalnp import const_eval
        while isinstance(bl, BlocksIf):
            bl = bl.then if const_eval(bl.cond, self.cur_env) else bl.other
        return bl

    BIG_BOUND = 512

    def big_instance(self, env) -> bool:
        """Whether a `forall` of a `require` ranges over `BIG_BOUND` values or more at this instance (its proofs do not enumerate)."""
        from .evalnp import const_eval
        for c in self.spec.clauses:
            if c.kind != "require":
                continue
            for y in nodes(c.body):
                if isinstance(y, Quant) and y.kind == "forall":
                    for b in y.binders:
                        if b.bound is None:
                            continue
                        try:
                            if const_eval(b.bound, env) >= self.BIG_BOUND:
                                return True
                        except Exception:
                            pass
        return False

    def quant_plan(self, body):
        """How a `require` of the form `forall x < a, ...: (P ->)* (exists w < b: Q | R)` is introduced: the hypotheses'
        names, the bounded variables (with their bound), and whether an `exists` is left (None: another shape)."""
        names, vars_, e = [], [], body
        while True:
            if isinstance(e, Quant) and e.kind == "forall" and all(b.bound is not None for b in e.binders):
                for b in e.binders:
                    names.append(b.var)
                    if b.lo is not None:
                        names.append(f"hl_{b.var}")
                    names.append(f"hb_{b.var}")
                    vars_.append((b.var, b.bound))
                e = e.body
            elif isinstance(e, Bin) and e.op == "->":
                names.append(f"hp{len(names)}")
                e = e.b
            else:
                break
        if not names:
            return None
        has_ex = isinstance(e, Quant) and e.kind == "exists"
        if not has_ex and any(isinstance(y, Quant) and y.kind in ("exists", "sum", "prod", "max", "min") for y in nodes(e)):
            return None
        if has_ex and any(isinstance(y, Quant) and y.kind in ("sum", "prod") for y in nodes(e)):
            return None
        return (tuple(names), tuple(vars_), has_ex)

    def quant_tactic(self, iname: str, plan) -> str:
        """The non-enumerating proof of a quantified `require` at the current instance (`quant_plan`'s plan)."""
        from .evalnp import const_eval
        names, vars_, has_ex = plan
        small = []
        for v, bd in vars_:
            try:
                if const_eval(bd, self.cur_env) < 64:
                    small.append(v)
            except Exception:
                pass
        simp = (f"(try simp only [{iname}, List.getD_cons_succ, List.getD_cons_zero, Bool.false_eq_true, ↓reduceIte] at *)")
        ic = " ".join(f"(try interval_cases {v}) <;>" for v in small)
        core = f"intro {' '.join(names)}; {simp}; " + (f"{ic} {simp} <;> " if small else "")
        if has_ex:
            cands = [v for v, _ in vars_]
            alts = " | ".join(f"(refine ⟨{v}, ?_⟩ <;> omega)" for v in cands)
            return f"({core}first | {alts} | omega)"
        return f"({core}omega)"

    def ok_proof(self, iname: str, kind: tuple) -> str:
        if kind[0] == "arith":
            lets = [x.name for x in self.spec.lets if isinstance(x, Let)]
            # a `require` that calls a `def` (a proposition about the instance): the proof unfolds it
            called = {y.fn for c in self.spec.clauses if c.kind == "require" for y in nodes(c.body) if isinstance(y, Call)} | \
                     {y.id for c in self.spec.clauses if c.kind == "require" for y in nodes(c.body) if isinstance(y, Name)}
            dbl = {p.name for p in self.spec.params if p.type == "double"}
            mv = sorted({FORMAT_NAME[y.args[0].id] for c in self.spec.clauses if c.kind == "require" for y in nodes(c.body)
                         if isinstance(y, Call) and y.fn == "maxval" and isinstance(y.args[0], Name) and y.args[0].id in FORMAT_NAME})
            lets += [f"Format.{f}.maxVal" for f in mv]       # `maxval(f32)` in a `require`
            lets += [x.name for x in self.spec.lets if isinstance(x, Def) and x.name in called and
                     any(isinstance(y, Name) and y.id in dbl for y in nodes(x.body))]
            # a `double`'s value is known to the proof as a rational (`<inst>_<p>_toReal`); a `pow2` condition
            # (`∃ e, n = 2 ^ e`) is decided over `e < 64`
            doubles = [f"{iname}_{p.name}_toReal" for p in self.spec.params if p.type == "double"]
            if "f32" in used_calls(self.spec) and "f32" not in self.el.defs:
                doubles += [f"{iname}_{p.name}_f32_{k}" for p in self.spec.params if p.type == "double"
                            for k in ("toReal", "fin") if self.f32_ok.get((iname, p.name))]
            tail = " <;> decide +kernel" if len(kind) > 1 and kind[1] else ""
            if len(kind) > 2 and kind[2]:      # a `forall` require: decided by the kernel when the instance is concrete
                if getattr(self, "cur_big", False) and len(kind) > 5 and kind[5] is not None:
                    # a large instance: the quantifiers are proved for a variable index (`omega` over the host formulas),
                    # not by enumerating the range
                    return (f"by first | {self.quant_tactic(iname, kind[5])} | decide +kernel | "
                            f"(norm_num [{', '.join([iname] + lets + doubles)}]{tail} <;> decide)")
                return f"by first | decide +kernel | (norm_num [{', '.join([iname] + lets + doubles)}]{tail} <;> decide)"
            if len(kind) > 3 and kind[3] and not tail:      # a double used as a number: its finiteness is decided
                tail += " <;> decide +kernel"
            pw = ", pow2_small" if len(kind) > 1 and kind[1] else ""
            if len(kind) > 4 and kind[4]:      # an address of a tensor whose dtype is a param: `inst.t.base` is stuck for `norm_num`
                return (f"by first | (norm_num [{', '.join([iname] + lets + doubles)}{pw}]{tail}; done) | "
                        f"(simp [{iname}]; done) | decide +kernel")
            return f"by norm_num [{', '.join([iname] + lets + doubles)}{pw}]{tail}"
        if kind[0].startswith("when_"):       # `c → condition`: a premise that may fail to hold
            inner = self.ok_proof(iname, (kind[0][5:],) + kind[1:])
            return f"fun _ => {inner}" if kind[0] != "when_decide" else "by decide"
        if kind[0] == "decide":
            return "by decide"
        if kind[0] == "index":
            n, ts = kind[1], kind[2]
            idx = " ".join(f"{t}Idx" for t in ts)
            hs = " ".join(f"_" for _ in range(n))
            rt = ", Int.reduceToNat" if self.red_tonat else ""
            rt += "".join(f", {x}" for x in self.shape_lets) + self.ITE_SIMPS * self.ite_shape
            if self.has_lists:      # a `host` function or a family's lengths are lists: `List.getD [..] g 0`
                rt += ", List.getD_cons_succ, List.getD_cons_zero"
            tail = " <;> omega"
            if len(kind) > 3:      # a family: its member variable is a numeral below the count, so the lists reduce
                tail = (f" <;> (try interval_cases {kind[3]}) <;> (try simp [List.getD_cons_succ, List.getD_cons_zero] at *)"
                        " <;> omega")
            intro = f"intro {kind[4]}; intros" if len(kind) > 4 else "intros"      # a family's member variable is named
            return (f"by {intro}; simp only [{idx}, {iname}, Bool.false_eq_true, ↓reduceIte{rt}] at *{tail}" if n else
                    f"by simp only [{idx}, {iname}, Bool.false_eq_true, ↓reduceIte{rt}]{tail}")
        if kind[0] == "disj":
            t, u = kind[1], kind[2]
            fam = isinstance(u, Family)
            lst = ", List.getD_cons_succ, List.getD_cons_zero" if self.has_lists else ""
            ftail = (f" <;> (try interval_cases {u.var}) <;> (try simp [List.getD_cons_succ, List.getD_cons_zero] at *) <;> omega"
                     if fam else " <;> omega")
            def elems(x):
                k = len(x.shape) - isinstance(x, Family)
                vs = " ".join(f"i{j}" for j in range(k))
                hs = " ".join(f"h{j}" for j in range(k))
                pat = ", ".join([f"i{j}" for j in range(k)] + [f"h{j}" for j in range(k)] + ["rfl"]) if k else "rfl"
                rt = ", Int.reduceToNat" if self.red_tonat else ""
                rt += "".join(f", {y}" for y in self.shape_lets) + self.ITE_SIMPS * self.ite_shape + lst
                return (f"(by rintro _ ⟨{pat}⟩; simp only [{x.name}Idx, {iname}, Bool.false_eq_true, ↓reduceIte{rt}] at *{ftail})")
            sep = (f"(by rw [Set.disjoint_left]; intro z hz hz'; "
                   f"simp only [Buf.bytes, {iname}, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte{lst}] at "
                   f"{'*' if fam else 'hz hz'+chr(39)}{ftail})")
            pre = "fun _ => " * (bool(t.when) + bool(u.when))
            if fam:      # for every member that exists
                intro = "fun " + u.var + " " + " ".join(f"h{k}" for k in range(1 + (u.fwhen is not None))) + " => "
                return f"{pre}{intro}Buf.elems_disjoint_of _ _ {sep}\n    {elems(t)}\n    {elems(u)}"
            return f"{pre}Buf.elems_disjoint_of _ _ {sep}\n    {elems(t)}\n    {elems(u)}"
        if kind[0] == "translated":
            # the dispatcher's match on a dtype parameter (a dependent discriminant) is reduced by `dsimp`
            names = ", ".join(self.translated.ok_names())
            if len(self.translated.cfg["kernels"][0]["specs"]) > self.translated.MANY_SIGNATURES:
                # more than `MANY_SIGNATURES` (32; the largest committed spec has 32): `norm_num` with every `gen_<sig>_ok` at once exceeds the whnf heartbeat limit; unfold the
                # dispatcher first (it selects one signature), then simplify with the signature's own `_ok`
                disp, gens = self.translated.ok_names()[0], ", ".join(self.translated.ok_names()[1:])
                return (f"by\n    dsimp only [{iname}, {disp}]\n"
                        f"    norm_num [{gens}, tl.py.floordiv, Int.fdiv_eq_ediv]")
            if not self.translated.implicit:
                return f"by norm_num [{iname}, {names}, tl.py.floordiv, Int.fdiv_eq_ediv]"
            return (f"by norm_num [{iname}, {names}, tl.py.floordiv, Int.fdiv_eq_ediv] <;> dsimp only [{iname}] <;> "
                    f"norm_num [{names}, tl.py.floordiv, Int.fdiv_eq_ediv]")
        if kind[0] == "desc":
            return (f"by norm_num [TensorDesc.Valid, TensorDesc.rank, {iname}, Buf.ptr, Ptr.addr, DType.bytes, List.getLast?, "
                    "List.getD] <;> decide")
        if kind[0] == "blocks_if":
            n = len(self.chosen_blocks(self.spec.launch.blocks))
            kind = ("blocks", n)
            if n == 0:
                return "by intro s hs; simp [blockShapes] at hs"
            pat = " | ".join(["rfl"] * n)
            return (f"by\n    intro s hs\n    simp [blockShapes, {iname}] at hs\n" +
                    (f"    rcases hs with {pat}\n" if n > 1 else "    subst hs\n") +
                    "    all_goals exact tritonOk_of (by decide) (by decide)")
        if kind[0] == "blocks":
            n = kind[1]
            if n == 0:
                return "by intro s hs; simp [blockShapes] at hs"
            pat = " | ".join(["rfl"] * n)
            return ("by\n    intro s hs\n"
                    "    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs\n"
                    f"    rcases hs with {pat}\n" if n > 1 else
                    "by\n    intro s hs\n"
                    "    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs\n"
                    "    subst hs\n") + \
                f"    all_goals exact tritonOk_of (by decide) (by decide)"
        raise SpecError(f"no proof for {kind}")


def host_formula_lean(fn: HostFn, h: Host, env: dict, ins) -> str:
    """The body of a host function given by a formula, as a Lean term over `i : Nat` (the instance's params are numerals)."""
    nat = h.type == "nat"

    def go(e):
        if isinstance(e, Num) and e.value.denominator == 1 and e.value >= 0:
            return str(int(e.value))
        if isinstance(e, Name) and e.id == fn.var:
            return "i" if nat else "(i : ℤ)"
        if isinstance(e, Name) and e.id in env and isinstance(env[e.id], int) and not isinstance(env[e.id], bool):
            v = env[e.id]
            return f"({v} : ℤ)" if v < 0 else str(v)
        if isinstance(e, Bin) and e.op in ("+", "*", "//", "%") or isinstance(e, Bin) and e.op == "-" and not nat:
            op = {"//": "/"}.get(e.op, e.op)
            return f"({go(e.a)} {op} {go(e.b)})"
        if isinstance(e, Call) and e.fn in ("min", "max") and len(e.args) == 2:
            return f"({e.fn} {go(e.args[0])} {go(e.args[1])})"
        raise SpecError(f"instance {ins.name}: the host function {h.name} by a formula: numbers, `{fn.var}`, the instance's "
                        "integer params, `+ * // %` (`-` for an integer function) and min/max", getattr(e, "line", ins.line))
    return go(fn.body)


def lean_value(p: Param, v) -> str:
    """An instance's value of parameter `p`, as a Lean term."""
    if p.type == "bool":
        return "true" if v else "false"
    if p.type == "dtype":
        return f"DType.{v}"
    if p.type == "double":
        import struct
        return f"FloatV.ofPat 0x{struct.unpack('>Q', struct.pack('>d', v))[0]:016X}"
    return f"({v})" if p.type in INT_PARAMS and v < 0 else str(v)


def tensor_len(t: Tensor, strides, env) -> int:
    """The elements a storage needs to hold the tensor: its largest index plus one."""
    from .evalnp import const_eval
    dims = [const_eval(x, env) for x in t.shape]
    if any(dd == 0 for dd in dims):
        return 0
    return sum((dd - 1) * const_eval(st, env) for dd, st in zip(dims, strides)) + 1


def rename_lean_keywords(spec: Spec) -> Spec:
    """A tensor, param or def argument named like a Lean keyword (`do`) is `do_` in the claim (as the translation's
    binders)."""
    import copy
    from .translated import LEAN_KEYWORDS
    spec = copy.deepcopy(spec)
    bad = {t.name for t in spec.tensors} | {p.name for p in spec.params}
    bad = {n for n in bad if n in LEAN_KEYWORDS}
    if not bad:
        return spec
    for x in nodes(spec):
        for attr in ("id", "tensor", "name", "var"):
            if isinstance(getattr(x, attr, None), str) and getattr(x, attr) in bad and not isinstance(x, (Clause,)):
                setattr(x, attr, getattr(x, attr) + "_")
        if isinstance(x, Instance):
            x.values = {(k + "_" if k in bad else k): v for k, v in x.values.items()}
    spec.gens = {(k + "_" if k in bad else k): v for k, v in spec.gens.items()}
    return spec


RESERVED = {"d", "e", "init", "fin", "q_dev", "Nat", "Int", "Fin", "Finset", "Real", "Set",
            "Bool", "Prop", "Type", "Sort", "min", "max", "abs", "id", "True", "False", "Mem", "Inst", "Buf", "Sum"}


def check_names(spec: Spec):
    """A name the spec chooses for something that appears free in the generated Lean beside the generator's own binders
    (`d`, `init`, `fin`, the set variable `e` of the `writes` sets and of `pow2`, `z` of the frame, the index variables
    `i0 ...`, `{k}_` of a `max`/`min`) must not be one of them: Lean would let the generator's binder capture it
    silently. Rejected: bound variables, tensors, `let`s, `def`s and their arguments (a param is always written
    `d.<name>`, so it cannot be captured)."""
    from .translated import LEAN_KEYWORDS
    uses_e = bool(spec.writes) or "pow2" in used_calls(spec)
    pow2s = [x for x in nodes(spec) if isinstance(x, Call) and x.fn == "pow2"]
    user = {x.name for x in nodes(spec) if isinstance(x, (Tensor, Def, Let))}

    def fail(n, what, line):
        raise SpecError(f"{what} {n!r} is a reserved name (the generated Lean binds it itself): reserved are "
                        f"{', '.join(sorted(RESERVED))}, `i0`/`j0`/`h0`..., a name ending in `_init`, Lean's keywords, "
                        "for a bound variable also a name ending in `_` or one whose `<name>_` is a tensor or def, and "
                        "`z` for a tensor of a spec with `writes`; choose another", line)

    def common(n):
        return (n in RESERVED and n != "e") or n in LEAN_KEYWORDS or bool(re.fullmatch(r"[ijh][0-9]+|.*_init", n))

    if "specnorm" in used_calls(spec):          # the helper defs of `specnorm`
        for x in nodes(spec):
            if isinstance(x, (Def, Let, Tensor)) and x.name in ("colNorm", "specNorm"):
                fail(x.name, "the name", x.line)
    if spec.gens:           # a `gen` hint is evaluated with `np`, `rng`, `shape` and the params, hosts and tensors by name
        for x in [*spec.params, *spec.hosts, *[t for t in spec.tensors]]:
            if x.name in ("np", "rng", "shape"):
                fail(x.name, "the name", x.line)
    for c in spec.clauses:      # a clause is a field of the claim's `Pre` / `Post` structure, named as written
        if c.name in LEAN_KEYWORDS:
            raise SpecError(f"the clause name {c.name!r} is a Lean keyword (it names a structure field); choose another",
                            c.line)
    for h in spec.hosts:
        if common(h.name) or h.name == "e" and uses_e:
            fail(h.name, "the host function", h.line)
    # `e` encloses the user's expressions inside a `writes` set and a `pow2` argument
    for x in [*spec.writes, *pow2s]:
        for y in nodes(x):
            if isinstance(y, Binder) and y.var == "e":
                fail("e", "the bound variable", y.line)
    for x in nodes(spec):
        if isinstance(x, Binder):
            if common(x.var) or x.var.endswith("_") or x.var + "_" in user:
                fail(x.var, "the bound variable", x.line)
        elif isinstance(x, (Def, Let)):
            if common(x.name) or x.name == "e" and uses_e:
                fail(x.name, "the def" if isinstance(x, Def) else "the let", x.line)
            for a, _ in getattr(x, "args", []):
                if common(a) or a == "e" and any(isinstance(y, Call) and y.fn == "pow2" for y in nodes(x.body)):
                    fail(a, "the argument", x.line)
        elif isinstance(x, Family):
            if common(x.var) or x.var.endswith("_") or x.var == "e":
                fail(x.var, "the member variable", x.line)
        if isinstance(x, Tensor):
            kw = x.name in LEAN_KEYWORDS      # renamed `do_`
            if not kw and (common(x.name) or x.name == "e" and uses_e or x.name == "z" and spec.writes):
                fail(x.name, "the tensor", x.line)


def emit(spec: Spec, model_text: str, spec_file: str = "spec.tvs", translated=None) -> str:
    """The claim of `spec`. An `extra` tensor (passed only to the Python call) is not part of it."""
    import dataclasses
    check_names(spec)
    spec = rename_lean_keywords(spec)
    extra = {t.name for t in spec.tensors if t.role == "extra"}
    if extra:
        for a in spec.launch.args if spec.launch else []:
            if isinstance(a, Name) and a.id in extra:
                raise SpecError(f"{a.id} is `extra` (Python only): it cannot be a model argument",
                                spec.launch.line)
        spec = dataclasses.replace(spec, tensors=[t for t in spec.tensors if t.role != "extra"])
    return Emitter(spec, model_text, spec_file, translated).run()
