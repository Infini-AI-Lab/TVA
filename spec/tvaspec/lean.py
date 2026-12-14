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

from dataclasses import dataclass, field
from fractions import Fraction

from .syntax import (FLOAT_DTYPES, Bin, Binder, Call, Clause, Def, Expr, If, Inf, Let, Name, Num,
                     Quant, Read, Spec, SpecError, Tensor, Un, Writes)

NAT, INT, REAL, PROP = "nat", "int", "real", "prop"
NUMERIC = (NAT, INT, REAL)
LEAN_TY = {NAT: "Nat", INT: "ℤ", REAL: "ℝ", PROP: "Prop"}
VAL_TY = {"i1": "Bool", "i8": "I8", "i16": "I16", "i32": "I32", "i64": "I64", "u8": "U8",
          "u16": "U16", "u32": "U32", "u64": "U64", "f16": "F16", "bf16": "BF16", "f32": "F32",
          "f64": "F64", "f8e5": "F8E5", "f8e4nv": "F8E4"}
INT_WIDTH = {"int32": 31, "int64": 63}
WRAP_BITS = {"i8": (8, True), "i16": (16, True), "i32": (32, True), "i64": (64, True),
             "u8": (8, False), "u16": (16, False), "u32": (32, False), "u64": (64, False)}
FORMAT_NAME = {"f16": "binary16", "bf16": "bfloat16", "f32": "binary32", "f64": "binary64",
               "f8e5": "e5m2", "f8e4nv": "e4m3"}
DTYPE_BYTES = {"i1": 1, "i8": 1, "u8": 1, "f8e5": 1, "f8e4nv": 1, "i16": 2, "u16": 2, "f16": 2,
               "bf16": 2, "i32": 4, "u32": 4, "f32": 4, "i64": 8, "u64": 8, "f64": 8}      # an argument of this type lies in [0, 2^w)
ARITH_FUNS = {"exp": "Real.exp", "log": "Real.log", "sqrt": "Real.sqrt"}
FLOAT_OPS = {"fadd": ("FloatV.add", 2), "fsub": ("FloatV.sub", 2), "fmul": ("FloatV.mul", 2),
             "fdiv": ("FloatV.div", 2), "ffma": ("FloatV.fma", 3), "fneg": ("FloatV.neg", 1)}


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
    if is_fval(t):
        return REAL
    if is_val(t):
        return INT
    return None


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
        self.defs: dict[str, DefInfo] = {}
        self.guards: list[list[str]] = []
        for p in spec.params:
            if p.name in self.tensors:
                raise SpecError(f"{p.name!r} is both a parameter and a tensor", p.line)

    # ------------------------------------------------------------------ types
    def param_type(self, name: str):
        p = self.params[name]
        if p.type in ("int32", "int64", "nat", "const"):
            return NAT
        if p.type == "int":
            return INT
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
                return sc.vars[e.id]
            if e.id in self.params:
                return self.param_type(e.id)
            if e.id in self.defs and self.defs[e.id].is_let:
                return self.defs[e.id].type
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
                raise SpecError("an exponent is a natural number, or an integer literal", e.line)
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
            return INT if (e.kind == "sum" and t == NAT and False) else t
        raise SpecError(f"cannot type {e}", getattr(e, "line", None))

    def const_int(self, e: Expr):
        if isinstance(e, Num) and e.value.denominator == 1:
            return int(e.value)
        if isinstance(e, Un) and e.op == "-" and isinstance(e.a, Num) and e.a.value.denominator == 1:
            return -int(e.a.value)
        return None

    def infer_call(self, e: Call, sc: Scope):
        f = e.fn
        if f in ARITH_FUNS:
            self.nargs(e, 1)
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
            if not all(is_fval(t) for t in ts) or len({t[1] for t in ts}) != 1:
                raise SpecError(f"`{f}` takes float elements of one dtype", e.line)
            return ts[0]
        if f == "cvt":
            self.nargs(e, 2)
            if not isinstance(e.args[0], Name) or e.args[0].id not in FLOAT_DTYPES:
                raise SpecError("`cvt(dtype, x)`: the first argument is a float dtype", e.line)
            return ("val", e.args[0].id)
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

    def nargs(self, e: Call, n: int):
        if len(e.args) != n:
            raise SpecError(f"`{e.fn}` takes {n} argument(s)", e.line)

    def tensor(self, e: Read) -> Tensor:
        t = self.tensors.get(e.tensor)
        if t is None:
            raise SpecError(f"unknown tensor {e.tensor!r}", e.line)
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
                REAL if b.dtype == "real" else ("val", b.dtype))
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
                return self.coerce(e.id, t, want, e.line)
            if e.id in self.params:
                return self.coerce(f"{sc.params_via}.{e.id}", t, want, e.line)
            info = self.defs[e.id]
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
        for b in reversed(e.binders):
            bound = self.emit(b.bound, NAT, sc)
            if e.kind == "sum":
                s = f"∑ {b.var} ∈ Finset.range {paren(bound)}, {paren(s)}"
            else:
                op = "⨆" if e.kind == "max" else "⨅"
                s = f"{op} {b.var}_ : Fin {paren(bound)}, (fun {b.var} : Nat => {paren(s)}) {b.var}_.val"
        if bound_g:
            gs = conj(bound_g)
            for b in reversed(e.binders):
                gs = f"∀ {b.var}, {b.var} < {paren(self.emit(b.bound, NAT, sc))} → {paren(gs)}"
            g.append(gs)
        return self.coerce(s, n, want, e.line)

    def emit_call(self, e: Call, t, want, sc: Scope) -> str:
        f = e.fn
        if f in ARITH_FUNS:
            return self.coerce(f"{ARITH_FUNS[f]} {paren(self.emit(e.args[0], REAL, sc))}", REAL,
                               want, e.line)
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
            return self.coerce(f"{fn} {args}", t, want, e.line)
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
        if f == "cvt":
            x = self.emit(e.args[1], None, sc)
            if not is_fval(self.infer(e.args[1], sc)):
                raise SpecError("`cvt` converts a float element", e.line)
            return self.coerce(f"({paren(x)}.cvt : {VAL_TY[t[1]]})", t, want, e.line)
        info = self.defs[f]
        args = []
        for a, (_, aty) in zip(e.args, info.args):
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
            for b in reversed(e.binders):
                if b.bound is None:
                    ty = "ℝ" if b.dtype == "real" else VAL_TY[b.dtype]
                    body = f"∃ {b.var} : {ty}, {body}"
                    continue
                bound = self.emit(b.bound, NAT, sc)
                if e.kind == "forall":
                    body = f"∀ {b.var}, {b.var} < {paren(bound)} → {body}"
                else:
                    body = f"∃ {b.var}, {b.var} < {paren(bound)} ∧ {paren(body)}"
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
            if e.op in ("==", "!=") and is_val(ta) and ta == tb:
                op = "=" if e.op == "==" else "≠"
                return f"{cmp_side(self.emit(e.a, ta, sc))} {op} {cmp_side(self.emit(e.b, tb, sc))}"
            na, nb = numeric(ta), numeric(tb)
            if na is None or nb is None:
                raise SpecError(f"`{e.op}` compares numbers", e.line)
            j = join(na, nb)
            op = {"==": "=", "!=": "≠", "<": "<", "<=": "≤", ">": ">", ">=": "≥"}[e.op]
            return f"{cmp_side(self.emit(e.a, j, sc))} {op} {cmp_side(self.emit(e.b, j, sc))}"
        if isinstance(e, Call):
            f = e.fn
            if f in ("finite", "isnan", "isinf"):
                x = e.args[0]
                tx = self.infer(x, sc)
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


def guard_when(t: Tensor, stmt: str) -> str:
    """A statement about a tensor passed only `when` a flag holds: it holds when the flag does."""
    return f"d.{t.when} = true → {stmt}" if t.when else stmt


class Emitter:
    def __init__(self, spec: Spec, model_text: str, spec_file: str = "spec.tvs", translated=None):
        self.spec = spec
        self.model_text = model_text
        self.translated = translated    # a `translated.Translated`: the model is the kernel's translation
        self.spec_file = spec_file
        self.el = Elab(spec)
        self.out: list[str] = []
        self.auto: list[tuple[str, str, str]] = []     # (name, statement, doc) of Inst.ok

    def w(self, s: str = ""):
        self.out.append(s)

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
        body += ["", f"This file is generated by `tva-spec lean` from `{self.spec_file}`; the spec is "
                 "the source, and this file is its meaning (`spec/README.md`)."]
        self.w("/-!\n" + "\n".join(body) + "\n-/\n")

    def inst(self):
        s = self.spec
        self.w(doc(f"What the host chooses: one launch of `{s.launch.kernel}`."))
        self.w("structure Inst where")
        for p in s.params:
            ty = "Nat" if p.type in ("int32", "int64", "nat", "const") else \
                "ℤ" if p.type == "int" else "Bool" if p.type == "bool" else VAL_TY[p.type]
            what = {"int32": "an `int32` argument", "int64": "an `int64` argument",
                    "const": "a `tl.constexpr`", "nat": "a natural number",
                    "int": "an integer (a `tl.constexpr` that may be negative)",
                    "bool": "a flag (a `tl.constexpr` or the host's choice of an optional argument)"}.get(p.type, f"a `{p.type}` scalar")
            self.w(doc(f"`{p.name}`, {what}" + (f": {p.doc}" if p.doc else "."), "  ").rstrip("\n"))
            self.w(f"  {p.name} : {ty}")
        for t in s.tensors:
            role = {"in": "input", "out": "output", "inout": "input and output"}[t.role]
            self.w(doc(f"The storage of `{t.name}` (`{t.dtype}`, {role})" +
                       (f": {t.doc}" if t.doc else "."), "  ").rstrip("\n"))
            self.w(f"  {t.name} : Buf .{t.dtype}")
        self.w("")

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
                val = el.emit(item.value, t, sc)
                el.defs[item.name] = DefInfo(item.name, t, [], [], False, True)
                nc = "noncomputable " if t == REAL else ""
                self.w(doc(item.doc or f"`{item.name}`."))
                self.w(f"{nc}def {item.name} (d : Inst) : {LEAN_TY[t]} := {val}\n")
            else:
                self.emit_def(item)

    def emit_def(self, item: Def):
        el = self.el
        if item.type not in (NAT, INT, REAL, PROP):
            raise SpecError("a def returns nat, int, real or prop", item.line)
        for a, at in item.args:
            if at not in (NAT, INT, REAL):
                raise SpecError("a def's arguments are nat, int or real", item.line)
        sc = Scope({a: at for a, at in item.args}, tensors=True)
        tens = decl_order(tensors_used(item.body, el, []), el)
        # emit the body, collecting the finiteness it needs
        el.guards.append([])
        body = el.emit(item.body, item.type, sc)
        g = el.guards.pop()
        el.defs[item.name] = DefInfo(item.name, item.type, item.args, tens, bool(g), False)
        binders = ["(d : Inst)"] + [f"({n} : {self.val_fn_type(n)})" for n in tens] + \
                  [f"({a} : {LEAN_TY[at]})" for a, at in item.args]
        nc = "noncomputable " if item.type == REAL else ""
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
        return " → ".join(["Nat"] * len(t.shape) + [VAL_TY[t.dtype]])

    def strides(self, t: Tensor) -> list[Expr]:
        return t.strides if t.strides is not None else default_strides(t)

    def layouts(self):
        el, sc = self.el, Scope()
        for t in self.spec.tensors:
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

    def idx_call(self, t: Tensor, ivars: list[str]) -> str:
        return " ".join([f"{t.name}Idx d"] + ivars)

    def bounds(self, t: Tensor, ivars: list[str]) -> list[str]:
        sc = Scope()
        return [f"{v} < {paren(self.el.emit(n, NAT, sc))}" for v, n in zip(ivars, t.shape)]

    def exists_index(self, t: Tensor, body: str) -> str:
        ivars = [f"i{k}" for k in range(len(t.shape))]
        if not ivars:
            return body
        return f"∃ {' '.join(ivars)}, {conj(self.bounds(t, ivars) + [body])}"

    def forall_index(self, t: Tensor, body: str, ivars: list[str] | None = None) -> str:
        ivars = ivars or [f"i{k}" for k in range(len(t.shape))]
        if not ivars:
            return body
        return f"∀ {' '.join(ivars)}, " + " → ".join(self.bounds(t, ivars) + [body])

    def written_tensors(self) -> list[Tensor]:
        out = [t for t in self.spec.tensors if t.role in ("out", "inout")]
        for t in out:
            if t.when:
                raise SpecError(f"{t.name}: an output cannot be passed only `when` a flag holds", t.line)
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
            if p.type in INT_WIDTH:
                fields.append((f"{p.name}_{p.type}", f"d.{p.name} < 2 ^ {INT_WIDTH[p.type]}",
                               f"`{p.name}` is an `{p.type}` argument (auto)."))
                kinds[fields[-1][0]] = ("arith",)
        for c in s.clauses:
            if c.kind == "require":
                fields.append((c.name, el.emit_prop(c.body, sc), c.doc))
                kinds[c.name] = ("arith",)
        if self.translated:
            fields.append(("translated", f"{self.translated.ok_names()[0]} {' '.join(self.model_args())}",
                           "Triton compiles the kernel at this launch's signature: the translation's range "
                           "assumptions hold (each symbolic `tl.constexpr` integer fits the dtype Triton builds it "
                           "in; Triton rejects the launch otherwise) (auto)."))
            kinds["translated"] = ("translated",)
        for t in s.tensors:
            ivars = [f"i{k}" for k in range(len(t.shape))]
            fields.append((f"{t.name}_fits",
                           guard_when(t, self.forall_index(t, f"{self.idx_call(t, ivars)} < d.{t.name}.len")),
                           f"`{t.name}`'s storage holds every element of the tensor (auto)."))
            kinds[fields[-1][0]] = ("index", len(t.shape), [t.name])
        for t in written:
            if t.strides is not None and len(t.shape) > 1:
                iv = [f"i{k}" for k in range(len(t.shape))]
                jv = [f"j{k}" for k in range(len(t.shape))]
                body = " → ".join(self.bounds(t, iv) + self.bounds(t, jv) + [
                    f"{self.idx_call(t, iv)} = {self.idx_call(t, jv)}",
                    conj([f"{a} = {b}" for a, b in zip(iv, jv)])])
                fields.append((f"{t.name}_inj", f"∀ {' '.join(iv + jv)}, {body}",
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
                fields.append((f"{t.name}_{u.name}_disj",
                               guard_when(u, f"Disjoint (d.{t.name}.elems ({t.name}Elems d)) (d.{u.name}.elems ({u.name}Elems d))"),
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
        fields.append(("blocks", "∀ s ∈ blockShapes d, s.TritonOk",
                       "Every block shape is a power of two in each dimension, with at most `2^20` "
                       "elements (Triton's rule; auto)."))
        kinds["blocks"] = ("blocks", len(s.launch.blocks))
        seen = set()
        for n, _, _ in fields:
            if n in seen:
                raise SpecError(f"two conditions are named {n!r}")
            seen.add(n)
        self.ok_fields = fields
        # blockShapes before Inst.ok, which mentions it
        shapes = ", ".join("[" + ", ".join(el.emit(x, NAT, sc) for x in b) + "]"
                           for b in s.launch.blocks)
        self.w(doc("The shapes of the source's block values (`tl.arange`, loaded tiles, "
                   "accumulators, ...)."))
        self.w(f"def blockShapes (d : Inst) : List Shape := [{shapes}]\n")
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
        args = []
        for a in L.args:
            if isinstance(a, If) and isinstance(a.cond, Name) and a.cond.id in el.params and \
                    isinstance(a.then, Call) and a.then.fn == "some" and \
                    isinstance(a.other, Name) and a.other.id == "none":
                args.append(f"(if d.{a.cond.id} then some (d.{a.then.args[0].id}.ptr 0) else none)")
            elif isinstance(a, Name) and a.id == "none":
                args.append("none")
            elif isinstance(a, Call) and a.fn == "some" and len(a.args) == 1 and \
                    isinstance(a.args[0], Name) and a.args[0].id in el.tensors:
                args.append(f"(some (d.{a.args[0].id}.ptr 0))")
            elif isinstance(a, Name) and a.id in el.tensors:
                args.append(f"(d.{a.id}.ptr 0)")
            elif isinstance(a, Name) and a.id in el.params:
                p = el.params[a.id]
                if p.type in INT_WIDTH:
                    args.append(f"(IntV.ofNat d.{p.name})")
                else:
                    args.append(f"d.{p.name}")
            elif isinstance(a, Call) and a.fn in ("int32", "int64"):
                args.append(f"(IntV.ofNat {paren(el.emit(a.args[0], NAT, sc))})")
            else:
                args.append(paren(el.emit(a, None, sc)))
        if self.translated:
            args = [a for i, a in enumerate(args) if i in self.translated.model_pos]
        return args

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
            ivars = [f"i{k}" for k in range(len(t.shape))]
            app = " ".join([n] + ivars)
            body = f"{m}.read .{t.dtype} (d.{t.name}.ptr ({self.idx_call(t, ivars)})).addr = some ({app})"
            out.append(guard_when(t, self.forall_index(t, body)))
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
        valid = [paren(guard_when(t, f"d.{t.name}.Valid init")) if t.when else f"d.{t.name}.Valid init"
                 for t in s.tensors]
        if assumes:
            names: list[str] = []
            for c in assumes:
                tensors_used(c.body, el, names)
            names = [n for n in names if not n.endswith("_init")]
            self.clause_struct("assume", "Assumes", assumes, names,
                               "What the initial values satisfy (the spec's `assume` clauses).")
            ex = f"∃ {self.binders(names)},\n      " + " ∧\n      ".join(
                [paren(r) for r in self.reads(names, "init")] + [f"Assumes d {' '.join(names)}"])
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
                parts.append(f"d.{t.name}.elems ({t.name}Elems d)")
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
                conds = [f"{b.var} < {paren(el.emit(b.bound, NAT, Scope()))}" for b in wr.binders]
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
            parts.append(f"d.{t.name}.elems ({' '.join([name, 'd'] + use_all)})")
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
        from .evalnp import const_eval
        self.w("/-! ## Covered launches -/\n")
        self.w(doc("A memory in which every byte is present (and `0`)."))
        self.w("def testMem : Mem := fun _ => some 0\n")
        self.w(doc("A dimension that is `2^e` for some `e < 64` is a power of two."))
        self.w("theorem pow2_of_lt {k : Nat} (h : ∃ e, e < 64 ∧ k = 2 ^ e) : ∃ e, k = 2 ^ e :=\n"
               "  let ⟨e, _, he⟩ := h; ⟨e, he⟩\n")
        self.w(doc("A shape whose dimensions are each `2^e` (`e < 64`) with at most `2^20` elements is "
                   "one Triton accepts."))
        self.w("theorem tritonOk_of {s : Shape} (h : ∀ k ∈ s, ∃ e, e < 64 ∧ k = 2 ^ e) "
               "(h2 : s.prod ≤ 2 ^ 20) :\n    s.TritonOk :=\n  ⟨fun k hk => pow2_of_lt (h k hk), h2⟩\n")
        for k, ins in enumerate(s.instances):
            vals = dict(ins.values)
            missing = [p.name for p in s.params if p.name not in vals]
            if missing:
                raise SpecError(f"instance {ins.name} gives no value to {missing}", ins.line)
            env = {p.name: const_eval(vals[p.name], {}) for p in s.params}
            fields = []
            for j, t in enumerate(s.tensors):
                n = tensor_len(t, self.strides(t), env)
                if n * DTYPE_BYTES[t.dtype] >= 2 ** 34:
                    raise SpecError(f"instance {ins.name}: {t.name} needs 2^34 bytes or more", ins.line)
                fields.append(f"  {t.name} := ⟨{j + 1} * 2 ^ 34, {n}⟩")
            pf = [f"  {p.name} := {('true' if env[p.name] else 'false') if p.type == 'bool' else env[p.name]}"
                  for p in s.params]
            iname = f"inst_{ins.name}"
            self.w(doc((ins.doc + ": " if ins.doc else f"The launch `{ins.name}`: ") +
                       "each storage at its own address, holding exactly its tensor."))
            self.w(f"def {iname} : Inst where\n" + "\n".join(pf + fields) + "\n")
            self.w(doc(f"`{iname}` is covered."))
            self.w(f"theorem {iname}_ok : {iname}.ok where")
            for name, _, _ in self.ok_fields:
                self.w(f"  {name} := {self.ok_proof(iname, self.ok_kinds[name])}")
            self.w("")
        first = f"inst_{s.instances[0].name}"
        if any(c.kind == "assume" for c in s.clauses):
            self.w("-- The spec has `assume` clauses: `claim_satisfiable` needs initial values that\n"
                   "-- meet them, which `tva-spec` does not construct.\n")
            return
        valid = ("⟨by norm_num [{i}], by norm_num [{i}, DType.bytes], by norm_num [{i}, DType.bytes],\n"
                 "      fun _ _ => by simp [testMem]⟩").format(i=first)
        parts = " ".join(["?_"] * len(s.tensors))
        self.w(doc("**Not vacuous**: the claim covers a launch."))
        self.w(f"theorem claim_satisfiable : claim.Satisfiable := by\n"
               f"  refine ⟨{first}, testMem, {first}_ok, {'⟨' + ', '.join(['?_'] * len(s.tensors)) + '⟩' if len(s.tensors) > 1 else '?_'}⟩\n"
               f"  all_goals exact {valid}\n")
        del parts

    def ok_proof(self, iname: str, kind: tuple) -> str:
        if kind[0] == "arith":
            lets = [x.name for x in self.spec.lets if isinstance(x, Let)]
            return f"by norm_num [{', '.join([iname] + lets)}]"
        if kind[0] == "index":
            n, ts = kind[1], kind[2]
            idx = " ".join(f"{t}Idx" for t in ts)
            hs = " ".join(f"_" for _ in range(n))
            return (f"by intros; simp only [{idx}, {iname}] at *; omega" if n else
                    f"by simp only [{idx}, {iname}]; omega")
        if kind[0] == "disj":
            t, u = kind[1], kind[2]
            def elems(x):
                k = len(x.shape)
                vs = " ".join(f"i{j}" for j in range(k))
                hs = " ".join(f"h{j}" for j in range(k))
                pat = ", ".join([f"i{j}" for j in range(k)] + [f"h{j}" for j in range(k)] + ["rfl"]) if k else "rfl"
                return (f"(by rintro _ ⟨{pat}⟩; simp only [{x.name}Idx, {iname}] at *; omega)")
            sep = (f"(by rw [Set.disjoint_left]; intro z hz hz'; "
                   f"simp only [Buf.bytes, {iname}, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)")
            pre = "fun _ => " if u.when else ""
            return f"{pre}Buf.elems_disjoint_of _ _ {sep}\n    {elems(t)}\n    {elems(u)}"
        if kind[0] == "translated":
            return f"by norm_num [{', '.join([iname] + self.translated.ok_names())}]"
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


def tensor_len(t: Tensor, strides, env) -> int:
    """The elements a storage needs to hold the tensor: its largest index plus one."""
    from .evalnp import const_eval
    dims = [const_eval(x, env) for x in t.shape]
    if any(dd == 0 for dd in dims):
        return 0
    return sum((dd - 1) * const_eval(st, env) for dd, st in zip(dims, strides)) + 1


def emit(spec: Spec, model_text: str, spec_file: str = "spec.tvs", translated=None) -> str:
    """The claim of `spec`. An `extra` tensor (passed only to the Python call) is not part of it."""
    import dataclasses
    extra = {t.name for t in spec.tensors if t.role == "extra"}
    if extra:
        for a in spec.launch.args if spec.launch else []:
            if isinstance(a, Name) and a.id in extra:
                raise SpecError(f"{a.id} is `extra` (Python only): it cannot be a model argument",
                                spec.launch.line)
        spec = dataclasses.replace(spec, tensors=[t for t in spec.tensors if t.role != "extra"])
    return Emitter(spec, model_text, spec_file, translated).run()
