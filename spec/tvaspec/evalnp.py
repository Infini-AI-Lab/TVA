"""Evaluating a spec on concrete values: the instance's parameters and the tensors' elements.

The meaning is the Lean translation's (`tvaspec.lean`), computed with numpy:

* numbers are exact for integers (int64) and float64 for reals; Lean's total operations are kept:
  `x / 0 = 0`, `n // 0 = 0`, `n % 0 = n`, `log 0 = 0`, `log x = log |x|`, `sqrt x = 0` below `0`,
  `max`/`min` over an empty range `= 0`;
* a float element used as a number carries its finiteness (`ok`); a comparison holds only where
  the elements it uses are finite (the guard of `tvaspec.lean`);
* float elements compare with `==` up to NaN payload, bit for bit otherwise (`-0 != +0`);
* `exists s in real: ...` is decided when `s` enters linearly (`|A + B*s| <= T`, `A + B*s <= T`,
  in conjunctions, implications from `s`-free premises and `forall`): the set of `s` is an
  interval, intersected over the constraints;
* a real comparison `a <= b` allows a relative slack of `1e-12` (float64 rounding of the exact
  value; every tolerance TVA states is far above it).

Bound variables are numpy axes: the variable bound `k`-th (outermost first) is axis `-(k+1)`, so
arrays broadcast from the right.

`const_eval(e, env)`: an expression over the parameters only, exactly (Python ints, Fractions).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .syntax import (FLOAT_DTYPES, Bin, Call, Def, Expr, If, Inf, Let, Name, Num, Quant, Read,
                     SpecError, Un)

SLACK = 1e-12
# (precision p, smallest normal exponent, largest finite value, has infinities)
FORMATS = {"f64": (53, -1022, float(np.finfo(np.float64).max), True),
           "f32": (24, -126, float(np.finfo(np.float32).max), True),
           "f16": (11, -14, 65504.0, True),
           "bf16": (8, -126, float.fromhex("0x1.fep127"), True),
           "f8e5": (3, -14, 57344.0, True),
           "f8e4nv": (4, -6, 448.0, False)}


def round_to(fmt: str, x: np.ndarray) -> np.ndarray:
    """Round float64 values to `fmt`, to nearest even (IEEE); overflow gives an infinity (NaN
    for a format without one)."""
    p, emin, fmax, has_inf = FORMATS[fmt]
    x = np.asarray(x, dtype=np.float64)
    if fmt == "f64":
        return x.copy()
    out = x.copy()
    fin = np.isfinite(x) & (x != 0)
    m, e = np.frexp(np.where(fin, x, 1.0))          # x = m * 2^e, 0.5 <= |m| < 1
    q = np.maximum(e - p, emin - p + 1).astype(np.float64)
    y = np.rint(np.where(fin, x, 0.0) * np.exp2(-q)) * np.exp2(q)
    y = np.where(y == 0, np.copysign(0.0, x), y)
    big = np.abs(y) > fmax
    y = np.where(big, np.copysign(np.inf, x) if has_inf else np.nan, y)
    out = np.where(fin, y, out)
    return out


@dataclass
class V:
    """A value over the bound variables: `a` (broadcastable), its type, and for numbers the
    finiteness of the float elements it uses (`ok`)."""
    a: np.ndarray
    t: object            # "nat" "int" "real" "prop" or ("val", dtype)
    ok: np.ndarray | bool = True
    raw: np.ndarray | None = None     # an element's bit pattern, when read from memory


@dataclass
class Affine:
    """`c0 + c1 * s` for the real variable `s` of an `exists s in real`."""
    c0: np.ndarray
    c1: np.ndarray
    ok: np.ndarray | bool = True


@dataclass
class Interval:
    """The values of `s` for which a proposition holds: `[lo, hi]` (empty when `lo > hi`)."""
    lo: np.ndarray
    hi: np.ndarray


class Unsupported(Exception):
    pass


def _all(a, axis):
    return np.all(a, axis=axis)


class Evaluator:
    def __init__(self, spec, params: dict, values: dict | None = None, strides: dict | None = None,
                 raw: dict | None = None):
        """`params`: name -> number; `values`: value function name (`t`, `t_init`) -> flat storage
        array (float64 for float dtypes, int64 for integer ones); `strides`: tensor -> list."""
        self.spec = spec
        self.params = params
        self.values = values or {}
        self.strides = strides or {}
        self.raw = raw or {}
        self.tensors = {t.name: t for t in spec.tensors}
        self.defs = {d.name: d for d in spec.lets}
        self.depth = 0
        self.real_var: str | None = None
        self.stats: dict = {}
        self.clause = None
        self.oob = 0
        self.cover: dict = {}     # (clause, line, branch) -> how many evaluations took it

    # ------------------------------------------------------------------ helpers
    def bind_axis(self, n: int) -> np.ndarray:
        a = np.arange(n, dtype=np.int64)
        return a.reshape((n,) + (1,) * self.depth)

    def reduce_axis(self, arr, red, empty):
        """Reduce the newest variable's axis (position -(depth+1) after binding)."""
        arr = np.asarray(arr)
        ax = arr.ndim - (self.depth + 1)
        if ax < 0 or arr.ndim < self.depth + 1:
            return None
        return red(arr, axis=ax)

    # ------------------------------------------------------------------ numbers
    def num(self, e: Expr, env: dict) -> V:
        if isinstance(e, Num):
            v = e.value
            if v.denominator == 1:
                return V(int(v), "nat" if v >= 0 else "int")
            return V(np.float64(float(v)), "real")
        if isinstance(e, Name):
            if e.id in env:
                return env[e.id]
            if e.id in self.params:
                p = next((p for p in self.spec.params if p.name == e.id), None)
                val = self.params[e.id]
                if p is None:          # a `let` over the parameters, already evaluated
                    if isinstance(val, Fraction):
                        return V(np.float64(float(val)), "real")
                    return V(int(val), "nat" if val >= 0 else "int")
                if p.type in FLOAT_DTYPES:
                    return V(np.float64(val), ("val", p.type))
                if p.type == "bool":
                    return V(np.int64(int(val)), ("val", "i1"))
                return V(int(val), "int" if p.type == "int" else "nat")
            if e.id in self.defs:
                d = self.defs[e.id]
                if isinstance(d, Let):
                    return self.num(d.value, {})
            raise SpecError(f"unknown name {e.id!r}", e.line)
        if isinstance(e, Read):
            return self.read(e, env)
        if isinstance(e, Un):
            if e.op == "-":
                x = self.as_number(self.num(e.a, env))
                if isinstance(x, Affine):
                    return Affine(-x.c0, -x.c1, x.ok)
                return V(-x.a, "int" if x.t == "nat" else x.t, x.ok)
            if e.op == "abs":
                x = self.as_number(self.num(e.a, env))
                if isinstance(x, Affine):
                    return ("abs", x)
                return V(np.abs(x.a), x.t, x.ok)
            raise SpecError("expected a number", e.line)
        if isinstance(e, Bin):
            return self.arith(e, env)
        if isinstance(e, If):
            c = self.prop(e.cond, env)
            if isinstance(c, Interval):
                raise Unsupported("`if` on the real variable")
            self.note_branch(e.line, "then", c)
            self.note_branch(e.line, "else", ~np.asarray(c))
            a, b = self.num(e.then, env), self.num(e.other, env)
            if isinstance(a, V) and isinstance(a.t, tuple) and a.t == getattr(b, "t", None):
                raw = None
                if a.raw is not None and b.raw is not None:
                    raw = np.where(c, a.raw, b.raw)
                return V(np.where(c, a.a, b.a), a.t, True, raw)
            a, b = self.as_number(a), self.as_number(b)
            if isinstance(a, Affine) or isinstance(b, Affine):
                raise Unsupported("`if` with the real variable in a branch")
            t = join(a.t, b.t)
            return V(np.where(c, a.a, b.a), t, np.where(c, a.ok, b.ok))
        if isinstance(e, Quant):
            return self.reduce(e, env)
        if isinstance(e, Call):
            return self.call(e, env)
        raise SpecError("expected a number", getattr(e, "line", None))

    def as_number(self, x):
        """A value used as a number: a float element is its value (finite or not: `ok`)."""
        if isinstance(x, (Affine, tuple)):
            if isinstance(x, tuple):
                raise Unsupported("|...| of the real variable inside arithmetic")
            return x
        if isinstance(x.t, tuple):
            dt = x.t[1]
            if dt == "i1":
                return V((np.asarray(x.a) != 0).astype(np.int64), "int", x.ok)
            if dt in FLOAT_DTYPES:
                fin = np.isfinite(x.a)
                return V(np.where(fin, x.a, 0.0), "real", fin & x.ok if x.ok is not True else fin)
            return V(x.a, "int", x.ok)
        return x

    def arith(self, e: Bin, env) -> V:
        a = self.as_number(self.num(e.a, env))
        b = self.as_number(self.num(e.b, env))
        op = e.op
        if isinstance(a, Affine) or isinstance(b, Affine):
            return self.affine(op, a, b)
        ok = a.ok & b.ok if not (a.ok is True and b.ok is True) else True
        if op == "^":
            k = b.a
            if np.ndim(k) == 0 and int(k) < 0 or a.t == "real" or b.t == "real":
                return V(np.power(np.asarray(a.a, dtype=np.float64), np.asarray(k, dtype=np.float64)),
                         "real", ok)
            if np.ndim(a.a) == 0 and np.ndim(k) == 0:
                return V(int(a.a) ** int(k), a.t, ok)
            return V(np.power(np.asarray(a.a, dtype=object), k), a.t, ok)
        t = join(a.t, b.t)
        if op == "/":
            x, y = np.asarray(a.a, dtype=np.float64), np.asarray(b.a, dtype=np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = np.where(y == 0, 0.0, x / np.where(y == 0, 1.0, y))
            return V(r, "real", ok)
        if op in ("//", "%"):
            y = np.asarray(b.a)
            safe = np.where(y == 0, 1, y)
            if op == "//":
                r = np.where(y == 0, 0, np.floor_divide(a.a, safe))
            else:
                r = np.where(y == 0, a.a, np.mod(a.a, safe))
            return V(r, t, ok)
        if op == "-" and t == "nat":
            t = "int"
        f = {"+": lambda x, y: x + y, "-": lambda x, y: x - y, "*": lambda x, y: x * y}[op]
        if t == "real":
            return V(f(np.asarray(a.a, np.float64), np.asarray(b.a, np.float64)), t, ok)
        return V(int_op(f, a.a, b.a), t, ok)

    def affine(self, op, a, b):
        def parts(x):
            if isinstance(x, Affine):
                return x.c0, x.c1, x.ok
            return np.asarray(x.a, dtype=np.float64), 0.0, x.ok
        a0, a1, ao = parts(a)
        b0, b1, bo = parts(b)
        ok = ao & bo if not (ao is True and bo is True) else True
        if op == "+":
            return Affine(a0 + b0, a1 + b1, ok)
        if op == "-":
            return Affine(a0 - b0, a1 - b1, ok)
        if op == "*":
            if isinstance(a, Affine) and isinstance(b, Affine):
                raise Unsupported("the real variable times itself")
            return Affine(a0 * b0, a1 * b0 + a0 * b1, ok)
        if op == "/" and not isinstance(b, Affine):
            return Affine(np.where(b0 == 0, 0.0, a0 / np.where(b0 == 0, 1, b0)),
                          np.where(b0 == 0, 0.0, a1 / np.where(b0 == 0, 1, b0)), ok)
        raise Unsupported(f"`{op}` with the real variable")

    def reduce(self, e: Quant, env) -> V:
        if e.kind not in ("sum", "max", "min"):
            raise SpecError("expected a number", e.line)
        return self._reduce(e.kind, e.binders, e.body, env)

    def _reduce(self, kind, binders, body, env):
        b = binders[0]
        n = self.as_number(self.num(b.bound, env))
        nmax = int(np.max(n.a)) if np.size(n.a) else 0
        nmax = max(nmax, 0)
        var = self.bind_axis(nmax)
        valid = var < n.a
        env2 = dict(env)
        env2[b.var] = V(var, "nat")
        self.depth += 1
        try:
            if len(binders) > 1:
                x = self._reduce(kind, binders[1:], body, env2)
            else:
                x = self.as_number(self.num(body, env2))
            if isinstance(x, Affine):
                raise Unsupported("a sum over the real variable")
            ok_arr = np.broadcast_to(np.asarray(x.ok), np.broadcast_shapes(np.shape(x.ok), np.shape(valid)))
            val = np.asarray(x.a, dtype=np.float64 if (x.t == "real" or kind != "sum") else None)
            shp = np.broadcast_shapes(np.shape(val), np.shape(valid))
            val = np.broadcast_to(val, shp)
            vb = np.broadcast_to(valid, shp)
            okb = np.broadcast_to(ok_arr, np.broadcast_shapes(shp, np.shape(ok_arr))) if np.ndim(ok_arr) else ok_arr
            ax = len(shp) - self.depth
            if kind == "sum":
                r = np.sum(np.where(vb, val, 0), axis=ax)
            elif kind == "max":
                m = np.where(vb, val, -np.inf).max(axis=ax) if shp[ax] else np.full(np.delete(shp, ax), -np.inf)
                r = np.where(np.isneginf(m), 0.0, m)
            else:
                m = np.where(vb, val, np.inf).min(axis=ax) if shp[ax] else np.full(np.delete(shp, ax), np.inf)
                r = np.where(np.isposinf(m), 0.0, m)
            if np.ndim(okb):
                okb = np.broadcast_to(okb, shp)
                ok = np.all(np.where(vb, okb, True), axis=ax)
            else:
                ok = okb
            t = "real" if kind != "sum" else x.t
        finally:
            self.depth -= 1
        return V(r, t, ok & n.ok if n.ok is not True else ok)

    def call(self, e: Call, env):
        f = e.fn
        if f in ("exp", "log", "sqrt"):
            x = self.as_number(self.num(e.args[0], env))
            a = np.asarray(x.a, dtype=np.float64)
            with np.errstate(all="ignore"):
                if f == "exp":
                    r = np.exp(a)
                elif f == "log":
                    r = np.where(a == 0, 0.0, np.log(np.abs(np.where(a == 0, 1.0, a))))
                else:
                    r = np.where(a < 0, 0.0, np.sqrt(np.maximum(a, 0.0)))
            return V(r, "real", x.ok)
        if f in ("min", "max"):
            a, b = (self.as_number(self.num(x, env)) for x in e.args)
            r = np.minimum(a.a, b.a) if f == "min" else np.maximum(a.a, b.a)
            ok = a.ok & b.ok if not (a.ok is True and b.ok is True) else True
            return V(r, join(a.t, b.t), ok)
        if f == "cdiv":
            a, b = (self.as_number(self.num(x, env)) for x in e.args)
            safe = np.where(b.a == 0, 1, b.a)
            return V(np.where(b.a == 0, 0, -np.floor_divide(-(a.a + 0), safe)), join(a.t, b.t))
        if f in ("real", "int"):
            x = self.as_number(self.num(e.args[0], env))
            return V(x.a, "real" if f == "real" else "int", x.ok)
        if f == "nat":
            x = self.as_number(self.num(e.args[0], env))
            return V(np.maximum(x.a, 0), "nat", x.ok)
        if f in ("int32", "int64"):
            return self.num(e.args[0], env)
        if f in ("fadd", "fsub", "fmul", "fdiv", "ffma", "fneg"):
            xs = [self.num(a, env) for a in e.args]
            dt = xs[0].t[1]
            a = [np.asarray(x.a, dtype=np.float64) for x in xs]
            with np.errstate(all="ignore"):
                r = {"fadd": lambda: a[0] + a[1], "fsub": lambda: a[0] - a[1],
                     "fmul": lambda: a[0] * a[1], "fdiv": lambda: a[0] / a[1],
                     "ffma": lambda: a[0] * a[1] + a[2], "fneg": lambda: -a[0]}[f]()
            return V(round_to(dt, r), ("val", dt))
        if f == "lit":
            dt = e.args[0].id
            v = const_eval(e.args[1], {})
            return V(round_to(dt, np.float64(float(v))), ("val", dt))
        if f == "wrap":
            bits, signed = {"i8": (8, 1), "i16": (16, 1), "i32": (32, 1), "i64": (64, 1), "u8": (8, 0),
                            "u16": (16, 0), "u32": (32, 0), "u64": (64, 0)}[e.args[0].id]
            x = self.as_number(self.num(e.args[1], env))
            m = 2 ** bits
            if signed:
                r = int_op(lambda a, b: (a + b // 2) % b - b // 2, x.a, m)
            else:
                r = int_op(lambda a, b: a % b, x.a, m)
            return V(r, "int", x.ok)
        if f == "liftmag":
            floor = {"f8e5": 2.0 ** -14, "f8e4nv": 2.0 ** -6, "f16": 2.0 ** -14,
                     "bf16": 2.0 ** -126}.get(e.args[0].id, 0.0)
            x = self.as_number(self.num(e.args[1], env))
            a = np.asarray(x.a, np.float64)
            return V(np.where(a == 0, 0.0, np.maximum(np.abs(a), floor)), "real", x.ok)
        if f == "maxval":
            return V(np.float64(FORMATS[e.args[0].id][2]), "real")
        if f == "cvt":
            dt = e.args[0].id
            x = self.num(e.args[1], env)
            if isinstance(x, Affine):
                return ("cvt", dt, x)
            return V(round_to(dt, np.asarray(x.a, dtype=np.float64)), ("val", dt))
        if f in self.defs:
            d = self.defs[f]
            env2 = {}
            for (an, at), ae in zip(d.args, e.args):
                env2[an] = self.as_number(self.num(ae, env))
            if d.type == "prop":
                return V(self.prop(d.body, env2), "prop")
            return self.num(d.body, env2)
        raise SpecError(f"unknown function {f!r}", e.line)

    def read(self, e: Read, env) -> V:
        t = self.tensors[e.tensor]
        name = f"{t.name}_init" if (e.initial and t.role == "inout") else t.name
        if e.initial and t.role == "out":
            name = f"{t.name}_init"
        if name not in self.values:
            raise SpecError(f"no values for {name!r} here", e.line)
        store = self.values[name]
        idx = [self.as_number(self.num(i, env)) for i in e.index]
        shape = [const_eval(s, self.params) for s in t.shape]
        strides = self.strides[t.name]
        off = 0
        inb = True
        for i, n, s in zip(idx, shape, strides):
            ia = np.asarray(i.a, dtype=np.int64)
            inb = inb & (ia >= 0) & (ia < n)
            off = off + np.clip(ia, 0, max(n - 1, 0)) * s
        off = np.asarray(off, dtype=np.int64)
        raw = None
        if store.size == 0:
            vals = np.zeros(off.shape)
        else:
            pos = np.clip(off, 0, store.size - 1)
            vals = store[pos]
            if name in self.raw:
                raw = self.raw[name][pos]
        if np.ndim(inb) and not np.all(inb):
            self.oob += int(np.size(inb) - np.count_nonzero(inb))
        return V(vals, ("val", t.dtype), True, raw)

    # ------------------------------------------------------------------ propositions
    def prop(self, e: Expr, env):
        """A bool array, or an `Interval` of the real variable."""
        if isinstance(e, Bin) and e.op in ("and", "or", "->", "<->"):
            a = self.prop(e.a, env)
            if e.op == "->" and not isinstance(a, Interval):
                self.note_branch(e.line, "premise", a)
                b = self.prop(e.b, env)
                if isinstance(b, Interval):
                    return Interval(np.where(a, b.lo, -np.inf), np.where(a, b.hi, np.inf))
                return ~a | b
            b = self.prop(e.b, env)
            if isinstance(a, Interval) or isinstance(b, Interval):
                if e.op != "and":
                    raise Unsupported(f"`{e.op}` of propositions about the real variable")
                return self.both(a, b)
            if e.op == "and":
                return a & b
            if e.op == "or":
                return a | b
            if e.op == "->":
                return ~a | b
            return a == b
        if isinstance(e, Un) and e.op == "not":
            a = self.prop(e.a, env)
            if isinstance(a, Interval):
                raise Unsupported("`not` of a proposition about the real variable")
            return ~a
        if isinstance(e, Quant) and e.kind in ("forall", "exists"):
            return self.quant(e.kind, e.binders, e.body, env)
        if isinstance(e, If):
            c = self.prop(e.cond, env)
            a, b = self.prop(e.then, env), self.prop(e.other, env)
            return np.where(c, a, b)
        return self.atom(e, env)

    def both(self, a, b):
        def iv(x):
            if isinstance(x, Interval):
                return x
            return Interval(np.where(x, -np.inf, np.inf), np.where(x, np.inf, -np.inf))
        a, b = iv(a), iv(b)
        return Interval(np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi))

    def quant(self, kind, binders, body, env):
        b = binders[0]
        if b.bound is None:
            if self.real_var is not None:
                raise Unsupported("two real variables")
            self.real_var = b.var
            env2 = dict(env)
            env2[b.var] = Affine(np.float64(0.0), np.float64(1.0))
            try:
                r = self.quant(kind, binders[1:], body, env2) if len(binders) > 1 else self.prop(body, env2)
            finally:
                self.real_var = None
            if not isinstance(r, Interval):
                return r
            return r.lo <= r.hi + SLACK * np.maximum(np.abs(r.lo), np.abs(r.hi))
        n = self.as_number(self.num(b.bound, env))
        nmax = max(int(np.max(n.a)) if np.size(n.a) else 0, 0)
        var = self.bind_axis(nmax)
        valid = var < n.a
        env2 = dict(env)
        env2[b.var] = V(var, "nat")
        self.depth += 1
        try:
            r = self.quant(kind, binders[1:], body, env2) if len(binders) > 1 else self.prop(body, env2)
            if isinstance(r, Interval):
                if kind == "exists":
                    raise Unsupported("`exists k < n` around the real variable")
                shp = np.broadcast_shapes(np.shape(r.lo), np.shape(r.hi), np.shape(valid))
                ax = len(shp) - self.depth
                lo = np.where(np.broadcast_to(valid, shp), np.broadcast_to(r.lo, shp), -np.inf)
                hi = np.where(np.broadcast_to(valid, shp), np.broadcast_to(r.hi, shp), np.inf)
                out = Interval(lo.max(axis=ax) if shp[ax] else np.full(np.delete(shp, ax), -np.inf),
                               hi.min(axis=ax) if shp[ax] else np.full(np.delete(shp, ax), np.inf))
            else:
                shp = np.broadcast_shapes(np.shape(r), np.shape(valid))
                ax = len(shp) - self.depth
                rb = np.broadcast_to(r, shp)
                vb = np.broadcast_to(valid, shp)
                if kind == "forall":
                    out = np.all(rb | ~vb, axis=ax) if shp[ax] else np.ones(np.delete(shp, ax), bool)
                else:
                    out = np.any(rb & vb, axis=ax) if shp[ax] else np.zeros(np.delete(shp, ax), bool)
                if kind == "forall" and self.clause is not None and np.ndim(rb):
                    bad = np.argwhere(vb & ~rb)
                    wit = self.stats.setdefault("_witness", {})
                    if bad.size and self.clause not in wit:
                        # the failing values of the variables bound so far, outermost first
                        wit[self.clause] = list(reversed(bad[0].tolist()))
        finally:
            self.depth -= 1
        return out

    def atom(self, e: Expr, env):
        if isinstance(e, Bin) and e.op in ("==", "!=", "<", "<=", ">", ">="):
            if isinstance(e.a, Inf) or isinstance(e.b, Inf):
                x, inf = (e.a, e.b) if isinstance(e.b, Inf) else (e.b, e.a)
                v = self.num(x, env)
                r = np.isneginf(v.a) if inf.neg else np.isposinf(v.a)
                return r if e.op == "==" else ~r
            a, b = self.num(e.a, env), self.num(e.b, env)
            if e.op == "==" and (isinstance(a, tuple) and a[0] == "cvt" or
                                 isinstance(b, tuple) and b[0] == "cvt"):
                (_, dt, aff), c = (a, b) if isinstance(a, tuple) else (b, a)
                return preimage(dt, np.asarray(c.a, np.float64), aff)
            if e.op in ("==", "!=") and isinstance(a, V) and isinstance(b, V) and \
                    isinstance(a.t, tuple) and isinstance(b.t, tuple):
                if a.t[1] in FLOAT_DTYPES:
                    x, y = np.asarray(a.a, np.float64), np.asarray(b.a, np.float64)
                    r = ((x == y) & (np.signbit(x) == np.signbit(y))) | (np.isnan(x) & np.isnan(y))
                else:
                    r = np.asarray(a.a) == np.asarray(b.a)
                return r if e.op == "==" else ~r
            if isinstance(a, tuple) or isinstance(b, tuple) or isinstance(a, Affine) or isinstance(b, Affine):
                return self.affine_atom(e.op, a, b)
            a, b = self.as_number(a), self.as_number(b)
            ok = a.ok & b.ok if not (a.ok is True and b.ok is True) else True
            x, y = a.a, b.a
            if e.op in ("<=", "<", ">=", ">") and ("real" in (a.t, b.t)):
                x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
                lhs, rhs = (x, y) if e.op in ("<=", "<") else (y, x)
                slack = SLACK * np.maximum(np.abs(lhs), np.abs(rhs))
                r = lhs <= rhs + slack
                self.note_ratio(lhs, rhs, ok)
            else:
                r = {"==": np.equal, "!=": np.not_equal, "<": np.less, "<=": np.less_equal,
                     ">": np.greater, ">=": np.greater_equal}[e.op](x, y)
            return np.asarray(ok & r) if ok is not True else np.asarray(r)
        if isinstance(e, Call):
            f = e.fn
            if f in ("finite", "isnan", "isinf"):
                x = self.num(e.args[0], env)
                if isinstance(x, Affine):      # the variable of `exists v in f32`: finite values
                    return np.asarray(f == "finite")
                v = np.asarray(x.a, np.float64)
                return {"finite": np.isfinite, "isnan": np.isnan, "isinf": np.isinf}[f](v)
            if f == "pow2":
                n = np.asarray(self.as_number(self.num(e.args[0], env)).a)
                return (n > 0) & ((n & (n - 1)) == 0)
            if f == "identical":
                a, b = (self.num(x, env) for x in e.args)
                x, y = np.asarray(a.a), np.asarray(b.a)
                if a.raw is not None and b.raw is not None:
                    return np.asarray(a.raw) == np.asarray(b.raw)
                if a.t[1] in FLOAT_DTYPES:
                    # one side computed (no NaN payload known): equal values with equal signs
                    return ((x == y) & (np.signbit(x) == np.signbit(y))) | (np.isnan(x) & np.isnan(y))
                return x == y
            if f in self.defs and self.defs[f].type == "prop":
                return self.call(e, env).a
        if isinstance(e, Name) and e.id in self.defs:
            return self.prop(self.defs[e.id].value, {})
        if isinstance(e, Read) and self.tensors[e.tensor].dtype == "i1":
            return np.asarray(self.num(e, env).a) != 0
        if isinstance(e, Name) and e.id in self.params and \
                any(p.name == e.id and p.type == "bool" for p in self.spec.params):
            return np.asarray(int(self.params[e.id]) != 0)
        raise SpecError("expected a proposition", getattr(e, "line", None))

    def note_branch(self, line, branch, c):
        if self.clause is None:
            return
        k = (self.clause, line, branch)
        self.cover[k] = self.cover.get(k, 0) + int(np.count_nonzero(c))

    def note_ratio(self, lhs, rhs, ok):
        if self.clause is None:
            return
        with np.errstate(all="ignore"):
            ratio = np.where(rhs > 0, lhs / np.where(rhs > 0, rhs, 1), np.where(lhs <= 0, 0, np.inf))
        if ok is not True:
            ratio = np.where(np.broadcast_to(ok, np.broadcast_shapes(np.shape(ok), np.shape(ratio))), ratio, 0)
        if np.size(ratio):
            m = float(np.max(ratio))
            self.stats[self.clause] = max(self.stats.get(self.clause, 0.0), m)

    def affine_atom(self, op, a, b):
        """`|A + B s| <= T` or `A + B s <= T` (and mirrored): the interval of `s`."""
        if op in (">=", ">"):
            a, b = b, a
            op = "<=" if op == ">=" else "<"
        if op not in ("<=", "<"):
            raise Unsupported(f"`{op}` with the real variable")
        if isinstance(b, (Affine, tuple)):
            raise Unsupported("the real variable on the right of a comparison")
        bv = self.as_number(b)
        T = np.asarray(bv.a, np.float64)
        ok = bv.ok
        if isinstance(a, tuple):              # |c0 + c1 s| <= T
            aff = a[1]
            ok = aff.ok & ok if not (aff.ok is True and ok is True) else True
            c0, c1 = np.broadcast_arrays(np.asarray(aff.c0, np.float64), np.asarray(aff.c1, np.float64))
            with np.errstate(all="ignore"):
                l1 = np.where(c1 != 0, (-T - c0) / np.where(c1 != 0, c1, 1), -np.inf)
                h1 = np.where(c1 != 0, (T - c0) / np.where(c1 != 0, c1, 1), np.inf)
            lo, hi = np.minimum(l1, h1), np.maximum(l1, h1)
            const_ok = np.abs(c0) <= T + SLACK * np.abs(T)
            lo = np.where(c1 != 0, lo, np.where(const_ok, -np.inf, np.inf))
            hi = np.where(c1 != 0, hi, np.where(const_ok, np.inf, -np.inf))
        else:                                 # c0 + c1 s <= T
            c0, c1 = np.broadcast_arrays(np.asarray(a.c0, np.float64), np.asarray(a.c1, np.float64))
            ok = a.ok & ok if not (a.ok is True and ok is True) else True
            with np.errstate(all="ignore"):
                bnd = (T - c0) / np.where(c1 != 0, c1, 1)
            lo = np.where(c1 < 0, bnd, -np.inf)
            hi = np.where(c1 > 0, bnd, np.inf)
            const = c0 <= T
            lo = np.where(c1 == 0, np.where(const, -np.inf, np.inf), lo)
            hi = np.where(c1 == 0, np.where(const, np.inf, -np.inf), hi)
        if ok is not True:
            lo = np.where(ok, lo, np.inf)
            hi = np.where(ok, hi, -np.inf)
        return Interval(lo, hi)


def ulp(fmt: str, x: np.ndarray) -> np.ndarray:
    """The spacing of `fmt`'s values at `|x|` (the gap above it)."""
    p, emin, _, _ = FORMATS[fmt]
    _, e = np.frexp(np.where(x == 0, 1.0, np.abs(x)))
    q = np.maximum(e - p, emin - p + 1)
    q = np.where(x == 0, emin - p + 1, q)
    return np.exp2(q.astype(np.float64))


def preimage(fmt: str, c: np.ndarray, aff) -> "Interval":
    """The values `s` with `c0 + c1 s` rounding (to nearest) to `c` in `fmt`: `c` plus or minus
    half a spacing on each side (ties and the discreteness of `s`'s own format are ignored: this
    is a test, not the definition)."""
    a = np.abs(c)
    up = ulp(fmt, a)
    down = np.where(a == 0, up, ulp(fmt, a * (1 - 2.0 ** -60)))
    lo_v = np.where(c >= 0, c - down / 2, c - up / 2)
    hi_v = np.where(c >= 0, c + up / 2, c + down / 2)
    fmax = FORMATS[fmt][2]
    lo_v = np.where(np.isposinf(c), fmax + ulp(fmt, np.float64(fmax)) / 2, lo_v)
    hi_v = np.where(np.isposinf(c), np.inf, hi_v)
    lo_v = np.where(np.isneginf(c), -np.inf, lo_v)
    hi_v = np.where(np.isneginf(c), -fmax - ulp(fmt, np.float64(fmax)) / 2, hi_v)
    nan = np.isnan(c)
    c0, c1 = np.broadcast_arrays(np.asarray(aff.c0, np.float64), np.asarray(aff.c1, np.float64))
    with np.errstate(all="ignore"):
        l1 = (lo_v - c0) / np.where(c1 != 0, c1, 1)
        h1 = (hi_v - c0) / np.where(c1 != 0, c1, 1)
    lo, hi = np.minimum(l1, h1), np.maximum(l1, h1)
    inside = (lo_v <= c0) & (c0 <= hi_v)
    lo = np.where(c1 != 0, lo, np.where(inside, -np.inf, np.inf))
    hi = np.where(c1 != 0, hi, np.where(inside, np.inf, -np.inf))
    lo = np.where(nan, np.inf, lo)
    hi = np.where(nan, -np.inf, hi)
    return Interval(lo, hi)


def join(a, b):
    order = {"nat": 0, "int": 1, "real": 2}
    return a if order.get(a, 0) >= order.get(b, 0) else b


def int_op(f, x, y):
    """`f` on integers, exactly: Python ints for scalars; int64 arrays while the values fit, else
    object arrays."""
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return f(int(x), int(y))
    def big(v):
        if np.ndim(v) == 0:
            return abs(int(v)) >= 2 ** 31
        a = np.asarray(v)
        return a.dtype == object or (a.size and int(np.max(np.abs(a))) >= 2 ** 31)
    if big(x) or big(y):
        xo = np.asarray(x, dtype=object) if np.ndim(x) else int(x)
        yo = np.asarray(y, dtype=object) if np.ndim(y) else int(y)
        return f(xo, yo)
    return f(np.asarray(x, np.int64), np.asarray(y, np.int64))


def _huge(a, k) -> bool:
    try:
        return int(np.max(np.abs(a))) ** int(np.max(k)) >= 2 ** 62
    except (TypeError, ValueError, OverflowError):
        return True


def const_eval(e: Expr, env: dict):
    """An expression over the parameters, exactly."""
    if isinstance(e, Num):
        v = e.value
        return int(v) if v.denominator == 1 else v
    if isinstance(e, Name):
        if e.id in ("true", "false") and e.id not in env:
            return int(e.id == "true")
        if e.id not in env:
            raise SpecError(f"no value for {e.id!r}", e.line)
        return env[e.id]
    if isinstance(e, Un) and e.op == "-":
        return -const_eval(e.a, env)
    if isinstance(e, Bin):
        a, b = const_eval(e.a, env), const_eval(e.b, env)
        if e.op == "+":
            return a + b
        if e.op == "-":
            return a - b
        if e.op == "*":
            return a * b
        if e.op == "//":
            return a // b if b else 0
        if e.op == "%":
            return a % b if b else a
        if e.op == "/":
            return Fraction(a) / Fraction(b) if b else 0
        if e.op == "^":
            return a ** b if b >= 0 else Fraction(a) ** b
    if isinstance(e, Call):
        args = [const_eval(a, env) for a in e.args]
        if e.fn == "cdiv":
            return -(-args[0] // args[1]) if args[1] else 0
        if e.fn in ("min", "max"):
            return min(args) if e.fn == "min" else max(args)
        if e.fn in ("int32", "int64", "nat"):
            return max(args[0], 0) if e.fn == "nat" else args[0]
    raise SpecError("not a constant expression", getattr(e, "line", None))


def lets_env(spec, params: dict) -> dict:
    """The parameters and the `let`s that are numbers over them."""
    env = dict(params)
    for d in spec.lets:
        if isinstance(d, Let):
            try:
                env[d.name] = const_eval(d.value, env)
            except SpecError:
                pass
    return env


del math, Def
