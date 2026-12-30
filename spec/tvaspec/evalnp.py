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
* `pow(x, y)` is Lean's `Real.rpow` (`0^0 = 1`, `0^y = 0`, a negative base `exp(y log|x|) cos(y pi)`),
  `clog2`/`flog2` are `Nat.clog 2` / `Nat.log 2` (`0` at `0`), `sum`/`prod`/`max`/`min` over `a..b` are over
  `a <= k < b` (empty when `b <= a`); `forall x in real` is decided when the body does not depend on `x` (or
  holds for every `x` as an interval); `exists x in int` is not evaluated (`NOT TESTED`);
* a real comparison `a <= b` / `a < b` allows a relative slack of `1e-12` (float64 rounding of the exact
  value; every tolerance TVA states is far above it) in the direction that cannot fail a correct kernel: in a
  conclusion it is true within the slack, in a premise (of `->`, under `not`) only beyond it; a condition (`if`,
  `<->`) compares exactly, so `<` is never `<=`.

Bound variables are numpy axes: the variable bound `k`-th (outermost first) is axis `-(k+1)`, so
arrays broadcast from the right.

`const_eval(e, env)`: an expression over the parameters only, exactly (Python ints, Fractions).
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from .syntax import (DTYPES, FLOAT_DTYPES, INT_PARAMS, Bin, Call, Def, Expr, Family, HostFn, If, Inf, Let, ListLit, Name, Num,
                     Quant, Read, SpecError, Un)

sys.setrecursionlimit(50000)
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


def round_int_to(fmt: str, n) -> np.ndarray:
    """The nearest value of `fmt` to the integers `n` (round to nearest even, exactly: no double rounding through
    float64); an overflow is an infinity (NaN for a format without one)."""
    p, emin, fmax, has_inf = FORMATS[fmt]
    arr = np.asarray(n)
    def one(v):
        v = int(v)
        if v == 0:
            return 0.0
        a = abs(v)
        q = max(a.bit_length() - p, emin - p + 1)
        r = round(Fraction(a, 2 ** q) if q > 0 else Fraction(a * 2 ** -q)) * 2 ** q if q > 0 else a
        r = float(r) if r < 2 ** 1000 else float("inf")
        if r > fmax:
            r = float("inf") if has_inf else float("nan")
        return -r if v < 0 else r
    if arr.dtype != object and arr.size and np.max(np.abs(arr)) < 2 ** 53 and fmt == "f64":
        return arr.astype(np.float64)
    out = np.array([one(v) for v in arr.reshape(-1)], dtype=np.float64)
    return out.reshape(arr.shape)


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


@dataclass
class Contain:
    """`forall s: P(s) -> Q(s)` for the real variable `s`: the values of `s` where the premises hold (`P`) must lie
    inside those where the conclusion holds (`Q`): decided by comparing the two intervals."""
    P: Interval
    Q: Interval


INT_SEARCH = range(-8, 1 << 12)      # `exists x in int` that is not an interval of `x`: a witness is looked for here


class Unsupported(Exception):
    pass


def _all(a, axis):
    return np.all(a, axis=axis)


class Evaluator:
    def __init__(self, spec, params: dict, values: dict | None = None, strides: dict | None = None,
                 raw: dict | None = None, bases: dict | None = None):
        """`params`: name -> number; `values`: value function name (`t`, `t_init`) -> flat storage
        array (float64 for float dtypes, int64 for integer ones); `strides`: tensor -> list."""
        self.spec = spec
        self.params = params
        self.pol = 1        # the polarity of the proposition being evaluated: 1 positive, -1 negative, 0 both (see `atom`)
        self.values = values or {}
        self.strides = strides or {}
        self.raw = raw or {}
        self.bases = bases        # tensor -> its storage's base address (for `base(t)`), once allocated
        self.tensors = {t.name: t for t in spec.tensors}
        self.hosts = {h.name: h for h in spec.hosts}
        self.defs = {d.name: d for d in spec.lets}
        self.depth = 0
        self.real_var: str | None = None
        self.stats: dict = {}
        self.pend: list = []      # the ratios `lhs / rhs` of the comparisons made so far in this clause, still to be masked
        self.clause = None
        self.oob = 0
        self.peak = 0             # the largest array made so far (elements): sizes the chunks of an outer `forall`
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
            if e.id.startswith("device."):
                return V(np.float64(DEVICE_CONST_EVAL[e.id[7:]]), "real")
            if e.id in self.params:
                p = next((p for p in self.spec.params if p.name == e.id), None)
                val = self.params[e.id]
                if p is None:          # a `let` over the parameters, already evaluated
                    if isinstance(val, (Fraction, float)):
                        return V(np.float64(float(val)), "real")
                    return V(int(val), "nat" if val >= 0 else "int")
                if p.type in FLOAT_DTYPES:
                    return V(np.float64(val), ("val", p.type))
                if p.type == "double":
                    return V(np.float64(val), "real", bool(np.isfinite(val)))
                if p.type == "bool":
                    return V(np.int64(int(val)), ("val", "i1"))
                if p.type == "dtype":
                    raise SpecError(f"{e.id!r} is a dtype: compare it (`{e.id} == i64`)", e.line)
                return V(int(val), "int" if p.type in INT_PARAMS else "nat")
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
            mc = len(self.pend)
            pol = self.pol
            self.pol = 0                   # a condition chooses a branch: compared exactly, as in Lean
            try:
                c = self.prop(e.cond, env)
            finally:
                self.pol = pol
            del self.pend[mc:]             # a condition's comparisons choose a branch: they are not bounds the clause tests
            if isinstance(c, Interval):
                raise Unsupported("`if` on the real variable")
            self.note_branch(e.line, "then", c)
            self.note_branch(e.line, "else", ~np.asarray(c))
            if np.ndim(c) == 0:            # a scalar condition: only the branch taken (a recursive def ends here)
                return self.num(e.then if bool(c) else e.other, env)
            m0 = len(self.pend)
            a = self.num(e.then, env)
            m1 = len(self.pend)
            b = self.num(e.other, env)
            self.mask_ratios(m0, c) if False else None
            for lo_, hi_, cc in ((m0, m1, c), (m1, len(self.pend), ~np.asarray(c))):
                saved = self.pend[hi_:]
                self.pend = self.pend[:hi_]
                self.mask_ratios(lo_, cc)
                self.pend += saved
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
            if np.ndim(k) == 0 and int(k) < 0 or a.t == "real" or b.t in ("real", "int"):
                return V(np.power(np.asarray(a.a, dtype=np.float64), np.asarray(k, dtype=np.float64)),
                         "real", ok)
            if np.ndim(a.a) == 0 and np.ndim(k) == 0:
                return V(int(a.a) ** int(k), a.t, ok)
            if a.t != "real" and not _huge(a.a, k):
                return V(np.power(np.asarray(a.a, dtype=np.int64), np.asarray(k, dtype=np.int64)), a.t, ok)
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
        if e.kind not in ("sum", "prod", "max", "min"):
            raise SpecError("expected a number", e.line)
        return self._reduce(e.kind, e.binders, e.body, env)

    def range_of(self, b, env):
        """`(var, valid, ok)` of a binder `k < n` / `k in lo..hi`: the values of `k` along a new axis (as many as
        the longest range), which of them are inside the range, and the finiteness the bounds need."""
        n = self.as_number(self.num(b.bound, env))
        lo = self.as_number(self.num(b.lo, env)) if b.lo is not None else None
        cnt = n.a if lo is None else np.maximum(np.asarray(n.a) - np.asarray(lo.a), 0)
        nmax = max(int(np.max(cnt)) if np.size(cnt) else 0, 0)
        idx = self.bind_axis(nmax)
        valid = idx < cnt
        var = idx if lo is None else idx + np.asarray(lo.a)
        ok = n.ok if lo is None or lo.ok is True else (lo.ok if n.ok is True else n.ok & lo.ok)
        return var, valid, ok

    def _reduce(self, kind, binders, body, env):
        b = binders[0]
        var, valid, nok = self.range_of(b, env)
        env2 = dict(env)
        env2[b.var] = V(var, "nat")
        self.depth += 1
        try:
            if b.cond is not None:
                c = self.prop(b.cond, env2)
                if isinstance(c, Interval):
                    raise Unsupported("`where` on the real variable")
                valid = np.asarray(valid) & np.asarray(c)
            if len(binders) > 1:
                x = self._reduce(kind, binders[1:], body, env2)
            else:
                x = self.as_number(self.num(body, env2))
            if isinstance(x, Affine):
                raise Unsupported("a sum over the real variable")
            ok_arr = np.broadcast_to(np.asarray(x.ok), np.broadcast_shapes(np.shape(x.ok), np.shape(valid)))
            val = np.asarray(x.a, dtype=np.float64 if (x.t == "real" or kind in ("max", "min")) else None)
            shp = np.broadcast_shapes(np.shape(val), np.shape(valid))
            self.peak = max(self.peak, int(np.prod(shp, dtype=np.int64)))
            val = np.broadcast_to(val, shp)
            vb = np.broadcast_to(valid, shp)
            okb = np.broadcast_to(ok_arr, np.broadcast_shapes(shp, np.shape(ok_arr))) if np.ndim(ok_arr) else ok_arr
            ax = len(shp) - self.depth
            if kind == "sum":
                r = np.sum(np.where(vb, val, 0), axis=ax)
            elif kind == "prod":
                one = np.where(vb, val, 1)
                r = np.prod(one if x.t == "real" else one.astype(object), axis=ax)
                if x.t != "real" and np.ndim(r) == 0:
                    r = int(r)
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
            t = "real" if kind in ("max", "min") else x.t
        finally:
            self.depth -= 1
        return V(r, t, ok & nok if nok is not True else ok)

    def elem_arg(self, x, env):
        """A float element operand, or an infinity literal, as float64 values."""
        if isinstance(x, Inf):
            return np.float64(-np.inf if x.neg else np.inf)
        return np.asarray(self.num(x, env).a, np.float64)

    def call(self, e: Call, env):
        try:
            return self._call(e, env)
        except AttributeError:      # a function that does not take the variable of `exists x in ...` (`cdiv(.., E)`)
            if self.real_var is not None:
                raise Unsupported(f"`{e.fn}` of the real variable")
            raise

    def _call(self, e: Call, env):
        f = e.fn
        if f in self.hosts:               # a `host` function: the instance's list, `0` beyond it
            x = self.as_number(self.num(e.args[0], env))
            if isinstance(self.params[f], HostFormula):      # a formula: its body at the argument
                fn = self.params[f].fn
                r = self.num(fn.body, {**env, fn.var: V(np.asarray(x.a, dtype=np.int64), "nat", x.ok)})
                return V(r.a, self.hosts[f].type, x.ok)
            lst = np.asarray(self.params[f] or [0], dtype=np.int64)
            a = np.asarray(x.a, dtype=np.int64)
            inb = (a >= 0) & (a < len(self.params[f]))
            return V(np.where(inb, lst[np.clip(a, 0, len(lst) - 1)], 0), self.hosts[f].type, x.ok)
        if f == "specnorm":
            return self.specnorm(e, env)
        if f.startswith("device."):
            name = f[7:]
            if name in ("u", "eta"):
                p, emin = FORMATS[e.args[0].id][:2]
                return V(np.float64(2.0 ** -p if name == "u" else 2.0 ** (emin - p)), "real")
            x = self.as_number(self.num(e.args[0], env))
            a = np.asarray(x.a, np.float64)
            if name == "e8m0Dom":
                return V((a >= 1) & (a <= 254), "prop")
            if name == "scaledDomBF16":
                m = np.abs(a)
                return V((a == 0) | ((m >= 2.0 ** -126) & (m <= FORMATS["bf16"][2])), "prop")
            return V(np.asarray(DEVICE_EVAL[name](a), np.float64), "real", x.ok)
        if f == "bits":
            x = self.num(e.args[0], env)
            dt = x.t[1]
            if x.raw is not None:
                return V(np.asarray(x.raw, np.int64) & ((1 << (8 * (4 if dt == "f32" else 2 if dt in ("f16", "bf16") else 8 if dt == "f64" else 1))) - 1)
                         if dt in FLOAT_DTYPES else np.asarray(x.raw, np.int64), "nat")
            if dt in FLOAT_DTYPES:
                return V(float_bits(dt, x.a), "nat")
            w = {"i8": 8, "u8": 8, "i16": 16, "u16": 16, "i32": 32, "u32": 32, "i64": 64, "u64": 64}.get(dt, 1)
            return V(int_op(lambda a, b: a % b, x.a, 2 ** w), "nat")
        if f == "fval":
            n = self.as_number(self.num(e.args[1], env))
            return V(fmt_decode(e.args[0].id, n.a), "real", n.ok)
        if f == "rand":
            sd = self.as_number(self.num(e.args[0], env))
            j = self.as_number(self.num(e.args[1], env))
            return V(philox_f32(int(np.asarray(sd.a).reshape(-1)[0]), j.a), ("val", "f32"))
        if f in ("exp", "log", "sqrt", "tanh", "log2", "exp2"):
            x = self.as_number(self.num(e.args[0], env))
            a = np.asarray(x.a, dtype=np.float64)
            with np.errstate(all="ignore"):
                if f == "exp":
                    r = np.exp(a)
                elif f == "exp2":
                    r = rpow(2.0, a)
                elif f == "tanh":
                    r = np.tanh(a)
                elif f == "log":
                    r = np.where(a == 0, 0.0, np.log(np.abs(np.where(a == 0, 1.0, a))))
                elif f == "log2":
                    r = np.where(a == 0, 0.0, np.log2(np.abs(np.where(a == 0, 1.0, a))))
                else:
                    r = np.where(a < 0, 0.0, np.sqrt(np.maximum(a, 0.0)))
            return V(r, "real", x.ok)
        if f == "pow":
            x, y = (self.as_number(self.num(a, env)) for a in e.args)
            ok = x.ok & y.ok if not (x.ok is True and y.ok is True) else True
            return V(rpow(x.a, y.a), "real", ok)
        if f in ("clog2", "flog2"):
            x = self.as_number(self.num(e.args[0], env))
            fn = clog2 if f == "clog2" else flog2
            a = np.asarray(x.a)
            if a.ndim == 0:
                return V(fn(int(a)), "nat", x.ok)
            if a.dtype != object:       # vectorised: `bit_length` through `frexp` (exact below 2^53)
                n = a.astype(np.int64)
                bl = lambda v: np.where(v >= 1, np.frexp(np.maximum(v, 1).astype(np.float64))[1], 0)
                r = np.where(n > 1, bl(n - 1), 0) if f == "clog2" else np.where(n >= 1, bl(n) - 1, 0)
                return V(r.astype(np.int64), "nat", x.ok)
            return V(np.array([fn(int(v)) for v in a.reshape(-1)], dtype=np.int64).reshape(a.shape), "nat", x.ok)
        if f == "base" and isinstance(e.args[0], Read):         # a family's member
            a0 = e.args[0]
            if not self.bases or a0.tensor not in self.bases:
                raise SpecError("`base(f[g])` needs the allocated storages (a `require` that uses it is evaluated after the "
                                "allocation)", e.line)
            g = self.as_number(self.num(a0.index[0], env))
            lst = self.bases[a0.tensor]
            return V(np.asarray(lst, dtype=np.int64)[np.clip(np.asarray(g.a, dtype=np.int64), 0, len(lst) - 1)], "int")
        if f == "base":
            if not self.bases or e.args[0].id not in self.bases:
                raise SpecError("`base(t)` needs the allocated storages (a `require` that uses it is "
                                "evaluated after the allocation)", e.line)
            return V(int(self.bases[e.args[0].id]), "int")
        if f == "f32" and f not in self.defs:
            p = self.as_number(self.num(e.args[0], env))
            r = round_to("f32", np.asarray(p.a, np.float64))
            return V(np.where(np.isfinite(r), r, 0.0), "real", np.isfinite(r))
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
            if f in ("fmul", "fadd", "fsub") and any(isinstance(x, Affine) for x in xs) and \
                    not any(isinstance(x, tuple) for x in xs) and sum(isinstance(x, Affine) for x in xs) == 1:
                # one operand is the variable of `exists u in f32` (a test, not the definition): the operation's own
                # rounding to the format is not applied, so the set of `u` is the interval the exact operation gives
                u, k = (xs[0], self.as_number(xs[1])) if isinstance(xs[0], Affine) else (xs[1], self.as_number(xs[0]))
                kv = np.asarray(k.a, np.float64)
                ok = u.ok & k.ok if not (u.ok is True and k.ok is True) else True
                if f == "fmul":
                    return Affine(u.c0 * kv, u.c1 * kv, ok)
                sign_u, sign_k = (1.0, 1.0) if f == "fadd" else ((1.0, -1.0) if isinstance(xs[0], Affine) else (-1.0, 1.0))
                return Affine(sign_u * u.c0 + sign_k * kv, sign_u * u.c1, ok)
            if any(isinstance(x, (Affine, tuple)) for x in xs):
                raise Unsupported(f"`{f}` of the real variable (a rounding of an unknown value)")
            dt = xs[0].t[1]
            a = [np.asarray(x.a, dtype=np.float64) for x in xs]
            with np.errstate(all="ignore"):
                r = {"fadd": lambda: a[0] + a[1], "fsub": lambda: a[0] - a[1],
                     "fmul": lambda: a[0] * a[1], "fdiv": lambda: a[0] / a[1],
                     "ffma": lambda: a[0] * a[1] + a[2], "fneg": lambda: -a[0]}[f]()
            return V(round_to(dt, r), ("val", dt))
        if f == "lit" and isinstance(e.args[1], Inf):
            return V(np.float64(-np.inf if e.args[1].neg else np.inf), ("val", e.args[0].id))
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
        if f in ("cvt", "cvtsat"):
            dt = e.args[0].id
            pm = next((q for q in self.spec.params if q.name == dt and q.type == "dtype"), None)
            if pm is not None:
                dt = self.params[dt]
            x = self.num(e.args[1], env)
            if isinstance(x, V) and x.t in ("nat", "int") and f == "cvt":      # an integer: its exact rounding
                return V(round_int_to(dt, x.a), ("val", dt))
            if isinstance(x, Affine):
                return ("cvt", dt, x, f == "cvtsat")
            a = np.asarray(x.a, dtype=np.float64)
            r = round_to(dt, a)
            if f == "cvtsat" and dt in ("f8e5", "f8e4nv"):
                fmax = FORMATS[dt][2]
                r = np.where(np.isnan(a), np.nan, np.where(np.abs(a) > fmax, np.copysign(fmax, a),
                                                           np.where(np.isfinite(r), r, np.copysign(fmax, a))))
            return V(r, ("val", dt))
        if f in self.defs:
            d = self.defs[f]
            vals = [self.as_number(self.num(ae, env)) for ae in e.args]
            # (inside `exists x in real/int` too for a recursive def: the variable reaches a def only through its
            # arguments, and these are plain scalars here, so the value does not depend on it)
            if all(isinstance(v, V) and np.ndim(v.a) == 0 and np.ndim(v.ok) == 0 for v in vals) and \
                    (not isinstance(self.real_var, str) or self.is_rec(d)):
                # a def of scalars reads only its arguments and the tensors: evaluated once per argument tuple, at depth 0
                # (a recursive def too: its calls with the same arguments, `tol(i, j, t - 1)` twice, share one evaluation)
                def tkey(t):        # `n - 1` on naturals is an `int`: the same integer argument hits the same entry
                    t = t if not isinstance(t, tuple) else t[1]
                    return "int" if t in ("nat", "int") else t
                key = (f,) + tuple((float(v.a) if v.t == "real" else int(v.a), tkey(v.t), bool(v.ok)) for v in vals)
                cache = self.__dict__.setdefault("_defcache", {})
                if key not in cache and len(vals) == 1 and tkey(vals[0].t) == "int" and int(vals[0].a) > 512 \
                        and self.is_rec(d) and not self.__dict__.get("_warming"):
                    # a deep self-recursive def of one integer (`maxTo(n)` over `n` lengths): evaluate it bottom-up first,
                    # so each level finds the one below in the cache (recursing `n` levels runs into the interpreter's C
                    # recursion limit). Only a warm-up: its out-of-range reads and ratios are not this call's.
                    oob, npend, self._warming = self.oob, len(self.pend), True
                    try:
                        for k in range(0, int(vals[0].a), 64):
                            self._call(Call(f, [Num(Fraction(k))]), {})
                    except (SpecError, Unsupported, RecursionError):
                        pass
                    finally:
                        self.oob, self._warming = oob, False
                        del self.pend[npend:]
                if key not in cache:
                    saved, self.depth = self.depth, 0
                    try:
                        env2 = {an: v for (an, at), v in zip(d.args, vals)}
                        if d.type == "prop":
                            cache[key] = V(self.prop(d.body, env2), "prop")
                        else:
                            r = self.num(d.body, env2)
                            if d.type == "real" and isinstance(r, V) and r.t != "real":
                                r = V(np.asarray(r.a, np.float64), "real", r.ok)
                            cache[key] = r
                    finally:
                        self.depth = saved
                return cache[key]
            if self.is_rec(d) and any(np.ndim(v.a) > 0 for v in vals):
                return self.call_rec(d, vals)
            env2 = {an: v for (an, at), v in zip(d.args, vals)}
            if d.type == "prop":
                return V(self.prop(d.body, env2), "prop")
            r = self.num(d.body, env2)
            if d.type == "real" and isinstance(r, V) and r.t != "real":
                r = V(np.asarray(r.a, np.float64), "real", r.ok)
            return r
        raise SpecError(f"unknown function {f!r}", e.line)

    def specnorm(self, e: Call, env) -> V:
        """`specnorm(A, m, n)`: the largest singular value of the `m x n` matrix `A(lead.., a, b)`, once per distinct argument
        tuple (the matrix is evaluated at depth 0: a def reads only its arguments and the tensors)."""
        a0 = e.args[0]
        fn, lead = (a0.id, []) if isinstance(a0, Name) else (a0.fn, a0.args)
        d = self.defs[fn]
        vals = [self.as_number(self.num(x, env)) for x in lead + list(e.args[1:])]
        shp = np.broadcast_shapes(*[np.shape(v.a) for v in vals]) if vals else ()
        flat = [np.broadcast_to(np.asarray(v.a), shp).reshape(-1) for v in vals]
        cache, out, oks = {}, [], []
        for k in range(int(np.prod(shp, dtype=np.int64)) if shp else 1):
            key = tuple(int(f_[k]) if f_.ndim else int(f_) for f_ in flat) if flat else ()
            if key not in cache:
                nl = len(lead)
                m, n = key[nl], key[nl + 1]
                saved, self.depth = self.depth, 2
                try:
                    env2 = {an: V(key[i], "nat") for i, (an, _) in enumerate(d.args[:nl])}
                    env2[d.args[nl][0]] = V(np.arange(m, dtype=np.int64).reshape(m, 1), "nat")
                    env2[d.args[nl + 1][0]] = V(np.arange(n, dtype=np.int64).reshape(1, n), "nat")
                    r = self.as_number(self.num(d.body, env2))
                finally:
                    self.depth = saved
                A = np.broadcast_to(np.asarray(r.a, np.float64), (m, n))
                ok = bool(np.all(r.ok)) and bool(np.all(np.isfinite(A)))
                cache[key] = (float(np.linalg.norm(A, 2)) if ok and m and n else 0.0, ok)
            out.append(cache[key][0])
            oks.append(cache[key][1])
        return V(np.array(out, dtype=np.float64).reshape(shp), "real", np.array(oks).reshape(shp))

    def is_rec(self, d) -> bool:
        cache = self.__dict__.setdefault("_isrec", {})
        if d.name not in cache:
            from .ext import nodes
            cache[d.name] = any(isinstance(x, Call) and x.fn == d.name for x in nodes(d.body))
        return cache[d.name]

    def call_rec(self, d, vals):
        """A recursive def applied to arrays: evaluated once per distinct argument tuple (a def reads only its
        arguments and the tensors)."""
        shp = np.broadcast_shapes(*[np.shape(v.a) for v in vals])
        flat = [np.broadcast_to(np.asarray(v.a), shp).reshape(-1) for v in vals]
        cache, out, oks = {}, [], []
        for k in range(flat[0].size if flat else 0):
            key = tuple(int(f_[k]) if np.issubdtype(f_.dtype, np.integer) else float(f_[k]) for f_ in flat)
            if key not in cache:
                env2 = {an: V(key[i], v.t) for i, ((an, at), v) in enumerate(zip(d.args, vals))}
                cache[key] = self.prop(d.body, env2) if d.type == "prop" else self.num(d.body, env2)
            r = cache[key]
            out.append(r)
        if d.type == "prop":
            return V(np.array([bool(np.all(r)) for r in out], dtype=bool).reshape(shp), "prop")
        a = np.array([np.asarray(r.a).item() for r in out], dtype=np.float64 if d.type == "real" else object).reshape(shp)
        ok = np.array([bool(np.all(r.ok)) for r in out], dtype=bool).reshape(shp)
        return V(a if d.type == "real" else a.astype(np.int64), d.type, ok)

    def read_family(self, e: Read, env) -> V:
        """`f[g][i, j]`: element `(i, j)` of member `g` (each member has its own storage, shape and strides)."""
        t = self.tensors[e.tensor]
        idx = [self.as_number(self.num(i, env)) for i in e.index]
        arrs = [np.asarray(i.a, dtype=np.int64) for i in idx]
        shp = np.broadcast_shapes(*[a.shape for a in arrs])
        arrs = [np.broadcast_to(a, shp) for a in arrs]
        count = const_eval(t.shape[0], self.params)
        vals = np.zeros(shp)
        raw = np.zeros(shp, np.int64) if e.tensor in self.raw else None
        stores, rstores = self.values[e.tensor], self.raw.get(e.tensor)
        for g in np.unique(arrs[0]):
            sel = arrs[0] == g
            if not 0 <= g < count:
                self.oob += int(np.count_nonzero(sel))
                continue
            env_g = {**self.params, t.var: int(g)}
            shape = [const_eval(s_, env_g) for s_ in t.shape[1:]]
            strides = self.strides[e.tensor][int(g)]
            off = np.zeros(shp, np.int64)
            inb = np.ones(shp, bool)
            for a, n, s_ in zip(arrs[1:], shape, strides):
                inb &= (a >= 0) & (a < n)
                off = off + np.clip(a, 0, max(n - 1, 0)) * s_
            store = stores[int(g)]
            if store.size == 0:
                continue
            pos = np.clip(off, 0, store.size - 1)[sel]
            vals[sel] = store[pos]
            if raw is not None:
                raw[sel] = rstores[int(g)][pos]
            self.oob += int(np.count_nonzero(sel & ~inb))
        return V(vals, ("val", t.dtype), True, raw)

    def read(self, e: Read, env) -> V:
        t = self.tensors[e.tensor]
        if isinstance(t, Family):
            return self.read_family(e, env)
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
        return V(vals, ("val", self.params.get(t.dtype, t.dtype)), True, raw)

    # ------------------------------------------------------------------ propositions
    def prop(self, e: Expr, env):
        """A bool array, or an `Interval` of the real variable."""
        if isinstance(e, Bin) and e.op in ("and", "or", "->", "<->"):
            mp = len(self.pend)
            pol = self.pol
            self.pol = -pol if e.op == "->" else (0 if e.op == "<->" else pol)
            try:
                a = self.prop(e.a, env)
            finally:
                self.pol = pol
            ma = len(self.pend)
            if e.op == "->" and not isinstance(a, (Interval, Contain)):
                del self.pend[mp:]         # a premise's comparisons are not bounds the clause tests: where it fails, the
                                           # clause holds whatever its value (e.g. `|R| + tol <= outMax -> ...` on an overflow)
                self.note_branch(e.line, "premise", a)
                mark = len(self.pend)
                b = self.prop(e.b, env)
                self.mask_ratios(mark, a)
                if isinstance(b, Interval):
                    return Interval(np.where(a, b.lo, -np.inf), np.where(a, b.hi, np.inf))
                if isinstance(b, Contain):
                    return Contain(b.P, Interval(np.where(a, b.Q.lo, -np.inf), np.where(a, b.Q.hi, np.inf)))
                return ~a | b
            if e.op == "<->":
                self.pol = 0
            try:
                b = self.prop(e.b, env)
            finally:
                self.pol = pol
            if e.op == "->" and isinstance(a, Interval):      # `forall s: P(s) -> ...`
                if isinstance(b, Contain):
                    return Contain(Interval(np.maximum(a.lo, b.P.lo), np.minimum(a.hi, b.P.hi)), b.Q)
                if isinstance(b, Interval):
                    return Contain(a, b)
                bb = np.asarray(b)
                return Contain(a, Interval(np.where(bb, -np.inf, np.inf), np.where(bb, np.inf, -np.inf)))
            if isinstance(a, Interval) or isinstance(b, Interval):
                if e.op != "and":
                    raise Unsupported(f"`{e.op}` of propositions about the real variable")
                return self.both(a, b)
            if e.op == "and":
                return a & b
            if e.op == "or":
                # a side's bounds matter only where the other side fails: where `b` holds, `a`'s comparisons are not
                # what makes the clause true (e.g. `|g - ref| <= tol or g == -inf`), and the same for `b`
                saved = self.pend[ma:]
                self.pend = self.pend[:ma]
                self.mask_ratios(mp, ~np.asarray(b))
                self.pend += saved
                self.mask_ratios(ma, ~np.asarray(a))
                return a | b
            if e.op == "->":
                return ~a | b
            return a == b
        if isinstance(e, Un) and e.op == "not":
            pol = self.pol
            self.pol = -pol
            try:
                a = self.prop(e.a, env)
            finally:
                self.pol = pol
            if isinstance(a, Interval):
                raise Unsupported("`not` of a proposition about the real variable")
            return ~a
        if isinstance(e, Quant) and e.kind in ("forall", "exists"):
            return self.quant(e.kind, e.binders, e.body, env)
        if isinstance(e, If):
            mc = len(self.pend)
            pol = self.pol
            self.pol = 0                   # a condition chooses a branch: compared exactly, as in Lean
            try:
                c = self.prop(e.cond, env)
            finally:
                self.pol = pol
            del self.pend[mc:]             # a condition's comparisons choose a branch: they are not bounds the clause tests
            m0 = len(self.pend)
            a = self.prop(e.then, env)
            m1 = len(self.pend)
            b = self.prop(e.other, env)
            for lo_, hi_, cc in ((m0, m1, c), (m1, len(self.pend), ~np.asarray(c))):
                saved = self.pend[hi_:]
                self.pend = self.pend[:hi_]
                self.mask_ratios(lo_, cc)
                self.pend += saved
            return np.where(c, a, b)
        return self.atom(e, env)

    def both(self, a, b):
        def iv(x):
            if isinstance(x, Interval):
                return x
            return Interval(np.where(x, -np.inf, np.inf), np.where(x, np.inf, -np.inf))
        a, b = iv(a), iv(b)
        return Interval(np.maximum(a.lo, b.lo), np.minimum(a.hi, b.hi))

    CHUNK_ELEMS = 1 << 24

    def quant(self, kind, binders, body, env, window=None):
        b = binders[0]
        if kind == "forall" and b.bound is not None and self.depth == 0 and self.real_var is None and window is None:
            # the outermost `forall`: its values in chunks, sized so that no array has more than CHUNK_ELEMS elements
            # (the first chunk is one value, which measures the arrays the body makes)
            nmax = len(self.range_of(b, env)[0])
            if nmax > 1:
                self.peak = 0
                out, pos, c = None, 0, 1
                while pos < nmax:
                    stop = min(nmax, pos + c)
                    r = np.asarray(self.quant(kind, binders, body, env, (pos, stop)))
                    out = r if out is None else out & r
                    if pos == 0:
                        c = max(1, self.CHUNK_ELEMS // max(self.peak, 1))
                    pos = stop
                return out
        if b.bound is None and b.dtype.startswith("fn"):
            raise Unsupported("a function-valued quantifier (`exists C : nat -> real`)")
        if b.bound is None:
            if self.real_var is not None:
                raise Unsupported("two real variables")
            is_int = b.dtype == "int"
            self.int_var = is_int
            self.real_var = b.var
            env2 = dict(env)
            env2[b.var] = Affine(np.float64(0.0), np.float64(1.0))
            try:
                r = self.quant(kind, binders[1:], body, env2) if len(binders) > 1 else self.prop(body, env2)
            except Unsupported:
                if not is_int or kind != "exists":
                    raise
                r = None
            finally:
                self.real_var = None
            if r is None:                 # an integer witness, searched for (a test: found = true, else not tested)
                out = None
                for v in INT_SEARCH:
                    env3 = dict(env)
                    env3[b.var] = V(v, "int")
                    q = np.asarray(self.quant(kind, binders[1:], body, env3) if len(binders) > 1
                                   else self.prop(body, env3))
                    out = q if out is None else out | q
                    if np.all(out):
                        return out
                raise Unsupported(f"`exists {b.var} in int`: no witness among the integers in "
                                  f"[{INT_SEARCH.start}, {INT_SEARCH.stop})")
            if isinstance(r, Contain):
                if kind != "forall":
                    raise Unsupported("`exists` over premises and a conclusion about the real variable")
                P, Q = r.P, r.Q
                if is_int:
                    plo, phi = np.ceil(P.lo), np.floor(P.hi)
                else:
                    plo, phi = P.lo, P.hi
                tol = SLACK * np.maximum(np.maximum(np.abs(np.where(np.isfinite(P.lo), P.lo, 0.0)),
                                                    np.abs(np.where(np.isfinite(P.hi), P.hi, 0.0))), 1.0)
                return (plo > phi) | ((Q.lo <= plo + tol) & (phi <= Q.hi + tol))
            if not isinstance(r, Interval):
                return r
            if kind == "forall":      # every real number: the set is the whole line
                return np.isneginf(r.lo) & np.isposinf(r.hi)
            if is_int:
                return np.ceil(r.lo) <= np.floor(r.hi)
            return r.lo <= r.hi + SLACK * np.maximum(np.abs(r.lo), np.abs(r.hi))
        var, valid, _ = self.range_of(b, env)
        if window is not None:
            var, valid = var[window[0]:window[1]], np.asarray(valid)[window[0]:window[1]]
        env2 = dict(env)
        env2[b.var] = V(var, "nat")
        self.depth += 1
        mark = len(self.pend)
        try:
            r = self.quant(kind, binders[1:], body, env2) if len(binders) > 1 else self.prop(body, env2)
            self.mask_ratios(mark, valid, reduce_axis=True)       # only the values of the variable inside its range count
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
                        if window is not None:
                            wit[self.clause][0] += window[0]
        finally:
            self.depth -= 1
        return out

    def dtype_of(self, e: Expr):
        """The dtype a `dtype` param or a dtype name stands for (None for other expressions)."""
        if isinstance(e, Name):
            p = next((p for p in self.spec.params if p.name == e.id), None)
            if p is not None:
                return self.params[e.id] if p.type == "dtype" else None
            if e.id in DTYPES and e.id not in self.defs:
                return e.id
        return None

    def atom(self, e: Expr, env):
        if isinstance(e, Bin) and e.op in ("==", "!=") and self.dtype_of(e.a) is not None and \
                self.dtype_of(e.b) is not None:
            r = np.asarray(self.dtype_of(e.a) == self.dtype_of(e.b))
            return r if e.op == "==" else ~r
        if isinstance(e, Bin) and e.op in ("==", "!=", "<", "<=", ">", ">="):
            if isinstance(e.a, Inf) or isinstance(e.b, Inf):
                x, inf = (e.a, e.b) if isinstance(e.b, Inf) else (e.b, e.a)
                v = self.num(x, env)
                r = np.isneginf(v.a) if inf.neg else np.isposinf(v.a)
                return r if e.op == "==" else ~r
            a, b = self.num(e.a, env), self.num(e.b, env)
            if e.op == "==" and (isinstance(a, tuple) and a[0] == "cvt" or
                                 isinstance(b, tuple) and b[0] == "cvt"):
                (_, dt, aff, sat), c = (a, b) if isinstance(a, tuple) else (b, a)
                return preimage(dt, np.asarray(c.a, np.float64), aff, sat)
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
                strict = e.op in ("<", ">")
                if self.pol == 0:          # exactly, as Lean decides it (a condition: either answer selects a branch)
                    r = lhs < rhs if strict else lhs <= rhs
                else:                      # the slack in the direction that cannot fail a correct kernel: allowed in a
                                           # conclusion (true within it), withheld in a premise (true only beyond it)
                    slack = self.pol * SLACK * np.maximum(np.abs(lhs), np.abs(rhs))
                    r = (lhs < rhs + slack) if strict else (lhs <= rhs + slack)
                self.note_ratio(lhs, rhs, ok)
            else:
                r = {"==": np.equal, "!=": np.not_equal, "<": np.less, "<=": np.less_equal,
                     ">": np.greater, ">=": np.greater_equal}[e.op](x, y)
            return np.asarray(ok & r) if ok is not True else np.asarray(r)
        if isinstance(e, Call) and e.fn in ("flt", "fle", "feq", "fgt", "fge"):
            x, y = self.elem_arg(e.args[0], env), self.elem_arg(e.args[1], env)
            with np.errstate(all="ignore"):
                return np.asarray({"flt": x < y, "fle": x <= y, "feq": x == y, "fgt": x > y, "fge": x >= y}[e.fn])
        if isinstance(e, Call) and e.fn == "ffin":
            return np.asarray(fmt_finite(e.args[0].id, self.as_number(self.num(e.args[1], env)).a))
        if isinstance(e, Call) and e.fn.startswith("device."):
            return np.asarray(self.call(e, env).a)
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
                if isinstance(a, tuple) and a[0] == "cvt" or isinstance(b, tuple) and b[0] == "cvt":
                    # `identical(c, cvt(v))` for the variable `v` of `exists v in f32`: the bits of `c` are those of the
                    # rounding of `v` exactly when `v` lies in the interval that rounds to `c` (as `==` reads it)
                    (_, dt, aff, sat), c = (a, b) if isinstance(a, tuple) else (b, a)
                    return preimage(dt, np.asarray(c.a, np.float64), aff, sat)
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
        """The ratio `lhs / rhs` of a comparison, element by element. It counts only where the comparison is part of the
        verdict: `quant`, `->` and `if` mask it by their range, premise and condition (`mask_ratios`), so that the largest
        ratio printed is the one of an element the clause really tested."""
        if self.clause is None:
            return
        with np.errstate(all="ignore"):
            ratio = np.where(rhs > 0, lhs / np.where(rhs > 0, rhs, 1), np.where(lhs <= 0, 0, np.inf))
        if ok is not True:
            ratio = np.where(np.broadcast_to(ok, np.broadcast_shapes(np.shape(ok), np.shape(ratio))), ratio, 0)
        if np.size(ratio):
            self.pend.append(np.asarray(ratio, dtype=np.float64))

    def mask_ratios(self, mark, mask, reduce_axis=False):
        """The ratios noted since `mark`, kept only where `mask` holds (the rest count `0`); with `reduce_axis` the newest
        bound variable's axis is then reduced (its maximum)."""
        for i in range(mark, len(self.pend)):
            arr = self.pend[i]
            m = np.asarray(mask)
            shp = np.broadcast_shapes(arr.shape, m.shape)
            arr = np.where(np.broadcast_to(m, shp), np.broadcast_to(arr, shp), 0.0)
            if reduce_axis:
                ax = arr.ndim - (self.depth + 1) if False else arr.ndim - self.depth
                arr = arr.max(axis=ax) if arr.shape[ax] else np.zeros(np.delete(arr.shape, ax))
            self.pend[i] = arr

    def finish_ratio(self, clause):
        """The tightest ratio of a finished clause (None if no comparison of reals was tested)."""
        vals = [float(np.max(a)) for a in self.pend if np.size(a)]
        self.pend = []
        return max(vals) if vals else None

    def affine_atom(self, op, a, b):
        """`|A + B s| <= T` or `A + B s <= T` (and mirrored): the interval of `s`."""
        if op == "==" and not (isinstance(a, tuple) or isinstance(b, tuple)) and not getattr(self, "int_var", False):
            # `c0 + c1 s == d0 + d1 s`: the one value of `s` (the equation pins it), or every / no value when `s` cancels
            def parts(x):
                if isinstance(x, Affine):
                    return x.c0, x.c1, x.ok
                xv = self.as_number(x)
                return np.asarray(xv.a, np.float64), 0.0, xv.ok
            a0, a1, ao = parts(a)
            b0, b1, bo = parts(b)
            c0, c1 = np.broadcast_arrays(np.asarray(a0 - b0, np.float64), np.asarray(a1 - b1, np.float64))
            with np.errstate(all="ignore"):
                pt = -c0 / np.where(c1 != 0, c1, 1)
            lo = np.where(c1 != 0, pt, np.where(c0 == 0, -np.inf, np.inf))
            hi = np.where(c1 != 0, pt, np.where(c0 == 0, np.inf, -np.inf))
            ok = ao & bo if not (ao is True and bo is True) else True
            if ok is not True:
                lo, hi = np.where(ok, lo, np.inf), np.where(ok, hi, -np.inf)
            return Interval(lo, hi)
        if op in (">=", ">"):
            a, b = b, a
            op = "<=" if op == ">=" else "<"
        if op not in ("<=", "<"):
            raise Unsupported(f"`{op}` with the real variable")
        if isinstance(b, Affine):               # `a <= B s + C`  is  `-B s - C <= -a`
            if isinstance(a, Affine):
                return self.affine_atom(op, Affine(a.c0 - b.c0, a.c1 - b.c1,
                                                   a.ok & b.ok if not (a.ok is True and b.ok is True) else True),
                                        V(np.float64(0.0), "real"))
            if not isinstance(a, tuple):
                av = self.as_number(a)
                return self.affine_atom(op, Affine(-b.c0, -b.c1, b.ok),
                                        V(-np.asarray(av.a, np.float64), "real", av.ok))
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


def preimage(fmt: str, c: np.ndarray, aff, sat: bool = False) -> "Interval":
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
    if sat and fmt in ("f8e5", "f8e4nv"):      # `cvtsat`: everything beyond the range rounds to the largest finite value
        hi_v = np.where(c >= fmax, np.inf, hi_v)
        lo_v = np.where(c <= -fmax, -np.inf, lo_v)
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


FMT_BITS = {"e2m1": (2, 1, 1, "finite"), "e4m3": (4, 3, 7, "nanonly"), "f8e4nv": (4, 3, 7, "nanonly"),
            "e5m2": (5, 2, 15, "ieee"), "f8e5": (5, 2, 15, "ieee"), "f16": (5, 10, 15, "ieee"),
            "bf16": (8, 7, 127, "ieee"), "f32": (8, 23, 127, "ieee"), "f64": (11, 52, 1023, "ieee")}


def fmt_decode(fmt, n):
    """`Format.<fmt>.toRat n`: the value of bit pattern `n` (`Format.toRat`: a subnormal `F 2^(emin-m)`, a normal
    `(2^m + F) 2^(E - bias - m)`; an infinity is `2^(bias+1)`, a NaN meaningless: here its exponent field's value)."""
    e, m, bias, _ = FMT_BITS[fmt]
    n = np.asarray(n, dtype=np.int64)
    sign = (n >> (e + m)) & 1
    mag = n & ((1 << (e + m)) - 1)
    E, F = mag >> m, mag & ((1 << m) - 1)
    sub = F.astype(np.float64) * 2.0 ** (1 - bias - m)
    nor = (2.0 ** m + F) * np.exp2((E - bias - m).astype(np.float64))
    v = np.where(E == 0, sub, nor)
    return np.where(sign == 1, -v, v)


def fmt_finite(fmt, n):
    e, m, bias, kind = FMT_BITS[fmt]
    n = np.asarray(n, dtype=np.int64)
    mag = n & ((1 << (e + m)) - 1)
    E, F = mag >> m, mag & ((1 << m) - 1)
    if kind == "ieee":
        return E != (1 << e) - 1
    if kind == "nanonly":
        return ~((E == (1 << e) - 1) & (F == (1 << m) - 1))
    return np.ones(n.shape, bool)


def float_bits(fmt, a):
    """The bit pattern of float64 values that are values of `fmt`."""
    a = np.asarray(a, np.float64)
    if fmt == "f64":
        return a.view(np.int64)
    if fmt == "f32":
        return a.astype(np.float32).view(np.int32).astype(np.int64) & 0xFFFFFFFF
    if fmt == "f16":
        return a.astype(np.float16).view(np.int16).astype(np.int64) & 0xFFFF
    if fmt == "bf16":
        return (a.astype(np.float32).view(np.int32).astype(np.int64) >> 16) & 0xFFFF
    raise Unsupported(f"`bits` of a {fmt} element that was computed here (only elements read from memory)")


def philox_f32(seed, j):
    """`randF32 seed j`: Philox 4x32-10, first word, made non-negative, `float32` of it times `Philox.scale32`."""
    seed = int(seed)
    k0 = np.uint64(seed % 2 ** 32)
    k1 = np.uint64((seed % 2 ** 64) // 2 ** 32)
    M = np.uint64(0xFFFFFFFF)
    j = np.asarray(j, dtype=np.int64)
    c0 = (j.astype(np.uint64)) & M
    c1 = np.zeros_like(c0)
    c2 = np.zeros_like(c0)
    c3 = np.zeros_like(c0)
    RA, RB = np.uint64(0xD2511F53), np.uint64(0xCD9E8D57)
    KA, KB = np.uint64(0x9E3779B9), np.uint64(0xBB67AE85)
    sh = np.uint64(32)
    for _ in range(10):
        n0 = (((RB * c2) >> sh) ^ c1 ^ k0) & M
        n1 = (RB * c2) & M
        n2 = (((RA * c0) >> sh) ^ c3 ^ k1) & M
        n3 = (RA * c0) & M
        c0, c1, c2, c3 = n0, n1, n2, n3
        k0 = (k0 + KA) & M
        k1 = (k1 + KB) & M
    r = c0.astype(np.int64)
    r = np.where(r < 2 ** 31, r, 2 ** 32 - 1 - r)
    scale = np.float32(4.6566127342e-10)
    return (r.astype(np.float32) * scale).astype(np.float64)


DEVICE_EVAL = {
    "relDot16": lambda K: (K + 2) * 2.0 ** -22, "absDot16": lambda K: (K + 2) * 2.0 ** -126,
    "stepRel": lambda K: (K + 2) * 2.0 ** -22 + 3 * 2.0 ** -24 * (1 + (K + 2) * 2.0 ** -22),
    "stepAbs": lambda K: (K + 2) * 2.0 ** -126 * (1 + 3 * 2.0 ** -24) + 4 * 2.0 ** -150,
    "relChunk16": lambda K: (1 + 2.0 ** -13) ** ((K + 63) // 64) - 1,
    "absChunk16": lambda K: ((K + 63) // 64) * (1 + 2.0 ** -13) ** ((K + 63) // 64) * 2.0 ** -143,
}
DEVICE_CONST_EVAL = {"rhoChunk8": 2.0 ** -7, "sigmaChunk8": 2.0 ** -12, "alphaChunk8": 2.0 ** -126, "kappaChunk8": 2.0,
                     "rhoLossChunk8": 2.0 ** -12,
                     "rhoChunk16": 2.0 ** -13, "sigmaChunk16": 2.0 ** -20, "alphaChunk16": 2.0 ** -143, "kappaChunk16": 2.0,
                     "rhoLossChunk16": 2.0 ** -22}


def rpow(x, y):
    """Lean's `Real.rpow x y`: `0 ^ 0 = 1`, `0 ^ y = 0`, `exp (log x * y)` for `x > 0`, and
    `exp (log |x| * y) * cos (y * pi)` for `x < 0`."""
    x, y = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64))
    with np.errstate(all="ignore"):
        pos = np.exp(np.log(np.abs(np.where(x == 0, 1.0, x))) * y)
        return np.where(x == 0, np.where(y == 0, 1.0, 0.0), np.where(x > 0, pos, pos * np.cos(y * np.pi)))


def clog2(n: int) -> int:
    """`Nat.clog 2 n`: the least `k` with `n <= 2^k` (`0` for `n <= 1`)."""
    return (n - 1).bit_length() if n > 1 else 0


def flog2(n: int) -> int:
    """`Nat.log 2 n`: the greatest `k` with `2^k <= n` (`0` for `n = 0`)."""
    return n.bit_length() - 1 if n >= 1 else 0


def join(a, b):
    order = {"nat": 0, "int": 1, "real": 2}
    return a if order.get(a, 0) >= order.get(b, 0) else b


def int_op(f, x, y):
    """`f` on integers, exactly: Python ints for scalars; int64 arrays while the values fit, else
    object arrays."""
    if np.ndim(x) == 0 and np.ndim(y) == 0:
        return f(int(x), int(y))
    def mag(v):
        if np.ndim(v) == 0:
            return abs(int(v))
        a = np.asarray(v)
        return None if a.dtype == object else (int(np.max(np.abs(a))) if a.size else 0)
    mx, my = mag(x), mag(y)
    if mx is None or my is None or not (mx * my < 2 ** 62 and mx + my < 2 ** 62):
        xo = np.asarray(x, dtype=object) if np.ndim(x) else int(x)
        yo = np.asarray(y, dtype=object) if np.ndim(y) else int(y)
        return f(xo, yo)
    return f(np.asarray(x, np.int64), np.asarray(y, np.int64))


def _huge(a, k) -> bool:
    try:
        return int(np.max(np.abs(a))) ** int(np.max(k)) >= 2 ** 62
    except (TypeError, ValueError, OverflowError):
        return True


class HostFormula:
    """An instance's host function given by a formula (`tIdx = (i => i)`): `f(k)` is the body at `i = k`, over the
    instance's parameters (`penv`, filled in once they are known) and the arguments' own values."""

    def __init__(self, fn, penv):
        self.fn, self.penv = fn, penv

    def __call__(self, k):
        return const_eval(self.fn.body, {**self.penv, self.fn.var: int(k)})

    def __getitem__(self, k):      # a `gen` hint reads `f[:M]` or `f[k]`
        if isinstance(k, slice):
            return [self(j) for j in range(*k.indices(1 << 24))]
        return self(k)


def const_eval(e: Expr, env: dict):
    """An expression over the parameters, exactly."""
    if isinstance(e, Num):
        v = e.value
        return int(v) if v.denominator == 1 else v
    if isinstance(e, Name):
        if e.id in ("true", "false") and e.id not in env:
            return int(e.id == "true")
        if e.id in DTYPES and e.id not in env:
            return e.id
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
        cmp = {"==": lambda: a == b, "!=": lambda: a != b, "<": lambda: a < b, "<=": lambda: a <= b,
               ">": lambda: a > b, ">=": lambda: a >= b, "and": lambda: bool(a) and bool(b),
               "or": lambda: bool(a) or bool(b), "->": lambda: (not a) or bool(b),
               "<->": lambda: bool(a) == bool(b)}
        if e.op in cmp:
            return int(cmp[e.op]())
    if isinstance(e, Un) and e.op == "not":
        return int(not const_eval(e.a, env))
    if isinstance(e, If):
        return const_eval(e.then if const_eval(e.cond, env) else e.other, env)
    if isinstance(e, Call):
        args = [const_eval(a, env) for a in e.args]
        if isinstance(env.get(e.fn), HostFormula):    # a `host` function given by a formula
            return env[e.fn](args[0])
        if isinstance(env.get(e.fn), list):          # a `host` function: its list, `0` beyond
            return env[e.fn][args[0]] if 0 <= args[0] < len(env[e.fn]) else 0
        if e.fn == "cdiv":
            return -(-args[0] // args[1]) if args[1] else 0
        if e.fn in ("min", "max"):
            return min(args) if e.fn == "min" else max(args)
        if e.fn in ("int32", "int64", "nat"):
            return max(args[0], 0) if e.fn == "nat" else args[0]
    raise SpecError("not a constant expression", getattr(e, "line", None))


def instance_params(spec, ins) -> dict:
    """An instance's parameters as values: numbers (exact), `1`/`0` for a bool, the dtype's name for a `dtype`
    param (it must be one of its choices), the nearest `float` for a `double`."""
    missing = [p.name for p in spec.params if p.name not in ins.values] + \
              [h.name for h in spec.hosts if h.name not in ins.values]
    if missing:
        raise SpecError(f"instance {ins.name} gives no value to {missing}", ins.line)
    unknown = [k for k in ins.values if all(p.name != k for p in spec.params) and all(h.name != k for h in spec.hosts)]
    if unknown:
        raise SpecError(f"instance {ins.name} gives a value to {unknown}, which are not params", ins.line)
    env = {}
    for h in spec.hosts:
        e = ins.values[h.name]
        if isinstance(e, HostFn):
            env[h.name] = HostFormula(e, env)       # `env` is complete when the function is called
            continue
        if not isinstance(e, ListLit):
            raise SpecError(f"instance {ins.name}: the host function {h.name} is given as a list, `{h.name} = [0, 5, 17]`, "
                            f"or a formula, `{h.name} = (i => i + 1)` / `{h.name} = identity`", ins.line)
        env[h.name] = [const_eval(x, {}) for x in e.items]
        if h.type == "nat" and any(v < 0 for v in env[h.name]):
            raise SpecError(f"instance {ins.name}: {h.name} is a natural number for each argument", ins.line)
    for p in spec.params:
        e = ins.values[p.name]
        if p.type == "dtype":
            if not (isinstance(e, Name) and e.id in p.choices):
                raise SpecError(f"instance {ins.name}: {p.name} is one of {', '.join(p.choices)}", ins.line)
            env[p.name] = e.id
        elif p.type == "double":
            env[p.name] = float(const_eval(e, {}))
        else:
            env[p.name] = const_eval(e, {})
    return env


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
