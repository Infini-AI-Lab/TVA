"""The values of `witness <instance> { tensor = value, ... }`: bit patterns of the elements a witness memory holds,
and the Lean `Nat` function of the element index (`wf_<tensor>`) that gives each element's pattern.

A value is a literal (`3`, `-1`, `1.5`), a list `[a, b, c]` (element `j` is the `j`-th item, `0` beyond), `rep(n, [a, b])`
(element `j` is item `j % n`, `0` beyond the list), or a function `(e => ...)` of the element index `e`
(an integer formula for an integer dtype; for a float dtype a tree of `if`s over integer conditions with float literals as leaves)."""
from __future__ import annotations

from fractions import Fraction

from .syntax import Bin, Call, FLOAT_DTYPES, HostFn, If, ListLit, Name, Num, SpecError, Un

# dtype -> (exponent bits, mantissa bits, nan only at the top code)
FMT = {"f16": (5, 10, False), "bf16": (8, 7, False), "f32": (8, 23, False), "f64": (11, 52, False),
       "f8e5": (5, 2, False), "f8e4nv": (4, 3, True)}
BITS = {"i8": 8, "i16": 16, "i32": 32, "i64": 64, "u8": 8, "u16": 16, "u32": 32, "u64": 64, "i1": 8,
        "f16": 16, "bf16": 16, "f32": 32, "f64": 64, "f8e5": 8, "f8e4nv": 8}
SIGNED = {"i8", "i16", "i32", "i64"}


def decode(dt: str, pat: int):
    """The exact value of a float pattern, or None for an infinity or NaN."""
    e, m, nan_only = FMT[dt]
    bias = 2 ** (e - 1) - 1
    sign = -1 if (pat >> (e + m)) & 1 else 1
    ex = (pat >> m) & (2 ** e - 1)
    mant = pat & (2 ** m - 1)
    if nan_only:
        if ex == 2 ** e - 1 and mant == 2 ** m - 1:
            return None
    elif ex == 2 ** e - 1:
        return None
    if ex == 0:
        return sign * Fraction(mant) * Fraction(2) ** (1 - bias - m)
    return sign * Fraction(2 ** m + mant) * Fraction(2) ** (ex - bias - m)


def encode(dt: str, v: Fraction, line=None) -> int:
    """The pattern of a float format holding exactly `v` (an error when `v` is not representable)."""
    e, m, _ = FMT[dt]
    bias = 2 ** (e - 1) - 1
    if v == 0:
        return 0
    sign = 1 if v < 0 else 0
    a = abs(v)
    ex = a.numerator.bit_length() - a.denominator.bit_length()
    if Fraction(2) ** ex > a:
        ex -= 1
    if Fraction(2) ** (ex + 1) <= a:
        ex += 1
    if ex + bias >= 1:
        mant = (a / Fraction(2) ** ex - 1) * 2 ** m
        pat_ex = ex + bias
    else:
        mant = a / Fraction(2) ** (1 - bias - m)
        pat_ex = 0
    if mant.denominator != 1 or pat_ex >= 2 ** e:
        raise SpecError(f"`witness`: {v} is not exactly a `{dt}` number", line)
    pat = (sign << (e + m)) | (pat_ex << m) | int(mant)
    if decode(dt, pat) != v:
        raise SpecError(f"`witness`: {v} is not exactly a `{dt}` number", line)
    return pat


def literal_bits(dt: str, e, line=None) -> int:
    """The pattern of a numeric literal (`3`, `-1`, `1.5`) in the dtype `dt`."""
    neg = isinstance(e, Un) and e.op == "-"
    n = e.a if neg else e
    if not isinstance(n, Num):
        raise SpecError("`witness`: a value is a number, a list of numbers, `rep(n, [...])` or `(e => ...)`", line)
    v = -n.value if neg else n.value
    if dt in FLOAT_DTYPES:
        return encode(dt, Fraction(v), line)
    if v.denominator != 1:
        raise SpecError(f"`witness`: {v} is not an integer, the dtype is `{dt}`", line)
    v = int(v)
    if dt == "i1":
        if v not in (0, 1):
            raise SpecError("`witness`: a `i1` value is `0` or `1`", line)
        return v
    b = BITS[dt]
    lo, hi = (-(2 ** (b - 1)), 2 ** (b - 1)) if dt in SIGNED else (0, 2 ** b)
    if not lo <= v < hi:
        raise SpecError(f"`witness`: {v} is outside `{dt}`", line)
    return v % 2 ** b


def lean_int(e, env: dict, var: str, line=None, kind: str = "int") -> str:
    """An integer formula of the element index `var` (and the instance's numeric parameters) as a Lean `Int`."""
    def go(x):
        if isinstance(x, Num):
            if x.value.denominator != 1:
                raise SpecError("`witness`: a formula over the element index uses integers", line)
            return f"({int(x.value)} : Int)"
        if isinstance(x, Name):
            if x.id == var:
                return f"(({var} : Nat) : Int)"
            if x.id in env and isinstance(env[x.id], int) and not isinstance(env[x.id], bool):
                return f"({env[x.id]} : Int)"
            if x.id in env and isinstance(env[x.id], bool):
                return f"({int(env[x.id])} : Int)"
            raise SpecError(f"`witness`: `{x.id}` is neither the element index nor an integer parameter", line)
        if isinstance(x, Un) and x.op == "-":
            return f"(-{go(x.a)})"
        if isinstance(x, Bin) and x.op in ("+", "-", "*", "%"):
            return f"({go(x.a)} {x.op} {go(x.b)})"
        if isinstance(x, Bin) and x.op == "//":
            return f"({go(x.a)} / {go(x.b)})"
        if isinstance(x, If):
            return f"(if {prop(x.cond)} then {go(x.then)} else {go(x.other)})"
        raise SpecError("`witness`: a formula uses `+ - * // %`, comparisons, `and`, `or`, `not` and `if`", line)

    def prop(x):
        if isinstance(x, Bin) and x.op in ("==", "!=", "<", "<=", ">", ">="):
            op = {"==": "=", "!=": "≠", "<=": "≤", ">=": "≥"}.get(x.op, x.op)
            return f"({go(x.a)} {op} {go(x.b)})"
        if isinstance(x, Bin) and x.op in ("and", "or"):
            return f"({prop(x.a)} {'∧' if x.op == 'and' else '∨'} {prop(x.b)})"
        if isinstance(x, Un) and x.op == "not":
            return f"(¬{prop(x.a)})"
        raise SpecError("`witness`: a condition is a comparison, `and`, `or` or `not`", line)

    return prop(e) if kind == "prop" else go(e)


def wf_body(dt: str, v, env: dict, line=None) -> tuple[str, str, list[int]]:
    """The Lean `Nat` (unreduced modulo the element size) of value `v` as a function of the element index, its binder's
    name, and the float patterns it contains (for their finiteness and value facts)."""
    pats: list[int] = []

    def lit(x):
        b = literal_bits(dt, x, line)
        if dt in FLOAT_DTYPES:
            pats.append(b)
        return b

    if isinstance(v, ListLit):
        items = [lit(x) for x in v.items]
        return f"(List.getD {items} j 0)", "j", pats
    if isinstance(v, Call) and v.fn == "rep":
        from .evalnp import const_eval
        n = const_eval(v.args[0], env)
        if not isinstance(n, int) or n <= 0:
            raise SpecError("`witness`: `rep(n, [...])` needs a positive integer `n`", line)
        items = [lit(x) for x in v.args[1].items]
        return f"(List.getD {items} (j % {n}) 0)", "j", pats
    if isinstance(v, HostFn):
        if dt in FLOAT_DTYPES:
            def tree(x):
                if isinstance(x, If):
                    return f"(if {lean_int(x.cond, env, v.var, line, 'prop')} then {tree(x.then)} else {tree(x.other)})"
                return str(lit(x))
            return tree(v.body), v.var, pats
        e = lean_int(v.body, env, v.var, line)
        return f"(({e}) % (2 ^ {BITS[dt]} : Int)).toNat", v.var, pats
    return str(lit(v)), "j", pats
