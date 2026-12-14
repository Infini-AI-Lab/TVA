"""The values the translator computes with, as Triton's front end has them: compile-time Python values (concrete,
or symbolic: a Lean expression for a `tl.constexpr` parameter), and runtime values (a Lean expression of a scalar or
a tensor, with its dtype and shape)."""
import re

from . import dtypes as D


class TranslateError(Exception):
    pass


ATOM = re.compile(r"^(?:[A-Za-z_][A-Za-z_0-9'.]*|«[^»]*»|\d+|0x[0-9A-Fa-f]+|\(.*\)|\[.*\]|\.[a-z0-9]+)$")


def balanced(s):
    d = 0
    for ch in s:
        d += ch in "([{"
        d -= ch in ")]}"
        if d < 0:
            return False
    return d == 0


def par(e):
    """`e` as an argument: parenthesised unless atomic."""
    e = e.strip()
    if ATOM.match(e) and (not e.startswith("(") or (balanced(e[1:-1]) and e.endswith(")"))) and \
            (not e.startswith("[") or balanced(e[1:-1])):
        return e
    return f"({e})"


class Py:
    """A compile-time value. kind: int, float, bool, str, none, dtype, tuple, func, module, builtin, slice, ellipsis,
    constexpr_type, ptrtype. For int/bool/float, `v` is the Python value when known; `lean` is a Lean expression
    (for an int, of Lean type `ltype`, `Nat` or `Int`; for a bool, a `Bool` expression, with `prop` its `Prop`)."""

    def __init__(self, kind, v=None, lean=None, ltype=None, prop=None):
        self.kind, self.v, self.lean, self.ltype, self.prop = kind, v, lean, ltype, prop

    @property
    def known(self):
        return self.lean is None

    def __repr__(self):
        return f"Py({self.kind}, {self.v!r}, {self.lean!r})"


def py_int(v):
    return Py("int", v)


def py_bool(v):
    return Py("bool", v)


NONE = Py("none")


def sym_int(lean, ltype="Nat"):
    return Py("int", None, lean, ltype)


def sym_bool(lean, prop=None):
    return Py("bool", None, lean, prop=prop or lean)


def int_lean(p, want="Int"):
    """A Python int as a Lean expression of type `want` (`Int` or `Nat`)."""
    if p.known:
        v = int(p.v)
        if want == "Nat" and v < 0:
            raise TranslateError(f"negative constant {v} as a Nat")
        return str(v) if v >= 0 else f"({v})"
    if want == p.ltype:
        return p.lean
    if want == "Int":
        return f"({par(p.lean)} : ℤ)"
    raise TranslateError(f"the Int expression {p.lean} as a Nat")


def bool_prop(p):
    if p.known:
        return "True" if p.v else "False"
    return p.prop


def bool_lean(p):
    if p.known:
        return "true" if p.v else "false"
    return p.lean


class RT:
    """A runtime value: Lean expression `e` (pure), dtype `dt` (a dtype name, or ('ptr', d)), `shape` None for a
    scalar of the program, else a list of Lean `Nat` expressions. `prod`: whether a product may feed it (True, False,
    or ('if', prop, a, b) when a compile-time condition decides)."""

    def __init__(self, e, dt, shape=None, prod=False):
        self.e, self.dt, self.shape, self.prod = e, dt, shape, prod

    @property
    def scalar(self):
        return self.shape is None

    @property
    def is_ptr(self):
        return isinstance(self.dt, tuple)

    @property
    def elem(self):
        return self.dt[1] if self.is_ptr else self.dt

    def __repr__(self):
        return f"RT({self.e!r}, {self.dt}, {self.shape}, prod={self.prod})"


def val_type(dt):
    if isinstance(dt, tuple):
        return f"Ptr {D.ctor(dt[1])}"
    return D.val(dt)


def shape_lean(shape):
    return "[" + ", ".join(shape) + "]"


def lean_type(v):
    t = val_type(v.dt)
    if v.scalar:
        return t
    return f"Tensor {shape_lean(v.shape)} {par(t)}"


class BlockPtr:
    def __init__(self, e, elem, block, prod=False):
        self.e, self.elem, self.block = e, elem, block


class Desc:
    def __init__(self, e, elem, block):
        self.e, self.elem, self.block = e, elem, block


class Func:
    """A `@triton.jit` function of the source."""

    def __init__(self, node, module):
        self.node, self.module = node, module
        self.name = node.name


def prod_or(a, b):
    if a is True or b is True:
        return True
    if a is False:
        return b
    if b is False:
        return a
    return a if a == b else ("or", a, b)
