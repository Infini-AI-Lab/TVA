"""Terms of the translator's target language (DSL.md).

A term is a `str` (its Lean text, exactly as printed), so the rest of the translator handles it as text; an
application also keeps its structure: `App(fn, *args)` is `fn a1 ... an`, each argument parenthesised unless atomic
(`par`), with `.fn` and `.args` for the passes that read a term's shape. Only a construct registered in `dsl.py`
can be applied: a model names the DSL by construction (`dsl_check.py` checks the registry against the Lean
library)."""
from . import dsl
from .values import TranslateError, par


class Lit(str):
    """An argument printed as is (a structure literal such as a dot configuration, a proof term)."""


class App(str):
    def __new__(cls, fn, *args):
        if fn not in dsl.NAMES:
            raise TranslateError(f"internal: `{fn}` is not a construct of the DSL (tvatrans/dsl.py)")
        text = fn + "".join(" " + (a if isinstance(a, Lit) else par(str(a))) for a in args)
        obj = super().__new__(cls, text)
        obj.fn, obj.args = fn, tuple(args)
        return obj


def head(t):
    """The construct a term applies (None for a term that is not an application)."""
    return getattr(t, "fn", None)


class Paren(str):
    """`(t)`: a term parenthesised where it is built (its structure is `t`'s)."""
    def __new__(cls, inner):
        obj = super().__new__(cls, f"({inner})")
        obj.inner = inner
        obj.fn, obj.args = getattr(inner, "fn", None), getattr(inner, "args", ())
        return obj
