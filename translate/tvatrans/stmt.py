"""Statements of a model's `do` block.

A `Line` is a `str` (its text exactly as printed, the TTIR trace comment included) that also keeps its structure:
`ind` (its indentation, in spaces), `kind` and the fields of that kind. A model is a list of lines whose nesting is
their indentation; the passes that model Triton's own rewrites (the dot-add combine, contraction) and the naming of
loop bodies (pieces.py) read the fields, never the text.

Kinds (`name`/`typ`: what a statement binds; `tail`: the block's last statement, its value the block's, printed
without `let name : typ ←`):

| kind | text |
|---|---|
| `let` | `let name : typ := rhs` |
| `bind` | `let name : typ ← rhs` |
| `act` | `rhs` (a `Prog Unit`) |
| `pure` | `pure rhs` |
| `if` | `[let name : typ ← ][(]if cond then do` (`paren`: the `if` a term, closed by the else branch's suffix `)`) |
| `else` | `else do` |
| `for` | `[let name : typ ← ]rhs fun (iv : ivt) pat => do`, or `… rhs call` once the body is a piece |
| `while` | `let name : typ ← tl.whileLoop init (fun pat => do`, or `… init call` once lifted |
| `while_body` | `) (fun pat => do` (between the condition and the body) |
| `while_end` | `)` |
| `mark` | `--@ev …` (a trace comment alone: the end of a `while` body whose closing line went with its piece) |

`vars`: the (name, type) pairs a loop or `if` binds; `src`: a loop's source line (its piece's name); `suffix`: text a
closing adds after the statement; `ev`, `ends`: the trace comment (`--@ev …`, one ` @end` per loop it ends);
`tags`: marks of the passes (`dotc`, `mulc`, `mula`). `with_(..)` returns the line with some fields changed."""
import re


class Line(str):
    FIELDS = ("ind", "kind", "name", "typ", "rhs", "suffix", "ev", "ends", "tags", "tail", "cond", "paren", "iv",
              "ivt", "pat", "src", "vars", "call", "init")

    def __new__(cls, ind, kind, name=None, typ=None, rhs=None, suffix="", ev="", ends=0, tags=None, tail=False,
                cond=None, paren=False, iv=None, ivt=None, pat=None, src=None, vars=(), call=None, init=None):
        binder = f"let {name}{' : ' + typ if typ else ''} {':=' if kind == 'let' else '←'} " \
            if name is not None and not tail else ""
        if kind in ("let", "bind"):
            core = binder + str(rhs)
        elif kind == "act":
            core = str(rhs)
        elif kind == "pure":
            core = f"pure {rhs}"
        elif kind == "if":
            core = f"{binder}{'(' if paren else ''}if {cond} then do"
        elif kind == "else":
            core = "else do"
        elif kind == "for":
            core = f"{binder}{rhs} " + (call if call is not None else f"fun ({iv} : {ivt}) {pat} => do")
        elif kind == "while":
            core = f"{binder}tl.whileLoop {init} " + (call if call is not None else f"(fun {pat} => do")
        elif kind == "while_body":
            core = f") (fun {pat} => do"
        elif kind == "while_end":
            core = ")"
        elif kind == "mark":
            core = ""
        else:
            raise ValueError(f"statement kind {kind}")
        tr = ev + " @end" * ends if ev else (" --@ev @nop" + " @end" * ends if ends else "")
        text = " " * ind + (core + suffix + tr if kind != "mark" else tr.lstrip())
        obj = super().__new__(cls, text)
        for k, v in zip(cls.FIELDS, (ind, kind, name, typ, rhs, suffix, ev, ends, dict(tags or {}), tail, cond, paren,
                                     iv, ivt, pat, src, tuple(vars), call, init)):
            setattr(obj, k, v)
        return obj

    def with_(self, **kw):
        f = {k: getattr(self, k) for k in self.FIELDS}
        tags = dict(f["tags"])
        for k in list(kw):
            if k not in self.FIELDS:
                tags[k] = kw.pop(k)
        f.update(kw)
        f["tags"] = {k: v for k, v in tags.items() if v is not None}
        return Line(**f)

    def renamed(self, old, new):
        """The line with the identifier `old` replaced by `new` in its terms and binders (not in its trace)."""
        pat = re.compile(r"(?<![\w.'])" + re.escape(old) + r"(?![\w'])")
        sub = lambda v: pat.sub(new, str(v)) if v is not None else None
        kw = {k: sub(getattr(self, k)) for k in ("name", "typ", "rhs", "cond", "iv", "pat", "call", "init")
              if getattr(self, k) is not None}
        kw["vars"] = tuple((sub(a), sub(b)) for a, b in self.vars)
        return self.with_(**kw)

    def binder_text(self):
        """The text of what this line binds (its name, loop variable, lambda pattern, `vars`)."""
        return " ".join(str(x) for x in (self.name, self.iv, self.pat) if x is not None) + " " + \
            " ".join(a for a, _ in self.vars)

    @property
    def binds(self):
        """The (name, type) pairs this statement binds for the statements after it ([] if none; None if a name is
        bound without a type)."""
        if self.tail or self.name is None or self.kind not in ("let", "bind", "if", "for", "while"):
            return []
        if self.kind in ("let", "bind"):
            return [(self.name, self.typ)] if self.typ else None
        return list(self.vars)
