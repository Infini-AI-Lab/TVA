"""The syntax of a TVA spec (`.tvs`): tokens, the tree, and the parser.

A spec is a list of statements. A statement starts at column 0; an indented line continues the
statement above it. `#` starts a comment. Each statement may end with one or more string literals,
its documentation (they are joined with a space).

The tree is plain dataclasses; `tvaspec.lean` gives it its meaning (the Lean it stands for), and
`tvaspec.evalnp` evaluates it on concrete values for the GPU test.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from fractions import Fraction


class SpecError(Exception):
    """An error in a spec, with its line."""

    def __init__(self, msg: str, line: int | None = None):
        super().__init__(f"line {line}: {msg}" if line else msg)
        self.line = line


# ---------------------------------------------------------------------------------------------
# Tokens

UNICODE = {"∀": "forall", "∃": "exists", "≤": "<=", "≥": ">=", "≠": "!=", "∧": "and", "∨": "or",
           "¬": "not", "→": "->", "↔": "<->", "∑": "sum", "Σ": "sum"}
KEYWORDS = {"forall", "exists", "and", "or", "not", "if", "then", "else", "sum", "max", "min",
            "in", "real", "for", "inf"}
SYMBOLS = ["<->", "->", "//", "<=", ">=", "==", "!=", ":=", "..", "<", ">", "+", "-", "*", "/",
           "%", "^", "(", ")", "[", "]", "{", "}", ",", ":", "|", "="]
TOKEN_RE = re.compile(r"""
    (?P<ws>[ \t]+)
  | (?P<comment>\#[^\n]*)
  | (?P<str>"(?:[^"\\]|\\.)*")
  | (?P<num>\d+(?:\.\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)*)
  | (?P<sym>""" + "|".join(re.escape(s) for s in SYMBOLS) + r""")
""", re.X)


@dataclass
class Tok:
    kind: str   # "name", "num", "str", "sym", "kw", "end"
    text: str
    line: int


def tokenize_statement(text: str, line0: int) -> list[Tok]:
    """The tokens of one statement (its lines joined)."""
    for u, a in UNICODE.items():
        text = text.replace(u, f" {a} ")
    toks: list[Tok] = []
    pos, line = 0, line0
    while pos < len(text):
        if text[pos] == "\n":
            pos += 1
            line += 1
            continue
        m = TOKEN_RE.match(text, pos)
        if not m:
            raise SpecError(f"unexpected character {text[pos]!r}", line)
        pos = m.end()
        k = m.lastgroup
        nl = m.group().count("\n")
        if k in ("ws", "comment"):
            line += nl
            continue
        s = m.group()
        if k == "name" and s in KEYWORDS:
            k = "kw"
        if k == "str":
            s = " ".join(s[1:-1].replace('\\"', '"').split())
        toks.append(Tok(k, s, line))
        line += nl
    toks.append(Tok("end", "", line))
    return toks


def split_statements(src: str) -> list[tuple[int, str]]:
    """The statements of a file: (first line, text). A line indented (or blank) continues the
    statement above it."""
    out: list[tuple[int, str]] = []
    for i, raw in enumerate(src.split("\n"), start=1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        if raw[0] in " \t":
            if not out:
                raise SpecError("an indented line with no statement above it", i)
            # keep the line count: blank and comment lines in between become empty lines
            gap = i - (out[-1][0] + out[-1][1].count("\n")) - 1
            out[-1] = (out[-1][0], out[-1][1] + "\n" * (gap + 1) + raw)
        else:
            out.append((i, raw))
    return out


# ---------------------------------------------------------------------------------------------
# The tree: expressions

@dataclass
class Expr:
    line: int = field(default=0, kw_only=True)


@dataclass
class Num(Expr):
    value: Fraction


@dataclass
class Name(Expr):
    id: str


@dataclass
class Inf(Expr):
    neg: bool


@dataclass
class Read(Expr):
    """`t[i, j]`: an element of tensor `t` (its final value for an output, else its initial value);
    `init(t[i, j])` sets `initial`."""
    tensor: str
    index: list[Expr]
    initial: bool = False


@dataclass
class Call(Expr):
    fn: str
    args: list[Expr]


@dataclass
class Bin(Expr):
    op: str      # + - * / // % ^ and or -> <-> == != < <= > >=
    a: Expr
    b: Expr


@dataclass
class Un(Expr):
    op: str      # - not abs
    a: Expr


@dataclass
class If(Expr):
    cond: Expr
    then: Expr
    other: Expr


@dataclass
class Binder:
    var: str
    bound: Expr | None     # `var < bound`; None for `var in real` / `var in <float dtype>`
    line: int = 0
    dtype: str = "real"    # for `exists v in f32`: the format whose values `v` ranges over


@dataclass
class Quant(Expr):
    kind: str              # forall exists sum max min
    binders: list[Binder]
    body: Expr


# ---------------------------------------------------------------------------------------------
# The tree: statements

DTYPES = {"i1", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f16", "bf16", "f32", "f64",
          "f8e5", "f8e4nv"}
FLOAT_DTYPES = {"f16", "bf16", "f32", "f64", "f8e5", "f8e4nv"}
PARAM_TYPES = {"int32", "int64", "nat", "const", "int", "bool"} | DTYPES
ROLES = {"in", "out", "inout", "extra"}


@dataclass
class Param:
    name: str
    type: str
    doc: str
    line: int


@dataclass
class Tensor:
    name: str
    dtype: str
    shape: list[Expr]
    strides: list[Expr] | None    # None: contiguous (row-major)
    role: str
    doc: str
    line: int
    when: str = ""     # a `bool` param: the tensor is passed only when it is true


@dataclass
class Let:
    name: str
    type: str | None
    value: Expr
    doc: str
    line: int


@dataclass
class Def:
    name: str
    args: list[tuple[str, str]]
    type: str
    body: Expr
    doc: str
    line: int


@dataclass
class Launch:
    kernel: str
    args: list[Expr]
    grid: list[Expr]
    blocks: list[list[Expr]]
    fusion: bool
    options: dict[str, Expr | str]
    doc: str
    line: int
    py_args: list | None = None   # `python (...)`: the Python call's arguments, when they differ


@dataclass
class Clause:
    kind: str      # require assume ensure
    name: str
    body: Expr
    doc: str
    line: int


@dataclass
class Writes:
    tensor: str
    index: list[Expr]
    binders: list[Binder]
    cond: Expr | None
    doc: str
    line: int


@dataclass
class Instance:
    name: str
    values: dict[str, Expr]
    doc: str
    line: int


@dataclass
class Spec:
    name: str = ""
    title: str = ""
    namespace: str = ""
    source: str = ""
    source_lines: str = ""
    source_kernel: str = ""     # the kernel's Python name, when it differs from the model's
    model: str = ""
    doc: str = ""
    params: list[Param] = field(default_factory=list)
    tensors: list[Tensor] = field(default_factory=list)
    lets: list[Let | Def] = field(default_factory=list)
    launch: Launch | None = None
    clauses: list[Clause] = field(default_factory=list)
    writes: list[Writes] = field(default_factory=list)
    instances: list[Instance] = field(default_factory=list)
    gens: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------
# The parser

class Parser:
    def __init__(self, toks: list[Tok]):
        self.toks = toks
        self.i = 0

    # -- token helpers
    @property
    def tok(self) -> Tok:
        return self.toks[self.i]

    def at(self, *texts: str) -> bool:
        t = self.tok
        return t.kind in ("sym", "kw", "name") and t.text in texts

    def eat(self, *texts: str) -> bool:
        if self.at(*texts):
            self.i += 1
            return True
        return False

    def expect(self, text: str) -> Tok:
        if not self.at(text):
            self.fail(f"expected {text!r}")
        t = self.tok
        self.i += 1
        return t

    def fail(self, msg: str):
        t = self.tok
        got = "end of statement" if t.kind == "end" else repr(t.text)
        raise SpecError(f"{msg}, found {got}", t.line)

    def ident(self) -> str:
        t = self.tok
        if t.kind != "name" or "." in t.text:
            self.fail("expected a name")
        self.i += 1
        return t.text

    def label(self) -> str:
        """A clause's name: any word, keywords included (`ensure sum: ...`)."""
        t = self.tok
        if t.kind not in ("name", "kw") or "." in t.text:
            self.fail("expected a name")
        self.i += 1
        return t.text

    def qualname(self) -> str:
        t = self.tok
        if t.kind != "name":
            self.fail("expected a name")
        self.i += 1
        return t.text

    def string(self) -> str:
        t = self.tok
        if t.kind != "str":
            self.fail("expected a string")
        self.i += 1
        return t.text

    def doc(self) -> str:
        parts = []
        while self.tok.kind == "str":
            parts.append(self.string())
        if self.tok.kind != "end":
            self.fail("unexpected text at the end of the statement")
        return " ".join(parts)

    # -- expressions
    def formula(self) -> Expr:
        line = self.tok.line
        if self.at("forall", "exists"):
            kind = self.tok.text
            self.i += 1
            binders = self.binders(allow_real=(kind == "exists"))
            self.expect(":")
            return Quant(kind, binders, self.formula(), line=line)
        return self.iff()

    def binders(self, allow_real: bool) -> list[Binder]:
        out = []
        while True:
            line = self.tok.line
            v = self.ident()
            if self.eat("in"):
                if allow_real and self.eat("real"):
                    out.append(Binder(v, None, line))
                elif allow_real and self.tok.kind == "name" and self.tok.text in FLOAT_DTYPES:
                    dt = self.ident()
                    out.append(Binder(v, None, line, dt))
                else:
                    self.fail("expected `real` or a float dtype (`exists s in real: ...`, "
                              "`exists v in f32: ...`)")
            else:
                self.expect("<")
                out.append(Binder(v, self.arith(), line))
            if not self.eat(","):
                return out

    def iff(self) -> Expr:
        a = self.implies()
        if self.at("<->"):
            line = self.tok.line
            self.i += 1
            return Bin("<->", a, self.implies(), line=line)
        return a

    def implies(self) -> Expr:
        a = self.or_()
        if self.at("->"):
            line = self.tok.line
            self.i += 1
            return Bin("->", a, self.formula_rhs(), line=line)
        return a

    def formula_rhs(self) -> Expr:
        # the right side of `->` may itself be a quantifier
        if self.at("forall", "exists"):
            return self.formula()
        return self.implies()

    def or_(self) -> Expr:
        a = self.and_()
        while self.at("or"):
            line = self.tok.line
            self.i += 1
            a = Bin("or", a, self.and_(), line=line)
        return a

    def and_(self) -> Expr:
        a = self.not_()
        while self.at("and"):
            line = self.tok.line
            self.i += 1
            a = Bin("and", a, self.not_(), line=line)
        return a

    def not_(self) -> Expr:
        if self.at("not"):
            line = self.tok.line
            self.i += 1
            return Un("not", self.not_(), line=line)
        if self.at("forall", "exists"):
            return self.formula()
        return self.cmp()

    CMP = ("==", "!=", "<", "<=", ">", ">=")

    def cmp(self) -> Expr:
        a = self.arith()
        out = None
        while self.at(*self.CMP):
            line = self.tok.line
            op = self.tok.text
            self.i += 1
            b = self.arith()
            c = Bin(op, a, b, line=line)
            out = c if out is None else Bin("and", out, c, line=line)
            a = b
        return a if out is None else out

    def arith(self) -> Expr:
        a = self.term()
        while self.at("+", "-"):
            line = self.tok.line
            op = self.tok.text
            self.i += 1
            a = Bin(op, a, self.term(), line=line)
        return a

    def term(self) -> Expr:
        a = self.unary()
        while self.at("*", "/", "//", "%"):
            line = self.tok.line
            op = self.tok.text
            self.i += 1
            a = Bin(op, a, self.unary(), line=line)
        return a

    def unary(self) -> Expr:
        if self.at("-"):
            line = self.tok.line
            self.i += 1
            if self.at("inf"):
                self.i += 1
                return Inf(True, line=line)
            return Un("-", self.unary(), line=line)
        return self.power()

    def power(self) -> Expr:
        a = self.postfix()
        if self.at("^"):
            line = self.tok.line
            self.i += 1
            return Bin("^", a, self.unary(), line=line)
        return a

    def postfix(self) -> Expr:
        return self.atom()

    def exprlist(self, close: str) -> list[Expr]:
        out = []
        if self.at(close):
            return out
        while True:
            out.append(self.formula())
            if not self.eat(","):
                return out

    def atom(self) -> Expr:
        t = self.tok
        line = t.line
        if t.kind == "num":
            self.i += 1
            return Num(Fraction(t.text), line=line)
        if self.eat("inf"):
            return Inf(False, line=line)
        if self.eat("("):
            e = self.formula()
            self.expect(")")
            return e
        if self.eat("|"):
            e = self.arith()
            self.expect("|")
            return Un("abs", e, line=line)
        if self.eat("if"):
            c = self.formula()
            self.expect("then")
            a = self.formula()
            self.expect("else")
            b = self.formula()
            return If(c, a, b, line=line)
        if self.at("sum", "max", "min") and self.toks[self.i + 1].text == "(" and self._is_binder_call():
            kind = self.tok.text
            self.i += 2
            binders = self.binders(allow_real=False)
            self.expect(":")
            body = self.formula()
            self.expect(")")
            return Quant(kind, binders, body, line=line)
        if t.kind == "kw" and t.text in ("max", "min"):
            self.i += 1
            self.expect("(")
            args = self.exprlist(")")
            self.expect(")")
            return Call(t.text, args, line=line)
        if t.kind == "name":
            self.i += 1
            if self.eat("["):
                idx = self.exprlist("]")
                self.expect("]")
                return Read(t.text, idx, line=line)
            if self.eat("("):
                args = self.exprlist(")")
                self.expect(")")
                if t.text == "init":
                    if len(args) != 1 or not isinstance(args[0], Read):
                        raise SpecError("init(...) takes one tensor element, `init(t[i])`", line)
                    args[0].initial = True
                    return args[0]
                return Call(t.text, args, line=line)
            return Name(t.text, line=line)
        self.fail("expected an expression")

    def _is_binder_call(self) -> bool:
        # `sum(k < n: e)`: a name, then `<`, after the parenthesis
        t1, t2 = self.toks[self.i + 2], self.toks[self.i + 3]
        return t1.kind == "name" and t2.text == "<"


def parse_expr(text: str, line: int = 1) -> Expr:
    p = Parser(tokenize_statement(text, line))
    e = p.formula()
    if p.tok.kind != "end":
        p.fail("unexpected text after the expression")
    return e


def parse(src: str) -> Spec:
    """Parse a spec file."""
    spec = Spec()
    for line, text in split_statements(src):
        p = Parser(tokenize_statement(text, line))
        head = p.tok
        if head.kind not in ("name", "kw"):
            p.fail("expected a statement keyword")
        kw = head.text
        p.i += 1
        if kw == "spec":
            spec.name = p.ident()
            spec.doc = p.doc()
        elif kw == "title":
            spec.title = p.string()
            p.doc()
        elif kw == "namespace":
            spec.namespace = p.qualname()
            p.doc()
        elif kw == "source":
            spec.source = p.string()
            if p.eat("lines"):
                spec.source_lines = p.string()
            if p.eat("kernel"):
                spec.source_kernel = p.string()
            p.doc()
        elif kw == "model":
            spec.model = p.string()
            p.doc()
        elif kw == "param":
            names = [p.ident()]
            while p.eat(","):
                names.append(p.ident())
            p.expect(":")
            ty = p.ident()
            if ty not in PARAM_TYPES:
                raise SpecError(f"unknown parameter type {ty!r} (one of {sorted(PARAM_TYPES)})", line)
            doc = p.doc()
            spec.params += [Param(n, ty, doc, line) for n in names]
        elif kw == "tensor":
            name = p.ident()
            p.expect(":")
            dt = p.ident()
            if dt not in DTYPES:
                raise SpecError(f"unknown dtype {dt!r}", line)
            p.expect("[")
            shape = p.exprlist("]")
            p.expect("]")
            strides = None
            if p.eat("strides"):
                p.expect("[")
                strides = p.exprlist("]")
                p.expect("]")
                if len(strides) != len(shape):
                    raise SpecError("`strides` must have one entry per dimension", line)
            role = p.tok.text if p.tok.kind in ("name", "kw") else ""
            p.i += role in ROLES
            if role not in ROLES:
                raise SpecError("a tensor ends with its role: `in`, `out`, `inout` or `extra`", line)
            when = ""
            if p.eat("when"):
                when = p.ident()
            spec.tensors.append(Tensor(name, dt, shape, strides, role, p.doc(), line, when))
        elif kw == "let":
            name = p.ident()
            ty = None
            if p.eat(":"):
                ty = p.tok.text
                p.i += 1
            p.expect(":=")
            spec.lets.append(Let(name, ty, p.formula(), p.doc(), line))
        elif kw == "def":
            name = p.ident()
            p.expect("(")
            args = []
            while not p.at(")"):
                a = p.ident()
                p.expect(":")
                at = p.tok.text
                p.i += 1
                args.append((a, at))
                if not p.eat(","):
                    break
            p.expect(")")
            p.expect(":")
            ty = p.tok.text
            p.i += 1
            p.expect(":=")
            spec.lets.append(Def(name, args, ty, p.formula(), p.doc(), line))
        elif kw == "launch":
            kernel = p.ident()
            p.expect("(")
            args = p.exprlist(")")
            p.expect(")")
            p.expect("grid")
            p.expect("(")
            grid = p.exprlist(")")
            p.expect(")")
            if not 1 <= len(grid) <= 3:
                raise SpecError("a grid has 1 to 3 dimensions", line)
            p.expect("blocks")
            p.expect("[")
            blocks = []
            while p.eat("["):
                blocks.append(p.exprlist("]"))
                p.expect("]")
                if not p.eat(","):
                    break
            p.expect("]")
            fusion = True
            options: dict[str, Expr | str] = {}
            py_args = None
            if p.eat("python"):
                p.expect("(")
                py_args = []
                while not p.at(")"):
                    key = None
                    if p.tok.kind == "name" and p.toks[p.i + 1].text == "=":
                        key = p.ident()
                        p.expect("=")
                    if p.tok.kind == "str":
                        val = ("str", p.string())
                    elif p.tok.kind == "name" and p.tok.text in ("None", "True", "False"):
                        val = ("lit", p.ident())
                    else:
                        val = ("expr", p.arith())
                    py_args.append((key, val))
                    if not p.eat(","):
                        break
                p.expect(")")
            while p.tok.kind == "name":
                key = p.ident()
                p.expect("=")
                if key == "fusion":
                    v = p.ident()
                    if v not in ("true", "false"):
                        raise SpecError("fusion = true | false", line)
                    fusion = v == "true"
                elif p.tok.kind == "str":
                    options[key] = p.string()      # a Python-only keyword (e.g. ACTIVATION="")
                else:
                    options[key] = p.arith()
            spec.launch = Launch(kernel, args, grid, blocks, fusion, options, p.doc(), line, py_args)
        elif kw in ("require", "assume", "ensure"):
            name = p.label()
            p.expect(":")
            spec.clauses.append(Clause(kw, name, p.formula(), p.doc(), line))
        elif kw == "writes":
            name = p.ident()
            p.expect("[")
            idx = p.exprlist("]")
            p.expect("]")
            p.expect("for")
            binders = p.binders(allow_real=False)
            cond = None
            if p.eat("if"):
                cond = p.formula()
            spec.writes.append(Writes(name, idx, binders, cond, p.doc(), line))
        elif kw == "instance":
            name = p.ident()
            p.expect("{")
            vals = {}
            while not p.at("}"):
                k = p.ident()
                p.expect("=")
                vals[k] = p.arith()
                if not p.eat(","):
                    break
            p.expect("}")
            spec.instances.append(Instance(name, vals, p.doc(), line))
        elif kw == "gen":
            name = p.ident()
            p.expect(":=")
            spec.gens[name] = p.string()
            p.doc()
        else:
            raise SpecError(f"unknown statement {kw!r}", line)
    if not spec.name:
        raise SpecError("the file must start with `spec <name>`")
    return spec
