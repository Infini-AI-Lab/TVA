"""The translator: an abstract interpreter of a `@triton.jit` kernel's Python source that does what Triton 3.8.0's
front end does (`code_generator.py`, `semantic.py`), but emits TVA's model of each operation (docs/SEMANTICS.md)
instead of MLIR. Compile-time values are evaluated (or kept symbolic, as Lean expressions of the `tl.constexpr`
parameters); every runtime operation becomes one Lean statement of the model's `do` block, in the order Python
evaluates it."""
import ast
import os
import re

from .pieces import lift_kernel, LINE_MARK
from . import dtypes as D
from .values import (Py, RT, Func, Desc, TranslateError, NONE, par, py_int, py_bool, sym_int, sym_bool, int_lean,
                     bool_prop, bool_lean, val_type, shape_lean, lean_type, prod_or)

TRITON_STD = None  # the jit functions of triton/language/standard.py, parsed once

LEAN_KEYWORDS = {"fun", "end", "at", "by", "have", "show", "from", "let", "then", "else", "match", "with", "do",
                 "where", "instance", "structure", "class", "theorem", "example", "open", "namespace", "section",
                 "variable", "universe", "mut", "return", "for", "unless", "try", "catch", "finally", "break",
                 "continue", "macro", "syntax", "local", "private", "protected", "partial", "nomatch", "if", "in",
                 "def", "abbrev", "Type", "Prop", "Sort", "deriving", "calc", "suffices", "obtain", "λ", "Π", "Σ"}


def balanced_inner(p):
    d = 0
    for ch in p[1:-1]:
        d += ch == "("
        d -= ch == ")"
        if d < 0:
            return False
    return d == 0


def lean_name(n):
    return f"«{n}»" if n in LEAN_KEYWORDS else n


class RangeSplit(Exception):
    """A `range_split` constexpr's dtype depends on a bound (`prop`) this path does not settle."""

    def __init__(self, prop):
        super().__init__(prop)
        self.prop = prop


class Return(Exception):
    def __init__(self, value):
        self.value = value


class Out:
    """The Lean `do` block being written: lines with their indentation."""

    def __init__(self):
        self.lines = []
        self.ind = 2

    def line(self, s):
        self.lines.append("  " * self.ind + s)

    def text(self):
        return "\n".join(self.lines)


def triton_std():
    global TRITON_STD
    if TRITON_STD is None:
        import importlib.util
        spec = importlib.util.find_spec("triton")
        path = os.path.join(os.path.dirname(spec.origin), "language", "standard.py")
        mod = ast.parse(open(path).read())
        TRITON_STD = {n.name: Func(n, "triton.language.standard") for n in mod.body
                      if isinstance(n, ast.FunctionDef) and any(_is_jit(d) for d in n.decorator_list)}
    return TRITON_STD


def _is_jit(d):
    s = ast.unparse(d)
    return s in ("jit", "triton.jit", "core.jit") or s.startswith(("triton.jit(", "jit(", "core.jit("))


class Translator:
    def __init__(self, source, extra_sources=()):
        self.path = source
        self.globals = {}
        self.funcs = {}
        for p in list(extra_sources) + [source]:
            self._load_module(p)

    # ---------------------------------------------------------------- module
    def _load_module(self, path):
        mod = ast.parse(open(path).read())
        for n in mod.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    full = (n.module + "." if isinstance(n, ast.ImportFrom) and n.module else "") + a.name
                    self.globals[a.asname or a.name.split(".")[0]] = Py("module", full if a.asname or
                                                                        isinstance(n, ast.ImportFrom) else a.name.split(".")[0])
            elif isinstance(n, ast.FunctionDef):
                if any(_is_jit(d) for d in n.decorator_list):
                    self.funcs[n.name] = Func(n, path)
                    self.globals[n.name] = self.funcs[n.name]
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                tgt = n.targets[0] if isinstance(n, ast.Assign) else n.target
                if isinstance(tgt, ast.Name) and n.value is not None:
                    try:
                        v = self._const_eval(n.value)
                        self.globals[tgt.id] = v
                    except Exception:
                        pass

    def _const_eval(self, node):
        """A module-level constant: a literal, `tl.constexpr(literal)`, or a tl dtype."""
        if isinstance(node, ast.Constant):
            return self.py_const(node.value)
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ("tl.constexpr", "triton.language.constexpr") \
                and node.args:
            return self._const_eval(node.args[0])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            v = self._const_eval(node.operand)
            return py_int(-v.v) if v.kind == "int" else Py("float", -v.v)
        if isinstance(node, ast.BinOp):
            a, b = self._const_eval(node.left), self._const_eval(node.right)
            return self.py_const(eval(compile(ast.Expression(ast.BinOp(ast.Constant(a.v), node.op,
                                                                             ast.Constant(b.v))), "", "eval")))
        s = ast.unparse(node)
        if s.startswith("tl.") and s[3:] in D.SOURCE_NAMES:
            return Py("dtype", D.SOURCE_NAMES[s[3:]])
        raise TranslateError(f"not a constant: {s}")

    @staticmethod
    def py_const(v):
        if isinstance(v, bool):
            return py_bool(v)
        if isinstance(v, int):
            return py_int(v)
        if isinstance(v, float):
            return Py("float", v)
        if isinstance(v, str):
            return Py("str", v)
        if v is None:
            return NONE
        if v is Ellipsis:
            return Py("ellipsis")
        raise TranslateError(f"constant {v!r}")

    # ---------------------------------------------------------------- the kernel
    # Comparison styles: only choices between EQUAL programs (by the library's definitions), never a different
    # program. The representations SEMANTICS.md allows for one conversion (`tl.convert` is every conversion's meaning; the
    # narrower operations are its parts): the default is the hand models' majority.
    STYLE = {"int_conv": "convert",      # int -> int: `tl.convert d d'` | "cast": the pure `Tensor.castInt`
             "float_conv": "cvt",        # std float -> std float: `tl.cvt` | "convert"
             "other_conv": "convert",    # `other=` of a load: `tl.convert` | "cvt" (the narrow part)
             "itof": "itof",             # int -> float: `tl.itof` | "convert"
             "same_dtype": "skip",       # `x.to(d)` with x already of dtype d: nothing | "convert": `tl.convert d d`
             "loop_order": "def",        # a loop's state tuple: definition order (Triton's) | "assign": body order
             # `let x ← if c then A else B`: "term", the `if` a term (`ite c A B >>= rest`) | "do", Lean's `do`
             # `if` (the rest of the block a join point inside each branch); equal programs, not by definition
             "if_value": "term",
             # symbolic `Nat` constexpr expressions (their Lean text, e.g. "(num_heads * head_size)") whose dtype
             # Triton picks by value where it matters (comparisons, minimum/maximum, constants): instead of assuming
             # `int32`, the rest of the block is split on `x < 2 ^ 31` (int32) / `x < 2 ^ 32` (uint32) / else
             # (int64, assuming `x < 2 ^ 63`), as Triton's `to_tensor` types the value
             "range_split": (),
             # each loop body its own definition (`pieces.lift_kernel`), so that proofs can be about one loop
             "pieces": True}

    def kernel(self, pyname, params, defname, facts=None, binders=None, style=None, trace=False):
        self.style = dict(self.STYLE, **(style or {}))
        self.tracing = trace
        self.conv_src = None
        """The Lean definition of the model of `pyname` at one signature. `params`: list of (python name, lean
        name, spec) in the Lean definition's order; spec: 'ptr D', an integer or float dtype (a runtime scalar
        argument), 'nat' / 'int' / 'bool' (a symbolic constexpr), '= <python literal>' (a fixed constexpr),
        'none'. `facts`: {lean name: lower bound} for symbolic `Nat` constexprs."""
        self.dims_seen = set()
        first = self._kernel(pyname, params, defname, dict(facts or {}), binders)
        known = dict(facts or {})
        for d in self.dims_seen:
            known.setdefault(d, 1)
        if known != dict(facts or {}):
            self.dims_seen = set()
            first = self._kernel(pyname, params, defname, known, binders)
        if not self.style["pieces"]:
            return LINE_MARK.sub("", first)
        pieces, main, self.kept_inline = lift_kernel(first)
        return (pieces + "\n" if pieces else "") + LINE_MARK.sub("", main)

    def _kernel(self, pyname, params, defname, facts, binders):
        f = self.funcs.get(pyname)
        if f is None:
            raise TranslateError(f"no @triton.jit function {pyname} in {self.path}")
        self.facts = dict(facts)
        self.path = []
        self.sym_cond = False
        self.renamed = {}
        self.unmarkable = set()
        self.last_hint = None
        self.stmt_call = False
        self.reshapes = 0
        self.proof_params = []
        self.out = Out()
        # what follows the block being translated: "top" (the kernel's end), "func" (a helper's end), a loop body
        # ({"carried": names, ...}: its carried tuple), or "nested" (an enclosing construct that reads the env after)
        self.blocks = ["top"]
        self.dot_cands = []
        self.mul_cands = []
        self.mul_alts = []
        self.fresh_n = 0
        # a declared fact (`lo ≤ p`, which decided compile-time comparisons) is an assumption of the translation
        self.assumptions = [f"{lo} ≤ {k}" for k, lo in sorted(facts.items()) if lo]
        env = {}
        lean_binders = []
        by_name = {p[0]: p for p in params}
        args = f.node.args
        names = [a.arg for a in args.args]
        defaults = dict(zip(names[len(names) - len(args.defaults):], args.defaults))
        for n in names:
            if n not in by_name:
                if n in defaults:
                    env[n] = self.eval(defaults[n], {})
                    continue
                raise TranslateError(f"no signature for parameter {n}")
        for pyn, ln, spec in params:
            if spec.split()[0] == "proof":
                self.proof_params.append((ln, spec.split(None, 1)[1] if len(spec.split()) > 1 else ""))
                lean_binders.append(f"({ln} : {spec.split(None, 1)[1]})" if len(spec.split()) > 1 else "")
                continue
            v, binder = self.param_value(ln, spec)
            if isinstance(v, RT):
                self.unmarkable.add(v.e)
            if pyn is not None:
                env[pyn] = v
            if binder:
                lean_binders.append(binder)
        self.ctx_env = env
        try:
            self.exec_block(f.node.body, env)
        except Return:
            pass
        self.close_unit(self.out.lines, self.out.ind)
        self.out.lines = combine_dots(fuse_muls(self.out.lines, self.mul_alts), self.dot_cands)
        bnd = binders if binders is not None else " ".join(lean_binders)
        return (f"def {defname} {bnd} : Kernel where\n  body ctx := do\n" + self.out.text() + "\n")

    def param_value(self, ln, spec):
        s = spec.split()
        k = s[0]
        if k == "ptr":
            return RT(ln, ("ptr", s[1])), f"({ln} : Ptr {D.ctor(s[1])})"
        if k in D.TABLE:
            return RT(ln, k), f"({ln} : {D.val(k)})"
        if k == "nat":
            return sym_int(ln, "Nat"), f"({ln} : Nat)"
        if k == "int":
            return sym_int(ln, "Int"), f"({ln} : Int)"
        if k == "bool":
            return sym_bool(ln, f"{ln} = true"), f"({ln} : Bool)"
        if k == "=":
            return self.py_const(ast.literal_eval(spec.split("=", 1)[1].strip())), None
        if k == "none":
            return NONE, None
        if k == "dtype":
            return Py("dtype", s[1]), None
        if k == "desc":
            # a host-built TensorDescriptor: its dtype and block shape are part of the kernel's signature
            d = s[1]
            block = [x.strip() for x in spec.split("[", 1)[1].rsplit("]", 1)[0].split(",")]
            for b in block:  # a block dimension named by a constexpr: at least 1
                if b.isidentifier():
                    self.note_dim(b)
            return Desc(ln, d, block), f"({ln} : TensorDesc {D.ctor(d)})"
        if k == "dropped":
            # an argument the model does not take: any use of it stops the translation
            return Py("dropped", ln), None
        raise TranslateError(f"parameter spec {spec}")

    # ---------------------------------------------------------------- emission
    def fresh(self, base="t"):
        self.fresh_n += 1
        return f"_{base}{self.fresh_n}"

    def ev(self):
        """In tracing mode (ttir_check.py), a trailing comment marking an emitted operation, with the source dtype of
        a conversion: the events of a translation, in the order of its text."""
        if not getattr(self, "tracing", False):
            return ""
        src, self.conv_src = getattr(self, "conv_src", None), None
        return f" --@ev{' src=' + D.ctor(src) if src else ''}"

    def mark_end(self, lines):
        """In tracing mode, mark the last line of a loop body as the loop's end."""
        if self.tracing and lines:
            lines[-1] += " @end" if " --@ev" in lines[-1] else " --@ev @nop @end"

    @staticmethod
    def append_tail(lines, s):
        """Append `s` to the last line, before a trailing event comment."""
        i = lines[-1].find(" --@ev")
        lines[-1] = lines[-1] + s if i < 0 else lines[-1][:i] + s + lines[-1][i:]

    def bind(self, prog, typ=None, name=None):
        """`let name : typ ← prog`; returns the name."""
        name = name or self.fresh()
        self.out.line(f"let {name}{' : ' + typ if typ else ''} ← {prog}{self.ev()}")
        return name

    def let(self, expr, typ=None, name=None, ev=False):
        name = name or self.fresh()
        self.out.line(f"let {name}{' : ' + typ if typ else ''} := {expr}{self.ev() if ev else ''}")
        return name

    def act(self, prog):
        self.out.line(prog + self.ev())

    @staticmethod
    def finish(lines, value, ind):
        """End a block with `value`: when its last statement binds exactly `value` (`let v ← p`), the block ends with
        `p` itself (`p >>= pure` is `p` only up to the monad law, not by definition); otherwise `pure value`."""
        indent = "  " * ind
        idx = [i for i, l in enumerate(lines) if l.startswith(indent) and not l.startswith(indent + " ")]
        if idx:
            i = idx[-1]
            head = lines[i][len(indent):]
            if (head.startswith(f"let {value} :") or head.startswith(f"let {value} ←")) and " ← " in head:
                lines[i] = indent + head.split(" ← ", 1)[1]
                return
        lines.append(indent + f"pure {par(value)}")

    @staticmethod
    def close_unit(lines, ind):
        """End a `Prog Unit` block: nothing when its last statement is an action (a `do` block ends with it),
        `pure ()` when it is empty or ends with a binding."""
        indent = "  " * ind
        idx = [i for i, l in enumerate(lines) if l.startswith(indent) and not l.startswith(indent + " ")]
        if not idx or re.match(r"(let|have) ", lines[idx[-1]][len(indent):]):
            lines.append(indent + "pure ()")

    def note_dim(self, d):
        """A block dimension: a symbolic constexpr used as one is at least 1 (Triton rejects the kernel
        otherwise), which lets `B - 1` be written in `Nat`. Only on a path no branch on a symbolic constexpr guards:
        Triton compiles a statically pruned branch only when taken, so `tl.arange(0, B)` under `if B > 0:` says
        nothing about `B` (B = 0 compiles the other branch)."""
        if not self.path:
            self.dims_seen.add(d)

    def prog_tensor(self, prog, dt, shape, prod=False):
        """Bind a `Prog` that returns a tensor of `shape` (or, `shape` None, a rank-0 tensor read back with .item)."""
        if shape is None:
            n = self.bind(prog, f"Tensor [] {par(val_type(dt))}")
            return RT(f"{n}.item", dt, None, prod)
        n = self.bind(prog, f"Tensor {shape_lean(shape)} {par(val_type(dt))}")
        return RT(n, dt, shape, prod)

    def prog_scalar(self, prog, dt, prod=False):
        n = self.bind(prog, val_type(dt))
        return RT(n, dt, None, prod)

    def as_tensor_e(self, v):
        """The Lean tensor of a runtime value: a scalar as a rank-0 tensor."""
        if v.scalar and v.e.endswith(".item") and v.e[:-5].startswith("_t"):
            return v.e[:-5]
        return f"(Tensor.scalar {par(v.e)})" if v.scalar else v.e

    # ---------------------------------------------------------------- statements
    def exec_block(self, stmts, env):
        i = 0
        while i < len(stmts):
            s = stmts[i]
            r = self.exec_stmt(s, env, stmts[i + 1:])
            if r == "consumed":
                return
            i += 1

    def exec_stmt(self, s, env, rest):
        mark = len(self.out.lines)
        try:
            return self._exec_stmt(s, env, rest)
        except RangeSplit as rs:
            # a value-typed constexpr whose range this path does not settle: this statement and the rest of the
            # block, once per side of the bound (each side knows it; `operand` then types the value)
            del self.out.lines[mark:]
            r = self.split_rest(rs.prop, [s], [s], env, rest)
            return r if r is not None else "consumed"
        except TranslateError as e:
            if not getattr(e, "located", False):
                e.args = (f"{e.args[0]} [line {s.lineno}: {ast.unparse(s).splitlines()[0][:90]}]",)
                e.located = True
            raise
        except (AttributeError, KeyError, TypeError, IndexError) as e:
            raise TranslateError(f"internal {type(e).__name__}: {e} [line {s.lineno}: "
                                 f"{ast.unparse(s).splitlines()[0][:90]}]") from e

    def _exec_stmt(self, s, env, rest):
        if isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                return  # a docstring
            self.eval(s.value, env, stmt=True)
        elif isinstance(s, ast.Assign):
            v = self.eval(s.value, env)
            for t in s.targets:
                self.assign(t, v, env)
        elif isinstance(s, ast.AnnAssign):
            v = self.eval(s.value, env)
            if ast.unparse(s.annotation) in ("tl.constexpr", "constexpr", "triton.language.constexpr") and \
                    isinstance(s.target, ast.Name) and s.target.id not in env:
                env[s.target.id] = v
            else:
                self.assign(s.target, v, env)
        elif isinstance(s, ast.AugAssign):
            op = self.binop_name(s.op)
            if isinstance(s.target, ast.Name):
                cur = self.lookup(s.target.id, env)
                v = self.binop_ast(op, None, s.value, env, left_val=cur)
                self.assign(s.target, v, env)
            else:
                raise TranslateError(f"augmented assignment to {ast.unparse(s.target)}")
        elif isinstance(s, ast.If):
            return self.exec_if(s, env, rest)
        elif isinstance(s, ast.For):
            return self.exec_for(s, env, rest)
        elif isinstance(s, ast.While):
            self.exec_while(s, env)
        elif isinstance(s, ast.Return):
            raise Return(self.eval(s.value, env) if s.value is not None else NONE)
        elif isinstance(s, ast.Pass):
            pass
        elif isinstance(s, ast.Assert):
            # without debug, `assert` emits nothing; its condition is evaluated (code_generator.visit_Assert)
            self.eval(s.test, env)
        else:
            raise TranslateError(f"statement {type(s).__name__}: {ast.unparse(s)[:80]}")

    def assign(self, t, v, env):
        if isinstance(t, ast.Name):
            env[t.id] = self.name_value(t.id, v)
        elif isinstance(t, (ast.Tuple, ast.List)):
            if isinstance(v, Py) and v.kind == "tuple":
                vals = v.v
            elif isinstance(v, tuple):
                vals = v
            else:
                raise TranslateError(f"unpacking {v}")
            if len(vals) != len(t.elts):
                raise TranslateError("unpacking: wrong length")
            for te, ve in zip(t.elts, vals):
                self.assign(te, ve, env)
        else:
            raise TranslateError(f"assignment to {ast.unparse(t)}")

    def name_value(self, name, v):
        """What a name holds after `name = v`: a Python number becomes a scalar tensor of its own dtype (`.tensor
        (ownType? c) false`, Promote.lean); a runtime value is bound with `let` under the name."""
        if isinstance(v, Py) and v.kind in ("int", "float", "bool"):
            v = self.py_to_rt(v)
        if isinstance(v, RT):
            ln = lean_name(name)
            last = self.out.lines[-1] if self.out.lines else ""
            head = f"let {v.e} "
            if v.e in self.renamed:
                self.let(self.renamed[v.e], lean_type(v), ln)
            elif v.e.startswith("_t") and last.lstrip().startswith(head):
                i = last.index(head)
                self.out.lines[-1] = last[:i] + f"let {ln} " + last[i + len(head):]
                self.renamed[v.e] = ln
            else:
                self.let(v.e, lean_type(v), ln)
            r = RT(ln, v.dt, v.shape, v.prod)
            r.zero = getattr(v, "zero", False)
            if getattr(v, "mulsrc", None) is not None:
                r.mulsrc = v.mulsrc
            return r
        if isinstance(v, Py) and v.kind == "tuple":
            return Py("tuple", tuple(self.name_value(f"{name}_{i}", x) if isinstance(x, RT) else x
                                     for i, x in enumerate(v.v)))
        return v

    # ---------------------------------------------------------------- if
    def exec_if(self, s, env, rest):
        t = s.test
        if isinstance(t, ast.BoolOp) and isinstance(t.op, ast.And) and len(t.values) > 1:
            mark = len(self.out.lines)
            first = self.eval(t.values[0], env)
            if isinstance(first, Py) and not self.truth(first).known:
                inner_test = t.values[1] if len(t.values) == 2 else ast.BoolOp(ast.And(), t.values[1:])
                inner = ast.If(test=inner_test, body=s.body, orelse=s.orelse)
                outer = ast.If(test=t.values[0], body=[inner], orelse=s.orelse)
                ast.copy_location(inner, s)
                ast.copy_location(outer, s)
                ast.fix_missing_locations(outer)
                return self.exec_if(outer, env, rest)
            del self.out.lines[mark:]
        c = self.eval(s.test, env)
        if isinstance(c, Py) or isinstance(c, Func):
            c = self.truth(c)
            if c.known:
                # the chosen branch and then the rest of the block, as one block (a split inside it sees the rest)
                self.exec_block(list(s.body if c.v else s.orelse) + list(rest), env)
                return "consumed"
            return self.sym_if(bool_prop(c), s.body, s.orelse, env, rest)
        if isinstance(c, RT):
            return self.runtime_if(c, s, env, rest)
        raise TranslateError(f"if on {c}")

    @staticmethod
    def atom(prop):
        """A compile-time condition as (atom, polarity): `a ≠ b` is the negation of `a = b`, `¬p` of `p`."""
        p = prop.strip()
        neg = False
        while True:
            if p.startswith("¬"):
                p, neg = p[1:].strip(), not neg
            elif p.startswith("(") and p.endswith(")") and balanced_inner(p):
                p = p[1:-1].strip()
            else:
                break
        if " ≠ " in p and p.count(" ≠ ") == 1 and "∧" not in p and "∨" not in p:
            p, neg = p.replace(" ≠ ", " = "), not neg
        return p, neg

    def decide(self, prop):
        """True/False when the path's assumptions settle `prop`, else None."""
        a, neg = self.atom(prop)
        for b, val in self.path:
            if b == a:
                return val != neg
        return None

    def truth(self, c):
        if isinstance(c, Py) and c.kind == "bool" and not c.known:
            d = self.decide(c.prop)
            if d is not None:
                return py_bool(d)
        if isinstance(c, Func):
            return py_bool(True)
        if c.kind == "bool":
            return c
        if c.kind == "none":
            return py_bool(False)
        if c.kind == "int":
            return py_bool(c.v != 0) if c.known else sym_bool(f"decide ({c.lean} ≠ 0)", f"{c.lean} ≠ 0")
        if c.kind in ("str", "tuple"):
            return py_bool(bool(c.v))
        if c.kind == "float":
            return py_bool(c.v != 0)
        if c.kind == "dtype":
            return py_bool(True)
        raise TranslateError(f"truth of {c}")

    def assigned_names(self, stmts):
        names = []
        for s in stmts:
            for n in ast.walk(s):
                if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For)):
                    tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                    for t in tg:
                        for x in ast.walk(t):
                            if isinstance(x, ast.Name) and x.id not in names:
                                names.append(x.id)
        return names

    def has_return(self, stmts):
        return any(isinstance(n, ast.Return) for s in stmts for n in ast.walk(s))

    def branch(self, stmts, env, extra_rest=None, assume=None):
        """Translate `stmts` (then `extra_rest`) into a new block; returns (lines, env after, returned). `assume`:
        (prop, value), a compile-time condition that holds on this path."""
        if assume is not None:
            self.path.append((self.atom(assume[0])[0], assume[1] != self.atom(assume[0])[1]))
        try:
            return self._branch(stmts, env, extra_rest)
        finally:
            if assume is not None:
                self.path.pop()

    def _branch(self, stmts, env, extra_rest=None):
        saved_out = self.out
        o = Out()
        o.ind = saved_out.ind + 2
        self.out = o
        e = dict(env)
        returned = None
        try:
            self.exec_block(list(stmts) + list(extra_rest or []), e)
        except Return as r:
            returned = r
        self.out = saved_out
        return o, e, returned

    def join(self, names, envs):
        """The names both branches leave, joined; the result is a list of (name, value in each branch)."""
        out = []
        for n in names:
            vs = [e.get(n) for e in envs]
            if any(v is None for v in vs):
                continue
            out.append((n, vs))
        return out

    def same_type(self, a, b):
        if isinstance(a, RT) and isinstance(b, RT):
            return a.dt == b.dt and a.shape == b.shape
        if isinstance(a, Py) and isinstance(b, Py):
            return a.kind == b.kind and a.known and b.known and a.v == b.v
        return a is b

    def sym_if(self, prop, body, orelse, env, rest):
        """A compile-time `if` on a symbolic condition: a Lean `if` on the parameters. The names either branch
        assigns are joined when both branches leave them with one type; otherwise each branch continues with the
        rest of the block."""
        if self.has_return(body) or self.has_return(orelse):
            return self.split_rest(prop, body, orelse, env, rest)
        ob, eb, _ = self.branch(body, env, assume=(prop, True))
        oe, ee, _ = self.branch(orelse, env, assume=(prop, False))
        new_only = all(n not in env for n in self.assigned_names(body))
        if not orelse and new_only and all(" ← " not in l and l.lstrip().startswith("let ") for l in ob.lines):
            # only new names bound to pure values: defining them when the condition fails changes nothing
            self.out.lines.extend(l[4:] for l in ob.lines)
            for n in self.assigned_names(body):
                if n in eb:
                    env[n] = eb[n]
            return None
        used_later = {x.id for st in rest for x in ast.walk(st) if isinstance(x, ast.Name)}
        one_sided = [n for n in self.assigned_names(body + orelse) if n not in env and ((n in eb) != (n in ee))
                     and n in used_later]
        if one_sided and rest:
            return self.split_rest(prop, body, orelse, env, rest)
        names = [n for n in self.assigned_names(body + orelse) if n in env or (n in eb and n in ee)]
        joined = self.join(names, [eb, ee])
        for n, (a, b) in joined:
            if not self.same_type(a, b) and not (isinstance(a, Py) and isinstance(b, Py) and a.kind == b.kind):
                return self.split_rest(prop, body, orelse, env, rest)
        rt = [(n, a, b) for n, (a, b) in joined if isinstance(a, RT)]
        pys = [(n, a, b) for n, (a, b) in joined if isinstance(a, Py) and not self.same_type(a, b)]
        if pys:
            return self.split_rest(prop, body, orelse, env, rest)
        self.emit_if(f"if {prop} then", ob, oe, rt, env, cond_prop=prop)
        for n, (a, b) in joined:
            if not isinstance(a, RT):
                env[n] = a
        return None

    def emit_if(self, head, ob, oe, rt, env, cond_prop=None):
        """Write `let (names) ← if c then do … pure (names) else do … pure (names)`."""
        names = [lean_name(n) for n, _, _ in rt]
        tup = self.tuple_e([a.e for _, a, _ in rt])
        tupe = self.tuple_e([b.e for _, _, b in rt])
        typ = self.tuple_t([lean_type(a) for _, a, _ in rt])
        pat = self.tuple_e(names)
        # a parenthesised term, so that `do` binds its result (`ite c A B >>= rest`) rather than moving the rest
        # of the block into both branches as a join point
        lp, rp = ("(", ")") if not rt or self.style["if_value"] == "term" else ("", "")
        if rt:
            self.out.line(f"let {pat} : {typ} ← {lp}{head} do")
        else:
            self.out.line(f"({head} do")
        self.finish(ob.lines, tup, ob.ind) if rt else self.close_unit(ob.lines, ob.ind)
        self.finish(oe.lines, tupe, oe.ind) if rt else self.close_unit(oe.lines, oe.ind)
        self.append_tail(oe.lines, rp)
        self.out.lines.extend(ob.lines)
        self.out.line("  else do")
        self.out.lines.extend(oe.lines)
        for n, a, b in rt:
            prod = a.prod if a.prod == b.prod else (("if", cond_prop, a.prod, b.prod) if cond_prop else
                                                     prod_or(a.prod, b.prod))
            env[n] = RT(lean_name(n), a.dt, a.shape, prod)

    @staticmethod
    def tuple_e(es):
        if not es:
            return "()"
        if len(es) == 1:
            return es[0]
        return "(" + ", ".join(es) + ")"

    @staticmethod
    def tuple_t(ts):
        if not ts:
            return "Unit"
        if len(ts) == 1:
            return ts[0]
        return " × ".join(par(t) for t in ts)

    def split_rest(self, prop, body, orelse, env, rest):
        top = self.blocks[-1]
        if top == "nested":
            raise TranslateError("a compile-time if takes the rest of a block whose enclosing construct reads the "
                                 "values after it")
        if isinstance(top, dict) and top["carried"]:
            # in a loop body: each arm is the rest of the body and ends with the carried tuple of its own values
            arms = []
            for val, stmts in ((True, body), (False, orelse)):
                top["done"] = False
                o, e_arm, r = self.branch(stmts, env, rest, assume=(prop, val))
                if r is not None:
                    raise TranslateError("return in a loop")
                if not top["done"]:
                    saved = self.out
                    self.out = o
                    vals = [self.to_rt(e_arm[n]).e for n in top["carried"]]
                    self.out = saved
                    self.finish(o.lines, self.tuple_e(vals), o.ind)
                    top["envs"].append(e_arm)
                arms.append(o)
            self.out.line(f"if {prop} then do")
            self.out.lines.extend(arms[0].lines)
            self.out.line("else do")
            self.out.lines.extend(arms[1].lines)
            top["done"] = True
            return "consumed"
        ob, _, rb = self.branch(body, env, rest, assume=(prop, True))
        oe, _, re_ = self.branch(orelse, env, rest, assume=(prop, False))
        va = rb.value if rb else NONE
        vb = re_.value if re_ else NONE
        if isinstance(va, (RT, Py)) and isinstance(vb, (RT, Py)) and not (isinstance(va, Py) and va.kind == "none"
                                                                         and isinstance(vb, Py) and vb.kind == "none"):
            # a helper that returns a value on both paths: one value, chosen by the condition
            va, vb = self.to_rt(va), self.to_rt(vb)
            if va.dt != vb.dt or va.shape != vb.shape:
                raise TranslateError("a helper returns two types on the two sides of a compile-time condition")
            n = self.fresh()
            self.finish(ob.lines, va.e, ob.ind)
            self.finish(oe.lines, vb.e, oe.ind)
            lp, rp = ("(", ")") if self.style["if_value"] == "term" else ("", "")
            self.append_tail(oe.lines, rp)
            self.out.line(f"let {n} : {lean_type(va)} ← {lp}if {prop} then do")
            self.out.lines.extend(ob.lines)
            self.out.line("  else do")
            self.out.lines.extend(oe.lines)
            raise Return(RT(n, va.dt, va.shape, va.prod if va.prod == vb.prod else ("if", prop, va.prod, vb.prod)))
        for o in (ob, oe):
            self.close_unit(o.lines, o.ind)
        self.out.line(f"if {prop} then do")
        self.out.lines.extend(ob.lines)
        self.out.line("else do")
        self.out.lines.extend(oe.lines)
        if rb or re_:
            raise Return(NONE)
        return "consumed"

    def runtime_if(self, c, s, env, rest):
        """A runtime `if`: each program runs the branch its condition takes (a Lean `if` on the value)."""
        cond = self.cond_bool(c)
        if self.has_return(s.body) or self.has_return(s.orelse):
            ob, _, rb = self.branch(s.body, env, rest if not self.has_return(s.body) else None)
            oe, _, re_ = self.branch(s.orelse, env, rest)
            for o in (ob, oe):
                self.close_unit(o.lines, o.ind)
            self.out.line(f"if {cond} then do")
            self.out.lines.extend(ob.lines)
            self.out.line("else do")
            self.out.lines.extend(oe.lines)
            raise Return(NONE)
        self.blocks.append("nested")
        try:
            ob, eb, _ = self.branch(s.body, env)
            oe, ee, _ = self.branch(s.orelse, env)
        finally:
            self.blocks.pop()
        names = [n for n in self.assigned_names(s.body + s.orelse) if n in env or (n in eb and n in ee)]
        joined = self.join(names, [eb, ee])
        rt = []
        for n, (a, b) in joined:
            if isinstance(a, RT) or isinstance(b, RT):
                a, b = self.to_rt(a), self.to_rt(b)
                if a.dt != b.dt or a.shape != b.shape:
                    raise TranslateError(f"runtime if: {n} has two types")
                rt.append((n, a, b))
            elif not self.same_type(a, b):
                raise TranslateError(f"runtime if: {n} is two Python values")
        self.emit_if(f"if {cond} then", ob, oe, rt, env)

    def cond_bool(self, c):
        """The Lean `Bool` of a runtime condition (a scalar; `c != 0` when not int1)."""
        if not c.scalar:
            raise TranslateError("if on a block")
        if c.is_ptr:
            return f"{par(c.e)}.addr ≠ 0"
        if c.dt != "i1":
            c = self.cmp("ne", c, py_int(0))
        return c.e

    def to_rt(self, v):
        return v if isinstance(v, RT) else self.py_to_rt(v)

    # ---------------------------------------------------------------- loops
    def exec_for(self, s, env, rest=()):
        it = s.iter
        if not isinstance(it, ast.Call):
            raise TranslateError(f"for over {ast.unparse(it)}")
        fn = ast.unparse(it.func)
        kw = {k.arg: k.value for k in it.keywords}
        if fn in ("tl.static_range", "triton.language.static_range"):
            return self.static_range(s, env, it, rest)
        if fn not in ("range", "tl.range", "triton.language.range"):
            raise TranslateError(f"for over {fn}")
        a = [self.eval(x, env) for x in it.args]
        if fn == "range" and len(a) == 1:
            # `range(n)` with one argument evaluates `n` twice (SEMANTICS.md, loops); the loop uses the second
            a = [self.eval(x, env) for x in it.args]
        if len(a) == 1:
            lo, hi, st = py_int(0), a[0], py_int(1)
        elif len(a) == 2:
            lo, hi, st = a[0], a[1], py_int(1)
        else:
            lo, hi, st = a
        if "step" in kw:
            st = self.eval(kw["step"], env)
        # the induction variable's type: the bounds made tensors and promoted (code_generator.visit_For)
        ds = [D.own_type(self.operand(x)) for x in (lo, hi, st)]
        iv = ds[0]
        for d in ds[1:]:
            iv = D.int_promote(iv, d)
        lo_e, hi_e, st_e = (self.as_scalar_in(x, iv) for x in (lo, hi, st))
        if not isinstance(s.target, ast.Name):
            raise TranslateError("for target")
        self.unmarkable.add(lean_name(s.target.id))
        self.loop(s, env, lambda carried_pat, init: f"tl.forRange {par(lo_e)} {par(hi_e)} {par(st_e)} {init}",
                  RT(lean_name(s.target.id), iv), s.target.id)

    def as_scalar_in(self, x, d):
        """A loop bound as a scalar of dtype `d` (a Python number built in `d`; a runtime scalar converted)."""
        if isinstance(x, Py):
            return f"({self.const_lean(x, d)} : {D.val(d)})"
        if not x.scalar:
            raise TranslateError("loop bound is a block")
        return self.convert(x, d).e

    def loop(self, s, env, head, ivar, ivname):
        body = s.body
        assigned = self.assigned_names(body)
        carried = [n for n in env if n in assigned and n != ivname and isinstance(env[n], RT)]
        if self.style["loop_order"] == "assign":
            # Triton's own order: the order in which the body assigns the names
            carried = [n for n in assigned if n in carried]
        # types and product flags of the carried names: run the body until they are stable
        state = {n: env[n] for n in carried}
        for _ in range(4):
            e = dict(env)
            for n in carried:
                e[n] = RT(lean_name(n), state[n].dt, state[n].shape, state[n].prod)
            e[ivname] = ivar
            saved = self.out
            self.out = Out()
            ent = {"carried": carried, "done": False, "envs": []}
            self.blocks.append(ent)
            try:
                self.exec_block(body, e)
            except Return:
                raise TranslateError("return in a loop")
            finally:
                self.out = saved
                self.blocks.pop()
            changed = False
            for n, ee in [(n, x) for x in (ent["envs"] if ent["done"] else [e]) for n in carried]:
                v = self.to_rt(ee[n])
                if v.dt != state[n].dt or v.shape != state[n].shape:
                    raise TranslateError(f"loop-carried {n} changes type")
                p = prod_or(state[n].prod, v.prod)
                if p != state[n].prod:
                    state[n] = RT(state[n].e, v.dt, v.shape, p)
                    changed = True
            if not changed:
                break
        names = [lean_name(n) for n in carried]
        init = par(self.tuple_e([env[n].e for n in carried]))
        pat = self.tuple_e(names)
        typ = self.tuple_t([lean_type(state[n]) for n in carried])
        lam_pat = pat if carried else "_"
        h = head(pat, init)
        mark = " --@ev @loop" if self.tracing else ""
        # the induction variable typed and the source line marked: what `pieces.lift_kernel` reads to lift the body
        lam = f"fun ({ivar.e} : {D.val(ivar.dt)}) {lam_pat} => do /- L{s.lineno} -/{mark}"
        if carried:
            self.out.line(f"let {pat} : {typ} ← {h} {lam}")
        else:
            self.out.line(f"{h} {lam}")
        e = dict(env)
        for n in carried:
            e[n] = RT(lean_name(n), state[n].dt, state[n].shape, state[n].prod)
        e[ivname] = ivar
        saved = self.out
        o = Out()
        o.ind = saved.ind + 2
        self.out = o
        ent = {"carried": carried, "done": False, "envs": []}
        self.blocks.append(ent)
        try:
            self.exec_block(body, e)
        finally:
            self.blocks.pop()
        if ent["done"]:
            pass  # a compile-time `if` took the rest of the body: each arm ends with its carried tuple
        elif carried:
            vals = [self.to_rt(e[n]).e for n in carried]
            self.finish(o.lines, self.tuple_e(vals), o.ind)
        else:
            self.close_unit(o.lines, o.ind)
        self.mark_end(o.lines)
        self.out = saved
        self.out.lines.extend(o.lines)
        for n in carried:
            env[n] = RT(lean_name(n), state[n].dt, state[n].shape, state[n].prod)

    def static_range(self, s, env, it, rest=()):
        a = [self.eval(x, env) for x in it.args]
        vals = [x.v if isinstance(x, Py) and x.known else None for x in a]
        if None in vals:
            raise TranslateError("tl.static_range with a symbolic bound")
        stmts = []
        for i in range(*vals):  # the iterations, then the rest of the block, as one block
            a = ast.Assign(targets=[ast.Name(id=s.target.id, ctx=ast.Store())], value=ast.Constant(i))
            ast.copy_location(a, s)
            ast.fix_missing_locations(a)
            stmts += [a] + list(s.body)
        self.exec_block(stmts + list(rest), env)
        return "consumed"

    def exec_while(self, s, env):
        """`while c:` (`tl.whileLoop init cond body`): the state is the names defined before the loop that the
        body assigns."""
        if s.orelse:
            raise TranslateError("while … else")
        assigned = self.assigned_names(s.body)
        carried = [n for n in env if n in assigned and isinstance(env[n], RT)]
        for n in assigned:
            if n in env and isinstance(env[n], Py) and env[n].kind in ("int", "float", "bool"):
                raise TranslateError(f"while: {n} holds a Python number")
        if not carried:
            raise TranslateError("while loop without state")
        state = {n: env[n] for n in carried}
        for _ in range(4):
            e = dict(env)
            for n in carried:
                e[n] = RT(lean_name(n), state[n].dt, state[n].shape, state[n].prod)
            saved = self.out
            self.out = Out()
            ent = {"carried": carried, "done": False, "envs": []}
            self.blocks.append(ent)
            try:
                self.exec_block(s.body, e)
            finally:
                self.out = saved
                self.blocks.pop()
            changed = False
            for n, ee in [(n, x) for x in (ent["envs"] if ent["done"] else [e]) for n in carried]:
                v = self.to_rt(ee[n])
                if v.dt != state[n].dt or v.shape != state[n].shape:
                    raise TranslateError(f"while: {n} changes type")
                p = prod_or(state[n].prod, v.prod)
                if p != state[n].prod:
                    state[n] = RT(state[n].e, v.dt, v.shape, p)
                    changed = True
            if not changed:
                break
        names = [lean_name(n) for n in carried]
        pat = self.tuple_e(names)
        typ = self.tuple_t([lean_type(state[n]) for n in carried])
        init = par(self.tuple_e([env[n].e for n in carried]))
        e = dict(env)
        for n in carried:
            e[n] = RT(lean_name(n), state[n].dt, state[n].shape, state[n].prod)
        saved = self.out
        oc = Out()
        oc.ind = saved.ind + 2
        self.out = oc
        c = self.eval(s.test, dict(e))
        if isinstance(c, Py):
            self.out = saved
            raise TranslateError("while on a compile-time condition")
        cb = self.cond_bool(c)
        oc.line(f"pure {par(cb)}")
        ob = Out()
        ob.ind = saved.ind + 2
        self.out = ob
        ent = {"carried": carried, "done": False, "envs": []}
        self.blocks.append(ent)
        try:
            self.exec_block(s.body, e)
        finally:
            self.blocks.pop()
        if not ent["done"]:
            self.finish(ob.lines, self.tuple_e([self.to_rt(e[n]).e for n in carried]), ob.ind)
        self.out = saved
        self.out.line(f"let {pat} : {typ} ← tl.whileLoop {init} (fun {pat} => do /- L{s.lineno} -/"
                      + (" --@ev @loop" if self.tracing else ""))
        self.out.lines.extend(oc.lines)
        self.out.line(f"  ) (fun {pat} => do")
        self.out.lines.extend(ob.lines)
        self.out.line("  )" + (" --@ev @nop @end" if self.tracing else ""))
        for n in carried:
            env[n] = RT(lean_name(n), state[n].dt, state[n].shape, state[n].prod)

    # ---------------------------------------------------------------- expressions
    def lookup(self, name, env):
        if name in env:
            return env[name]
        if name in self.globals:
            return self.globals[name]
        if name in BUILTINS:
            return Py("builtin", name)
        raise TranslateError(f"unknown name {name}")

    def eval(self, node, env, stmt=False):
        m = getattr(self, "ev_" + type(node).__name__, None)
        if m is None:
            raise TranslateError(f"expression {type(node).__name__}: {ast.unparse(node)[:80]}")
        if stmt and isinstance(node, ast.Call):
            return self.ev_Call(node, env, stmt=True)
        if isinstance(node, ast.Call):
            return self.ev_Call(node, env, stmt=False)
        return m(node, env)

    def ev_Constant(self, n, env):
        return self.py_const(n.value)

    def ev_Name(self, n, env):
        return self.lookup(n.id, env)

    def ev_Tuple(self, n, env):
        return Py("tuple", tuple(self.eval(x, env) for x in n.elts))

    ev_List = ev_Tuple

    def ev_Attribute(self, n, env):
        base = self.eval(n.value, env)
        a = n.attr
        if isinstance(base, Py) and base.kind == "module":
            full = base.v + "." + a
            if a in D.SOURCE_NAMES and base.v in TL_MODULES:
                return Py("dtype", D.SOURCE_NAMES[a])
            return Py("module", full)
        if isinstance(base, RT):
            if a in ("dtype", "type"):
                return Py("ptrtype", base.elem) if base.is_ptr else Py("dtype", base.dt)
            if a == "shape":
                return Py("tuple", tuple(self.dim_py(d) for d in (base.shape or [])))
            if a == "T":
                return self.trans(base)
            return Py("method", (base, a))
        if isinstance(base, Desc):
            if a == "block_shape":
                return Py("tuple", tuple(self.dim_py(x) for x in base.block))
            if a == "dtype":
                return Py("dtype", base.elem)
            return Py("method", (base, a))
        if isinstance(base, Py) and base.kind == "ptrtype":
            if a == "element_ty":
                return Py("dtype", base.v)
        if isinstance(base, Py) and base.kind == "dtype":
            if a == "element_ty":
                return base
            return Py("method", (base, a))
        raise TranslateError(f"attribute {ast.unparse(n)}")

    def dim_py(self, d):
        return py_int(int(d)) if d.isdigit() else sym_int(d, "Nat")

    def ev_BinOp(self, n, env):
        return self.binop_ast(self.binop_name(n.op), n.left, n.right, env)

    @staticmethod
    def binop_name(op):
        return {ast.Add: "add", ast.Sub: "sub", ast.Mult: "mul", ast.Div: "div", ast.FloorDiv: "floordiv",
                ast.Mod: "mod", ast.BitAnd: "band", ast.BitOr: "bor", ast.BitXor: "bxor", ast.LShift: "shl",
                ast.RShift: "shr", ast.Pow: "pow"}[type(op)]

    def binop_ast(self, op, left, right, env, left_val=None):
        """`left op right`, with the forms that look at the operands' syntax: `a * b + c` (`tl.mul_add`) and
        `tl.dot(a, b) + c` (`tl.dot_add`)."""
        if op == "add":
            r = self.try_fused_add(left, right, env, left_val)
            if r is not None:
                return r
        a = left_val if left_val is not None else self.eval(left, env)
        b = self.eval(right, env)
        return self.binop(op, a, b)

    def is_float_mul(self, node, env):
        return isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)

    def try_fused_add(self, left, right, env, left_val):
        # `tl.dot(a, b) + c`: no special case here. Triton's combine pass (after inlining and canonicalisation) folds
        # an add into a dot with a zero accumulator on the IR, whatever the source looks like: `combine_dots`.
        # a * b + c, c + a * b on floats
        if right is not None and self.is_float_mul(right, env) and (left_val is not None or
                                                                  not self.is_float_mul(left, env)):
            c = left_val if left_val is not None else self.eval(left, env)
            x = self.eval(right.left, env)
            y = self.eval(right.right, env)
            r = self.mul_add(x, y, c)
            if r is not None:
                return r
            return self.binop("add", c, self.binop("mul", x, y))
        if left is not None and self.is_float_mul(left, env):
            x = self.eval(left.left, env)
            y = self.eval(left.right, env)
            if not self.float_op(x, y):
                return self.binop("add", self.binop("mul", x, y), self.eval(right, env))
            if self.is_float_mul(right, env):
                # `a * b + c * d`: both products, in source order; either may fuse
                p = self.binop("mul", x, y)
                return self.binop("add", p, self.eval(right, env))
            p_t = self.arith_typing("mul", x, y)
            x2, y2, shape = self.operands_in(x, y, p_t[0], "mul")
            c = self.eval(right, env)
            r = self.mul_add_c(x2, y2, shape, c)
            if r is not None:
                return r
            p = self.float_bin("mul", x2, y2, shape)
            return self.binop("add", p, c)
        return None

    def float_op(self, x, y):
        t = self.arith_typing("mul", x, y)
        return t is not None and D.is_float(t[0])

    def mul_add(self, x, y, c):
        """`c + x * y` with `c` evaluated first."""
        if not self.float_op(x, y):
            return None
        p_t = self.arith_typing("mul", x, y)
        x2, y2, shape = self.operands_in(x, y, p_t[0], "mul")
        return self.mul_add_c(x2, y2, shape, c)

    def mul_add_c(self, x2, y2, shape, c):
        if c.prod is not False:
            return None  # products on both sides: either may fuse (`tl.addc`, from the caller's fallback)
        d = x2.dt
        prod = RT("?", d, shape, True)
        t = self.arith_typing("add", prod, c)
        if t is None or t[0] != d:
            return None
        c2 = self.to_dtype(c, d)
        sh = self.bshape(shape, c2.shape)
        if sh != shape:
            return None
        # scalars as rank-0 tensors (`tl.mul_add` is defined on tensors)
        f = (lambda v: self.as_tensor_e(v)) if sh is None else (lambda v: self.bcast(v, sh))
        e = f"tl.mul_add {par(f(x2))} {par(f(y2))} {par(f(c2))}"
        return self.prog_tensor(e, d, sh, prod=False)

    # ---------------------------------------------------------------- Python arithmetic at compile time
    def py_binop(self, op, a, b):
        if a.kind == "tuple" and b.kind == "tuple" and op == "add":
            return Py("tuple", a.v + b.v)
        if a.kind == "str" and b.kind == "str" and op == "add":
            return Py("str", a.v + b.v)
        if a.known and b.known and a.kind in ("int", "float", "bool") and b.kind in ("int", "float", "bool"):
            pyop = {"add": "+", "sub": "-", "mul": "*", "div": "/", "floordiv": "//", "mod": "%", "band": "&",
                    "bor": "|", "bxor": "^", "shl": "<<", "shr": ">>", "pow": "**"}[op]
            return self.py_const(eval(f"({a.v!r}) {pyop} ({b.v!r})"))
        if a.kind in ("int", "bool") and b.kind in ("int", "bool"):
            return self.sym_arith(op, a, b)
        raise TranslateError(f"compile-time {op} of {a} and {b}")

    def lower(self, p):
        """A lower bound of a Python int (concrete, a declared fact, or derived)."""
        if p.known:
            return int(p.v)
        return self.facts.get(p.lean, 0 if p.ltype == "Nat" else None)

    @staticmethod
    def prec(e):
        """The precedence of the top-level operator of a Lean expression (1024 for an atom or application)."""
        e = e.strip()
        depth, best = 0, 1024
        i = 0
        while i < len(e):
            c = e[i]
            if c in "([{":
                depth += 1
            elif c in ")]}":
                depth -= 1
            elif depth == 0:
                if e.startswith("if ", i) and (i == 0 or e[i - 1] == " "):
                    return 0
                for tok, pr in ((" &&& ", 58), (" ||| ", 55), (" ^^^ ", 58), (" <<< ", 75), (" >>> ", 75),
                                (" + ", 65), (" - ", 65), (" * ", 70), (" / ", 70), (" % ", 70)):
                    if e.startswith(tok, i):
                        best = min(best, pr)
            i += 1
        if best == 1024 and e.startswith("-"):
            return 75
        return best

    def infix(self, a, lop, b):
        """`a lop b` with the parentheses Lean needs (left-associative operators)."""
        p = {"+": 65, "-": 65, "*": 70, "/": 70, "%": 70, "&&&": 58, "|||": 55, "^^^": 58, "<<<": 75, ">>>": 75}[lop]
        la = a if self.prec(a) >= p else f"({a})"
        lb = b if self.prec(b) > p else f"({b})"
        return f"{la} {lop} {lb}"

    def sym_arith(self, op, a, b):
        both_nat = all(x.known and int(x.v) >= 0 or (not x.known and x.ltype == "Nat") for x in (a, b))
        if both_nat and op in ("add", "mul", "floordiv", "mod"):
            lop = {"add": "+", "mul": "*", "floordiv": "/", "mod": "%"}[op]
            r = sym_int(self.infix(int_lean(a, 'Nat'), lop, int_lean(b, 'Nat')), "Nat")
            la, lb = self.lower(a), self.lower(b)
            if la is not None and lb is not None:
                lo = {"add": la + lb, "mul": la * lb}.get(op)
                if lo is not None:
                    self.facts[r.lean] = lo
            return r
        if both_nat and op == "sub":
            la = self.lower(a)
            if b.known and la is not None and la >= int(b.v):
                r = sym_int(self.infix(int_lean(a, 'Nat'), "-", int_lean(b, 'Nat')), "Nat")
                self.facts[r.lean] = la - int(b.v)
                return r
        if both_nat and op in ("band", "bor", "bxor", "shl", "shr"):
            lop = {"band": "&&&", "bor": "|||", "bxor": "^^^", "shl": "<<<", "shr": ">>>"}[op]
            return sym_int(self.infix(int_lean(a, 'Nat'), lop, int_lean(b, 'Nat')), "Nat")
        if op in ("add", "sub", "mul"):
            lop = {"add": "+", "sub": "-", "mul": "*"}[op]
            return sym_int(self.infix(int_lean(a, 'Int'), lop, int_lean(b, 'Int')), "Int")
        if op == "floordiv":
            return sym_int(f"tl.py.floordiv {par(int_lean(a, 'Int'))} {par(int_lean(b, 'Int'))}", "Int")
        if op == "mod":
            return sym_int(f"tl.py.mod {par(int_lean(a, 'Int'))} {par(int_lean(b, 'Int'))}", "Int")
        raise TranslateError(f"symbolic {op}")

    def py_compare(self, op, a, b):
        if a.kind == "int" and b.kind == "int" and (a.known != b.known):
            # a symbolic Nat with a lower bound against a constant: decided when the bound settles it
            sym, c, flip = (a, b.v, False) if not a.known else (b, a.v, True)
            lo = self.lower(sym)
            if lo is not None and isinstance(c, int) and c < lo:
                o = {"lt": "gt", "le": "ge", "gt": "lt", "ge": "le"}.get(op, op) if flip else op
                r = {"eq": False, "ne": True, "gt": True, "ge": True, "lt": False, "le": False}[o]
                return py_bool(r)
        if a.known and b.known:
            pyop = {"lt": "<", "le": "<=", "gt": ">", "ge": ">=", "eq": "==", "ne": "!="}[op]
            return py_bool(eval(f"({a.v!r}) {pyop} ({b.v!r})"))
        if a.kind in ("int", "bool") and b.kind in ("int", "bool"):
            nat = all(x.known or x.ltype == "Nat" for x in (a, b)) and all(not x.known or x.v >= 0 for x in (a, b))
            t = "Nat" if nat else "Int"
            x, y = int_lean(a, t), int_lean(b, t)
            sym = {"lt": "<", "le": "≤", "gt": ">", "ge": "≥", "eq": "=", "ne": "≠"}[op]
            if op == "gt":
                x, y, sym = y, x, "<"
            if op == "ge":
                x, y, sym = y, x, "≤"
            prop = f"{x} {sym} {y}"
            return sym_bool(f"decide ({prop})", prop)
        if a.kind == "str" or b.kind == "str" or a.kind == "none" or b.kind == "none":
            if op == "eq":
                return py_bool(a.kind == b.kind and a.v == b.v)
            if op == "ne":
                return py_bool(not (a.kind == b.kind and a.v == b.v))
        raise TranslateError(f"compile-time comparison of {a} and {b}")

    # ---------------------------------------------------------------- runtime arithmetic
    def operand(self, v, record=True, split=True):
        if isinstance(v, RT):
            return ("tensor", v.dt)
        if v.kind == "int":
            if not v.known and split and par(v.lean) in self.style["range_split"]:
                return ("int", None, self.split_dtype(v))
            if not v.known and record:
                # Triton types a constexpr int by its value (int32, then uint32, int64, uint64): the translation types a
                # symbolic one as int32, valid only when its value fits (recorded: `range_assumptions`)
                a = (f"{par(v.lean)} < 2 ^ 31" if v.ltype == "Nat" else
                     f"-2 ^ 31 ≤ {par(v.lean)} ∧ {par(v.lean)} < 2 ^ 31")
                if a not in self.assumptions:
                    self.assumptions.append(a)
            return ("int", v.v)
        if v.kind == "float":
            if not v.known:
                a = f"FloatV.F32Range {par(v.lean)}"
                if a not in self.assumptions:
                    self.assumptions.append(a)
            return ("float", v.v)
        if v.kind == "bool":
            return ("bool", v.v)
        raise TranslateError(f"operand {v}")

    def split_dtype(self, v):
        """Triton's own dtype of the symbolic `Nat` constexpr `v` (a `range_split` expression) on this path: int32
        below `2^31`, uint32 below `2^32`, else int64 (assumed below `2^63`). Raises `RangeSplit` when the path
        does not settle a bound."""
        x = par(v.lean)
        if v.ltype != "Nat":
            raise TranslateError(f"range_split of the non-Nat {x}")
        for bound, dt in ((f"{x} < 2 ^ 31", "i32"), (f"{x} < 2 ^ 32", "u32")):
            d = self.decide(bound)
            if d is None:
                raise RangeSplit(bound)
            if d:
                return dt
        a = f"{x} < 2 ^ 63"
        if a not in self.assumptions:
            self.assumptions.append(a)
        return "i64"

    WEAK_OPS = ("add", "sub", "mul", "div", "floordiv", "mod", "band", "bor", "bxor", "shl", "shr")

    def arith_typing(self, op, a, b):
        # Triton 3.8 (core.tensor.__add__ .. __rshift__ pass a constexpr on as a Python number;
        # semantic.binary_op_type_checking_impl): a Python scalar of a lower or equal kind than the tensor
        # (bool < uint < int < fp) takes no part in the promotion. Against a signed integer tensor, every own dtype of
        # an int (int32, uint32, int64, uint64) is of such a kind, so a symbolic int is built in the tensor's dtype
        # whatever its value, and Triton rejects a value outside that dtype: the assumption is the tensor dtype's
        # range, not int32. Comparisons and minimum/maximum first make the scalar a tensor of its own dtype
        # (`to_tensor`), and pointer arithmetic skips the check: those keep the int32 assumption.
        if op in self.WEAK_OPS:
            for s, t in ((a, b), (b, a)):
                if (isinstance(s, Py) and s.kind == "int" and not s.known and isinstance(t, RT) and not t.is_ptr
                        and t.dt in ("i8", "i16", "i32", "i64")):
                    r = D.binop_typing(op, self.operand(a, False, False), self.operand(b, False, False))
                    if r is not None:
                        lo, hi = D.int_min(t.dt), D.int_max(t.dt)
                        x = par(s.lean)
                        asm = (f"{x} ≤ {hi}" if s.ltype == "Nat" else f"{lo} ≤ {x} ∧ {x} ≤ {hi}")
                        if t.dt == "i32":  # the same bound as the int32 typing: keep its usual form
                            asm = (f"{x} < 2 ^ 31" if s.ltype == "Nat" else f"-2 ^ 31 ≤ {x} ∧ {x} < 2 ^ 31")
                        elif t.dt == "i64":
                            asm = (f"{x} < 2 ^ 63" if s.ltype == "Nat" else f"-2 ^ 63 ≤ {x} ∧ {x} < 2 ^ 63")
                        if asm not in self.assumptions:
                            self.assumptions.append(asm)
                        return r
        return D.binop_typing(op, self.operand(a), self.operand(b))

    def const_lean(self, p, d):
        """`Operand.constIn? p d`: the constant Triton builds for the Python number `p` in dtype `d`."""
        if D.is_int(d):
            if d == "i1":
                if p.kind == "bool":
                    return bool_lean(p)
                if not p.known:  # a symbolic int as int1: nonzero
                    return f"(decide ({int_lean(p, p.ltype)} ≠ 0))"
                return "true" if p.v else "false"
            if p.kind == "bool":
                if not p.known:  # a symbolic compile-time bool as an integer: 1 or 0
                    return f"(cond {par(bool_lean(p))} (IntV.ofInt 1) (IntV.ofInt 0))"
                return "(IntV.ofInt 1)" if p.v else "(IntV.ofInt 0)"
            if p.kind == "float":
                raise TranslateError("a float constant in an integer dtype")
            if p.known:
                return f"IntV.ofInt {p.v}" if p.v >= 0 else f"IntV.ofInt ({p.v})"
            return f"IntV.ofNat {par(p.lean)}" if p.ltype == "Nat" else f"IntV.ofInt {par(p.lean)}"
        if p.kind in ("int", "bool") and d in D.LIT:
            # a Python int's double is `FloatV.ofRat v` (Operand.toF64?)
            if p.known:
                v = int(p.v)
                if abs(v) < 2 ** 53:
                    # `FloatV.ofRat v` is the double `float(v)` exactly: written by its bits
                    return f"{D.LIT[d]} (FloatV.ofPat {D.f64_pat(float(v))})"
                return f"{D.LIT[d]} (FloatV.ofRat ({v} : ℚ))"
            if p.kind == "bool":
                raise TranslateError("a symbolic bool as a float constant")
            return f"{D.LIT[d]} (FloatV.ofRat ({int_lean(p, p.ltype)} : ℚ))"
        x = float(p.v) if p.known else None
        if x is None:
            raise TranslateError("a symbolic float constant")
        if d in D.LIT:
            return f"{D.LIT[d]} (FloatV.ofPat {D.f64_pat(x)})"
        raise TranslateError(f"a constant in {d}")

    def py_to_rt(self, p, d=None):
        """A Python number as a scalar of its own dtype (or of `d`)."""
        d = d or D.own_type(self.operand(p))
        return RT(f"({self.const_lean(p, d)} : {D.val(d)})" if d != "i1" else self.const_lean(p, d), d)

    def to_dtype(self, v, d):
        """A Python number built in `d`, or a runtime value converted to `d`."""
        if isinstance(v, Py):
            return self.py_to_rt(v, d)
        return self.convert(v, d)

    def operands_in(self, a, b, d, op):
        """Both operands in the computation dtype `d` (Python numbers built in `d`), broadcast to one shape."""
        a2 = self.to_dtype(a, d)
        b2 = self.to_dtype(b, d)
        return a2, b2, self.bshape(a2.shape, b2.shape)

    def binop(self, op, a, b):
        if isinstance(a, Py) and isinstance(b, Py):
            if op in ("lt", "le", "gt", "ge", "eq", "ne"):
                return self.py_compare(op, a, b)
            return self.py_binop(op, a, b)
        if op in ("lt", "le", "gt", "ge", "eq", "ne"):
            return self.cmp(op, a, b)
        if isinstance(a, RT) and a.is_ptr:
            return self.ptr_arith(op, a, b)
        if isinstance(b, RT) and b.is_ptr and op == "add":
            return self.ptr_arith(op, b, a)
        if op == "pow":
            raise TranslateError("** on a tensor")
        t = self.arith_typing(op, a, b)
        if t is None:
            raise TranslateError(f"Triton rejects {op} of {a} and {b}")
        od, rd = t
        a2, b2, shape = self.operands_in(a, b, od, op)
        if D.is_float(od):
            return self.float_bin(op, a2, b2, shape)
        return self.int_bin(op, a2, b2, shape, a, b)

    def bshape(self, s1, s2):
        """The broadcast shape of two operands (None: both scalars)."""
        if s1 is None:
            return s2
        if s2 is None:
            return s1
        if len(s1) < len(s2):
            s1 = ["1"] * (len(s2) - len(s1)) + s1
        if len(s2) < len(s1):
            s2 = ["1"] * (len(s1) - len(s2)) + s2
        out = []
        for x, y in zip(s1, s2):
            out.append(y if x == "1" else x)
        return out

    def bcast(self, v, shape):
        """The Lean tensor of `v` broadcast to `shape` (Triton's implicit broadcast)."""
        if shape is None:
            return v.e
        if v.scalar:
            return f"(bc {par(v.e)} : Tensor {shape_lean(shape)} {par(val_type(v.dt))})"
        s = v.shape
        if s == shape:
            return v.e
        if len(s) == 1 and len(shape) == 2:
            if s[0] == "1":
                raise TranslateError("broadcast of a [1] tensor to rank 2")
            return f"(Tensor.row {par(v.e)} {par(shape[0])})"
        if len(s) == 2 and len(shape) == 2:
            e = v.e
            if s[0] == "1" and shape[0] != "1":
                e = f"(Tensor.bcastRows {par(e)} {par(shape[0])})"
                if s[1] == "1" and shape[1] != "1":
                    raise TranslateError("broadcast of a [1, 1] tensor")
                return e
            if s[1] == "1" and shape[1] != "1":
                return f"(Tensor.bcastCols {par(e)} {par(shape[1])})"
            return e
        if len(s) == 1 and len(shape) == 1:
            if s[0] == "1" and shape[0] != "1":
                return f"(Tensor.bcast1 {par(v.e)} {par(shape[0])})"
            return v.e
        raise TranslateError(f"broadcast {s} to {shape}")

    def int_bin(self, op, a, b, shape, a_src, b_src):
        d = a.dt
        if shape is None:
            if op in ("add", "sub", "mul"):
                s = {"add": "+", "sub": "-", "mul": "*"}[op]
                return RT(f"{par(a.e)} {s} {par(b.e)}", d)
            if op in ("floordiv", "mod"):
                f = "tl.idiv" if op == "floordiv" else "tl.irem"
                return self.prog_tensor(f"{f} (Tensor.scalar {par(a.e)}) (Tensor.scalar {par(b.e)})", d, None)
            if op in ("band", "bor", "bxor"):
                if d == "i1":
                    s = {"band": "&&", "bor": "||", "bxor": "^^"}[op]
                    return RT(f"{par(a.e)} {s} {par(b.e)}", d)
                f = {"band": "IntV.and", "bor": "IntV.or", "bxor": "IntV.xor"}[op]
                return RT(f"{f} {par(a.e)} {par(b.e)}", d)
            if op in ("shl", "shr"):
                f = self.shift_fn(op, a_src, b_src)
                return self.prog_tensor(f"{f} (Tensor.scalar {par(a.e)}) (Tensor.scalar {par(b.e)})", d, None)
            raise TranslateError(f"scalar {op}")
        x, y = self.bcast(a, shape), self.bcast(b, shape)
        if op in ("add", "sub", "mul"):
            s = {"add": "+", "sub": "-", "mul": "*"}[op]
            return RT(f"{par(x)} {s} {par(y)}", d, shape)
        if op in ("floordiv", "mod"):
            f = "tl.idiv" if op == "floordiv" else "tl.irem"
            return self.prog_tensor(f"{f} {par(x)} {par(y)}", d, shape)
        if op in ("band", "bor", "bxor"):
            if d == "i1":
                f = {"band": "Tensor.and", "bor": "Tensor.or", "bxor": "Tensor.xor"}[op]
                return RT(f"{f} {par(x)} {par(y)}", d, shape)
            f = {"band": "IntV.and", "bor": "IntV.or", "bxor": "IntV.xor"}[op]
            return RT(f"Tensor.map2 {f} {par(x)} {par(y)}", d, shape)
        if op in ("shl", "shr"):
            f = self.shift_fn(op, a_src, b_src)
            return self.prog_tensor(f"{f} {par(x)} {par(y)}", d, shape)
        raise TranslateError(f"integer {op}")

    def shift_fn(self, op, a, b):
        if op == "shl":
            return "tl.shl"
        disp = a if isinstance(a, RT) else b
        return "tl.ashr" if D.is_signed(disp.dt) else "tl.lshr"

    def float_bin(self, op, a, b, shape):
        d = a.dt
        if op in ("add", "sub"):
            prod = prod_or(a.prod, b.prod)
            return self.add_sub(op, a, b, shape, prod)
        x, y = self.tensor_operands(a, b, shape)
        if op == "mul":
            r = self.prog_tensor(f"tl.mul {par(x)} {par(y)}", d, shape, prod=True)
            k = len(self.mul_cands)
            self.mul_cands.append((par(x), par(y)))
            self.out.lines[-1] += f" --@mulc{k}"
            r.mulsrc = k
            return r
        if op == "div":
            return self.prog_tensor(f"tl.div {par(x)} {par(y)}", d, shape, prod=(d == "f32"))
        if op in ("minimum", "maximum"):
            return self.prog_tensor(f"tl.{op} {par(x)} {par(y)}", d, shape)
        raise TranslateError(f"float {op}")

    def tensor_operands(self, a, b, shape):
        if shape is None:
            return self.as_tensor_e(a), self.as_tensor_e(b)
        return self.bcast(a, shape), self.bcast(b, shape)

    def add_sub(self, op, a, b, shape, prod):
        x, y = self.tensor_operands(a, b, shape)
        if op == "add" and prod is True:
            # one side a visible `tl.mul p q` (not broadcast since), the other no product: `tl.mul_add p q other`
            # (either the two roundings or one fma, what LLVM's contraction may give), decided in `fuse_muls`
            for prd, oth, pe in ((a, b, x), (b, a, y)):
                if getattr(prd, "mulsrc", None) is not None and oth.prod is False and pe == prd.e:
                    oe = y if prd is a else x
                    k = prd.mulsrc
                    xa, xb = self.mul_cands[k]
                    n = self.bind(f"tl.mul_add {xa} {xb} {par(oe)}", f"Tensor {shape_lean(shape)} "
                                  f"{par(val_type(a.dt))}")
                    self.out.lines[-1] += f" --@mula{k}:{len(self.mul_alts)}"
                    self.mul_alts.append(f"tl.addc {par(x)} {par(y)}")
                    return RT(n, a.dt, shape, False)

        def form(p):
            if p is True:
                return f"tl.{op}c {par(x)} {par(y)}"
            if p is False:
                return f"tl.{op} {par(x)} {par(y)}"
            if p[0] == "if":
                return f"if {p[1]} then {form(p[2])} else {form(p[3])}"
            return f"tl.{op}c {par(x)} {par(y)}"
        return self.prog_tensor(form(prod), a.dt, shape)

    def ptr_arith(self, op, p, k):
        if isinstance(k, Py):
            k = self.py_to_rt(k)
        if k.is_ptr:
            raise TranslateError("pointer minus pointer")
        if not D.is_int(k.dt):
            raise TranslateError("pointer plus a float")
        shape = self.bshape(p.shape, k.shape)
        s = "+" if op == "add" else "-"
        if shape is None:
            return RT(f"{par(p.e)} {s} {par(k.e)}", p.dt)
        if p.scalar:
            return RT(f"{par(p.e)} {s} {par(self.bcast(k, shape))}", p.dt, shape)
        return RT(f"{par(self.bcast(p, shape))} {s} {par(self.bcast(k, shape))}", p.dt, shape)

    def cmp(self, op, a, b):
        if isinstance(a, RT) and a.is_ptr or isinstance(b, RT) and b.is_ptr:
            raise TranslateError("pointer comparison")
        t = self.arith_typing(op, a, b)
        if t is None:
            raise TranslateError(f"Triton rejects the comparison {op} of {a} and {b}")
        od = t[0]
        # each Python number first becomes a tensor of its own dtype, then the promotion converts it
        a1 = self.py_to_rt(a) if isinstance(a, Py) else a
        b1 = self.py_to_rt(b) if isinstance(b, Py) else b
        a2, b2 = self.convert(a1, od), self.convert(b1, od)
        shape = self.bshape(a2.shape, b2.shape)
        if op in ("gt", "ge"):
            a2, b2, op = b2, a2, {"gt": "lt", "ge": "le"}[op]
        if D.is_int(od):
            if shape is None:
                if od == "i1":
                    f = {"lt": "(fun x y => !x && y)", "le": "(fun x y => !x || y)", "eq": "(· == ·)",
                         "ne": "(· != ·)"}[op]
                    return RT(f"{f} {par(a2.e)} {par(b2.e)}", "i1")
                if op == "ne":
                    return RT(f"!(IntV.eq {par(a2.e)} {par(b2.e)})", "i1")
                return RT(f"IntV.{op} {par(a2.e)} {par(b2.e)}", "i1")
            x, y = self.bcast(a2, shape), self.bcast(b2, shape)
            if op == "ne":
                return RT(f"(Tensor.eq {par(x)} {par(y)}).not", "i1", shape)
            return RT(f"Tensor.{op} {par(x)} {par(y)}", "i1", shape)
        f = {"lt": "lt", "le": "le", "eq": "eq", "ne": "ne"}[op]
        if shape is None:
            return RT(f"FloatV.{f} {par(a2.e)} {par(b2.e)}", "i1")
        x, y = self.bcast(a2, shape), self.bcast(b2, shape)
        return RT(f"Tensor.f{f} {par(x)} {par(y)}", "i1", shape)

    # ---------------------------------------------------------------- conversions
    def convert(self, v, d, how="cvt"):
        """`v` converted to dtype `d` as Triton's implicit or explicit cast does (`TVA.Triton.Convert`). `how`:
        'cvt' (the narrow operation for each pair), 'convert' (always `tl.convert`)."""
        if isinstance(v, Py):
            v = self.py_to_rt(v)
        s = v.dt
        if s == d:
            if how == "explicit" and self.style["same_dtype"] == "convert":
                self.conv_src = s
                return self.prog_tensor(f"tl.convert {D.ctor(s)} {D.ctor(d)} {par(self.as_tensor_e(v))}", d, v.shape,
                                        v.prod)
            return v
        if isinstance(s, tuple) or isinstance(d, tuple):
            raise TranslateError("pointer conversion")
        te = self.as_tensor_e(v)
        if how == "explicit":
            how = "cvt"
        if how == "other":
            how = "convert" if self.style["other_conv"] == "convert" else "cvt"
        if D.is_int(s) and D.is_int(d) and "i1" not in (s, d) and how != "convert" and \
                self.style["int_conv"] == "cast":
            # the pure form of an integer conversion (ConvRel between integers is `IntV.ofInt x.toInt`; the kit's
            # `safe_convert_iff`): bound to a name, so that a trace marks it as the conversion it is
            self.conv_src = s
            if v.scalar:
                n = self.let(f"(IntV.cast {par(v.e)} : {D.val(d)})", D.val(d), ev=True)
                return RT(n, d)
            n = self.let(f"(Tensor.castInt {par(v.e)} : {lean_type(RT('', d, v.shape))})",
                         lean_type(RT('', d, v.shape)), ev=True)
            return RT(n, d, v.shape)
        if how == "convert" or (D.is_int(s) and D.is_int(d) and "i1" not in (s, d)) or \
                (D.is_std_float(s) and D.is_std_float(d) and self.style["float_conv"] == "convert") or \
                (D.is_int(s) and D.is_float(d) and s != "i1" and self.style["itof"] == "convert"):
            prog = f"tl.convert {D.ctor(s)} {D.ctor(d)} {par(te)}"
        elif d == "i1":
            return self.cmp("ne", v, py_int(0) if D.is_int(s) else Py("float", 0.0))
        elif s == "i1":
            prog = f"tl.convert {D.ctor(s)} {D.ctor(d)} {par(te)}"
        elif D.is_std_float(s) and D.is_std_float(d):
            prog = f"tl.cvt {par(te)}"
        elif D.is_fp8(d) and D.is_float(s):
            prog = f"tl.cvt8 {par(te)}"
        elif D.is_fp8(s) and D.is_float(d):
            prog = f"tl.cvtFrom8 {par(te)}"
        elif D.is_int(s) and D.is_float(d):
            prog = f"tl.itof {par(te)}"
        elif D.is_float(s) and D.is_int(d):
            prog = f"tl.ftoi {par(te)}"
        else:
            raise TranslateError(f"conversion {s} -> {d}")
        self.conv_src = s
        return self.prog_tensor(prog, d, v.shape)

    # ---------------------------------------------------------------- calls
    def ev_Call(self, n, env, stmt=False):
        self.stmt_call = False
        f = self.eval(n.func, env)
        if isinstance(f, Func):
            return self.call_jit(f, n, env)
        if isinstance(f, Py) and f.kind == "method":
            obj, name = f.v
            return self.method(obj, name, n, env)
        if isinstance(f, Py) and f.kind == "builtin":
            return self.builtin(f.v, n, env)
        if isinstance(f, Py) and f.kind == "module":
            name = f.v
            for pre in TL_MODULES:
                if name.startswith(pre + "."):
                    short = name[len(pre) + 1:]
                    return self.tl_call(short, n, env, stmt)
            raise TranslateError(f"call of {name}")
        raise TranslateError(f"call of {ast.unparse(n.func)}")

    def call_args(self, n, env, names, defaults=None):
        """Bind a call's arguments by Python's rules: by position, by keyword, then the defaults. Evaluated as
        Triton's `visit_Call` does: the keyword arguments first, then the positional ones."""
        vals = {}
        kws = {k.arg: self.eval(k.value, env) for k in n.keywords}
        for i, a in enumerate(n.args):
            if isinstance(a, ast.Starred):
                raise TranslateError("*args")
            vals[names[i]] = self.eval(a, env)
        vals.update(kws)
        for k, v in (defaults or {}).items():
            vals.setdefault(k, v)
        return vals

    def call_jit(self, f, n, env):
        """A call of a `@triton.jit` function: its body inlined, its arguments bound as Python binds them."""
        args = f.node.args
        names = [a.arg for a in args.args]
        vals = {}
        kws = {k.arg: self.eval(k.value, env) for k in n.keywords}  # Triton's visit_Call: keywords first
        for i, a in enumerate(n.args):
            vals[names[i]] = self.eval(a, env)
        vals.update(kws)
        dflt = dict(zip(names[len(names) - len(args.defaults):], args.defaults))
        for nm in names:
            if nm not in vals:
                if nm in dflt:
                    vals[nm] = self.eval(dflt[nm], {})
                else:
                    raise TranslateError(f"call of {f.name}: no {nm}")
        e = dict(vals)
        self.blocks.append("func")
        try:
            self.exec_block(f.node.body, e)
        except Return as r:
            return r.value
        finally:
            self.blocks.pop()
        return NONE

    def method(self, obj, name, n, env):
        if isinstance(obj, Desc):
            return self.desc_method(obj, name, n, env)
        if isinstance(obj, Py) and obj.kind == "dtype":
            d = obj.v
            r = {"is_fp8": D.is_fp8(d), "is_floating": D.is_float(d), "is_int": D.is_int(d),
                 "is_int_signed": D.is_signed(d), "is_int_unsigned": D.is_int(d) and not D.is_signed(d),
                 "is_fp16": d == "f16", "is_bf16": d == "bf16", "is_fp32": d == "f32", "is_fp64": d == "f64",
                 "is_int1": d == "i1", "is_int32": d == "i32", "is_int64": d == "i64",
                 "primitive_bitwidth": D.WIDTH[d]}.get(name)
            if r is None:
                raise TranslateError(f"dtype method {name}")
            return self.py_const(r)
        if isinstance(obj, RT):
            if name in ("to", "cast"):
                return self.cast_call(obj, n, env, skip_first=False)
            if name == "broadcast_to":
                return self.broadcast_to(obj, self.shape_of(Py("tuple", tuple(self.eval(a, env) for a in n.args))
                                                            if len(n.args) != 1 or not isinstance(self.eval(n.args[0], env), Py)
                                                            or self.eval(n.args[0], env).kind != "tuple"
                                                            else self.eval(n.args[0], env)))
            if name == "reshape":
                a = [self.eval(x, env) for x in n.args]
                shp = a[0] if len(a) == 1 and a[0].kind == "tuple" else Py("tuple", tuple(a))
                return self.reshape(obj, self.shape_of(shp))
            fn = TENSOR_METHODS.get(name)
            if fn:
                node = ast.Call(func=ast.Attribute(value=ast.Name("tl"), attr=fn), args=[ast.Constant(None)] +
                                n.args, keywords=n.keywords)
                return self.tl_call(fn, node, env, False, first=obj)
        raise TranslateError(f"method {name}")

    def builtin(self, name, n, env):
        a = [self.eval(x, env) for x in n.args]
        if name in ("min", "max"):
            if all(isinstance(x, Py) for x in a):
                if all(x.known for x in a):
                    return self.py_const((min if name == "min" else max)(x.v for x in a))
                raise TranslateError("symbolic min/max")
            r = a[0]
            for x in a[1:]:
                r = self.minmax("minimum" if name == "min" else "maximum", r, x)
            return r
        if name == "len":
            return py_int(len(a[0].v))
        if name in ("int", "float", "bool"):
            x = a[0]
            if isinstance(x, Py) and x.known:
                return self.py_const({"int": int, "float": float, "bool": bool}[name](x.v))
            raise TranslateError(f"{name}() of a symbolic value")
        if name == "isinstance":
            x, t = a
            tn = t.v if isinstance(t, Py) and t.kind == "module" else None
            if tn and tn.endswith("tensor_descriptor"):
                return py_bool(isinstance(x, Desc))
            if tn and tn.endswith(".tensor"):
                return py_bool(isinstance(x, RT))
            if tn and tn.endswith("constexpr"):
                return py_bool(isinstance(x, Py))
            raise TranslateError(f"isinstance(…, {tn})")
        if name == "print":
            return NONE
        raise TranslateError(f"builtin {name}")

    def minmax(self, op, a, b):
        t = self.arith_typing(op, a, b)
        if t is None:
            raise TranslateError(f"Triton rejects {op}")
        d = t[0]
        a1 = self.py_to_rt(a) if isinstance(a, Py) else a
        b1 = self.py_to_rt(b) if isinstance(b, Py) else b
        a2, b2 = self.convert(a1, d), self.convert(b1, d)
        shape = self.bshape(a2.shape, b2.shape)
        if D.is_int(d):
            x, y = self.tensor_operands(a2, b2, shape)
            f = "tl.iminimum" if op == "minimum" else "tl.imaximum"
            e = f"{f} {par(x)} {par(y)}"
            return RT(f"({e}).item" if shape is None else e, d, shape)
        x, y = self.tensor_operands(a2, b2, shape)
        return self.prog_tensor(f"tl.{op} {par(x)} {par(y)}", d, shape)

    def ev_UnaryOp(self, n, env):
        v = self.eval(n.operand, env)
        if isinstance(n.op, ast.Not):
            if isinstance(v, Py):
                t = self.truth(v)
                return py_bool(not t.v) if t.known else sym_bool(f"!{par(t.lean)}", f"¬{par(t.prop)}")
            if v.dt != "i1":
                raise TranslateError("not of a non-int1 tensor")
            return RT(f"!{par(v.e)}" if v.scalar else f"Tensor.not {par(v.e)}", "i1", v.shape)
        if isinstance(n.op, ast.USub):
            if isinstance(v, Py):
                if v.known:
                    return self.py_const(-v.v)
                return sym_int(f"-{par(int_lean(v, 'Int'))}", "Int")
            if D.is_float(v.dt):
                return self.prog_tensor(f"tl.neg {par(self.as_tensor_e(v))}", v.dt, v.shape)
            return RT(f"-{par(v.e)}", v.dt, v.shape)
        if isinstance(n.op, ast.Invert):
            if isinstance(v, Py) and v.known:
                return self.py_const(~v.v)
            if isinstance(v, RT) and D.is_int(v.dt):
                if v.dt == "i1":
                    return RT(f"!{par(v.e)}" if v.scalar else f"Tensor.not {par(v.e)}", "i1", v.shape)
                return RT(f"IntV.not {par(v.e)}" if v.scalar else f"Tensor.map IntV.not {par(v.e)}", v.dt, v.shape)
        if isinstance(n.op, ast.UAdd):
            return v
        raise TranslateError(f"unary {type(n.op).__name__}")

    def ev_Compare(self, n, env):
        if len(n.ops) != 1:
            raise TranslateError("chained comparison")
        op = n.ops[0]
        a = self.eval(n.left, env)
        b = self.eval(n.comparators[0], env)
        if isinstance(op, (ast.Is, ast.IsNot)):
            same = (isinstance(a, Py) and isinstance(b, Py) and a.kind == b.kind == "none")
            if not (isinstance(b, Py) and b.kind == "none"):
                raise TranslateError("`is` against something other than None")
            r = isinstance(a, Py) and a.kind == "none"
            return py_bool(r if isinstance(op, ast.Is) else not r)
        name = {ast.Lt: "lt", ast.LtE: "le", ast.Gt: "gt", ast.GtE: "ge", ast.Eq: "eq", ast.NotEq: "ne"}.get(type(op))
        if name is None:
            raise TranslateError(f"comparison {type(op).__name__}")
        return self.binop(name, a, b)

    def ev_BoolOp(self, n, env):
        is_and = isinstance(n.op, ast.And)
        v = self.eval(n.values[0], env)
        for x in n.values[1:]:
            if isinstance(v, Py):
                t = self.truth(v)
                if t.known:
                    if t.v != is_and:  # decides
                        return v
                    v = self.eval(x, env)
                    continue
                w = self.eval(x, env)
                if isinstance(w, Py):
                    tw = self.truth(w)
                    op = "&&" if is_and else "||"
                    pop = "∧" if is_and else "∨"
                    v = sym_bool(f"{par(bool_lean(t))} {op} {par(bool_lean(tw))}",
                                 f"{par(bool_prop(t))} {pop} {par(bool_prop(tw))}")
                    continue
                raise TranslateError("a symbolic compile-time condition and a tensor")
            w = self.eval(x, env)
            if isinstance(w, Py):
                t = self.truth(w)
                if t.known:
                    if t.v != is_and:
                        v = w
                    continue
                raise TranslateError("a tensor and a symbolic condition")
            if v.dt != "i1" or w.dt != "i1":
                raise TranslateError("and/or of non-int1 tensors")
            v = self.int_bin("band" if is_and else "bor", v, w, self.bshape(v.shape, w.shape), v, w)
        return v

    def ev_IfExp(self, n, env):
        c = self.eval(n.test, env)
        if isinstance(c, Py):
            t = self.truth(c)
            if t.known:
                return self.eval(n.body if t.v else n.orelse, env)
            self.sym_cond = True
            return self.cond_expr(bool_prop(t), n.body, n.orelse, env)
        self.sym_cond = False
        return self.cond_expr(self.cond_bool(c), n.body, n.orelse, env)

    def branch_expr(self, node, env, assume=None):
        if assume is not None:
            self.path.append((self.atom(assume[0])[0], assume[1] != self.atom(assume[0])[1]))
        try:
            return self._branch_expr(node, env)
        finally:
            if assume is not None:
                self.path.pop()

    def _branch_expr(self, node, env):
        saved = self.out
        o = Out()
        o.ind = saved.ind + 2
        self.out = o
        try:
            v = self.eval(node, dict(env))
        finally:
            self.out = saved
        return o, v

    def cond_expr(self, cond, a_node, b_node, env):
        """`a if c else b` on a condition the compiler does not decide: the sides as values of their own dtype,
        a Lean `if` (a statement when a side has effects)."""
        oa, va = self.branch_expr(a_node, env, (cond, True) if self.sym_cond else None)
        ob, vb = self.branch_expr(b_node, env, (cond, False) if self.sym_cond else None)
        if isinstance(va, Py) and isinstance(vb, Py):
            if va.kind == vb.kind == "int" and not oa.lines and not ob.lines:
                t = "Nat" if all((x.known and x.v >= 0) or (not x.known and x.ltype == "Nat") for x in (va, vb)) \
                    else "Int"
                r = sym_int(f"if {cond} then {int_lean(va, t)} else {int_lean(vb, t)}", t)
                la, lb = self.lower(va), self.lower(vb)
                if la is not None and lb is not None:
                    self.facts[r.lean] = min(la, lb)
                return r
            raise TranslateError("a conditional expression between two Python values on an undecided condition")
        if isinstance(va, Py):
            va = self.py_to_rt(va, vb.dt if D.own_type(self.operand(va)) == vb.dt else None)
        if isinstance(vb, Py):
            vb = self.py_to_rt(vb, va.dt if D.own_type(self.operand(vb)) == va.dt else None)
        if va.dt != vb.dt or va.shape != vb.shape:
            raise TranslateError("a conditional expression with two types")
        prod = va.prod if va.prod == vb.prod else prod_or(va.prod, vb.prod)
        if not oa.lines and not ob.lines:
            return RT(f"if {cond} then {par(va.e)} else {par(vb.e)}", va.dt, va.shape, prod)
        n = self.fresh()
        self.finish(oa.lines, va.e, oa.ind)
        self.finish(ob.lines, vb.e, ob.ind)
        lp, rp = ("(", ")") if self.style["if_value"] == "term" else ("", "")
        self.append_tail(ob.lines, rp)
        self.out.line(f"let {n} : {lean_type(va)} ← {lp}if {cond} then do")
        self.out.lines.extend(oa.lines)
        self.out.line("  else do")
        self.out.lines.extend(ob.lines)
        return RT(n, va.dt, va.shape, prod)

    def ev_Subscript(self, n, env):
        base = self.eval(n.value, env)
        idx = n.slice
        if isinstance(base, Py) and base.kind == "tuple":
            i = self.eval(idx, env)
            if not i.known:
                raise TranslateError("symbolic tuple index")
            return base.v[i.v]
        if isinstance(base, RT):
            items = idx.elts if isinstance(idx, ast.Tuple) else [idx]
            return self.expand(base, items, env)
        raise TranslateError(f"subscript {ast.unparse(n)}")

    def expand(self, v, items, env):
        """`x[:, None]`, `x[None, :]`, `x[None]`: a new axis of size 1."""
        kinds = []
        for it in items:
            if isinstance(it, ast.Slice) and it.lower is None and it.upper is None and it.step is None:
                kinds.append(":")
            elif isinstance(it, ast.Constant) and it.value is None:
                kinds.append("None")
            else:
                raise TranslateError(f"subscript {ast.unparse(it)}")
        if v.scalar:
            raise TranslateError("subscript of a scalar")
        if len(v.shape) == 1:
            if kinds in ([":", "None"],):
                return RT(f"Tensor.unsqueeze1 {par(v.e)}", v.dt, [v.shape[0], "1"], v.prod)
            if kinds in (["None", ":"], ["None"]):
                return RT(f"Tensor.unsqueeze0 {par(v.e)}", v.dt, ["1", v.shape[0]], v.prod)
            if kinds == [":"]:
                return v
        raise TranslateError(f"subscript {kinds} of rank {len(v.shape)}")

    # ---------------------------------------------------------------- tl.*
    def tl_call(self, name, n, env, stmt, first=None):
        if name == "cast":
            return self.tl_cast_fn(n, env, first)
        self.stmt_call = stmt
        h = getattr(self, "tl_" + name.replace(".", "_"), None)
        if h is None:
            std = triton_std().get(name.split(".")[-1])
            if std is not None and name.split(".")[-1] not in NOT_INLINED:
                return self.call_jit(std, n if first is None else
                                     ast.Call(func=n.func, args=n.args[1:], keywords=n.keywords), env) \
                    if first is None else self.std_method(std, first, n, env)
            raise TranslateError(f"tl.{name}")
        return h(n, env, first)

    def call_jit_vals(self, f, args, kw):
        names = [a.arg for a in f.node.args.args]
        vals = dict(zip(names, args))
        vals.update(kw)
        dflt = dict(zip(names[len(names) - len(f.node.args.defaults):], f.node.args.defaults))
        for nm in names:
            if nm not in vals:
                vals[nm] = self.eval(dflt[nm], {})
        self.blocks.append("func")
        try:
            self.exec_block(f.node.body, dict(vals))
        except Return as r:
            return r.value
        finally:
            self.blocks.pop()
        return NONE

    def args(self, n, env, names, first=None, defaults=None):
        vals = {}
        pos = list(n.args)
        i0 = 0
        if first is not None:
            vals[names[0]] = first
            pos = pos[1:]
            i0 = 1
        kws = {k.arg: self.eval(k.value, env) for k in n.keywords}  # Triton's visit_Call: keywords first
        for i, a in enumerate(pos):
            vals[names[i0 + i]] = self.eval(a, env)
        vals.update(kws)
        for k, v in (defaults or {}).items():
            vals.setdefault(k, v)
        return vals

    def tl_program_id(self, n, env, first):
        a = self.args(n, env, ["axis"])
        return RT(f"tl.program_id ctx {a['axis'].v}", "i32")

    def tl_num_programs(self, n, env, first):
        a = self.args(n, env, ["axis"])
        return RT(f"tl.num_programs ctx {a['axis'].v}", "i32")

    def tl_arange(self, n, env, first):
        a = self.args(n, env, ["start", "end"])
        lo, hi = a["start"], a["end"]
        if not hi.known and hi.ltype == "Nat" and lo.known and lo.v == 0:
            self.note_dim(hi.lean)
        size = hi.lean if lo.known and lo.v == 0 and not hi.known else (str(hi.v - lo.v) if lo.known and hi.known
                                                                          else self.infix(int_lean(hi, 'Nat'), "-", int_lean(lo, 'Nat')))
        return RT(f"tl.arange {par(int_lean(lo, 'Nat'))} {par(int_lean(hi, 'Nat'))}", "i32", [size])

    def shape_of(self, p):
        for d in (p.v if p.kind == "tuple" else (p,)):
            if isinstance(d, Py) and not d.known and d.ltype == "Nat":
                self.note_dim(d.lean)
        if p.kind == "tuple":
            return [d.lean if not d.known else str(d.v) for d in p.v]
        if p.kind == "int":
            return [p.lean if not p.known else str(p.v)]
        raise TranslateError(f"shape {p}")

    def tl_zeros(self, n, env, first):
        a = self.args(n, env, ["shape", "dtype"])
        shape = self.shape_of(a["shape"])
        d = a["dtype"].v
        if not shape:
            return RT(f"(tl.zeros [] {D.ctor(d)}).item", d)
        r = RT(f"tl.zeros {shape_lean(shape)} {D.ctor(d)}", d, shape)
        r.zero = True
        return r

    def tl_full(self, n, env, first):
        a = self.args(n, env, ["shape", "value", "dtype"])
        shape = self.shape_of(a["shape"])
        d = a["dtype"].v
        v = a["value"]
        if not shape:
            return self.to_dtype(v, d)
        if isinstance(v, RT):
            v = self.convert(v, d)
            return RT(f"tl.full {shape_lean(shape)} {par(v.e)}", d, shape)
        return RT(f"tl.full {shape_lean(shape)} {par(self.const_lean(v, d))}", d, shape)

    def tl_load(self, n, env, first):
        a = self.args(n, env, ["pointer", "mask", "other", "boundary_check", "padding_option", "cache_modifier",
                               "eviction_policy", "volatile"], first)
        p = a["pointer"]
        if not isinstance(p, RT) or not p.is_ptr:
            raise TranslateError("tl.load of a block pointer or descriptor")
        d = p.elem
        mask = a.get("mask", NONE)
        other = a.get("other", NONE)
        if p.scalar:
            if isinstance(mask, Py) and mask.kind == "none":
                return self.prog_scalar(f"tl.load1 {par(p.e)}", d)
            m = self.to_mask(mask, None)
            args = [f"(Tensor.scalar {par(p.e)})", f"(some (Tensor.scalar {par(m)}))"]
            if not (isinstance(other, Py) and other.kind == "none"):
                o = other if isinstance(other, RT) else self.py_to_rt(other)
                o = self.other_conv(o, d)
                args.append(f"(some {par(self.as_tensor_e(o))})")
            return self.prog_tensor("tl.load " + " ".join(args), d, None)
        shape = p.shape
        args = [par(p.e)]
        if not (isinstance(mask, Py) and mask.kind == "none"):
            m = self.to_mask(mask, shape)
            args.append(f"(some {par(m)})")
        if not (isinstance(other, Py) and other.kind == "none"):
            if len(args) == 1:
                args.append("none")
            o = self.other_value(other, d, shape)
            args.append(f"(some {par(o)})")
        return self.prog_tensor("tl.load " + " ".join(args), d, shape)

    def to_mask(self, m, shape):
        if isinstance(m, Py):
            m = self.py_to_rt(m)
        if m.dt != "i1":
            m = self.convert(m, "i1")
        return self.bcast(m, shape)

    def other_value(self, o, d, shape):
        """`other=`: a Python number first becomes a tensor of its own dtype; broadcast to the pointer's shape;
        then converted to the pointer's dtype (`_load_legacy`)."""
        if isinstance(o, Py) and self.style["other_conv"] == "fold" and self.fold_exact(o, d):
            # the constant built directly in the pointer's dtype (the conversion folded)
            return self.bcast(RT(f"{self.const_lean(o, d)}", d), shape)
        if isinstance(o, Py):
            o = self.py_to_rt(o)
        if o.dt == d:
            return self.bcast(o, shape)
        if o.scalar:
            full = RT(f"tl.full {shape_lean(shape)} {par(o.e)}", o.dt, shape)
        else:
            full = RT(self.bcast(o, shape), o.dt, shape)
        return self.other_conv(full, d).e

    def other_conv(self, o, d):
        """`other` converted to the pointer's element dtype. Triton loads `int1` through an `int8` pointer: `other`
        is cast to `int8` (a truncation), and the loaded `int8` back to `int1` (`!= 0`), which for `other` is the
        same as `(other as int8) != 0` per lane (`_load_legacy`)."""
        if o.dt == d:
            return o
        if d == "i1":
            o = self.convert(o, "i8", how="other") if o.dt != "i8" else o
        return self.convert(o, d, how="other")

    @staticmethod
    def fold_exact(o, d):
        """Whether `other=o` built directly in `d` is the same value as Triton's `o` as a tensor of its own dtype
        converted to `d`: a float exactly representable in float32 (its own dtype), so that the one rounding to `d`
        is the same; an integer (exact in its own dtype, then one conversion either way)."""
        import math
        import struct
        if not o.known or o.kind not in ("int", "float"):
            return False
        if d not in tuple(D.LIT) + ("i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"):
            return False
        if o.kind == "float":
            if d not in D.LIT or math.isnan(o.v):
                return False
            return math.isinf(o.v) or struct.unpack("<f", struct.pack("<f", o.v))[0] == o.v
        return True

    def tl_store(self, n, env, first):
        a = self.args(n, env, ["pointer", "value", "mask", "boundary_check", "cache_modifier", "eviction_policy"],
                      first)
        p = a["pointer"]
        if not isinstance(p, RT) or not p.is_ptr:
            raise TranslateError("tl.store to a block pointer or descriptor")
        d = p.elem
        v = a["value"]
        mask = a.get("mask", NONE)
        if p.scalar:
            if not (isinstance(mask, Py) and mask.kind == "none"):
                raise TranslateError("a masked scalar store")
            v = self.to_dtype(v, d) if isinstance(v, RT) else self.convert(self.py_to_rt(v), d)
            self.act(f"tl.store1 {par(p.e)} {par(v.e)}")
            return NONE
        shape = p.shape
        if isinstance(v, Py):
            v = self.py_to_rt(v)
        v = RT(self.bcast(v, shape), v.dt, shape, v.prod) if v.shape != shape else v
        v = self.convert(v, d)
        args = [par(p.e), par(v.e)]
        if not (isinstance(mask, Py) and mask.kind == "none"):
            args.append(f"(some {par(self.to_mask(mask, shape))})")
        self.act("tl.store " + " ".join(args))
        return NONE

    def tl_cast(self, obj, n, env, skip_first=True):
        if isinstance(obj, dict) or obj is None or not isinstance(obj, RT):
            # tl.cast(x, dtype, ...): the handler form (n, env, first)
            n, env = obj if isinstance(obj, ast.Call) else n, env
        return self.cast_call(obj, n, env, skip_first)

    def std_method(self, std, first, n, env):
        """A method of Triton's own (`x.sum()`): keywords evaluated first, then the positional arguments."""
        kws = {k.arg: self.eval(k.value, env) for k in n.keywords}
        return self.call_jit_vals(std, [first] + [self.eval(a, env) for a in n.args[1:]], kws)

    def cast_call(self, obj, n, env, skip_first):
        args = n.args[1:] if skip_first else n.args
        kw = {k.arg: self.eval(k.value, env) for k in n.keywords}
        d = self.eval(args[0], env) if args else kw.get("dtype")
        if isinstance(d, Py) and d.kind == "ptrtype":
            if not isinstance(obj, RT) or not D.is_int(obj.dt) or not obj.scalar:
                raise TranslateError("a cast to a pointer type of a non-integer scalar")
            return RT(f"tl.intToPtr {D.ctor(d.v)} {par(obj.e)}", ("ptr", d.v))
        if kw.get("bitcast") and kw["bitcast"].v:
            raise TranslateError("bitcast")
        if "fp_downcast_rounding" in kw and kw["fp_downcast_rounding"].kind != "none":
            raise TranslateError("fp_downcast_rounding")
        return self.convert(obj, d.v, how="explicit")

    def tl_cast_fn(self, n, env, first):
        x = first if first is not None else self.eval(n.args[0], env)
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        return self.cast_call(x, n, env, skip_first=first is None)

    def tl_pointer_type(self, n, env, first):
        d = self.eval(n.args[0], env)
        return Py("ptrtype", d.v)

    def tl_where(self, n, env, first):
        a = self.args(n, env, ["condition", "x", "y"])
        c, x, y = a["condition"], a["x"], a["y"]
        t = D.where_typing(self.operand(x), self.operand(y))
        if t is None:
            raise TranslateError("Triton rejects tl.where")
        d = t[0]
        if isinstance(c, Py):
            c = self.py_to_rt(c)
        if c.dt != "i1":
            c = self.convert(c, "i1")
        x2, y2 = self.to_dtype(x, d), self.to_dtype(y, d)
        shape = self.bshape(self.bshape(c.shape, x2.shape), y2.shape)
        if shape is None:
            return RT(f"if {c.e} then {par(x2.e)} else {par(y2.e)}", d)
        return RT(f"tl.where {par(self.bcast(c, shape))} {par(self.bcast(x2, shape))} {par(self.bcast(y2, shape))}",
                  d, shape)

    def unary_math(self, fn, n, env, first):
        a = self.args(n, env, ["x"], first)
        x = a["x"]
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        return self.prog_tensor(f"tl.{fn} {par(self.as_tensor_e(x))}", x.dt, x.shape)

    def tl_exp(self, n, env, first):
        return self.unary_math("exp", n, env, first)

    def tl_log(self, n, env, first):
        return self.unary_math("log", n, env, first)

    def tl_exp2(self, n, env, first):
        return self.unary_math("exp2", n, env, first)

    def tl_log2(self, n, env, first):
        return self.unary_math("log2", n, env, first)

    def tl_sqrt(self, n, env, first):
        return self.unary_math("sqrt", n, env, first)

    def tl_rsqrt(self, n, env, first):
        return self.unary_math("rsqrt", n, env, first)

    def tl_sin(self, n, env, first):
        return self.unary_math("sin", n, env, first)

    def tl_cos(self, n, env, first):
        return self.unary_math("cos", n, env, first)

    def tl_erf(self, n, env, first):
        return self.unary_math("erf", n, env, first)

    def tl_abs(self, n, env, first):
        a = self.args(n, env, ["x"], first)
        x = a["x"]
        if D.is_float(x.dt):
            return self.prog_tensor(f"tl.abs {par(self.as_tensor_e(x))}", x.dt, x.shape)
        raise TranslateError("integer abs")

    tl_math_exp = tl_exp
    tl_math_log = tl_log
    tl_math_exp2 = tl_exp2
    tl_math_log2 = tl_log2
    tl_math_sqrt = tl_sqrt
    tl_math_rsqrt = tl_rsqrt
    tl_math_abs = tl_abs

    def tl_sigmoid(self, n, env, first):
        a = self.args(n, env, ["x"], first)
        x = a["x"]
        return self.prog_tensor(f"tl.sigmoid {par(self.as_tensor_e(x))}", x.dt, x.shape, prod=(x.dt == "f32"))

    def tl_maximum(self, n, env, first):
        a = self.args(n, env, ["x", "y"], first)
        return self.minmax("maximum", a["x"], a["y"])

    def tl_minimum(self, n, env, first):
        a = self.args(n, env, ["x", "y"], first)
        return self.minmax("minimum", a["x"], a["y"])

    def tl_fma(self, n, env, first):
        a = self.args(n, env, ["x", "y", "z"], first)
        x, y, z = a["x"], a["y"], a["z"]
        d = x.dt
        shape = self.bshape(self.bshape(x.shape, y.shape), z.shape)
        return self.prog_tensor(f"tl.fma {par(self.bcast(x, shape))} {par(self.bcast(y, shape))} "
                                f"{par(self.bcast(z, shape))}", d, shape)

    def tl_cdiv(self, n, env, first):
        a = self.args(n, env, ["x", "div"], first)
        x, dv = a["x"], a["div"]
        if isinstance(x, Py) and isinstance(dv, Py):
            if x.known and dv.known:
                return py_int(-(-x.v // dv.v))
        # Triton's body (`standard.py`): (x + (div - 1)) // div, Python arithmetic when both are compile-time
        return self.binop("floordiv", self.binop("add", x, self.binop("sub", dv, py_int(1))), dv)

    def reduce_axis(self, a, rank=None):
        ax = a.get("axis", NONE)
        if ax.kind == "none":
            return None
        v = ax.v
        if v < 0 and rank is not None:
            v += rank
        return v

    def widen_int(self, x, for_sum):
        """Triton widens integers narrower than 32 bits before a reduction: `tl.sum` to int32 (uint32 when
        unsigned, int1 included), `tl.max`/`tl.min` to int32."""
        if D.int_width(x.dt) >= 32:
            return x
        if for_sum and not D.is_signed(x.dt):
            return self.convert(x, "u32", how="convert")
        return self.convert(x, "i32", how="convert")

    def int_fold(self, x, ax, op, init):
        if len(x.shape) == 1 and ax in (None, 0):
            return RT(f"Tensor.foldAll {op} {init} {par(x.e)}", x.dt)
        if len(x.shape) == 2 and ax is None:
            return RT(f"Tensor.foldAll {op} {init} {par(x.e)}", x.dt)
        if len(x.shape) == 2 and ax == 1:
            return RT(f"Tensor.foldRows {op} {init} {par(x.e)}", x.dt, [x.shape[0]])
        if len(x.shape) == 2 and ax == 0:
            return RT(f"Tensor.foldCols {op} {init} {par(x.e)}", x.dt, [x.shape[1]])
        raise TranslateError(f"integer reduction of rank {len(x.shape)} axis {ax}")

    def tl_sum(self, n, env, first):
        a = self.args(n, env, ["input", "axis", "keep_dims", "dtype"], first)
        x = a["input"]
        ax = self.reduce_axis(a, len(x.shape))
        if a.get("keep_dims", py_bool(False)).v:
            raise TranslateError("keep_dims")
        if a.get("dtype", NONE).kind != "none":
            raise TranslateError("tl.sum dtype=")
        if D.is_int(x.dt):
            x = self.widen_int(x, True)
            return self.int_fold(x, ax, "(· + ·)", f"(0 : {D.val(x.dt)})")
        if D.is_float(x.dt):
            c = "c" if x.prod is True else ""
            if x.prod not in (True, False):
                raise TranslateError("a conditionally fused sum")
            # a sum of products over an axis that may have length 1 is that product: an addition it feeds
            # may contract with it (the fusable form is the sound one)
            def keeps(dim):
                return x.prod is True and not (str(dim).isdigit() and int(dim) > 1)
            if len(x.shape) == 1 and ax in (None, 0):
                r = self.prog_scalar(f"tl.sum{c} {par(x.e)}", x.dt)
                r.prod = keeps(x.shape[0])
                return r
            if len(x.shape) == 2 and ax == 1:
                return self.prog_tensor(f"tl.sum1{c} {par(x.e)}", x.dt, [x.shape[0]], prod=keeps(x.shape[1]))
            if len(x.shape) == 2 and ax == 0:
                return self.prog_tensor(f"tl.sum0{c} {par(x.e)}", x.dt, [x.shape[1]], prod=keeps(x.shape[0]))
        raise TranslateError(f"tl.sum of {x.dt} rank {len(x.shape)} axis {ax}")

    def tl_max(self, n, env, first, is_max=True):
        a = self.args(n, env, ["input", "axis", "return_indices", "return_indices_tie_break_left", "keep_dims"],
                      first)
        x = a["input"]
        ax = self.reduce_axis(a, len(x.shape))
        if a.get("return_indices", py_bool(False)).v or a.get("keep_dims", py_bool(False)).v:
            raise TranslateError("tl.max return_indices/keep_dims")
        flag = "true" if is_max else "false"
        if D.is_int(x.dt):
            x = self.widen_int(x, False)
            lim = D.int_min(x.dt) if is_max else D.int_max(x.dt)
            init = f"(IntV.ofInt ({lim}) : {D.val(x.dt)})"
            return self.int_fold(x, ax, "IntV.max" if is_max else "IntV.min", init)
        if D.is_float(x.dt):
            if x.dt in ("f16", "bf16"):
                x = self.convert(x, "f32")
            if len(x.shape) == 1 and ax in (None, 0):
                return self.prog_scalar(f"tl.maxAll {flag} {par(x.e)}", x.dt)
            if len(x.shape) == 2 and ax == 1:
                return self.prog_tensor(f"tl.max1 {flag} {par(x.e)}", x.dt, [x.shape[0]])
            if len(x.shape) == 2 and ax == 0:
                return self.prog_tensor(f"tl.max0 {flag} {par(x.e)}", x.dt, [x.shape[1]])
        raise TranslateError(f"tl.max of {x.dt} rank {len(x.shape)}")

    def tl_min(self, n, env, first):
        return self.tl_max(n, env, first, is_max=False)

    def tl_cumsum(self, n, env, first):
        a = self.args(n, env, ["input", "axis", "reverse", "dtype"], first, {"axis": py_int(0),
                                                                         "reverse": py_bool(False)})
        x = a["input"]
        if a.get("dtype", NONE).kind != "none":
            raise TranslateError("tl.cumsum dtype=")
        if not D.is_float(x.dt):
            raise TranslateError("integer cumsum")
        if x.dt == "bf16":
            x = self.convert(x, "f32")
        ax = a["axis"].v % len(x.shape)
        c = "c" if x.prod is True else ""
        # the first prefix sum is the element itself: a cumsum of products is a product
        return self.prog_tensor(f"tl.cumsum{c} {par(x.e)} {ax} {bool_lean(a['reverse'])}", x.dt, x.shape,
                                prod=x.prod is True)

    def tl_rand(self, n, env, first):
        a = self.args(n, env, ["seed", "offset", "n_rounds"])
        seed, off = a["seed"], a["offset"]
        if isinstance(seed, Py):
            seed = self.py_to_rt(seed)
        if "n_rounds" in a:
            raise TranslateError("tl.rand n_rounds")
        return self.prog_tensor(f"tl.rand {par(seed.e)} {par(off.e)}", "f32", off.shape, prod=True)

    def tl_randint(self, n, env, first):
        a = self.args(n, env, ["seed", "offset", "n_rounds"])
        seed, off = a["seed"], a["offset"]
        if isinstance(seed, Py):
            seed = self.py_to_rt(seed)
        return RT(f"tl.randint {par(seed.e)} {par(off.e)}", "u32", off.shape)

    # ---- atomics
    def atomic(self, op, n, env, first):
        unused = self.stmt_call
        names = ["pointer", "cmp", "val", "sem", "scope"] if op == "cas" else ["pointer", "val", "mask", "sem", "scope"]
        a = self.args(n, env, names, first)
        p = a["pointer"]
        d = p.elem
        shape = p.shape
        sem = a.get("sem", NONE)
        scope = a.get("scope", NONE)
        args = [par(p.e)]

        def operand(v):
            if isinstance(v, Py):
                v = self.py_to_rt(v)
            if shape is not None and v.shape != shape:
                v = RT(self.bcast(v, shape), v.dt, shape, v.prod)
            return self.convert(v, d)
        if op == "cas":
            args += [par(operand(a["cmp"]).e), par(operand(a["val"]).e)]
        else:
            args.append(par(operand(a["val"]).e))
            mask = a.get("mask", NONE)
            if not (isinstance(mask, Py) and mask.kind == "none"):
                args.append(f"(some {par(self.to_mask(mask, shape))})")
            elif sem.kind != "none" or scope.kind != "none":
                args.append("none")
        if sem.kind != "none":
            args.append({"relaxed": ".relaxed", "acquire": ".acquire", "release": ".release",
                         "acq_rel": ".acqRel"}[sem.v])
        if scope.kind != "none":
            if sem.kind == "none":
                args.append(".acqRel")
            args.append({"gpu": ".gpu", "cta": ".cta", "sys": ".sys"}[scope.v])
        if shape is None:
            raise TranslateError("scalar atomic")
        f = f"tl.atomic_{op}{'_unused' if unused else ''}"
        if unused:
            self.act(f"{f} " + " ".join(args))
            return NONE
        return self.prog_tensor(f"{f} " + " ".join(args), d, shape)

    def tl_atomic_add(self, n, env, first):
        return self.atomic("add", n, env, first)

    def tl_atomic_max(self, n, env, first):
        return self.atomic("max", n, env, first)

    def tl_atomic_min(self, n, env, first):
        return self.atomic("min", n, env, first)

    def tl_atomic_xchg(self, n, env, first):
        return self.atomic("xchg", n, env, first)

    def tl_atomic_cas(self, n, env, first):
        return self.atomic("cas", n, env, first)

    # ---- compiler hints
    def hint_target(self, x):
        """A hint marks the operation that defined its argument; on a parameter or an induction variable it marks
        nothing and is dropped (SEMANTICS.md, compiler hints)."""
        return isinstance(x, RT) and x.e not in self.unmarkable

    def tl_multiple_of(self, n, env, first):
        a = self.args(n, env, ["input", "values"], first)
        return self.hint(a["input"], mult=a["values"])

    def tl_max_contiguous(self, n, env, first):
        a = self.args(n, env, ["input", "values"], first)
        inner = n.args[0] if first is None and n.args else None
        if isinstance(inner, ast.Call) and ast.unparse(inner.func) in ("tl.multiple_of",) and self.last_hint:
            x, v, line = self.last_hint
            if self.out.lines and self.out.lines[-1] == line:
                self.out.lines.pop()
                return self.hint(x, mult=v, contig=a["values"])
        return self.hint(a["input"], contig=a["values"])

    def tl_max_constancy(self, n, env, first):
        a = self.args(n, env, ["input", "values"], first)
        return self.hint(a["input"], const=a["values"])

    def hint(self, x, mult=None, contig=None, const=None):
        self.last_hint = None
        if not self.hint_target(x):
            return x
        vals = lambda p: [int_lean(v, "Nat") for v in (p.v if p.kind == "tuple" else (p,))]
        if x.scalar:
            if mult is None or contig is not None or const is not None:
                raise TranslateError("a contiguity hint on a scalar")
            r = self.prog_scalar(f"tl.multiple_of1 {par(x.e)} {par(vals(mult)[0])}", x.dt)
        else:
            rank1 = len(x.shape) == 1
            one = lambda p: par(vals(p)[0]) if rank1 else "[" + ", ".join(vals(p)) + "]"
            sfx = "" if rank1 else "N"
            if const is not None:
                e = f"tl.max_constancy{sfx} {par(x.e)} {one(const)}"
            elif mult is not None and contig is not None:
                e = f"tl.max_contiguous_multiple_of{sfx} {par(x.e)} {one(contig)} {one(mult)}"
            elif contig is not None:
                e = f"tl.max_contiguous{sfx} {par(x.e)} {one(contig)}"
            else:
                e = f"tl.multiple_of{sfx} {par(x.e)} {one(mult)}"
            r = self.prog_tensor(e, x.dt, x.shape, x.prod)
        if mult is not None and contig is None:
            self.last_hint = (x, mult, self.out.lines[-1])
        return r

    # ---- shapes
    def broadcast_to(self, x, shape):
        if x.shape == shape:
            return x
        t = shape_lean(shape)
        return self.prog_tensor(f"if h : Shape.bcastOk {shape_lean(x.shape)} {t} = true then pure "
                                f"(Tensor.broadcastTo {par(x.e)} {t} h) else .ub", x.dt, shape, x.prod)

    def tl_broadcast_to(self, n, env, first):
        a = [self.eval(v, env) for v in (n.args[1:] if first is not None else n.args)]
        x = first if first is not None else a.pop(0)
        shp = a[0] if len(a) == 1 and a[0].kind == "tuple" else Py("tuple", tuple(a))
        return self.broadcast_to(x, self.shape_of(shp))

    def reshape(self, x, shape):
        if x.shape == shape:
            return x
        self.reshapes += 1
        target = " ".join(shape_lean(shape).split())
        h = next((ln for ln, prop in self.proof_params if " ".join(prop.split(".prod")[0].split()) == target), None)
        if h is None:
            h = "(by simp only [List.prod_cons, List.prod_nil]; ring)"
            if "Tensor.permute" in x.e:
                # the size of a permuted tensor is `(List.map (Shape.dim s) perm).prod`: a literal shape needs `simp [Shape.dim]`
                # (only the proof term differs; Lean checks the size equality either way)
                h = "(by first | (simp only [List.prod_cons, List.prod_nil]; ring1) | (simp [Shape.dim]; done) | decide)"
        return RT(f"Tensor.reshape {par(x.e)} {shape_lean(shape)} {h}", x.dt, shape, x.prod)

    def tl_permute(self, n, env, first):
        a = [self.eval(v, env) for v in (n.args[1:] if first is not None else n.args)]
        x = first if first is not None else a.pop(0)
        dims = a[0].v if len(a) == 1 and a[0].kind == "tuple" else tuple(a)
        ds = [d.v for d in dims]
        shape = [x.shape[d] for d in ds]
        if ds == [1, 0]:
            return self.trans(x)
        return RT(f"Tensor.permute {par(x.e)} [{', '.join(map(str, ds))}]", x.dt, shape, x.prod)

    def tl_split(self, n, env, first):
        x = first if first is not None else self.eval(n.args[0], env)
        if x.shape[-1] != "2":
            raise TranslateError("tl.split of a last dimension that is not 2")
        s = x.shape[:-1]
        t = self.let(f"Tensor.split (s := {shape_lean(s)}) {par(x.e)}")
        return Py("tuple", (RT(f"{t}.1", x.dt, s, x.prod), RT(f"{t}.2", x.dt, s, x.prod)))

    def tl_join(self, n, env, first):
        a = [self.eval(v, env) for v in (n.args[1:] if first is not None else n.args)]
        x = first if first is not None else a.pop(0)
        y = a[0]
        return RT(f"tl.join {par(x.e)} {par(y.e)}", x.dt, x.shape + ["2"], prod_or(x.prod, y.prod))

    def tl_reshape(self, n, env, first):
        kw = {k.arg: self.eval(k.value, env) for k in n.keywords}
        a = [self.eval(v, env) for v in n.args]
        x = first if first is not None else a.pop(0)
        shp = (a[0] if len(a) == 1 and a[0].kind == "tuple" else Py("tuple", tuple(a))) if a else kw["shape"]
        return self.reshape(x, self.shape_of(shp))

    def trans(self, x):
        if len(x.shape) != 2:
            raise TranslateError("trans of rank != 2")
        return RT(f"Tensor.trans {par(x.e)}", x.dt, [x.shape[1], x.shape[0]], x.prod)

    def tl_trans(self, n, env, first):
        if len(n.args) > 1:
            return self.tl_permute(n, env, first)
        a = self.args(n, env, ["input"], first)
        return self.trans(a["input"])

    # ---- dot
    def dot_operands(self, n, env):
        a = self.args(n, env, ["input", "other", "acc", "input_precision", "allow_tf32", "max_num_imprecise_acc",
                               "out_dtype"])
        x, y = a["input"], a["other"]
        prec = a.get("input_precision", NONE)
        allow = a.get("allow_tf32", NONE)
        out = a.get("out_dtype", Py("dtype", "f32"))
        if D.is_int(x.dt):
            out = Py("dtype", "i32")
        p = ".tf32"
        if prec.kind == "str":
            p = "." + prec.v
        elif allow.kind == "bool" and allow.v is False:
            p = ".ieee"
        mia = a.get("max_num_imprecise_acc", NONE)
        if mia.kind == "none":
            m = 2 ** 30 if D.is_fp8(x.dt) and D.is_fp8(y.dt) else 0
        else:
            m = mia.v
        cfg = (f"{{ a := {D.ctor(x.dt)}, b := {D.ctor(y.dt)}, acc := {D.ctor(out.v)}, precision := {p}, "
               f"maxImpreciseAcc := {m} }}")
        return x, y, (cfg, out.v, a.get("acc", NONE))

    def tl_dot(self, n, env, first):
        x, y, (cfg, od, acc) = self.dot_operands(n, env)
        M, N = x.shape[0], y.shape[1]
        zero = acc.kind == "none" if isinstance(acc, Py) else getattr(acc, "zero", False)
        if acc.kind == "none" if isinstance(acc, Py) else False:
            acc_e = f"tl.zeros [{M}, {N}] {D.ctor(od)}"
        else:
            acc_e = acc.e
        r = self.prog_tensor(f"tl.dot {cfg} {par(x.e)} {par(y.e)} {par(acc_e)}", od, [M, N], prod=True)
        if zero and "maxImpreciseAcc := 0 }" in cfg:
            # Triton's CombineDotAdd{F,I}Pattern: `add(d, dot(a, b, 0))` -> `dot(a, b, d)` when the dot's result has
            # one use and maxNumImpreciseAcc is 0: marked here, decided on the finished text (`combine_dots`)
            k = len(self.dot_cands)
            self.dot_cands.append((cfg, par(x.e), par(y.e)))
            self.out.lines[-1] += f" --@dotc{k}"
        return r

    def dot_add(self, cfg, x, y, c):
        cfg_e, od, _ = cfg
        M, N = x.shape[0], y.shape[1]
        c2 = self.to_dtype(c, od)
        return self.prog_tensor(f"tl.dot_add {cfg_e} {par(x.e)} {par(y.e)} {par(self.bcast(c2, [M, N]))}", od,
                                [M, N], prod=True)

    def desc_offsets(self, offs):
        vals = offs.v if isinstance(offs, Py) and offs.kind == "tuple" else (offs,)
        out = []
        for v in vals:
            out.append(f"({self.const_lean(v, 'i32')} : I32)" if isinstance(v, Py) else self.convert(v, "i32").e)
        return "[" + ", ".join(out) + "]"

    def desc_method(self, dsc, name, n, env):
        kw = {k.arg: self.eval(k.value, env) for k in n.keywords}
        a = [self.eval(x, env) for x in n.args]
        offs = a[0] if a else kw["offsets"]
        if name == "load":
            o = self.desc_offsets(offs)
            return self.prog_tensor(f"tl.desc_load (bs := {shape_lean(dsc.block)}) {dsc.e} {o}", dsc.elem,
                                    list(dsc.block))
        if name in ("store", "atomic_add", "atomic_min", "atomic_max", "atomic_and", "atomic_or", "atomic_xor"):
            v = a[1] if len(a) > 1 else kw["value"]
            o = self.desc_offsets(offs)
            v = self.to_dtype(v, dsc.elem)
            if v.shape != dsc.block:
                v = RT(self.bcast(v, dsc.block), v.dt, dsc.block, v.prod)
            if name == "store":
                self.act(f"tl.desc_store {dsc.e} {o} {par(v.e)}")
            else:
                op = {"atomic_add": ".add", "atomic_min": ".min", "atomic_max": ".max", "atomic_and": ".and",
                      "atomic_or": ".or", "atomic_xor": ".xor"}[name]
                self.act(f"tl.desc_atomic {op} {dsc.e} {o} {par(v.e)}")
            return NONE
        raise TranslateError(f"descriptor method {name}")

    def tl_histogram(self, n, env, first):
        a = self.args(n, env, ["input", "num_bins", "mask"], first)
        x = a["input"]
        bins = int_lean(a["num_bins"], "Nat")
        m = a.get("mask", NONE)
        extra = "" if isinstance(m, Py) and m.kind == "none" else f" (some {par(self.to_mask(m, x.shape))})"
        if a["num_bins"].kind == "int" and not a["num_bins"].known:
            self.note_dim(a["num_bins"].lean)
        return self.prog_tensor(f"tl.histogram {par(x.e)} {par(bins)}{extra}", "i32", [bins])

    def tl_argmax(self, n, env, first, is_max=True):
        a = self.args(n, env, ["input", "axis", "tie_break_left", "keep_dims"], first,
                      {"tie_break_left": py_bool(True), "keep_dims": py_bool(False)})
        x = a["input"]
        if a["keep_dims"].v:
            raise TranslateError("argmax keep_dims")
        if x.dt == "bf16":
            x = self.convert(x, "f32")
        ax = self.reduce_axis(a, len(x.shape))
        flags = f"{'true' if is_max else 'false'} {bool_lean(a['tie_break_left'])}"
        if len(x.shape) == 1 and ax in (None, 0):
            t = self.prog_pair(f"tl.argmaxAll {flags} {par(x.e)}", f"{val_type(x.dt)} × I32")
            return RT(f"{t}.2", "i32")
        if len(x.shape) == 2 and ax in (0, 1):
            t = self.prog_pair(f"tl.argmax{ax} {flags} {par(x.e)}",
                               f"Tensor [{x.shape[1 - ax]}] {par(val_type(x.dt))} × Tensor [{x.shape[1 - ax]}] I32")
            return RT(f"{t}.2", "i32", [x.shape[1 - ax]])
        raise TranslateError(f"argmax of rank {len(x.shape)}")

    def tl_argmin(self, n, env, first):
        return self.tl_argmax(n, env, first, is_max=False)

    def prog_pair(self, prog, typ):
        return self.bind(prog, typ)

    def tl_dot_scaled(self, n, env, first):
        a = self.args(n, env, ["lhs", "lhs_scale", "lhs_format", "rhs", "rhs_scale", "rhs_format", "acc",
                               "fast_math", "lhs_k_pack", "rhs_k_pack", "out_dtype"], first,
                      {"acc": NONE, "fast_math": py_bool(False), "lhs_k_pack": py_bool(True),
                       "rhs_k_pack": py_bool(True), "out_dtype": Py("dtype", "f32")})
        x, y, sx, sy = a["lhs"], a["rhs"], a["lhs_scale"], a["rhs_scale"]
        lf, rf = a["lhs_format"].v, a["rhs_format"].v
        M, N = x.shape[0], y.shape[1]
        K = x.shape[1] if not (lf == "e2m1" and a["lhs_k_pack"].v) else f"{par(x.shape[1])} * 2"
        scale = sx if isinstance(sx, RT) else sy
        group = f"{par(K)} / {par(scale.shape[-1])}"
        sfmt = lambda v: ".e8m0" if isinstance(v, Py) or D.is_int(v.dt) else "." + v.dt
        cfg = (f"{{ lhs := .{lf}, rhs := .{rf}, lhsScale := {sfmt(sx)}, rhsScale := {sfmt(sy)}, group := {group}, "
               f"lhsKPack := {bool_lean(a['lhs_k_pack'])}, rhsKPack := {bool_lean(a['rhs_k_pack'])}, "
               f"fastMath := {bool_lean(a['fast_math'])} }}")
        opt = lambda v: "none" if isinstance(v, Py) else f"(some {par(v.e)})"
        acc = a["acc"]
        if isinstance(acc, Py):
            acc_e = f"tl.zeros [{M}, {N}] .f32"
        else:
            acc_e = acc.e
        dts = (f"(dl := {D.ctor(x.dt)}) (dr := {D.ctor(y.dt)})"
               + (f" (dsl := {D.ctor(sx.dt)})" if isinstance(sx, RT) else "")
               + (f" (dsr := {D.ctor(sy.dt)})" if isinstance(sy, RT) else ""))
        return self.prog_tensor(f"tl.dot_scaled {cfg} {par(M)} {par(N)} {par(K)} {dts} {par(x.e)} {opt(sx)} {par(y.e)} "
                                f"{opt(sy)} {par(acc_e)}", "f32", [M, N], prod=True)

    def tl_static_assert(self, n, env, first):
        a = self.args(n, env, ["cond", "msg"])
        c = a["cond"]
        if isinstance(c, Py):
            t = self.truth(c)
            if t.known:
                if not t.v:
                    self.act("tl.static_assert false")
                return NONE
            self.act(f"tl.static_assert {par(bool_lean(t))}")
            return NONE
        raise TranslateError("static_assert of a tensor")

    def tl_device_assert(self, n, env, first):
        for x in n.args:
            self.eval(x, env)
        return NONE

    tl_static_print = tl_device_assert
    tl_device_print = tl_device_assert

    def tl_debug_barrier(self, n, env, first):
        return NONE

    def tl_constexpr(self, n, env, first):
        return self.eval(n.args[0], env)

    def tl_assume(self, n, env, first):
        a = self.args(n, env, ["cond"])
        c = a["cond"]
        if isinstance(c, Py):
            raise TranslateError("tl.assume of a Python value")
        self.act(f"tl.assume {par(c.e)}")
        return NONE


TL_MODULES = ("tl", "triton.language", "tl.math", "triton.language.math", "tl.extra.cuda.libdevice")
BUILTINS = {"min", "max", "len", "int", "float", "bool", "isinstance", "range", "print", "getattr", "hasattr"}
TENSOR_METHODS_EXTRA = None
TENSOR_METHODS = {"sum": "sum", "max": "max", "min": "min", "exp": "exp", "log": "log", "sqrt": "sqrt",
                  "abs": "abs", "sigmoid": "sigmoid", "trans": "trans", "cumsum": "cumsum", "exp2": "exp2",
                  "log2": "log2", "permute": "permute", "split": "split"}
# standard.py functions the library models as one operation (not inlined)
NOT_INLINED = {"sigmoid", "cdiv", "zeros", "sum", "max", "min", "argmax", "argmin", "cumsum", "cumprod",
               "maximum", "minimum", "softmax", "xor_sum", "reduce_or", "sort", "flip"}


# ------------------------------------------------------------------------------------------------ dot-add combine
def _indent(l):
    return len(l) - len(l.lstrip())


def _code(l):
    i = l.find(" --")
    return l if i < 0 else l[:i]


def _uses(name, text):
    return len(re.findall(r"(?<![\w.'])" + re.escape(name) + r"(?![\w'])", text))


def _top_args(t):
    """`a (b c) d` -> ['a', '(b c)', 'd']."""
    out, depth, cur = [], 0, ""
    for ch in t:
        if ch == " " and depth == 0:
            if cur:
                out.append(cur)
            cur = ""
            continue
        depth += ch in "([{"
        depth -= ch in ")]}"
        cur += ch
    if cur:
        out.append(cur)
    return out


def _bound(l):
    m = re.match(r"\s*let (\S+?)(?: : [^←]*?)? (?:←|:=) ", _code(l))
    return m.group(1) if m else None


def combine_dots(lines, cands):
    """Triton's combine pass on the translation: a dot marked as a candidate (zero accumulator, maxImpreciseAcc 0)
    whose result has exactly one use, that use an addition (`tl.add`/`tl.addc`, or an integer `+`), becomes
    `tl.dot_add cfg a b other` at the addition. Uses are counted in the binding's scope (until the block ends or the
    name is bound again). A case this cannot decide (a pure integer `+`, a dead extra use the canonicaliser would
    drop, a shadowing binding) stops the translation instead of guessing."""
    lines = list(lines)
    for k, (cfg, xa, xb) in enumerate(cands):
        tag = f" --@dotc{k}"
        idx = next((i for i, l in enumerate(lines) if l.endswith(tag) or tag + " " in l), None)
        if idx is None:
            continue
        lines[idx] = lines[idx].replace(tag, "")
        name = _bound(lines[idx])
        if name is None:
            raise TranslateError("dot-add combine: unbound dot")
        uses = _scope_uses(lines, idx, name)
        if len(uses) != 1:
            for j in set(uses):
                b = _bound(lines[j])
                if b and _uses(b, "\n".join(_code(x) for x in lines[j + 1:])) == 0 and \
                        not re.search(r"tl\.(load|store|atomic|desc_)", lines[j]):
                    raise TranslateError(f"dot-add combine: `{name}` has a dead use the canonicaliser would drop")
            continue
        j = uses[0]
        m = re.match(r"(\s*let \S+(?: : [^←]*?)? ← )tl\.addc? (.*?)((?: --.*)?)$", lines[j])
        if m:
            args = _top_args(m.group(2))
            if len(args) == 2 and name in (args[0].strip("()"), args[1].strip("()")):
                other = args[1] if args[0].strip("()") == name else args[0]
                lines[j] = f"{m.group(1)}tl.dot_add {cfg} {xa} {xb} {other}{m.group(3)}"
                del lines[idx]
                continue
        if re.search(r"(?<![\w.'])" + re.escape(name) + r"(?![\w'])\s*\+|\+\s*\(?" + re.escape(name) + r"(?![\w'])",
                     _code(lines[j])):
            raise TranslateError(f"dot-add combine: `{name}` feeds an addition the translator does not bind")
    return lines


def _idents(e):
    return set(re.findall(r"(?<![\w.'])([A-Za-z_][\w']*)", e)) - {"bc", "Tensor", "F32", "F16", "BF16", "fun"}


def fuse_muls(lines, alts):
    """At each addition marked by `add_sub`: `tl.mul_add p q c` for the product `let m ← tl.mul p q` (each such
    addition fused or not, independently: LLVM's contraction), when every use of `m` in its scope is such an
    addition (e.g. one per arm of a symbolic constexpr `if`) and `p`, `q` mean the same there; the `tl.mul` line
    goes. Otherwise every marked addition of `m` is `tl.addc m c` as before."""
    lines = list(lines)
    sites = {}
    for i, l in enumerate(lines):
        for m in re.finditer(r" --@mula(\d+):(\d+)", l):
            sites.setdefault(int(m.group(1)), []).append((i, int(m.group(2)), m.group(0)))
    drop = set()
    for k, adds in sites.items():
        j = next((t for t, l in enumerate(lines) if re.search(rf" --@mulc{k}(?!\d)", l)), None)
        idxs = sorted(i for i, _, _ in adds)
        ok = j is not None and all(j < i for i in idxs)
        if ok:
            name = _bound(lines[j])
            mm = re.search(r"← tl\.mul (.*)$", _code(lines[j]))
            frees = _idents(mm.group(1)) if mm else set()
            ok = name is not None and mm is not None and sorted(set(_scope_uses(lines, j, name))) == idxs and \
                len(_scope_uses(lines, j, name)) == len(idxs)
            for i in idxs if ok else []:
                for t in range(j + 1, i):
                    c = _code(lines[t])
                    if (_bound(lines[t]) in frees and _cont_end(lines, t) < i) or any(re.search(r"fun [^=]*(?<![\w.'])" + re.escape(f) +
                                                                  r"(?![\w'])[^=]*=>", c) for f in frees):
                        ok = False
        for i, a, tag in adds:
            lines[i] = lines[i].replace(tag, "")
            if not ok:
                hm = re.match(r"(.*?)tl\.mul_add ", lines[i])
                if not hm:
                    raise TranslateError("mul fusion: unexpected addition line: " + lines[i].strip()[:200])
                tail = re.search(r"( --.*)?$", lines[i]).group(0)
                lines[i] = hm.group(1) + alts[a] + tail
        if ok:
            drop.add(j)
    lines = [l for t, l in enumerate(lines) if t not in drop]
    return [re.sub(r" --@mulc\d+", "", l) for l in lines]

def _cont_end(lines, t):
    """The last line of line `t`'s statement: `t` and the following lines indented deeper than it."""
    u = t
    for v in range(t + 1, len(lines)):
        if lines[v].strip() and _indent(lines[v]) <= _indent(lines[t]):
            break
        u = v
    return u


def _scope_uses(lines, idx, name):
    """The lines using the name bound on line `idx`, in its scope: until the block ends or the name is bound again
    (a rebinding takes effect after its whole statement, whose right-hand side may span deeper lines; a nested
    rebinding hides it only inside that nested block). One entry per occurrence."""
    ind = _indent(lines[idx])
    uses = []
    pat = r"(?<![\w.'])" + re.escape(name) + r"(?![\w'])"
    skip_from = None  # lines deeper than this indent are out of scope (a nested rebinding)
    pending = None  # (indent, line end) of a rebinding statement still being read
    for j in range(idx + 1, len(lines)):
        l = lines[j]
        if not l.strip():
            continue
        m_ind = _indent(l)
        if m_ind < ind:
            break
        if pending is not None and j > pending[1]:
            if pending[0] == ind:
                break
            skip_from = (pending[0], True)
            pending = None
        if skip_from is not None:
            if m_ind > skip_from[0] or (m_ind == skip_from[0] and skip_from[1]):
                continue
            skip_from = None
        c = _code(l)
        binder = re.search(r"fun [^=]*" + pat + r"[^=]*=>", c)
        if binder:  # `fun … name … =>`: the following deeper lines see the binder
            uses += [j] * _uses(name, c[:binder.start()] + c[binder.end():])
            skip_from = (m_ind, False)
            continue
        if _bound(l) == name and pending is None:
            rhs = re.split(r" (?:←|:=) ", c, maxsplit=1)[1]
            uses += [j] * _uses(name, rhs)
            pending = (m_ind, _cont_end(lines, j))
            continue
        uses += [j] * _uses(name, c)
    return uses
