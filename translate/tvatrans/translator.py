"""The translator: an abstract interpreter of a `@triton.jit` kernel's Python source that does what Triton 3.8.0's
front end does (`code_generator.py`, `semantic.py`), but emits TVA's model of each operation (docs/SEMANTICS.md)
instead of MLIR. Compile-time values are evaluated (or kept symbolic, as Lean expressions of the `tl.constexpr`
parameters); every runtime operation becomes one Lean statement of the model's `do` block, in the order Python
evaluates it."""
import ast
import collections
import os
import re
import sys

# a compile-time `if` runs its branch and the rest of the block as one block (a split inside it sees the rest), so
# an unrolled `tl.static_range` nests one level per `if`: pure-Python frames, heap-allocated in Python 3.11+
sys.setrecursionlimit(max(sys.getrecursionlimit(), 100000))

from .pieces import lift_kernel
from .term import App, Lit, Paren, head
from .stmt import Line
from . import dsl

DSL_NAME = re.compile(r"(?<![\w.'])((?:tl|Tensor|IntV|FloatV|Shape|Operand|DType|Ptr|Idx|TensorDesc|Format)"
                      r"\.[A-Za-z_][\w']*(?:\.[A-Za-z_][\w']*)*)")
from . import dtypes as D
from .values import (Py, RT, BP, Func, Desc, TranslateError, NONE, par, py_int, py_bool, sym_int, sym_bool, int_lean,
                     bool_prop, bool_lean, val_type, shape_lean, lean_type, prod_or)

TRITON_STD = None  # the jit functions of triton/language/standard.py, parsed once

PLAIN = "__plain_globals__"  # a namespace's module-level values that are not `tl.constexpr` objects
LEAN_KEYWORDS = {"fun", "end", "at", "by", "have", "show", "from", "let", "then", "else", "match", "with", "do",
                 "where", "instance", "structure", "class", "theorem", "example", "open", "namespace", "section",
                 "variable", "universe", "mut", "return", "for", "unless", "try", "catch", "finally", "break",
                 "continue", "macro", "syntax", "local", "private", "protected", "partial", "nomatch", "if", "in",
                 "def", "abbrev", "Type", "Prop", "Sort", "deriving", "calc", "suffices", "obtain", "λ", "Π", "Σ",
                 "matches", "extends", "mutual", "inductive", "axiom", "import", "noncomputable", "unsafe",
                 "notation", "infix", "infixl", "infixr", "prefix", "postfix", "macro_rules", "elab", "attribute",
                 "set_option", "termination_by", "decreasing_by", "nofun", "fun_prop", "omit", "include", "export",
                 "forall", "exists", "this"}
# names the translation uses unqualified (helpers, the monad's context, types, the `tl` namespace): a source name equal
# to one would capture or shadow it, and «bc» is still `bc`, so these get a prime (no Python name has one)
DSL_RESERVED = {"bc", "tl", "ctx", "Tensor", "IntV", "FloatV", "Ptr", "Prog", "TVA", "Gen", "some", "none",
                "true", "false", "pure", "Nat", "Int", "Bool", "Fin", "List", "Option", "Unit", "I8", "I16", "I32",
                "I64", "U8", "U16", "U32", "U64", "F16", "BF16", "F32", "F64", "F8E4", "F8E5"}


def balanced_inner(p):
    d = 0
    for ch in p[1:-1]:
        d += ch == "("
        d -= ch == ")"
        if d < 0:
            return False
    return d == 0


def lean_name(n):
    if n in DSL_RESERVED:
        return n + "'"
    return f"«{n}»" if n in LEAN_KEYWORDS else n


class RangeSplit(Exception):
    """A `range_split` constexpr's dtype depends on a bound (`prop`) this path does not settle."""

    def __init__(self, prop):
        super().__init__(prop)
        self.prop = prop


class BindConst(ast.stmt):
    """A static_range iteration's binding: `visit_For` sets `lscope[target] = constexpr(i)` directly, not through
    `visit_Assign` (which would make the int a tensor)."""
    _fields = ("name", "value")


def stmt_src(s):
    """A statement's source for messages (a synthetic `BindConst` has none)."""
    if isinstance(s, BindConst):
        return f"{s.name} = {s.value}  # static_range"
    return ast.unparse(s)


class Return(Exception):
    def __init__(self, value):
        self.value = value


class Out:
    """The Lean `do` block being written: lines with their indentation."""

    def __init__(self):
        self.lines = []
        self.ind = 2

    @staticmethod
    def check_dsl(s):
        # the closed DSL (dsl.py): a construct the registry does not have cannot reach a model, whatever built the text
        for m in DSL_NAME.finditer(s.split(" --", 1)[0]):
            if m.group(1) not in dsl.NAMES:
                raise TranslateError(f"internal: `{m.group(1)}` is not a construct of the DSL (tvatrans/dsl.py)")

    def stmt(self, kind, extra=0, **fields):
        """A statement of this block (stmt.py), `extra` spaces deeper than the block (an `else` of a parenthesised
        `if`, a `while`'s inner lines)."""
        line = Line(2 * self.ind + extra, kind, **fields)
        self.check_dsl(line)
        self.lines.append(line)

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
        # standard.py's own namespace: `from . import core` (core's functions are `tl.*`), `from . import math`
        ns = dict(TRITON_STD, core=Py("module", "triton.language"), math=Py("module", "triton.language.math"))
        for f in TRITON_STD.values():
            f.globals = ns
    return TRITON_STD


def _is_jit(d):
    s = ast.unparse(d)
    return s in ("jit", "triton.jit", "core.jit") or s.startswith(("triton.jit(", "jit(", "core.jit("))


class Translator:
    def __init__(self, source, extra_sources=(), resolve=None, aliases=None):
        """`source` (and `extra_sources`, sharing its namespace): the kernel's files. `resolve(module, level, path)`:
        the file a `from module import ...` in `path` names, or None (an import of another source file then gives
        that file's own namespace, as Python does); `aliases`: {imported name: the triton module it is} for a
        package that re-exports triton (e.g. vLLM's `vllm.triton_utils.tl`)."""
        self.path = source
        self.globals = {}
        self.funcs = {}
        self.resolve = resolve
        self.aliases = dict(aliases or {})
        self.mods = {}     # resolved file -> its namespace
        self.gstack = []   # the namespace of the jit function being translated
        self.in_default = 0  # evaluating a parameter's default value (Triton allows any global there)
        for p in list(extra_sources) + [source]:
            self._load_module(p, self.globals, main=True)

    # ---------------------------------------------------------------- module
    def _module_ns(self, path):
        """The namespace of another source file (loaded once)."""
        if path not in self.mods:
            self.mods[path] = {}
            self._load_module(path, self.mods[path])
        return self.mods[path]

    def _bind_import(self, g, n, a, path):
        full = (n.module + "." if isinstance(n, ast.ImportFrom) and n.module else "") + a.name
        if full in self.aliases:
            g[a.asname or a.name.split(".")[0]] = Py("module", self.aliases[full])
            return
        if isinstance(n, ast.ImportFrom) and self.resolve is not None:
            sub = self.resolve((n.module + "." if n.module else "") + a.name, n.level, path)
            if sub is not None:
                g[a.asname or a.name] = Py("srcmodule", sub)
                return
            src = self.resolve(n.module or "", n.level, path)
            if src is not None:
                ns = self._module_ns(src)
                if a.name in ns:
                    g[a.asname or a.name] = ns[a.name]
                    if a.name in ns.get(PLAIN, ()):
                        g.setdefault(PLAIN, set()).add(a.asname or a.name)
                return
        g[a.asname or a.name.split(".")[0]] = Py("module", full if a.asname or isinstance(n, ast.ImportFrom)
                                                 else a.name.split(".")[0])

    def _load_module(self, path, g, main=False):
        mod = ast.parse(open(path).read())
        for n in mod.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                for a in n.names:
                    if a.name != "*":
                        self._bind_import(g, n, a, path)
            elif isinstance(n, ast.FunctionDef):
                if any(_is_jit(d) for d in n.decorator_list):
                    f = Func(n, path)
                    f.globals = g
                    if main:
                        self.funcs[n.name] = f
                    g[n.name] = f
            elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                tgt = n.targets[0] if isinstance(n, ast.Assign) else n.target
                if isinstance(tgt, ast.Name) and n.value is not None:
                    try:
                        self.gstack.append(g)
                        v = self._const_eval(n.value)
                        g[tgt.id] = v
                        # Triton reads only `tl.constexpr(..)` globals (and dtypes) in a kernel
                        # (code_generator.global_lookup): a plain `X = 2` is kept for parameter defaults only
                        if self._constexpr_global(n.value) or (isinstance(v, Py) and v.kind == "dtype"):
                            g.get(PLAIN, set()).discard(tgt.id)
                        else:
                            g.setdefault(PLAIN, set()).add(tgt.id)
                    except Exception:
                        g.pop(tgt.id, None)  # a later non-constant binding hides an earlier constant
                    finally:
                        self.gstack.pop()

    @staticmethod
    def _constexpr_global(node):
        """Whether a module-level value is a `tl.constexpr` object: `tl.constexpr(..)`, or arithmetic with one
        (constexpr's operators return constexpr)."""
        if isinstance(node, ast.Call):
            return ast.unparse(node.func) in ("tl.constexpr", "triton.language.constexpr", "constexpr")
        if isinstance(node, ast.UnaryOp):
            return Translator._constexpr_global(node.operand)
        if isinstance(node, ast.BinOp):
            return Translator._constexpr_global(node.left) or Translator._constexpr_global(node.right)
        return False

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
        self.conv_src, self.conv_bit, self.red, self.atom_tag = None, False, None, None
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
            return first
        pieces, main, self.kept_inline = lift_kernel(*self.kernel_parts)
        return (pieces + "\n" if pieces else "") + main

    def _kernel(self, pyname, params, defname, facts, binders):
        f = self.funcs.get(pyname)
        if f is None:
            raise TranslateError(f"no @triton.jit function {pyname} in {self.path}")
        self.facts = dict(facts)
        self.path = []
        self.sym_cond = False
        self.renamed = {}
        self.unmarkable = set()
        # the symbolic `tl.static_range` bodies being translated (static_fold): their depth, and the Lean names of the
        # runtime values defined outside each
        self.fold_depth = 0
        self.fold_outer = []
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
        # binder hygiene (`bname`): the call frames (0 the kernel), and which frame made each Lean binder
        self.frames, self.next_frame, self.owner, self.fmap = [0], 1, {}, {}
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
                    env[n] = self.default_value(defaults[n])
                    continue
                raise TranslateError(f"no signature for parameter {n}")
        for pyn, ln, spec in params:
            ln = lean_name(ln)  # a parameter named as a Lean keyword (`do`, a common gradient name) is `«do»`
            self.owner[ln] = 0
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
        self.out.lines = self.unrename(self.out.lines)
        bnd = binders if binders is not None else " ".join(lean_binders)
        header = f"def {defname} {bnd} : Kernel where"
        self.kernel_parts = (defname, header, self.out.lines)
        return f"{header}\n  body ctx := do\n" + self.out.text() + "\n"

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
        # consumed whether or not tracing (a flag left set would mark a later operation of another translation)
        src, self.conv_src = getattr(self, "conv_src", None), None
        bit, self.conv_bit = getattr(self, "conv_bit", False), False
        red, self.red = getattr(self, "red", None), None
        at, self.atom_tag = getattr(self, "atom_tag", None), None
        op, self.ev_op = getattr(self, "ev_op", None), None
        if not getattr(self, "tracing", False):
            return ""
        return (f" --@ev{' src=' + D.ctor(src) if src else ''}{' bitcast' if bit else ''}{' red=' + red if red else ''}"
                f"{' atom=' + at if at else ''}{' @op=' + op if op else ''}")

    def red_tag(self, ax, shape):
        """In tracing mode, the axis and input shape of the reduction or scan about to be bound, as the kernel states
        them (a rank-3 reduction's own axis and shape, not those of its rank-2 rewrite): compared with `tt.reduce`."""
        over = getattr(self, "red_override", None)
        self.red = over if over else f"{ax}:{'x'.join(str(d) for d in shape)}"

    def mark_end(self, lines):
        """In tracing mode, mark the last line of a loop body as the loop's end."""
        if self.tracing and lines:
            lines[-1] = lines[-1].with_(ends=lines[-1].ends + 1)

    @staticmethod
    def append_tail(lines, s):
        """Append `s` to the last line, before its trace comment."""
        lines[-1] = lines[-1].with_(suffix=lines[-1].suffix + s)

    def bind(self, prog, typ=None, name=None):
        """`let name : typ ← prog`; returns the name."""
        name = name or self.fresh()
        self.out.stmt("bind", name=name, typ=typ, rhs=prog, ev=self.ev())
        return name

    def let(self, expr, typ=None, name=None, ev=False):
        name = name or self.fresh()
        self.out.stmt("let", name=name, typ=typ, rhs=expr, ev=self.ev() if ev else "")
        return name

    def act(self, prog):
        self.out.stmt("act", rhs=prog, ev=self.ev())

    @staticmethod
    def finish(lines, value, ind):
        """End a block with `value`: when its last statement binds exactly `value` (`let v ← p`), the block ends with
        `p` itself (`p >>= pure` is `p` only up to the monad law, not by definition); otherwise `pure value`."""
        idx = [i for i, l in enumerate(lines) if l.ind == 2 * ind]
        if idx:
            last = lines[idx[-1]]
            if last.kind in ("bind", "if", "for", "while") and last.name == value and not last.tail:
                lines[idx[-1]] = last.with_(tail=True)  # the same program, its value the block's
                return
        lines.append(Line(2 * ind, "pure", rhs=par(value)))

    @staticmethod
    def close_unit(lines, ind):
        """End a `Prog Unit` block: nothing when its last statement is an action (a `do` block ends with it),
        `pure ()` when it is empty or ends with a binding."""
        idx = [i for i, l in enumerate(lines) if l.ind == 2 * ind]
        if not idx or lines[idx[-1]].binds != []:
            lines.append(Line(2 * ind, "pure", rhs="()"))

    def note_dim(self, d):
        """A block dimension: a symbolic constexpr used as one is at least 1 (Triton rejects the kernel
        otherwise), which lets `B - 1` be written in `Nat`. Only on a path no branch on a symbolic constexpr guards:
        Triton compiles a statically pruned branch only when taken, so `tl.arange(0, B)` under `if B > 0:` says
        nothing about `B` (B = 0 compiles the other branch)."""
        if not self.path and not getattr(self, "fold_depth", 0):
            # (a symbolic tl.static_range body is compiled only when the range is not empty)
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
        self.cur_lineno = getattr(s, "lineno", 0)  # the source line (a block pointer's materialization reuses it)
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
                e.args = (f"{e.args[0]} [line {s.lineno}: {stmt_src(s).splitlines()[0][:90]}]",)
                e.located = True
            raise
        except (AttributeError, KeyError, TypeError, IndexError) as e:
            raise TranslateError(f"internal {type(e).__name__}: {e} [line {s.lineno}: "
                                 f"{stmt_src(s).splitlines()[0][:90]}]") from e

    def _exec_stmt(self, s, env, rest):
        if isinstance(s, ast.Expr):
            if isinstance(s.value, ast.Constant) and isinstance(s.value.value, str):
                return  # a docstring
            self.eval(s.value, env, stmt=True)
        elif isinstance(s, BindConst):
            env[s.name] = py_int(s.value)  # a compile-time int (constexpr), as Triton binds a static_range variable
        elif isinstance(s, ast.Assign):
            v = self.eval(s.value, env)
            for t in s.targets:
                self.assign(t, v, env)
        elif isinstance(s, ast.AnnAssign):
            # code_generator.visit_AnnAssign: the value is visited, then (unless the annotation is `constexpr`)
            # `visit_Assign` visits it again: the right-hand side runs twice and the second result is bound (an
            # atomic in it is performed twice)
            is_cx = ast.unparse(s.annotation) in ("tl.constexpr", "constexpr", "triton.language.constexpr",
                                                   "core.constexpr", "language.constexpr")
            if s.value is None:
                if is_cx:
                    raise TranslateError("a bare constexpr annotation is not modelled")
                return  # a pending annotation of a non-constexpr type: no effect
            v = self.eval(s.value, env)
            if is_cx:
                if not isinstance(s.target, ast.Name):
                    raise TranslateError("a constexpr annotation on a non-name target")
                if s.target.id in env:
                    raise TranslateError(f"Triton rejects reassigning the constexpr `{s.target.id}` (constexpr cannot "
                                         f"be reassigned)")
                env[s.target.id] = v
            else:
                v = self.eval(s.value, env)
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
            raise TranslateError(f"statement {type(s).__name__}: {stmt_src(s)[:80]}")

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
            # Python evaluates every value before binding any target (`a, b = b, a`): a value that reads the binder of
            # an earlier target is bound to a temporary first
            vals = list(vals)
            seen = set()
            for i, (te, ve) in enumerate(zip(t.elts, vals)):
                if isinstance(ve, RT) and seen and _idents(ve.e) & seen:
                    r = RT(self.let(ve.e, lean_type(ve)), ve.dt, ve.shape, ve.prod)
                    r.zero = getattr(ve, "zero", False)
                    vals[i] = r
                if isinstance(te, ast.Name):
                    seen.add(self.bname(te.id))
                else:
                    seen |= {self.bname(x.id) for x in ast.walk(te) if isinstance(x, ast.Name)}
            for te, ve in zip(t.elts, vals):
                self.assign(te, ve, env)
        else:
            raise TranslateError(f"assignment to {ast.unparse(t)}")

    def unrename(self, lines):
        """Give a fresh helper binder (`a_1`, `bname`) its source name back where that captures nothing: no line in its
        scope (the rest of its block) mentions the source name, and the line that binds it binds no such name. What
        stays renamed is where a capture would happen."""
        ident = lambda x: re.compile(r"(?<![\w.'])" + re.escape(x) + r"(?![\w'])(?!\s*:=)")  # not a field `acc :=`
        code = lambda l: str(l).split("--@ev")[0]
        renames = [(ln, lean_name(n)) for (f, n), ln in self.fmap.items() if ln != lean_name(n)]
        lines = list(lines)
        for new, base in renames:
            pn, pb = ident(new), ident(base)
            if not any(pn.search(code(l)) for l in lines):
                continue
            ok = True
            for i, l in enumerate(lines):
                if not isinstance(l, Line) or not pn.search(l.binder_text()):
                    continue
                if pb.search(l.binder_text()):
                    ok = False
                    break
                rest = lines[i + 1:]
                for j, m in enumerate(rest):
                    if isinstance(m, Line) and m.ind < l.ind:
                        break
                    if isinstance(m, Line) and m.ind == l.ind and m.kind in ("let", "bind") and \
                            pb.search(m.binder_text()):
                        # the base name rebound in the same block (`let pid_m := pid_m_1`): its right-hand side may
                        # read the fresh name, not the outer base; after it the fresh name must not be read
                        if pb.search(str(m.rhs)):
                            ok = False
                        else:
                            for m2 in rest[j + 1:]:
                                if isinstance(m2, Line) and m2.ind < l.ind:
                                    break
                                if pn.search(code(m2)):
                                    ok = False
                                    break
                        break
                    if pb.search(code(m)):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                lines = [l.renamed(new, base) if isinstance(l, Line) and pn.search(str(l)) else l for l in lines]
        return lines

    def bname(self, n):
        """The Lean binder for the source name `n` in the current call frame. A helper's body is inlined into the
        caller's `do` block, so a helper's local must not reuse a binder another frame made (the kernel's, an enclosing
        helper's, or an earlier call's, whose value may still be pending in an expression: `h(v) - h(v + 1)`): it gets
        a fresh name (`a_1`). The kernel's own names are kept."""
        f = self.frames[-1]
        key = (f, n)
        if key in self.fmap:
            return self.fmap[key]
        ln = lean_name(n)
        if f != 0:
            k = 0
            while self.owner.get(ln, f) != f:
                k += 1
                ln = lean_name(f"{n}_{k}")
        self.owner.setdefault(ln, f)
        self.fmap[key] = ln
        return ln

    def name_value(self, name, v):
        """What a name holds after `name = v`: a Python number becomes a scalar tensor of its own dtype (`.tensor
        (ownType? c) false`, Promote.lean); a runtime value is bound with `let` under the name."""
        if isinstance(v, Py) and v.kind in ("int", "float", "bool"):
            v = self.py_to_rt(v)
        if isinstance(v, RT):
            ln = self.bname(name)
            last = self.out.lines[-1] if self.out.lines else ""
            head = f"let {v.e} "
            if v.e in self.renamed:
                self.let(self.renamed[v.e], lean_type(v), ln)
            elif v.e.startswith("_t") and isinstance(last, Line) and last.kind in ("let", "bind") and \
                    last.name == v.e:
                self.out.lines[-1] = last.with_(name=ln)  # the statement just made binds the source's name
                self.renamed[v.e] = ln
            else:
                self.let(v.e, lean_type(v), ln)
            r = RT(ln, v.dt, v.shape, v.prod)
            r.zero = getattr(v, "zero", False)
            if getattr(v, "mulsrc", None) is not None:
                r.mulsrc = v.mulsrc
            return r
        if isinstance(v, Py) and v.kind == "tuple":
            # `visit_Assign`'s `_sanitize_value` applies to each element: a Python number becomes a tensor (so
            # `shp = (B,)` holds a tensor, which `tl.zeros(shp)` then rejects), a dtype or None stays
            def elem(i, x):
                if isinstance(x, RT) or (isinstance(x, Py) and x.kind in ("int", "float", "bool", "tuple")):
                    return self.name_value(f"{name}_{i}", x)
                if isinstance(x, Py) and x.kind == "str":
                    raise TranslateError("Triton rejects assigning a string (to_tensor of a str)")
                return x
            return Py("tuple", tuple(elem(i, x) for i, x in enumerate(v.v)))
        if isinstance(v, Py) and v.kind == "str":
            raise TranslateError("Triton rejects assigning a string (to_tensor of a str)")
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
            self.check_if_cond(c)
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

    @staticmethod
    def check_if_cond(c):
        """`visit_If`/`visit_IfExp` on a compile-time condition: Triton accepts exactly `bool`, `int` or `None`
        (`_condition_types`, no subclasses): a dtype, string, float, tuple or function is a compile error."""
        if isinstance(c, Func) or (isinstance(c, Py) and c.kind not in ("bool", "int", "none")):
            kind = "function" if isinstance(c, Func) else c.kind
            raise TranslateError(f"Triton rejects an `if` on a {kind} (only bool, int, None)")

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
        if not orelse and new_only and all(l.kind == "let" for l in ob.lines):
            # only new names bound to pure values: defining them when the condition fails changes nothing
            self.out.lines.extend(l.with_(ind=l.ind - 4) for l in ob.lines)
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
        self.emit_if(prop, ob, oe, rt, env, cond_prop=prop)
        for n, (a, b) in joined:
            if not isinstance(a, RT):
                env[n] = a
        return None

    def emit_if(self, cond, ob, oe, rt, env, cond_prop=None):
        """Write `let (names) ← if c then do … pure (names) else do … pure (names)`."""
        names = [self.bname(n) for n, _, _ in rt]
        tup = self.tuple_e([a.e for _, a, _ in rt])
        tupe = self.tuple_e([b.e for _, _, b in rt])
        typ = self.tuple_t([lean_type(a) for _, a, _ in rt])
        pat = self.tuple_e(names)
        # a parenthesised term, so that `do` binds its result (`ite c A B >>= rest`) rather than moving the rest
        # of the block into both branches as a join point
        lp, rp = ("(", ")") if not rt or self.style["if_value"] == "term" else ("", "")
        cev = self.cif_ev() if cond_prop is not None else ""
        if rt:
            self.out.stmt("if", name=pat, typ=typ, cond=cond, paren=bool(lp), ev=cev,
                          vars=[(self.bname(n), lean_type(a)) for n, a, _ in rt])
        else:
            self.out.stmt("if", cond=cond, paren=True, ev=cev)
        self.finish(ob.lines, tup, ob.ind) if rt else self.close_unit(ob.lines, ob.ind)
        self.finish(oe.lines, tupe, oe.ind) if rt else self.close_unit(oe.lines, oe.ind)
        self.append_tail(oe.lines, rp)
        self.out.lines.extend(ob.lines)
        self.out.stmt("else", extra=2)
        self.out.lines.extend(oe.lines)
        for n, a, b in rt:
            prod = a.prod if a.prod == b.prod else (("if", cond_prop, a.prod, b.prod) if cond_prop else
                                                     prod_or(a.prod, b.prod))
            env[n] = RT(self.bname(n), a.dt, a.shape, prod)

    def cif_ev(self):
        """In tracing mode, the mark of a Lean `if` on a compile-time condition (ttir_check.py takes the branch the
        instance's values choose)."""
        return " --@ev @cif" if self.tracing else ""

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
            self.out.stmt("if", cond=prop, ev=self.cif_ev())
            self.out.lines.extend(arms[0].lines)
            self.out.stmt("else")
            self.out.lines.extend(arms[1].lines)
            top["done"] = True
            return "consumed"
        ob, eb, rb = self.branch(body, env, rest, assume=(prop, True))
        oe, ee, re_ = self.branch(orelse, env, rest, assume=(prop, False))
        if isinstance(top, dict) and "arm_envs" in top:
            top["arm_envs"] += [eb, ee]  # a symbolic tl.static_range body: the names each arm leaves (static_fold)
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
            self.out.stmt("if", name=n, typ=lean_type(va), cond=prop, paren=bool(lp), vars=[(n, lean_type(va))],
                          ev=self.cif_ev())
            self.out.lines.extend(ob.lines)
            self.out.stmt("else", extra=2)
            self.out.lines.extend(oe.lines)
            raise Return(RT(n, va.dt, va.shape, va.prod if va.prod == vb.prod else ("if", prop, va.prod, vb.prod)))
        for o in (ob, oe):
            self.close_unit(o.lines, o.ind)
        self.out.stmt("if", cond=prop, ev=self.cif_ev())
        self.out.lines.extend(ob.lines)
        self.out.stmt("else")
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
            self.out.stmt("if", cond=cond)
            self.out.lines.extend(ob.lines)
            self.out.stmt("else")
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
                    raise TranslateError(f"runtime if: {n} has two types ({a.dt} {a.shape or 'scalar'} / "
                                         f"{b.dt} {b.shape or 'scalar'})")
                rt.append((n, a, b))
            elif not self.same_type(a, b):
                raise TranslateError(f"runtime if: {n} is two Python values")
        self.emit_if(cond, ob, oe, rt, env)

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
        if isinstance(v, Py) and v.kind == "undef":
            raise TranslateError(v.v)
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
        self.unmarkable.add(self.bname(s.target.id))
        head = lambda carried_pat, init: App("tl.forRange", lo_e, hi_e, st_e, Lit(init))
        trips = None

        def const_int(x):
            """A bound Triton's IR has as a constant: a compile-time int, or a name bound to one (`n = 1` makes an
            `arith.constant` tensor, which the canonicaliser sees as a constant too)."""
            if isinstance(x, Py) and x.kind == "int" and x.known:
                return x.v
            if isinstance(x, RT) and x.scalar and not x.is_ptr:
                m = re.fullmatch(r"\(IntV\.ofInt \(?(-?\d+)\)? : [IU]\d+\)", x.e.strip())
                if m:
                    return int(m.group(1))
                src = next((l for l in reversed(self.out.lines) if isinstance(l, Line) and l.kind == "let"
                            and l.name == x.e), None)
                if src is not None:
                    m = re.fullmatch(r"\(IntV\.ofInt \(?(-?\d+)\)? : [IU]\d+\)", str(src.rhs).strip())
                    if m:
                        return int(m.group(1))
            return None
        cs = [const_int(x) for x in (lo, hi, st)]
        if all(c is not None for c in cs) and cs[2] != 0:
            trips = len(range(*cs))
            lo = py_int(cs[0])
        if trips is not None and trips <= 1:
            return self.trivial_loop(s, env, head, RT(self.bname(s.target.id), iv), s.target.id, trips, lo, iv)
        self.loop(s, env, head, RT(self.bname(s.target.id), iv), s.target.id)

    def trivial_loop(self, s, env, head, ivar, ivname, trips, lo, iv):
        """A `for` whose constant bounds give it 0 or 1 iteration. make_ttir's canonicaliser (scf.for's
        SimplifyTrivialLoops) removes such a loop before the combine pass: the body is inlined once with the induction
        variable the lower bound, or dropped. The difference shows when a dot-add fold becomes possible across the
        former loop (`acc = zeros; for ..: acc = dot(a, b, acc)` then `acc + c`), which changes the rounding. The loop
        is first translated as usual into a discarded buffer (every check Triton's `visit_For` makes still applies),
        then the body runs inline, or not at all."""
        saved, n_cands, n_alts, n_dots = self.out, len(self.mul_cands), len(self.mul_alts), len(self.dot_cands)
        scratch = Out()
        scratch.ind = saved.ind
        self.out = scratch
        try:
            self.loop(s, dict(env), head, ivar, ivname)
        finally:
            self.out = saved
            del self.mul_cands[n_cands:]
            del self.mul_alts[n_alts:]
            del self.dot_cands[n_dots:]
        if trips == 1:
            e = dict(env)
            e[ivname] = RT(f"({self.const_lean(lo, iv)} : {D.val(iv)})", iv)
            ent = {"carried": [], "done": False, "envs": []}
            self.blocks.append(ent)
            try:
                self.exec_block(s.body, e)
            except Return:
                raise TranslateError("return in a loop")
            finally:
                self.blocks.pop()
            if ent["done"]:
                raise TranslateError("a one-iteration loop whose body a compile-time if splits is not modelled")
            # Triton's scoping: only the names defined before the loop (its carried values) survive it
            assigned = set(self.assigned_names(s.body))
            for n in list(env):
                if n in assigned and n != ivname and isinstance(env[n], (RT, BP)):
                    env[n] = self.to_rt(e[n]) if isinstance(env[n], RT) else e[n]
        env[ivname] = Py("poison", (ivname, iv))

    def as_scalar_in(self, x, d):
        """A loop bound as a scalar of dtype `d` (a Python number built in `d`; a runtime scalar converted)."""
        if isinstance(x, Py):
            return f"({self.const_lean(x, d)} : {D.val(d)})"
        if not x.scalar:
            raise TranslateError("loop bound is a block")
        return self.convert(x, d).e

    def loop(self, s, env, head, ivar, ivname):
        body = s.body
        assigned = list(self.assigned_names(body))
        # a block pointer the body reassigns: Triton's front end flattens the aggregate into the loop's state; here its
        # runtime fields are carried under hidden names and the block pointer is rebuilt from them
        bps = [n for n in env if n in assigned and n != ivname and isinstance(env[n], BP)]
        bpn = {n: len(env[n].fields()) for n in bps}
        for n in bps:
            for k, f in enumerate(env[n].fields()):
                env[f"{n}__bp{k}"] = f
            assigned += [f"{n}__bp{k}" for k in range(bpn[n])]

        def bp_in(e):
            for n in bps:
                e[n] = env[n].with_fields([e[f"{n}__bp{k}"] for k in range(bpn[n])])

        def bp_out(e):
            for n in bps:
                v = e.get(n)
                if not isinstance(v, BP) or v.static_key() != env[n].static_key():
                    raise TranslateError(f"loop-carried block pointer {n} changes type")
                for k, f in enumerate(v.fields()):
                    e[f"{n}__bp{k}"] = f
        carried = [n for n in env if n in assigned and n != ivname and isinstance(env[n], RT)]
        if self.style["loop_order"] == "assign":
            # Triton's own order: the order in which the body assigns the names
            carried = [n for n in assigned if n in carried]
        # types and product flags of the carried names: run the body until they are stable
        state = {n: env[n] for n in carried}
        for _ in range(4):
            e = dict(env)
            for n in carried:
                e[n] = RT(self.bname(n), state[n].dt, state[n].shape, state[n].prod)
            bp_in(e)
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
            if bps and ent["done"]:
                raise TranslateError("a block pointer in a loop whose body a compile-time if splits")
            if bps:
                bp_out(e)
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
        names = [self.bname(n) for n in carried]
        init = par(self.tuple_e([env[n].e for n in carried]))
        pat = self.tuple_e(names)
        typ = self.tuple_t([lean_type(state[n]) for n in carried])
        lam_pat = pat if carried else "_"
        h = head(pat, init)
        mark = " --@ev @loop" if self.tracing else ""
        # the induction variable typed and the source line kept: what `pieces.lift_kernel` reads to lift the body
        self.out.stmt("for", name=pat if carried else None, typ=typ if carried else None, rhs=h, iv=ivar.e,
                      ivt=D.val(ivar.dt), pat=lam_pat, src=s.lineno, ev=mark,
                      vars=[(self.bname(n), lean_type(state[n])) for n in carried])
        e = dict(env)
        for n in carried:
            e[n] = RT(self.bname(n), state[n].dt, state[n].shape, state[n].prod)
        bp_in(e)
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
            if bps:
                raise TranslateError("a block pointer in a loop whose body a compile-time if splits")
            pass  # a compile-time `if` took the rest of the body: each arm ends with its carried tuple
        elif carried:
            if bps:
                bp_out(e)
            vals = [self.to_rt(e[n]).e for n in carried]
            self.finish(o.lines, self.tuple_e(vals), o.ind)
        else:
            self.close_unit(o.lines, o.ind)
        self.mark_end(o.lines)
        self.out = saved
        self.out.lines.extend(o.lines)
        for n in carried:
            env[n] = RT(self.bname(n), state[n].dt, state[n].shape, state[n].prod)
        for n in bps:
            env[n] = env[n].with_fields([env[f"{n}__bp{k}"] for k in range(bpn[n])])
        # after an `scf.for`, Triton's induction variable is `ub.poison` of the induction variable's type (a branch
        # that redefines the name with another type is then rejected, as Triton's `visit_If` does)
        env[ivname] = Py("poison", (ivname, ivar.dt))

    def static_range(self, s, env, it, rest=()):
        """`for i in tl.static_range(...)` (code_generator.visit_For, core.static_range): the iterator's positional
        arguments, then its keywords, are visited; each must be a compile-time value (`static_range.__init__` asserts
        `constexpr`), and the front end runs `for i in range(start, end, step)` in Python, binding `i` to
        `constexpr(i)` and visiting the body once per value. Known bounds: the copies, then the rest of the block, as
        one block. A bound the claim leaves symbolic: `tl.staticRange` (`static_fold`)."""
        if s.orelse:
            # visit_For runs `ast.NodeVisitor.generic_visit` on each `else` statement once per copy: not modelled
            raise TranslateError("for … else over tl.static_range is not modelled")
        if any(k.arg is None for k in it.keywords):
            raise TranslateError("tl.static_range(**kwargs) is not modelled")
        a = [self.eval(x, env) for x in it.args]
        kw = {k.arg: self.eval(k.value, env) for k in it.keywords}
        names = ["arg1", "arg2", "step"]
        if len(a) > 3 or any(k not in names for k in kw) or any(names[i] in kw for i in range(len(a))) or \
                not (a or "arg1" in kw):
            raise TranslateError("Triton rejects the arguments of tl.static_range (arg1, arg2=None, step=None)")
        b = dict(zip(names, a), **kw)
        for v in b.values():
            if not isinstance(v, Py):
                raise TranslateError("Triton rejects a tl.static_range bound that is not a compile-time value "
                                     "(static_range asserts constexpr)")
            if v.kind not in ("int", "bool") or (v.kind == "bool" and not v.known):
                raise TranslateError(f"tl.static_range bound of a {v.kind} (Python's range takes integers)")
        lo, hi = (py_int(0), b["arg1"]) if "arg2" not in b else (b["arg1"], b["arg2"])
        st = b.get("step", py_int(1))
        if not isinstance(s.target, ast.Name):
            raise TranslateError("tl.static_range with a target that is not a name")
        if all(x.known for x in (lo, hi, st)):
            vals = [int(x.v) for x in (lo, hi, st)]
            if vals[2] == 0:
                raise TranslateError("Triton rejects tl.static_range with step 0 (range() arg 3 must not be zero)")
            stmts = []
            for i in range(*vals):  # the iterations, then the rest of the block, as one block
                a = BindConst(name=s.target.id, value=i)
                ast.copy_location(a, s)
                stmts += [a] + list(s.body)
            self.exec_block(stmts + list(rest), env)
            return "consumed"
        return self.static_fold(s, env, lo, hi, st)

    def static_fold(self, s, env, lo, hi, st):
        """A `tl.static_range` whose bounds are symbolic: `tl.staticRange lo hi step init fun (i : Int) state => body`,
        the body run once per value of Python's `range(lo, hi, step)` in order (Loop.lean: by definition the copies in
        sequence), `i` a symbolic Python int (`Int`). The body is translated once, for every copy: this is exact only
        when every copy's translation is that one text with `i` its value, which is checked or else the loop is
        rejected:

        * the state is the names defined before the loop that the body assigns: runtime values whose dtype and shape
          the body keeps (Triton's copies may change them), and that no product feeds, before or after the body
          (LLVM contracts a product into an addition across copies, straight-line code: `fuse_muls` cannot see that
          through the state); a compile-time value the body assigns must be left as it was;
        * no `tl.dot` in a body with a state (the dot-add combine after the loop depends on the trip count: with one
          copy, a dot of zero accumulator reaches the addition), no read of an outer value a product feeds (the number
          of its uses, hence its contraction, depends on the trip count), no hint on an outer value, no assignment to
          the loop variable, no `return`;
        * a name first bound in the body that is still bound at its end exists in Triton's next copies (the copies
          share one scope): the body is translated again with such names bound to opaque values of their types (the
          previous copy's), and the two translations must be the same text;
        * after the loop, the loop variable and the names first bound in the body are not usable (they hold the last
          copy's values, or nothing; EXCLUSIONS P5).

        Each range assumption the body adds (a symbolic int fits the dtype Triton builds it in) holds for every value
        of the loop variable: `∀ i ∈ tl.pyRange lo hi step, …`."""
        if not st.known:
            raise TranslateError("tl.static_range with a symbolic step is not modelled")
        if int(st.v) == 0:
            raise TranslateError("Triton rejects tl.static_range with step 0 (range() arg 3 must not be zero)")
        for x in (lo, hi):
            if x.kind != "int":
                raise TranslateError(f"tl.static_range bound of a {x.kind}")
        ivname = s.target.id
        body = list(s.body)
        if self.has_return(body):
            raise TranslateError("return in a loop")
        assigned = self.assigned_names(body)
        if ivname in assigned:
            raise TranslateError(f"a tl.static_range with a symbolic bound whose body assigns its variable "
                                 f"`{ivname}` is not modelled")
        lo_e, hi_e, st_e = int_lean(lo, "Int"), int_lean(hi, "Int"), int_lean(st, "Int")
        carried, fixed = [], []
        for n in env:
            if n in assigned and n != ivname:
                v = env[n]
                if isinstance(v, RT):
                    carried.append(n)
                elif isinstance(v, BP):
                    raise TranslateError(f"a tl.static_range with a symbolic bound whose body reassigns the block "
                                         f"pointer `{n}` is not modelled")
                else:
                    fixed.append(n)
        if self.style["loop_order"] == "assign":
            carried = [n for n in assigned if n in carried]
        lv = self.bname(ivname)
        # the loop variable is a Lean binder of the body and of the range assumptions: a name some value already
        # mentions (a parameter the source rebinds, an enclosing loop's variable) would be captured
        if any(re.search(r"(?<![\w.'])" + re.escape(lv) + r"(?![\w'])", t) for t in self.value_texts(env)):
            raise TranslateError(f"a tl.static_range with a symbolic bound whose variable `{ivname}` names a value "
                                 "already in use is not modelled")
        for n in carried:
            if env[n].prod is not False:
                raise TranslateError(f"tl.static_range with a symbolic bound: `{n}`, which the loop carries, may be a "
                                     "product (LLVM contracts across unrolled copies) — not modelled")
        reads = {x.id for st_ in body for x in ast.walk(st_) if isinstance(x, ast.Name)}
        for n in sorted(reads):
            v = env.get(n)
            if n not in carried and isinstance(v, RT) and v.prod is not False:
                raise TranslateError(f"tl.static_range with a symbolic bound: the body reads `{n}`, which a product "
                                     "or dot feeds (its uses, and so its contraction, depend on the trip count) — not "
                                     "modelled")
        ivar = sym_int(lv, "Int")
        state = {n: env[n] for n in carried}
        outer_names = {v.e for v in env.values() if isinstance(v, RT)} | {self.bname(n) for n in carried}

        def run(extra):
            """Translate the body once (state as before the loop, `extra` names bound); returns (lines, env, ent)."""
            e = dict(env)
            for n in carried:
                e[n] = RT(self.bname(n), state[n].dt, state[n].shape, False)
            e.update(extra)
            e[ivname] = ivar
            saved = self.out
            o = Out()
            o.ind = saved.ind + 2
            self.out = o
            ent = {"carried": carried, "done": False, "envs": [], "arm_envs": []}
            self.blocks.append(ent)
            self.fold_outer.append(outer_names)
            self.fold_depth += 1
            if lo.known and int(st.v) > 0:
                self.facts[lv] = int(lo.v)  # i ≥ lo: decides comparisons such as `i >= 0` on every copy
            else:
                self.facts.pop(lv, None)
            try:
                self.exec_block(body, e)
            except Return:
                raise TranslateError("return in a loop")
            finally:
                self.out = saved
                self.blocks.pop()
                self.fold_outer.pop()
                self.fold_depth -= 1
            return o, e, ent

        snap = self.fold_snapshot()
        n_asm, n_dots = len(self.assumptions), len(self.dot_cands)
        o, e, ent = run({})
        ends = ent["envs"] if ent["done"] else [e]
        arms = ent["arm_envs"]  # (a compile-time `if` that took the rest of a body without a state)
        if carried and (len(self.dot_cands) > n_dots or any("tl.dot" in str(l) for l in o.lines)):
            raise TranslateError("tl.static_range with a symbolic bound: a dot in a body with a loop state (Triton's "
                                 "dot-add combine after the loop depends on the trip count) — not modelled")
        for ee in ends:
            for n in carried:
                v = ee.get(n)
                if not isinstance(v, RT):
                    raise TranslateError(f"tl.static_range with a symbolic bound: the body leaves `{n}` a "
                                         "compile-time value (the next copy would see a Python number) — not modelled")
                if v.dt != state[n].dt or v.shape != state[n].shape:
                    raise TranslateError(f"loop-carried {n} changes type (tl.static_range with a symbolic bound: "
                                         "Triton's copies would differ) — not modelled")
                if v.prod is not False:
                    raise TranslateError(f"tl.static_range with a symbolic bound: `{n}`, which the loop carries, may "
                                         "be a product (LLVM contracts across unrolled copies) — not modelled")
            for n in fixed:
                if not self.same_value(env[n], ee.get(n)):
                    raise TranslateError(f"tl.static_range with a symbolic bound: the body changes the compile-time "
                                         f"value `{n}` — not modelled")
        # names first bound in the body and still bound at its end: Triton's next copy sees them
        persist = [n for n in assigned if n not in env and n != ivname and any(n in ee for ee in ends + arms)]
        if persist:
            prev = {}
            for n in persist:
                vs = [ee[n] for ee in ends + arms if n in ee]
                v = vs[0]
                if any(not self.same_kind(v, w) for w in vs[1:]):
                    raise TranslateError(f"tl.static_range with a symbolic bound: `{n}` ends the body with two types "
                                         "— not modelled")
                if isinstance(v, RT):
                    pv = RT(f"_prev_{lv}_{len(prev)}", v.dt, v.shape, v.prod)
                    pv.zero = False
                    prev[n] = pv
                elif isinstance(v, Py) and v.kind in ("int", "bool", "float") and not v.known:
                    prev[n] = Py(v.kind, None, f"_prev_{lv}_{len(prev)}", v.ltype,
                                 f"_prev_{lv}_{len(prev)} = true" if v.kind == "bool" else None)
                elif isinstance(v, Py) and (v.known or v.kind not in ("int", "bool", "float")):
                    prev[n] = v
                else:
                    raise TranslateError(f"tl.static_range with a symbolic bound: `{n}` (first bound in the body) "
                                         "holds a value the next copy would see — not modelled")
            after1 = self.fold_snapshot()
            self.fold_restore(snap)
            try:
                o2, e2, ent2 = run(prev)
            except TranslateError as err:
                raise TranslateError(f"tl.static_range with a symbolic bound: the body depends on names an earlier "
                                     f"copy binds ({', '.join(persist)}): {err.args[0]}")
            if [str(l) for l in o2.lines] != [str(l) for l in o.lines] or ent2["done"] != ent["done"]:
                raise TranslateError(f"tl.static_range with a symbolic bound: the body translates differently when "
                                     f"an earlier copy has bound {', '.join(persist)} — not modelled")
            self.fold_restore(after1)
        # the range assumptions the body added hold at every value of the loop variable
        added = self.assumptions[n_asm:]
        del self.assumptions[n_asm:]
        for a_ in added:
            w = f"∀ {lv} ∈ tl.pyRange {par(lo_e)} {par(hi_e)} {par(st_e)}, {a_}"
            if w not in self.assumptions:
                self.assumptions.append(w)
        self.facts.pop(lv, None)
        names = [self.bname(n) for n in carried]
        init = par(self.tuple_e([env[n].e for n in carried]))
        pat = self.tuple_e(names)
        typ = self.tuple_t([lean_type(state[n]) for n in carried])
        lam_pat = pat if carried else "_"
        h = App("tl.staticRange", lo_e, hi_e, st_e, Lit(init))
        mark = f" --@ev @sfold iv={lv} lo={lo_e} hi={hi_e} step={st_e} @@" if self.tracing else ""
        self.out.stmt("for", name=pat if carried else None, typ=typ if carried else None, rhs=h, iv=lv,
                      ivt="Int", pat=lam_pat, src=s.lineno, ev=mark,
                      vars=[(self.bname(n), lean_type(state[n])) for n in carried])
        if ent["done"]:
            pass  # a compile-time `if` took the rest of the body: each arm ends with its carried tuple
        elif carried:
            vals = [self.to_rt(e[n]).e for n in carried]
            self.finish(o.lines, self.tuple_e(vals), o.ind)
        else:
            self.close_unit(o.lines, o.ind)
        self.out.lines.extend(o.lines)
        for n in carried:
            env[n] = RT(self.bname(n), state[n].dt, state[n].shape, False)
        undef = Py("undef", f"`{{}}` used after a tl.static_range with a symbolic bound: it holds the last copy's value, "
                            "or nothing when no copy runs (EXCLUSIONS P5)")
        for n in [ivname] + persist:
            env[n] = Py("undef", undef.v.format(n))

    def value_texts(self, env):
        """The Lean texts of the values of `env`."""
        out = []

        def walk(v):
            if isinstance(v, RT):
                out.append(v.e)
            elif isinstance(v, BP):
                for f in v.fields():
                    walk(f)
            elif isinstance(v, Py):
                out.extend(x for x in (v.lean, v.prop) if isinstance(x, str))
                if v.kind == "tuple":
                    for x in v.v:
                        walk(x)
        for v in env.values():
            walk(v)
        return out

    def fold_snapshot(self):
        """The translator's state a body translation changes (counters, candidates, names, facts), to translate the
        same body twice from the same state (`static_fold`)."""
        import copy
        keep = ("fresh_n", "next_frame", "fmap", "owner", "renamed", "dot_cands", "mul_cands", "mul_alts",
                "assumptions", "facts", "unmarkable", "dims_seen", "reshapes", "last_hint", "proof_params")
        return {k: copy.copy(getattr(self, k)) for k in keep if hasattr(self, k)}

    def fold_restore(self, snap):
        import copy
        for k, v in snap.items():
            setattr(self, k, copy.copy(v))

    @staticmethod
    def same_value(a, b):
        """The same compile-time value (a name the body must leave as it was)."""
        if a is b:
            return True
        if isinstance(a, Py) and isinstance(b, Py):
            return a.kind == b.kind and a.v == b.v and a.lean == b.lean and a.ltype == b.ltype
        return False

    @staticmethod
    def same_kind(a, b):
        if isinstance(a, RT) and isinstance(b, RT):
            return a.dt == b.dt and a.shape == b.shape and a.prod == b.prod
        if isinstance(a, Py) and isinstance(b, Py):
            return a.kind == b.kind and a.ltype == b.ltype and (a.known == b.known) and (not a.known or a.v == b.v)
        return a is b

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
            if n in env and isinstance(env[n], BP):
                raise TranslateError(f"while: {n} holds a block pointer")
        if not carried:
            raise TranslateError("while loop without state")
        state = {n: env[n] for n in carried}
        for _ in range(4):
            e = dict(env)
            for n in carried:
                e[n] = RT(self.bname(n), state[n].dt, state[n].shape, state[n].prod)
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
        names = [self.bname(n) for n in carried]
        pat = self.tuple_e(names)
        typ = self.tuple_t([lean_type(state[n]) for n in carried])
        init = par(self.tuple_e([env[n].e for n in carried]))
        e = dict(env)
        for n in carried:
            e[n] = RT(self.bname(n), state[n].dt, state[n].shape, state[n].prod)
        saved = self.out
        oc = Out()
        oc.ind = saved.ind + 2
        self.out = oc
        c = self.eval(s.test, dict(e))
        if isinstance(c, Py):
            self.out = saved
            raise TranslateError("while on a compile-time condition")
        if c.is_ptr or c.dt != "i1" or not c.scalar:
            # visit_While passes the condition to `scf.condition` as it is (no `.to(int1)`, unlike `if`)
            self.out = saved
            raise TranslateError(f"Triton rejects a while condition of {c.dt} (scf.condition takes int1)")
        cb = self.cond_bool(c)
        oc.stmt("pure", rhs=par(cb))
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
        self.out.stmt("while", name=pat, typ=typ, init=init, pat=pat, src=s.lineno,
                      ev=" --@ev @loop" if self.tracing else "",
                      vars=[(self.bname(n), lean_type(state[n])) for n in carried])
        self.out.lines.extend(oc.lines)
        self.out.stmt("while_body", extra=2, pat=pat)
        self.out.lines.extend(ob.lines)
        self.out.stmt("while_end", extra=2, ev=" --@ev @nop" if self.tracing else "", ends=1 if self.tracing else 0)
        for n in carried:
            env[n] = RT(self.bname(n), state[n].dt, state[n].shape, state[n].prod)

    # ---------------------------------------------------------------- expressions
    def lookup(self, name, env):
        if name in env:
            v = env[name]
            if isinstance(v, Py) and v.kind == "poison":
                raise TranslateError(f"`{name}` used after its `for` loop: Triton 3.8.0 defines the loop variable "
                                     "there as `ub.poison` (visit_For)")
            if isinstance(v, Py) and v.kind == "undef":
                raise TranslateError(v.v)
            return v
        g = self.gstack[-1] if self.gstack else self.globals
        if name in g:
            if name in g.get(PLAIN, ()) and not self.in_default:
                raise TranslateError(f"Triton rejects reading the global `{name}` in a kernel: only "
                                     "`tl.constexpr(..)` globals (code_generator.global_lookup)")
            return g[name]
        if name in BUILTINS:
            return Py("builtin", name)
        raise TranslateError(f"unknown name {name}")

    def default_value(self, node):
        """A parameter's default value: Triton reads any global there (`visiting_arg_default_value`)."""
        self.in_default += 1
        try:
            return self.eval(node, {})
        finally:
            self.in_default -= 1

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

    def ev_JoinedStr(self, n, env):
        """`visit_JoinedStr`: every formatted value must be a compile-time value; the string is built then."""
        out = []
        for v in n.values:
            if isinstance(v, ast.Constant):
                out.append(str(v.value))
                continue
            x = self.eval(v.value, env)
            if not isinstance(x, Py) or not x.known or x.kind in ("module", "method", "builtin", "poison"):
                raise TranslateError("Triton rejects an f-string with a value that is not a compile-time constant")
            pv = x.v if x.kind != "dtype" else x.v
            out.append(("{}" if v.conversion < 0 else "{!" + chr(v.conversion) + "}").format(pv))
        return Py("str", "".join(out))

    def ev_Name(self, n, env):
        return self.lookup(n.id, env)

    def ev_Tuple(self, n, env):
        return Py("tuple", tuple(self.eval(x, env) for x in n.elts))

    ev_List = ev_Tuple

    def ev_Attribute(self, n, env):
        base = self.eval(n.value, env)
        a = n.attr
        if isinstance(base, Py) and base.kind == "srcmodule":
            ns = self._module_ns(base.v)
            if a not in ns:
                raise TranslateError(f"`{a}` of {os.path.basename(base.v)}: not a jit function or constant")
            return ns[a]
        if isinstance(base, Py) and base.kind == "module":
            full = base.v + "." + a
            if a in D.SOURCE_NAMES and base.v in TL_MODULES:
                return Py("dtype", D.SOURCE_NAMES[a])
            return Py("module", full)
        if isinstance(base, RT):
            if a in ("dtype", "type"):
                sc = Py("ptrtype", base.elem) if base.is_ptr else Py("dtype", base.dt)
                # `x.type` of a block tensor is a block type (its `element_ty` the scalar type); `x.dtype` and a
                # scalar's `x.type` are the scalar type
                return Py("blocktype", sc) if a == "type" and not base.scalar else sc
            if a == "shape":
                return Py("tuple", tuple(self.dim_py(d) for d in (base.shape or [])))
            if a == "T":
                return self.trans(base)
            return Py("method", (base, a))
        if isinstance(base, BP):
            if a in ("dtype", "type"):
                return Py("ptrtype", base.base.elem)  # `_block_ptr.dtype` is its base's (core.py)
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
        if isinstance(base, Py) and base.kind == "blocktype":
            # `x.type` of a block tensor: its element type is the scalar type
            if a == "element_ty":
                return base.v
            raise TranslateError(f"block type attribute {a}")
        if isinstance(base, Py) and base.kind == "dtype":
            if a == "element_ty":
                raise TranslateError(f"Triton rejects `.element_ty` of the dtype {base.v} (not a pointer or block type)")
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
            if not self.float_op(x, y):
                return self.binop("add", c, self.binop("mul", x, y))
            # the operands converted once, used by the fused form or else by the product (as Triton's front end
            # builds the product once; the fusion is a later pass)
            p_t = self.arith_typing("mul", x, y)
            x2, y2, shape = self.operands_in(x, y, p_t[0], "mul")
            r = self.mul_add_c(x2, y2, shape, c)
            if r is not None:
                return r
            return self.binop("add", c, self.float_bin("mul", x2, y2, shape))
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
        # a compile-time Python number is never a product (it has no `prod`)
        if getattr(c, "prod", False) is not False:
            return None  # products on both sides: either may fuse (`tl.addc`, from the caller's fallback)
        d = x2.dt
        prod = RT("?", d, shape, True)
        t = self.arith_typing("add", prod, c)
        if t is None or t[0] != d:
            return None
        # the shape decided before converting `c` (a conversion emitted here and then not used would be dead code)
        sh = self.bshape(shape, c.shape if isinstance(c, RT) else None)
        if sh != shape:
            return None
        c2 = self.to_dtype(c, d)
        # scalars as rank-0 tensors (`tl.mul_add` is defined on tensors)
        f = (lambda v: self.as_tensor_e(v)) if sh is None else (lambda v: self.bcast(v, sh))
        e = App("tl.mul_add", f(x2), f(y2), f(c2))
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
            return sym_int(App("tl.py.floordiv", int_lean(a, 'Int'), int_lean(b, 'Int')), "Int")
        if op == "mod":
            return sym_int(App("tl.py.mod", int_lean(a, 'Int'), int_lean(b, 'Int')), "Int")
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
                a = f"Operand.f32Range {par(v.lean)} = true"  # Promote.lean: float32 when in its range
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
                return App("IntV.ofInt", str(p.v))
            return App("IntV.ofNat" if p.ltype == "Nat" else "IntV.ofInt", p.lean)
        if p.kind in ("int", "bool") and d in D.LIT:
            # a Python int's double is `FloatV.ofRat v` (Operand.toF64?)
            if p.known:
                v = int(p.v)
                if abs(v) < 2 ** 53:
                    # `FloatV.ofRat v` is the double `float(v)` exactly: written by its bits
                    return App(D.LIT[d], App("FloatV.ofPat", D.f64_pat(float(v))))
                return App(D.LIT[d], App("FloatV.ofRat", f"({v} : ℚ)"))
            if p.kind == "bool":
                raise TranslateError("a symbolic bool as a float constant")
            return App(D.LIT[d], App("FloatV.ofRat", f"({int_lean(p, p.ltype)} : ℚ)"))
        x = float(p.v) if p.known else None
        if x is None:
            raise TranslateError("a symbolic float constant")
        if d in D.LIT:
            return App(D.LIT[d], App("FloatV.ofPat", D.f64_pat(x)))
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
            if x != "1" and y != "1" and x != y and x.isdigit() and y.isdigit():
                # broadcast_impl_value: "Cannot make_shape_compatible: incompatible dimensions"
                raise TranslateError(f"Triton rejects broadcasting {x} against {y} (incompatible dimensions)")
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
        if len(s) == 1 and len(shape) == 2 and s[0] != "1":
            return Paren(App("Tensor.row", v.e, shape[0]))
        if len(s) == 2 and len(shape) == 2 and not (s[0] == "1" and shape[0] != "1" and s[1] == "1" and
                                                     shape[1] != "1"):
            e = v.e
            if s[0] == "1" and shape[0] != "1":
                return Paren(App("Tensor.bcastRows", e, shape[0]))
            if s[1] == "1" and shape[1] != "1":
                return Paren(App("Tensor.bcastCols", e, shape[1]))
            return e
        if len(s) == 1 and len(shape) == 1 and not (s[0] == "1" and shape[0] != "1"):
            return v.e
        # any other case (`broadcast_impl_value`): a lower rank first gets leading axes of size 1 (`expand_dims(.., 0)`,
        # here the exact reshape), then `Tensor.broadcastTo`, whose check `Shape.bcastOk` (each dimension equal or 1)
        # holds by construction
        if len(s) < len(shape):
            v = self.reshape(v, ["1"] * (len(shape) - len(s)) + s)
            s = v.shape
        if len(s) == len(shape) and all(a == b or a == "1" for a, b in zip(s, shape)):
            if s == shape:
                return v.e
            return Paren(App("Tensor.broadcastTo", v.e, shape_lean(shape), Lit("(by simp [Shape.bcastOk])")))
        raise TranslateError(f"broadcast {s} to {shape}")

    def int_bin(self, op, a, b, shape, a_src, b_src):
        d = a.dt
        if shape is None:
            if op in ("add", "sub", "mul"):
                s = {"add": "+", "sub": "-", "mul": "*"}[op]
                return RT(f"{par(a.e)} {s} {par(b.e)}", d)
            if op in ("floordiv", "mod"):
                f = "tl.idiv" if op == "floordiv" else "tl.irem"
                return self.prog_tensor(App(f, App("Tensor.scalar", a.e), App("Tensor.scalar", b.e)), d, None)
            if op in ("band", "bor", "bxor"):
                if d == "i1":
                    s = {"band": "&&", "bor": "||", "bxor": "^^"}[op]
                    return RT(f"{par(a.e)} {s} {par(b.e)}", d)
                f = {"band": "IntV.and", "bor": "IntV.or", "bxor": "IntV.xor"}[op]
                return RT(f"{f} {par(a.e)} {par(b.e)}", d)
            if op in ("shl", "shr"):
                f = self.shift_fn(op, a_src, b_src)
                return self.prog_tensor(App(f, App("Tensor.scalar", a.e), App("Tensor.scalar", b.e)), d, None)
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
                if op == "bxor":  # `arith.xori` on int1: boolean xor (the library has `and`/`or` only)
                    return RT(App("Tensor.map2", Lit("(· ^^ ·)"), x, y), d, shape)
                f = {"band": "Tensor.and", "bor": "Tensor.or"}[op]
                return RT(f"{f} {par(x)} {par(y)}", d, shape)
            f = {"band": "IntV.and", "bor": "IntV.or", "bxor": "IntV.xor"}[op]
            return RT(App("Tensor.map2", Lit(f), x, y), d, shape)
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
            r = self.prog_tensor(App("tl.mul", x, y), d, shape, prod=True)
            k = len(self.mul_cands)
            self.mul_cands.append((par(x), par(y)))
            self.out.lines[-1] = self.out.lines[-1].with_(mulc=k)
            r.mulsrc = k
            return r
        if op == "div":
            return self.prog_tensor(App("tl.div", x, y), d, shape, prod=(d == "f32"))
        if op in ("minimum", "maximum"):
            return self.prog_tensor(App(f"tl.{op}", x, y), d, shape)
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
                    n = self.bind(App("tl.mul_add", xa, xb, oe), f"Tensor {shape_lean(shape)} "
                                  f"{par(val_type(a.dt))}")
                    last = self.out.lines[-1]
                    self.out.lines[-1] = last.with_(mula=last.tags.get("mula", []) + [(k, len(self.mul_alts))])
                    self.mul_alts.append(App("tl.addc", x, y))
                    return RT(n, a.dt, shape, False)

        def form(p):
            if p is True:
                return App(f"tl.{op}c", x, y)
            if p is False:
                return App(f"tl.{op}", x, y)
            if p[0] == "if":
                return f"if {p[1]} then {form(p[2])} else {form(p[3])}"
            return App(f"tl.{op}c", x, y)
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
                    return RT(f"!{Paren(App('IntV.eq', a2.e, b2.e))}", "i1")
                return RT(App(f"IntV.{op}", a2.e, b2.e), "i1")
            x, y = self.bcast(a2, shape), self.bcast(b2, shape)
            if od == "i1":
                # int1 is unsigned: the library's `Tensor.lt/le/eq` are on integer tensors, so booleans compare
                # element-wise with the scalar forms
                f = {"lt": "(fun x y => !x && y)", "le": "(fun x y => !x || y)", "eq": "(· == ·)",
                     "ne": "(· != ·)"}[op]
                return RT(App("Tensor.map2", Lit(f), x, y), "i1", shape)
            if op == "ne":
                return RT(f"{Paren(App('Tensor.eq', x, y))}.not", "i1", shape)
            return RT(App(f"Tensor.{op}", x, y), "i1", shape)
        f = {"lt": "lt", "le": "le", "eq": "eq", "ne": "ne"}[op]
        if shape is None:
            return RT(App(f"FloatV.{f}", a2.e, b2.e), "i1")
        x, y = self.bcast(a2, shape), self.bcast(b2, shape)
        return RT(App(f"Tensor.f{f}", x, y), "i1", shape)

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
                return self.prog_tensor(App("tl.convert", D.ctor(s), D.ctor(d), self.as_tensor_e(v)), d, v.shape,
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
                n = self.let(f"({App('IntV.cast', v.e)} : {D.val(d)})", D.val(d), ev=True)
                return RT(n, d)
            n = self.let(f"({App('Tensor.castInt', v.e)} : {lean_type(RT('', d, v.shape))})",
                         lean_type(RT('', d, v.shape)), ev=True)
            return RT(n, d, v.shape)
        if how == "convert" or (D.is_int(s) and D.is_int(d) and "i1" not in (s, d)) or \
                (D.is_std_float(s) and D.is_std_float(d) and self.style["float_conv"] == "convert") or \
                (D.is_int(s) and D.is_float(d) and s != "i1" and self.style["itof"] == "convert"):
            prog = App("tl.convert", D.ctor(s), D.ctor(d), te)
        elif d == "i1":
            return self.cmp("ne", v, py_int(0) if D.is_int(s) else Py("float", 0.0))
        elif s == "i1":
            prog = App("tl.convert", D.ctor(s), D.ctor(d), te)
        elif D.is_std_float(s) and D.is_std_float(d):
            prog = App("tl.cvt", te)
        elif D.is_fp8(d) and D.is_float(s):
            prog = App("tl.cvt8", te)
        elif D.is_fp8(s) and D.is_float(d):
            prog = App("tl.cvtFrom8", te)
        elif D.is_int(s) and D.is_float(d):
            prog = App("tl.itof", te)
        elif D.is_float(s) and D.is_int(d):
            prog = App("tl.ftoi", te)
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
        if isinstance(f, Py) and f.kind == "module" and f.v in ("triton.cdiv", "triton.next_power_of_2"):
            return self.constexpr_fn(f.v, n, env)
        if isinstance(f, Py) and f.kind == "module" and f.v.split(".")[-1] in ("_log2", "_is_power_of_two") and \
                f.v.rsplit(".", 1)[0] in ("triton.language.standard", "tl.standard"):
            return self.constexpr_fn(f.v.split(".")[-1], n, env)
        if isinstance(f, Py) and f.kind == "module":
            name = f.v
            for pre in TL_MODULES:
                if name.startswith(pre + "."):
                    short = name[len(pre) + 1:]
                    return self.tl_call(short, n, env, stmt)
            raise TranslateError(f"call of {name}")
        raise TranslateError(f"call of {ast.unparse(n.func)}")

    def constexpr_fn(self, name, n, env):
        """`triton.cdiv(x, y)` / `triton.next_power_of_2(n)` (triton/__init__.py, `@constexpr_function`): run at
        compile time on constexpr arguments; a tensor argument fails in Triton."""
        names = ["x", "y"] if name == "triton.cdiv" else ["n"] if name == "triton.next_power_of_2" else ["i"]
        a = self.args(n, env, names)
        for k in names:
            if k not in a or not (isinstance(a[k], Py) and a[k].kind == "int"):
                raise TranslateError(f"{name}: Triton runs it at compile time, on compile-time integers only")
        if name == "triton.cdiv":
            # its body, `(x + y - 1) // y`, on the compile-time values (symbolic ones included)
            body = ast.parse("(x + y - 1) // y", mode="eval").body
            return self.eval(body, {"x": a["x"], "y": a["y"]})
        if name in ("_log2", "_is_power_of_two"):
            # standard.py's `@constexpr_function`s, run on the compile-time integer
            if not a["i"].known:
                raise TranslateError(f"standard.{name} of a symbolic value")
            i = a["i"].v
            if name == "_is_power_of_two":
                return py_bool(i > 0 and (i & (i - 1)) == 0)
            r, m = 0, i
            while m > 1:
                m >>= 1
                r += 1
            return py_int(r)
        if not a["n"].known:
            raise TranslateError("triton.next_power_of_2 of a symbolic value")
        m = a["n"].v - 1
        for k in (1, 2, 4, 8, 16, 32):
            m |= m >> k
        return py_int(m + 1)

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
        self.gstack.append(getattr(f, "globals", self.globals))
        self.frames.append(self.next_frame)  # binder hygiene: the inlined body is a frame of its own (`bname`)
        self.next_frame += 1
        try:
            for nm in names:
                if nm not in vals:
                    if nm in dflt:
                        vals[nm] = self.default_value(dflt[nm])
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
        finally:
            self.frames.pop()
            self.gstack.pop()

    def method(self, obj, name, n, env):
        if isinstance(obj, Desc):
            return self.desc_method(obj, name, n, env)
        if isinstance(obj, BP):
            if name == "advance":
                node = ast.Call(func=n.func, args=[ast.Constant(None)] + n.args, keywords=n.keywords)
                return self.tl_advance(node, env, obj)
            raise TranslateError(f"block pointer method {name}")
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
            if name in ("reshape", "view"):
                node = ast.Call(func=n.func, args=[ast.Constant(None)] + n.args, keywords=n.keywords)
                return self.tl_reshape(node, env, obj, reorder=True if name == "view" else None)
            fn = TENSOR_METHODS.get(name)
            if fn:
                node = ast.Call(func=ast.Attribute(value=ast.Name("tl"), attr=fn), args=[ast.Constant(None)] +
                                n.args, keywords=n.keywords)
                return self.tl_call(fn, node, env, False, first=obj)
        raise TranslateError(f"method {name}")

    def builtin(self, name, n, env):
        self.no_kw(n)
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
            if isinstance(x, Py) and x.known and x.kind in ("int", "float", "bool", "str"):
                try:
                    return self.py_const({"int": int, "float": float, "bool": bool}[name](x.v))
                except ValueError:
                    raise TranslateError(f"{name}({x.v!r})")
            raise TranslateError(f"{name}() of a symbolic value or a {getattr(x, 'kind', 'tensor')}")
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
        return self.prog_tensor(App(f"tl.{op}", x, y), d, shape)

    def ev_UnaryOp(self, n, env):
        v = self.eval(n.operand, env)
        if isinstance(n.op, ast.Not):
            if isinstance(v, Py):
                t = self.truth(v)
                return py_bool(not t.v) if t.known else sym_bool(f"!{par(t.lean)}", f"¬{par(t.prop)}")
            if v.dt != "i1":
                raise TranslateError("not of a non-int1 tensor")
            return RT(f"!{par(v.e)}" if v.scalar else App("Tensor.not", v.e), "i1", v.shape)
        if isinstance(n.op, ast.USub):
            if isinstance(v, Py):
                if v.known:
                    return self.py_const(-v.v)
                return sym_int(f"-{par(int_lean(v, 'Int'))}", "Int")
            if D.is_float(v.dt):
                return self.prog_tensor(App("tl.neg", self.as_tensor_e(v)), v.dt, v.shape)
            return RT(f"-{par(v.e)}", v.dt, v.shape)
        if isinstance(n.op, ast.Invert):
            if isinstance(v, Py) and v.known:
                return self.py_const(~v.v)
            if isinstance(v, RT) and D.is_int(v.dt):
                if v.dt == "i1":
                    return RT(f"!{par(v.e)}" if v.scalar else App("Tensor.not", v.e), "i1", v.shape)
                return RT(App("IntV.not", v.e) if v.scalar else App("Tensor.map", "IntV.not", v.e), v.dt, v.shape)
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
        if isinstance(c, (Py, Func)):
            self.check_if_cond(c)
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
        cif = self.sym_cond  # (a nested conditional expression resets the flag)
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
        self.out.stmt("if", name=n, typ=lean_type(va), cond=cond, paren=bool(lp), vars=[(n, lean_type(va))],
                      ev=self.cif_ev() if cif else "")
        self.out.lines.extend(oa.lines)
        self.out.stmt("else", extra=2)
        self.out.lines.extend(ob.lines)
        return RT(n, va.dt, va.shape, prod)

    def ev_Subscript(self, n, env):
        base = self.eval(n.value, env)
        idx = n.slice
        if isinstance(base, Py) and base.kind == "tuple":
            if isinstance(idx, ast.Slice):
                # a compile-time slice of a tuple or list (e.g. `x.shape[:-1]`)
                bounds = []
                for part in (idx.lower, idx.upper, idx.step):
                    v = None if part is None else self.eval(part, env)
                    if v is not None and not (isinstance(v, Py) and v.kind == "int" and v.known):
                        raise TranslateError("a slice bound that is not a compile-time integer")
                    bounds.append(None if v is None else v.v)
                return Py("tuple", base.v[slice(*bounds)])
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
        # `tensor.__getitem__`: for each position, `None` inserts an axis there (`expand_dims(ret, dim)`), `:` passes
        for dim, k in enumerate(kinds):
            if k == "None":
                v = self.expand_one(v, dim)
        return v

    # ---------------------------------------------------------------- tl.*
    def tl_call(self, name, n, env, stmt, first=None):
        if name.startswith("math.") and name[5:] in MATH_ALIASES:
            name = name[5:]  # `tl.math.erf` is `tl.erf`: the same function object
        elif name.startswith("extra."):
            raise TranslateError(f"tl.{name}")  # libdevice and other extras: not the `tl` functions of the same name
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
        self.gstack.append(getattr(f, "globals", self.globals))
        self.frames.append(self.next_frame)
        self.next_frame += 1
        try:
            for nm in names:
                if nm not in vals:
                    vals[nm] = self.default_value(dflt[nm])
            self.blocks.append("func")
            try:
                self.exec_block(f.node.body, dict(vals))
            except Return as r:
                return r.value
            finally:
                self.blocks.pop()
            return NONE
        finally:
            self.frames.pop()
            self.gstack.pop()

    def args(self, n, env, names, first=None, defaults=None):
        vals = {}
        pos = list(n.args)
        i0 = 0
        if first is not None:
            vals[names[0]] = first
            pos = pos[1:]
            i0 = 1
        # every argument must bind to a parameter the handler knows: an argument it never looks at would otherwise
        # be dropped without notice
        for k in n.keywords:
            if k.arg is None or k.arg not in names:
                raise TranslateError(f"argument {k.arg}= not modelled for this call")
        if i0 + len(pos) > len(names):
            raise TranslateError("more positional arguments than the call takes")
        if any(isinstance(a, ast.Starred) for a in pos):
            raise TranslateError("*args")
        kws = {k.arg: self.eval(k.value, env) for k in n.keywords}  # Triton's visit_Call: keywords first
        for i, a in enumerate(pos):
            vals[names[i0 + i]] = self.eval(a, env)
        vals.update(kws)
        for k, v in (defaults or {}).items():
            vals.setdefault(k, v)
        return vals

    @staticmethod
    def no_kw(n, allowed=()):
        """Handlers that read positional arguments only: a keyword they do not read is rejected, not dropped."""
        for k in n.keywords:
            if k.arg is None or k.arg not in allowed:
                raise TranslateError(f"argument {k.arg}= not modelled for this call")

    def tl_program_id(self, n, env, first):
        a = self.args(n, env, ["axis"])
        return RT(App("tl.program_id", "ctx", str(a['axis'].v)), "i32")

    def tl_num_programs(self, n, env, first):
        a = self.args(n, env, ["axis"])
        return RT(App("tl.num_programs", "ctx", str(a['axis'].v)), "i32")

    def tl_arange(self, n, env, first):
        a = self.args(n, env, ["start", "end"])
        lo, hi = a["start"], a["end"]
        # semantic.arange's checks, on compile-time integers
        for v in (lo, hi):
            if not (isinstance(v, Py) and v.kind == "int"):
                raise TranslateError("Triton rejects tl.arange of a value that is not a compile-time integer")
        if lo.known and hi.known:
            if lo.v >> 32 or hi.v >> 32:
                raise TranslateError("Triton rejects tl.arange: arange must fit in int32")
            if hi.v <= lo.v:
                raise TranslateError("Triton rejects tl.arange: end must be greater than start")
            if (hi.v - lo.v) & (hi.v - lo.v - 1):
                raise TranslateError("Triton rejects tl.arange: the range must be a power of 2")
        if not hi.known and hi.ltype == "Nat" and lo.known and lo.v == 0:
            self.note_dim(hi.lean)
        size = hi.lean if lo.known and lo.v == 0 and not hi.known else (str(hi.v - lo.v) if lo.known and hi.known
                                                                          else self.infix(int_lean(hi, 'Nat'), "-", int_lean(lo, 'Nat')))
        return RT(App("tl.arange", int_lean(lo, 'Nat'), int_lean(hi, 'Nat')), "i32", [size])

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
            return RT(f"{Paren(App('tl.zeros', '[]', D.ctor(d)))}.item", d)
        r = RT(App("tl.zeros", shape_lean(shape), D.ctor(d)), d, shape)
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
            return RT(App("tl.full", shape_lean(shape), v.e), d, shape)
        self.full_const_ok(v, d)
        c = self.const_lean(v, d)
        if D.is_int(d) and d != "i1":
            c = Lit(f"({c} : {D.val(d)})")  # the width explicit (a later conversion cannot infer it)
        return RT(App("tl.full", shape_lean(shape), c), d, shape)

    @staticmethod
    def hints_ok(a, caches):
        """semantic's `_str_to_*_cache_modifier` / `_str_to_eviction_policy`: a falsy value is the default, else it
        must be one of the named strings. The hints do not change a load's or store's meaning."""
        for key, ok in (("cache_modifier", caches), ("eviction_policy", ("evict_last", "evict_first"))):
            v = a.get(key, NONE)
            if not isinstance(v, Py) or not v.known and v.kind != "none":
                raise TranslateError(f"{key} must be a compile-time value")
            if v.kind == "none" or not v.v:
                continue
            if not (v.kind == "str" and v.v in ok):
                raise TranslateError(f"Triton rejects {key}={v.v!r} (not supported)")

    @staticmethod
    def full_const_ok(v, d):
        """semantic.scalar_constant: a nonzero Python integer goes through the builder's `get_<dtype>`, whose argument
        is a C++ int64_t (signed dtypes) or uint64_t (unsigned): outside that range Triton rejects it."""
        if not (isinstance(v, Py) and v.kind == "int" and v.known) or v.v == 0 or not D.is_int(d) or d == "i1":
            return
        lo, hi = (0, 2 ** 64) if not D.is_signed(d) else (-2 ** 63, 2 ** 63)
        if not lo <= v.v < hi:
            raise TranslateError(f"Triton rejects the constant {v.v} for {d} (outside the builder's "
                                 f"{'uint64' if lo == 0 else 'int64'} argument)")

    def tl_load(self, n, env, first):
        a = self.args(n, env, ["pointer", "mask", "other", "boundary_check", "padding_option", "cache_modifier",
                               "eviction_policy", "volatile"], first)
        self.hints_ok(a, (".ca", ".cg", ".cs", ".cv"))
        p = a["pointer"]
        if isinstance(p, BP):
            return self.bp_load(p, a, env)
        if not isinstance(p, RT) or not p.is_ptr:
            raise TranslateError("tl.load of a block pointer or descriptor")
        mask = a.get("mask", NONE)
        other = a.get("other", NONE)
        # `semantic.load`'s checks
        if self.is_none(mask) and not self.is_none(other):
            raise TranslateError("Triton rejects `other` without `mask`")
        if self.truthy_arg(a.get("boundary_check", NONE)) or self.truthy_arg(a.get("padding_option", NONE)):
            raise TranslateError("Triton rejects boundary_check/padding_option on a load of pointers")
        return self.load_ptr(p, mask, other)

    @staticmethod
    def is_none(v):
        return isinstance(v, Py) and v.kind == "none"

    @staticmethod
    def truthy_arg(v):
        """A `boundary_check` or `padding_option` argument Triton treats as given (a non-empty tuple or string)."""
        if not isinstance(v, Py) or v.kind == "none":
            return v is not None and not isinstance(v, Py)
        if v.kind == "tuple":
            return len(v.v) > 0
        if v.kind == "str":
            return v.v not in ("", None)
        return True

    def load_ptr(self, p, mask, other):
        """`tl.load` of a pointer or a tensor of pointers, with `mask` and `other` (or `NONE`)."""
        d = p.elem
        if p.scalar:
            for v, nm in ((mask, "mask"), (other, "other")):
                if isinstance(v, RT) and not v.scalar:
                    raise TranslateError(f"Triton rejects a block {nm} with a scalar pointer")
            if isinstance(mask, Py) and mask.kind == "none":
                return self.prog_scalar(App("tl.load1", p.e), d)
            m = self.to_mask(mask, None)
            args = [Paren(App("Tensor.scalar", p.e)), f"(some {Paren(App('Tensor.scalar', m))})"]
            if not (isinstance(other, Py) and other.kind == "none"):
                o = other if isinstance(other, RT) else self.py_to_rt(other)
                o = self.other_conv(o, d)
                args.append(f"(some {par(self.as_tensor_e(o))})")
            return self.prog_tensor(App("tl.load", *[Lit(x) for x in args]), d, None)
        # semantic.load: the pointers broadcast with the mask, then with `other`, both ways (`broadcast_impl_value`):
        # the result takes the common shape, which may be larger than the pointers'
        has_m = not (isinstance(mask, Py) and mask.kind == "none")
        has_o = not (isinstance(other, Py) and other.kind == "none")
        shape = self.bshape(p.shape, mask.shape) if has_m and isinstance(mask, RT) else p.shape
        s1 = shape
        if has_o and isinstance(other, RT):
            shape = self.bshape(shape, other.shape)
        if has_m and shape != s1:
            raise TranslateError("a load whose `other` is larger than its pointers and mask is not modelled")
        args = [par(p.e) if shape == p.shape else par(self.bcast(p, shape))]
        if has_m:
            m = self.to_mask(mask, shape)
            args.append(f"(some {par(m)})")
        if not (isinstance(other, Py) and other.kind == "none"):
            if len(args) == 1:
                args.append("none")
            o = self.other_value(other, d, shape)
            args.append(f"(some {par(o)})")
        return self.prog_tensor(App("tl.load", *[Lit(x) for x in args]), d, shape)

    def to_mask(self, m, shape):
        # semantic.py: "Mask must have boolean scalar type" (stores, atomics, histograms; a load's non-boolean mask
        # fails Triton's IR verifier): no conversion
        if isinstance(m, Py) and m.kind != "bool":
            raise TranslateError(f"Triton rejects a mask of {m.kind} (masks must be boolean)")
        if isinstance(m, Py):
            m = self.py_to_rt(m)
        if m.dt != "i1":
            raise TranslateError(f"Triton rejects a mask of {m.dt} (masks must be boolean)")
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
            full = RT(App("tl.full", shape_lean(shape), o.e), o.dt, shape)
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
        self.hints_ok(a, (".wb", ".cg", ".cs", ".wt"))
        p = a["pointer"]
        if isinstance(p, BP):
            return self.bp_store(p, a, env)
        if not isinstance(p, RT) or not p.is_ptr:
            raise TranslateError("tl.store to a block pointer or descriptor")
        if self.truthy_arg(a.get("boundary_check", NONE)):
            raise TranslateError("Triton rejects boundary_check on a store of pointers")
        return self.store_ptr(p, a["value"], a.get("mask", NONE))

    def store_ptr(self, p, v, mask):
        """`tl.store` of `v` through a pointer or a tensor of pointers, with `mask` (or `NONE`)."""
        d = p.elem
        if p.scalar:
            if isinstance(v, RT) and not v.scalar:
                raise TranslateError("Triton rejects storing a block through a scalar pointer")
            v = self.to_dtype(v, d) if isinstance(v, RT) else self.convert(self.py_to_rt(v), d)
            if isinstance(mask, Py) and mask.kind == "none":
                self.act(App("tl.store1", p.e, v.e))
                return NONE
            # a masked scalar store: one lane, the library's store on a tensor of shape []
            m = self.to_mask(mask, None)
            self.act(App("tl.store", Lit(Paren(App("Tensor.scalar", p.e))), Lit(Paren(App("Tensor.scalar", v.e))),
                         Lit(f"(some {Paren(App('Tensor.scalar', m))})")))
            return NONE
        shape = p.shape
        if isinstance(v, Py):
            v = self.py_to_rt(v)
        # semantic._broadcast_ptr_val_mask: all three broadcast together; the pointers may not grow
        full = self.bshape(shape, v.shape)
        if isinstance(mask, RT):
            full = self.bshape(full, mask.shape)
        if full != shape:
            raise TranslateError(f"Triton rejects a store whose value or mask is larger than its pointers "
                                 f"({'x'.join(shape)} -> {'x'.join(full)})")
        v = RT(self.bcast(v, shape), v.dt, shape, v.prod) if v.shape != shape else v
        v = self.convert(v, d)
        args = [par(p.e), par(v.e)]
        if not (isinstance(mask, Py) and mask.kind == "none"):
            args.append(f"(some {par(self.to_mask(mask, shape))})")
        self.act(App("tl.store", *[Lit(x) for x in args]))
        return NONE

    def std_method(self, std, first, n, env):
        """A method of Triton's own (`x.sum()`): keywords evaluated first, then the positional arguments."""
        kws = {k.arg: self.eval(k.value, env) for k in n.keywords}
        return self.call_jit_vals(std, [first] + [self.eval(a, env) for a in n.args[1:]], kws)

    def cast_call(self, obj, n, env, skip_first):
        self.no_kw(n, ("dtype", "fp_downcast_rounding", "bitcast"))
        args = n.args[1:] if skip_first else n.args
        kw = {k.arg: self.eval(k.value, env) for k in n.keywords}
        # `to(dtype, fp_downcast_rounding=None, bitcast=False)`, `tl.cast(input, dtype, fp_downcast_rounding, bitcast)`
        for i, nm in enumerate(("fp_downcast_rounding", "bitcast"), 1):
            if len(args) > i:
                kw[nm] = self.eval(args[i], env)
        if len(args) > 3:
            raise TranslateError("a cast with too many arguments")
        d = self.eval(args[0], env) if args else kw.get("dtype")
        bc = kw.get("bitcast")
        if bc is not None and not (isinstance(bc, Py) and bc.kind in ("bool", "none", "int") and bc.known):
            raise TranslateError("bitcast= must be a compile-time bool")
        if bc is not None and bc.v:
            # `core.cast`: `to_tensor`, then `semantic.bitcast` (fp_downcast_rounding unused)
            return self.bitcast(obj, d)
        if isinstance(d, Py) and d.kind == "ptrtype" and isinstance(obj, RT) and obj.is_ptr:
            # semantic.cast: a pointer to a pointer type is `tt.bitcast`: the same byte address, read as `d`
            src_t = f"Ptr {D.ctor(obj.elem)}"
            dst_t = f"Ptr {D.ctor(d.v)}"
            if obj.scalar:
                return RT(f"(Ptr.mk {par(obj.e)}.addr : {dst_t})", ("ptr", d.v))
            return RT(App("Tensor.map", Lit(f"(fun q : {src_t} => (Ptr.mk q.addr : {dst_t}))"), obj.e),
                      ("ptr", d.v), obj.shape)
        if isinstance(d, Py) and d.kind == "ptrtype":
            if not isinstance(obj, RT) or not D.is_int(obj.dt) or not obj.scalar:
                raise TranslateError("a cast to a pointer type of a non-integer scalar")
            if obj.dt not in ("i64", "u64"):
                # semantic.cast emits `tt.int_to_ptr`, whose verifier takes 64-bit integers only
                raise TranslateError(f"Triton rejects a cast of {obj.dt} to a pointer (int_to_ptr takes 64-bit "
                                     f"integers)")
            return RT(App("tl.intToPtr", D.ctor(d.v), obj.e), ("ptr", d.v))
        if "fp_downcast_rounding" in kw and kw["fp_downcast_rounding"].kind != "none":
            raise TranslateError("fp_downcast_rounding")
        return self.convert(obj, d.v, how="explicit")

    def bitcast(self, x, d):
        """`semantic.bitcast`: the same dtype is the input itself; a pointer on either side is an ordinary cast (not
        modelled here); otherwise the bits read as `d` (`tl.bitcast`), which Triton allows only between dtypes of the
        same width."""
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        if not isinstance(d, Py) or d.kind != "dtype" or x.is_ptr:
            raise TranslateError("a bitcast of or to a pointer")
        s, t = x.dt, d.v
        if s == t:
            return x
        if D.WIDTH[s] != D.WIDTH[t]:
            raise TranslateError(f"Triton rejects a bitcast from {s} to {t}")
        self.conv_src, self.conv_bit = s, True
        e = App("tl.bitcast", D.ctor(s), D.ctor(t), self.as_tensor_e(x))
        if x.scalar:
            n = self.let(e, f"Tensor [] {par(val_type(t))}", ev=True)
            return RT(f"{n}.item", t)
        n = self.let(e, lean_type(RT("", t, x.shape)), ev=True)
        return RT(n, t, x.shape)

    def tl_cast_fn(self, n, env, first):
        x = first if first is not None else self.eval(n.args[0], env)
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        return self.cast_call(x, n, env, skip_first=first is None)

    def tl_pointer_type(self, n, env, first):
        self.no_kw(n)
        if len(n.args) != 1:
            raise TranslateError("tl.pointer_type with an address space or const")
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
        return RT(App("tl.where", self.bcast(c, shape), self.bcast(x2, shape), self.bcast(y2, shape)),
                  d, shape)

    # math.py's `_check_dtype`: the dtypes each function accepts for a tensor argument (others: a ValueError)
    MATH_DTYPES = {"exp": ("f32", "f64"), "exp2": ("f32", "f64"), "log": ("f32", "f64"), "log2": ("f32", "f64"),
                   "cos": ("f32", "f64"), "sin": ("f32", "f64"), "sqrt": ("f32", "f64"), "rsqrt": ("f32", "f64"),
                   "erf": ("f32", "f64"), "floor": ("f32", "f64"), "ceil": ("f32", "f64"), "sqrt_rn": ("f32",)}

    def unary_math(self, fn, n, env, first):
        a = self.args(n, env, ["x"], first)
        x = a["x"]
        if isinstance(x, RT) and fn in self.MATH_DTYPES and x.dt not in self.MATH_DTYPES[fn]:
            raise TranslateError(f"Triton rejects tl.{fn} of {x.dt} (fp32/fp64 only)")
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        return self.prog_tensor(App(f"tl.{fn}", self.as_tensor_e(x)), x.dt, x.shape)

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
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        if D.is_float(x.dt):
            if D.is_fp8(x.dt):
                raise TranslateError(f"tl.abs of {x.dt} is not modelled")
            return self.prog_tensor(App("tl.abs", self.as_tensor_e(x)), x.dt, x.shape)
        if x.is_ptr or not D.is_int(x.dt):
            raise TranslateError(f"tl.abs of {x.dt}")
        if not D.is_signed(x.dt):
            return x  # math.abs: an unsigned integer (int1 included) is returned as is
        # a signed integer: `math.absi`, which wraps (|INT_MIN| = INT_MIN), as `0 - v` does
        t = D.val(x.dt)
        f = f"(fun v : {t} => if IntV.lt v (IntV.ofInt 0 : {t}) then (IntV.ofInt 0 : {t}) - v else v)"
        self.ev_op = "absi"  # traced: TTIR's `math.absi`
        if x.scalar:
            return RT(self.let(f"{f} {par(x.e)}", t, ev=True), x.dt)
        return RT(self.let(App("Tensor.map", Lit(f), x.e), lean_type(x), ev=True), x.dt, x.shape, x.prod)


    def tl_sigmoid(self, n, env, first):
        a = self.args(n, env, ["x"], first)
        x = a["x"]
        return self.prog_tensor(App("tl.sigmoid", self.as_tensor_e(x)), x.dt, x.shape, prod=(x.dt == "f32"))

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
        return self.prog_tensor(App("tl.fma", self.bcast(x, shape), self.bcast(y, shape), self.bcast(z, shape)), d,
                                shape)

    def tl_sort(self, n, env, first):
        """`tl.sort(x, dim=None, descending=False)` (standard.sort_impl, a bitonic network): along the last dimension
        only (`static_assert`); `tl.sort` in the library: each row without NaN comes out as a sorted permutation."""
        a = self.args(n, env, ["x", "dim", "descending"], first, {"dim": NONE, "descending": py_int(0)})
        x = a["x"]
        if not isinstance(x, RT) or x.scalar or x.is_ptr:
            raise TranslateError("tl.sort of a scalar or pointers")
        dim = a["dim"]
        if not (isinstance(dim, Py) and (dim.kind == "none" or (dim.kind == "int" and dim.known))):
            raise TranslateError("tl.sort dim must be a compile-time integer")
        if dim.kind == "int" and dim.v != len(x.shape) - 1:
            raise TranslateError("Triton rejects tl.sort along a dimension other than the last (static_assert)")
        desc = a["descending"]
        if not (isinstance(desc, Py) and desc.kind in ("bool", "int") and desc.known):
            raise TranslateError("tl.sort descending must be a compile-time value")
        return self.prog_tensor(App("tl.sort", x.e, "true" if desc.v else "false"), x.dt, x.shape)

    def tl_sqrt_rn(self, n, env, first):
        """`tl.math.sqrt_rn(x)` (`_check_dtype(["fp32"])`): the IEEE square root, `tt.precise_sqrt`."""
        return self.unary_math("sqrt_rn", n, env, first)

    def tl_div_rn(self, n, env, first):
        """`tl.math.div_rn(x, y)` (math.py: `_check_dtype(["fp32"])` on its tensor arguments, operands legalized as for
        `+`): the IEEE quotient, `tt.precise_divf`."""
        a = self.args(n, env, ["x", "y"], first)
        x, y = a["x"], a["y"]
        for v in (x, y):
            if isinstance(v, RT) and (v.is_ptr or v.dt != "f32"):
                raise TranslateError(f"Triton rejects tl.div_rn of {v.dt} (fp32 only)")
            if not isinstance(v, (RT, Py)) or (isinstance(v, Py) and v.kind not in ("int", "float")):
                raise TranslateError("tl.div_rn of a value that is not a number")
        t = self.arith_typing("add", x, y)
        if t is None or t[0] != "f32":
            raise TranslateError("Triton rejects tl.div_rn: the operands are not float32")
        x2, y2, shape = self.operands_in(x, y, "f32", "add")
        xe, ye = self.tensor_operands(x2, y2, shape)
        return self.prog_tensor(App("tl.div_rn", xe, ye), "f32", shape)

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
            return RT(App("Tensor.foldAll", Lit(op), Lit(init), x.e), x.dt)
        if ax is None:
            # Triton reshapes to rank 1 (any order) and folds: an integer `+`/`max`/`min` fold is the same in any order
            return RT(App("Tensor.foldAll", Lit(op), Lit(init), x.e), x.dt)
        if len(x.shape) == 2 and ax == 1:
            return RT(App("Tensor.foldRows", Lit(op), Lit(init), x.e), x.dt, [x.shape[0]])
        if len(x.shape) == 2 and ax == 0:
            return RT(App("Tensor.foldCols", Lit(op), Lit(init), x.e), x.dt, [x.shape[1]])
        raise TranslateError(f"integer reduction of rank {len(x.shape)} axis {ax}")

    def reduce_shaped(self, x, ax, keep, core, is_float):
        """`core.reduce` around a rank-1/rank-2 reduction `core(x, ax)`:
        - `axis=None` on a float tensor of rank >= 2: `semantic.reduction` reshapes to rank 1 with `can_reorder=True`
          (`tl.reshape_any`), then reduces axis 0 (an integer fold does not depend on the order: `Tensor.foldAll`);
        - rank >= 3 along `axis`: the axis moved last (`Tensor.permute`, exact) and the others flattened (exact
          reshape), so each row is one of Triton's fibres; the row reduction (each row along its own tree, whose
          depth the device facts bound on any axis); the result reshaped back;
        - `keep_dims`: the reduced axis kept with size 1 (`expand_dims`; every axis for `axis=None`)."""
        if isinstance(x, Py) or x.scalar:
            raise TranslateError("a reduction of a scalar")
        r = len(x.shape)
        if ax is not None and not 0 <= ax < r:
            raise TranslateError("reduction axis out of range")
        if ax is None and r >= 2 and is_float:
            res = core(self.reshape_reorder(x, [self.dims_product(x.shape)]), 0)
        elif ax is None or r <= 2:
            res = core(x, ax)
        else:
            orig_shape = list(x.shape)
            others = [x.shape[i] for i in range(r) if i != ax]
            if ax != r - 1:
                perm = [i for i in range(r) if i != ax] + [ax]
                x = RT(App("Tensor.permute", x.e, f"[{', '.join(map(str, perm))}]"), x.dt, others + [x.shape[ax]],
                       x.prod)
            x2 = self.reshape(x, [self.dims_product(others), x.shape[-1]], sym_permute=True)
            self.red_override = f"{ax}:{'x'.join(str(d) for d in orig_shape)}"
            try:
                res = core(x2, 1)
            finally:
                self.red_override = None
            res = self.reshape(res, others)
        if keep:
            if ax is None:
                for _ in range(r):
                    res = self.expand_one(res, 0)
            else:
                res = self.expand_one(res, ax)
        return res

    def tl_sum(self, n, env, first):
        a = self.args(n, env, ["input", "axis", "keep_dims", "dtype"], first)
        x = a["input"]
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        ax = self.reduce_axis(a, None if x.scalar else len(x.shape))
        keep = a.get("keep_dims", py_bool(False))
        if not isinstance(keep, Py) or not keep.known:
            raise TranslateError("keep_dims must be a compile-time bool")
        x = self.sum_dtype(x, a.get("dtype", NONE))
        return self.reduce_shaped(x, ax, bool(keep.v), lambda y, k: self.sum_core(y, k), D.is_float(x.dt))

    def sum_dtype(self, x, dt):
        """`_pick_sum_dtype` (standard.py) applied: `input.to(dtype)` when `dtype` is given, else integers below 32
        bits widened (int32, uint32 when unsigned)."""
        if isinstance(dt, Py) and dt.kind == "dtype":
            return self.convert(x, dt.v, how="explicit") if dt.v != x.dt else x
        if not (isinstance(dt, Py) and dt.kind == "none"):
            raise TranslateError("dtype= must be a dtype or None")
        return self.widen_int(x, True) if D.is_int(x.dt) else x

    def sum_core(self, x, ax):
        if D.is_int(x.dt):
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
                self.red_tag(0, x.shape)
                r = self.prog_scalar(App(f"tl.sum{c}", x.e), x.dt)
                r.prod = keeps(x.shape[0])
                return r
            if len(x.shape) == 2 and ax == 1:
                self.red_tag(1, x.shape)
                return self.prog_tensor(App(f"tl.sum1{c}", x.e), x.dt, [x.shape[0]], prod=keeps(x.shape[1]))
            if len(x.shape) == 2 and ax == 0:
                self.red_tag(0, x.shape)
                return self.prog_tensor(App(f"tl.sum0{c}", x.e), x.dt, [x.shape[1]], prod=keeps(x.shape[0]))
        raise TranslateError(f"tl.sum of {x.dt} rank {len(x.shape)} axis {ax}")

    def tl_max(self, n, env, first, is_max=True):
        a = self.args(n, env, ["input", "axis", "return_indices", "return_indices_tie_break_left", "keep_dims"],
                      first)
        x = a["input"]
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        ax = self.reduce_axis(a, None if x.scalar else len(x.shape))
        ri = a.get("return_indices", py_bool(False))
        if not isinstance(ri, Py) or not ri.known:
            raise TranslateError("return_indices must be a compile-time bool")
        if ri.v:
            return Py("tuple", self.index_reduce(x, ax, is_max, a.get("return_indices_tie_break_left", py_bool(True)),
                                                 a.get("keep_dims", py_bool(False))))
        keep = a.get("keep_dims", py_bool(False))
        if not isinstance(keep, Py) or not keep.known:
            raise TranslateError("keep_dims must be a compile-time bool")
        if D.is_int(x.dt):
            x = self.widen_int(x, False)
        elif D.is_float(x.dt) and x.dt in ("f16", "bf16"):
            x = self.convert(x, "f32")
        return self.reduce_shaped(x, ax, bool(keep.v), lambda y, k: self.max_core(y, k, is_max), D.is_float(x.dt))

    def max_core(self, x, ax, is_max):
        flag = "true" if is_max else "false"
        if D.is_int(x.dt):
            lim = D.int_min(x.dt) if is_max else D.int_max(x.dt)
            init = f"(IntV.ofInt ({lim}) : {D.val(x.dt)})"
            return self.int_fold(x, ax, "IntV.max" if is_max else "IntV.min", init)
        if D.is_float(x.dt):
            if len(x.shape) == 1 and ax in (None, 0):
                self.red_tag(0, x.shape)
                return self.prog_scalar(App("tl.maxAll", flag, x.e), x.dt)
            if len(x.shape) == 2 and ax == 1:
                self.red_tag(1, x.shape)
                return self.prog_tensor(App("tl.max1", flag, x.e), x.dt, [x.shape[0]])
            if len(x.shape) == 2 and ax == 0:
                self.red_tag(0, x.shape)
                return self.prog_tensor(App("tl.max0", flag, x.e), x.dt, [x.shape[1]])
        raise TranslateError(f"tl.max of {x.dt} rank {len(x.shape)}")

    def tl_min(self, n, env, first):
        return self.tl_max(n, env, first, is_max=False)

    def tl_cumsum(self, n, env, first):
        a = self.args(n, env, ["input", "axis", "reverse", "dtype"], first, {"axis": py_int(0),
                                                                         "reverse": py_bool(False)})
        x = a["input"]
        if isinstance(x, Py) or x.scalar or x.is_ptr:
            raise TranslateError("tl.cumsum of a scalar or pointers")
        # standard.cumsum: bf16 -> f32, then `_pick_sum_dtype` (the given dtype, else ints below 32 bits widened)
        if x.dt == "bf16":
            x = self.convert(x, "f32")
        x = self.sum_dtype(x, a.get("dtype", NONE))
        ax = a["axis"].v % len(x.shape)
        if D.is_int(x.dt):
            self.red_tag(ax, x.shape)
            # an integer prefix sum wraps; its order does not matter
            return self.prog_tensor(App("tl.icumsum", x.e, str(ax), bool_lean(a['reverse'])), x.dt, x.shape)
        if not D.is_float(x.dt):
            raise TranslateError(f"tl.cumsum of {x.dt}")
        c = "c" if x.prod is True else ""
        self.red_tag(ax, x.shape)
        # the first prefix sum is the element itself: a cumsum of products is a product
        return self.prog_tensor(App(f"tl.cumsum{c}", x.e, str(ax), bool_lean(a['reverse'])), x.dt, x.shape,
                                prod=x.prod is True)

    def tl_rand(self, n, env, first):
        a = self.args(n, env, ["seed", "offset", "n_rounds"])
        seed, off = a["seed"], a["offset"]
        if isinstance(seed, Py):
            seed = self.py_to_rt(seed)
        if not seed.scalar:
            # Triton's philox takes a tensor of seeds elementwise; the library's `tl.rand` takes one seed
            raise TranslateError("tl.rand with a tensor of seeds is not modelled (one seed per call)")
        # random.philox: `static_assert(seed.dtype.is_int())`; the offsets are integers (32 or 64 bits)
        if seed.is_ptr or not D.is_int(seed.dt) or seed.dt == "i1":
            raise TranslateError(f"Triton rejects tl.rand with a seed of {seed.dt} (an integer seed only)")
        if isinstance(off, Py) or off.is_ptr or not D.is_int(off.dt) or D.WIDTH[off.dt] not in (32, 64):
            raise TranslateError("tl.rand offsets that are not a 32- or 64-bit integer tensor are not modelled")
        if "n_rounds" in a:
            raise TranslateError("tl.rand n_rounds")
        return self.prog_tensor(App("tl.rand", seed.e, self.as_tensor_e(off)), "f32", off.shape, prod=True)

    def tl_randint(self, n, env, first):
        a = self.args(n, env, ["seed", "offset", "n_rounds"])
        seed, off = a["seed"], a["offset"]
        if isinstance(seed, Py):
            seed = self.py_to_rt(seed)
        if not seed.scalar:
            # Triton's philox takes a tensor of seeds elementwise; the library's `tl.randint` takes one seed
            raise TranslateError("tl.randint with a tensor of seeds is not modelled (one seed per call)")
        # random.philox: `static_assert(seed.dtype.is_int())`; the offsets are integers (32 or 64 bits)
        if seed.is_ptr or not D.is_int(seed.dt) or seed.dt == "i1":
            raise TranslateError(f"Triton rejects tl.randint with a seed of {seed.dt} (an integer seed only)")
        if isinstance(off, Py) or off.is_ptr or not D.is_int(off.dt) or D.WIDTH[off.dt] not in (32, 64):
            raise TranslateError("tl.randint offsets that are not a 32- or 64-bit integer tensor are not modelled")
        if "n_rounds" in a:
            raise TranslateError("tl.randint n_rounds")  # the model is Philox with the default 10 rounds
        if off.scalar:
            return RT(f"({App('tl.randint', seed.e, self.as_tensor_e(off))}).item", "u32")
        return RT(App("tl.randint", seed.e, off.e), "u32", off.shape)

    # ---- atomics
    def atomic(self, op, n, env, first):
        unused = self.stmt_call
        names = ["pointer", "cmp", "val", "sem", "scope"] if op == "cas" else ["pointer", "val", "mask", "sem", "scope"]
        a = self.args(n, env, names, first)
        p = a["pointer"]
        if not isinstance(p, RT) or not p.is_ptr:
            raise TranslateError("an atomic on a value that is not a pointer")
        d = p.elem
        shape = p.shape
        one = shape is None  # a scalar atomic: one lane, the library's atomic on a tensor of shape []
        if one:
            vals = [a.get(k, NONE) for k in ("cmp", "val", "mask")]
            if any(isinstance(v, RT) and not v.scalar for v in vals):
                raise TranslateError("an atomic on a scalar pointer with a tensor operand")
            shape = []
        # `atom_red_typechecking_impl` and the per-operation checks (semantic.py): the element types Triton accepts
        ok = {"add": ("i32", "u32", "i64", "u64", "f16", "bf16", "f32", "f64"),
              "cas": ("i16", "u16", "f16", "bf16", "i32", "u32", "f32", "i64", "u64", "f64")}.get(
            op, ("i32", "u32", "i64", "u64", "f32", "f64"))
        if op in ("and", "or", "xor") and d in ("f32", "f64"):
            # Triton's checks let it through; a bitwise atomic on a float has no meaning (docs/EXCLUSIONS.md)
            raise TranslateError(f"tl.atomic_{op} on {d} is excluded (a bitwise atomic on a float)")
        if d not in ok:
            raise TranslateError(f"Triton rejects tl.atomic_{op} on {d}")
        if op in ("max", "min") and D.is_float(d):
            # Triton lowers a float max/min to integer atomics on the bit pattern (a signed max where the value is
            # non-negative, an unsigned min where it is negative, one per lane); the model's `fBound` leaves the
            # zero and NaN cases open accordingly. Traced, so the TTIR check expands it.
            self.atom_tag = f"{op}:{d}:{'x'.join(str(x) for x in shape) if shape else ''}"
        if op == "cas":
            # semantic.atomic_cas: `cmp` and `val` go to `tt.atomic_cas` as `to_tensor` made them (no broadcast, no
            # conversion): the verifier wants the pointee's type and the pointers' shape
            ir = lambda t: "i" + t[1:] if t.startswith("u") else t
            for nm in ("cmp", "val"):
                v = a[nm]
                vd = v.dt if isinstance(v, RT) else D.own_type(self.operand(v))
                vs = v.shape if isinstance(v, RT) else None
                if ir(vd) != ir(d) or vs != p.shape:
                    raise TranslateError(f"Triton rejects tl.atomic_cas with {nm} of {vd} "
                                         f"{'x'.join(vs) if vs else 'scalar'} on pointers to {d} "
                                         f"{'x'.join(p.shape) if p.shape else 'scalar'} (no broadcast or conversion)")
                if vd != d:
                    raise TranslateError(f"tl.atomic_cas with {nm} of {vd} on pointers to {d} is not modelled")
        elif not one:
            # semantic._broadcast_ptr_val_mask: value and mask broadcast with the pointers, which may not grow
            full = shape
            for nm in ("val", "mask"):
                v = a.get(nm, NONE)
                if isinstance(v, RT):
                    full = self.bshape(full, v.shape)
            if full != shape:
                raise TranslateError(f"Triton rejects an atomic whose value or mask is larger than its pointers")
        sem = a.get("sem", NONE)
        scope = a.get("scope", NONE)
        args = [par(Paren(App("Tensor.scalar", p.e)) if one else p.e)]

        def operand(v):
            if isinstance(v, Py):
                v = self.py_to_rt(v)
            if one:
                c = self.convert(v, d)
                return RT(Paren(App("Tensor.scalar", c.e)), d, [], c.prod)
            if shape is not None and v.shape != shape:
                v = RT(self.bcast(v, shape), v.dt, shape, v.prod)
            return self.convert(v, d)
        if op == "cas":
            args += [par(operand(a["cmp"]).e), par(operand(a["val"]).e)]
        else:
            args.append(par(operand(a["val"]).e))
            mask = a.get("mask", NONE)
            if not (isinstance(mask, Py) and mask.kind == "none") and one:
                m = mask if isinstance(mask, RT) else self.py_to_rt(mask)
                if m.dt != "i1":
                    raise TranslateError("an atomic's scalar mask must be a bool")
                args.append(f"(some {Paren(App('Tensor.scalar', m.e))})")
            elif not (isinstance(mask, Py) and mask.kind == "none"):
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
        f = f"tl.atomic_{op}{'_unused' if unused else ''}"
        if unused:
            self.act(App(f, *[Lit(x) for x in args]))
            return NONE
        r = self.prog_tensor(App(f, *[Lit(x) for x in args]), d, shape)
        return RT(f"{r.e}.item", d) if one else r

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

    def tl_atomic_and(self, n, env, first):
        return self.atomic("and", n, env, first)

    def tl_atomic_or(self, n, env, first):
        return self.atomic("or", n, env, first)

    def tl_atomic_xor(self, n, env, first):
        return self.atomic("xor", n, env, first)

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
        if any(x.e in outer for outer in getattr(self, "fold_outer", ())):
            # it would mark the outer definition only when a copy runs
            raise TranslateError("a hint in a tl.static_range body with a symbolic bound on a value defined outside "
                                 "the body is not modelled")
        vals = lambda p: [int_lean(v, "Nat") for v in (p.v if p.kind == "tuple" else (p,))]
        if x.scalar:
            if mult is None or contig is not None or const is not None:
                raise TranslateError("a contiguity hint on a scalar")
            r = self.prog_scalar(App("tl.multiple_of1", x.e, vals(mult)[0]), x.dt)
        else:
            rank1 = len(x.shape) == 1
            one = lambda p: par(vals(p)[0]) if rank1 else "[" + ", ".join(vals(p)) + "]"
            sfx = "" if rank1 else "N"
            if const is not None:
                e = App(f"tl.max_constancy{sfx}", x.e, Lit(one(const)))
            elif mult is not None and contig is not None:
                e = App(f"tl.max_contiguous_multiple_of{sfx}", x.e, Lit(one(contig)), Lit(one(mult)))
            elif contig is not None:
                e = App(f"tl.max_contiguous{sfx}", x.e, Lit(one(contig)))
            else:
                e = App(f"tl.multiple_of{sfx}", x.e, Lit(one(mult)))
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
                                f"{Paren(App('Tensor.broadcastTo', x.e, t, 'h'))} else .ub", x.dt, shape, x.prod)

    # ---------------------------------------------------------------- block pointers (core.py `_block_ptr`)
    def bp_items(self, v):
        return list(v.v) if isinstance(v, Py) and v.kind == "tuple" else [v]

    def bp_dyn(self, v, name):
        """`_canonicalize_block_ptr_dynamic_tuple`: each entry made a tensor (`to_tensor`: a Python int in its own
        dtype), a scalar integer, cast to `int64` when it is not one."""
        out = []
        for x in self.bp_items(v):
            if isinstance(x, Py):
                if x.kind != "int":
                    raise TranslateError(f"tl.make_block_ptr: a {x.kind} in `{name}`")
                x = self.py_to_rt(x)
            if not isinstance(x, RT) or not x.scalar or x.is_ptr or not D.is_int(x.dt) or x.dt == "i1":
                raise TranslateError(f"tl.make_block_ptr: `{name}` entries must be integer scalars")
            if x.dt != "i64":
                x = self.convert(x, "i64", how="explicit")
            out.append(x)
        return out

    def bp_static(self, v, name, positive=False):
        """`_canonicalize_block_ptr_static_tuple`: compile-time ints (`block_shape`: positive)."""
        out = self.bp_items(v)
        for x in out:
            if not isinstance(x, Py) or x.kind != "int":
                raise TranslateError(f"tl.make_block_ptr: `{name}` must hold compile-time integers")
            if positive and x.known and x.v <= 0:
                raise TranslateError(f"tl.make_block_ptr: `{name}` must be positive")
        return out

    def tl_make_block_ptr(self, n, env, first):
        a = self.args(n, env, ["base", "shape", "strides", "offsets", "block_shape", "order"])
        base = a["base"]
        if not isinstance(base, RT) or not base.is_ptr or not base.scalar:
            raise TranslateError("tl.make_block_ptr: `base` must be a scalar pointer")
        # `_block_ptr.__init__`: shape, strides, offsets (casts in this order), then the static tuples
        shape = self.bp_dyn(a["shape"], "shape")
        strides = self.bp_dyn(a["strides"], "strides")
        offsets = self.bp_dyn(a["offsets"], "offsets")
        block = self.bp_static(a["block_shape"], "block_shape", positive=True)
        order = self.bp_static(a["order"], "order")
        r = len(block)
        if r == 0:
            raise TranslateError("tl.make_block_ptr of rank 0")
        if any(len(f) != r for f in (shape, strides, offsets, order)):
            raise TranslateError("tl.make_block_ptr: fields of different lengths")
        if not all(o.known for o in order) or sorted(o.v for o in order) != list(range(r)):
            raise TranslateError("tl.make_block_ptr: `order` is not a permutation")
        for b in block:
            if not b.known and b.ltype == "Nat":
                self.note_dim(b.lean)
        return BP(base, shape, strides, offsets, block, [o.v for o in order])

    def tl_advance(self, n, env, first):
        a = self.args(n, env, ["base", "offsets"], first)
        p = a["base"]
        if not isinstance(p, BP):
            raise TranslateError("tl.advance of a value that is not a block pointer")
        ds = self.bp_dyn(a["offsets"], "offsets")
        if len(ds) != p.rank:
            raise TranslateError("tl.advance: offsets of the wrong length")
        # `_block_ptr.advance`: `add(old_offset, delta)` per dimension
        return BP(p.base, p.shape, p.strides, [self.binop("add", o, d) for o, d in zip(p.offsets, ds)], p.block,
                  p.order)

    def bp_checked(self, v, rank):
        """`_canonicalize_block_ptr_boundary_check`: distinct dimensions in `[0, rank)`."""
        if self.is_none(v):
            return []
        items = self.bp_items(v)
        dims = []
        for x in items:
            if not isinstance(x, Py) or x.kind != "int" or not x.known or not 0 <= x.v < rank:
                raise TranslateError("boundary_check: dimensions must be compile-time ints in range")
            dims.append(x.v)
        if len(set(dims)) != len(dims):
            raise TranslateError("boundary_check: a repeated dimension")
        return dims

    def bp_materialize(self, p, boundary_check, env, stmt_line):
        """`_block_ptr._materialize`, statement for statement: per dimension, `offsets[dim] + arange(0, extent)`,
        `expand_dims` to the block's rank, `broadcast_to` the block, `ptrs + coord * strides[dim]`, and for a
        checked dimension `(coord >= 0) & (coord < shape[dim])` folded into the mask. Returns (ptrs, mask)."""
        checked = set(self.bp_checked(boundary_check, p.rank))
        r = p.rank
        e = dict(env)
        e["blkptr__tl"] = Py("module", "triton.language")
        e["blkptr__ptrs"] = p.base
        # `_semantic.greater_equal(coord, 0)` gets a raw Python 0, built in the computation dtype (int64): no
        # conversion, unlike a source `coord >= 0` (a constexpr, made an int32 tensor first)
        e["blkptr__zero"] = RT("(IntV.ofInt 0 : I64)", "i64")
        for k in range(r):
            e[f"blkptr__o{k}"], e[f"blkptr__s{k}"], e[f"blkptr__n{k}"] = p.offsets[k], p.strides[k], p.shape[k]
            e[f"blkptr__B{k}"] = p.block[k]
        tile = self.shape_of(Py("tuple", tuple(p.block)))
        saved = self.stmt_call

        def run(code):
            tree = ast.parse("\n".join(code))
            for node in ast.walk(tree):
                if hasattr(node, "lineno"):
                    node.lineno = node.end_lineno = stmt_line
            self.exec_block(tree.body, e)

        have_mask = False
        try:
            for dim in range(r):
                run([f"blkptr__c = blkptr__o{dim} + blkptr__tl.arange(0, blkptr__B{dim})"]
                    + ["blkptr__c = blkptr__tl.expand_dims(blkptr__c, 0)"] * dim
                    + ["blkptr__c = blkptr__tl.expand_dims(blkptr__c, -1)"] * (r - dim - 1))
                # `broadcast_to(coord, tile_shape)`: compatible by construction (only size-1 dimensions grow)
                c = e["blkptr__c"]
                e["blkptr__c"] = RT(self.bcast(c, tile), c.dt, tile, c.prod) if c.shape != tile else c
                code = [f"blkptr__ptrs = blkptr__ptrs + blkptr__c * blkptr__s{dim}"]
                if dim in checked:
                    code.append(f"blkptr__v = (blkptr__c >= blkptr__zero) & (blkptr__c < blkptr__n{dim})")
                    code.append("blkptr__m = blkptr__m & blkptr__v" if have_mask else "blkptr__m = blkptr__v")
                    have_mask = True
                run(code)
        finally:
            self.stmt_call = saved
        return e["blkptr__ptrs"], (e["blkptr__m"] if have_mask else NONE)

    def bp_load(self, p, a, env):
        """`_block_ptr.load`: no `mask` or `other`; `padding_option` becomes `other` (`0.0`/`0`, or `nan` for a float);
        a load of the materialized pointers with the boundary mask."""
        if not self.is_none(a.get("mask", NONE)) or not self.is_none(a.get("other", NONE)):
            raise TranslateError("Triton rejects mask/other on a block pointer load")
        pad = a.get("padding_option", NONE)
        if self.is_none(pad):
            pv = ""
        elif isinstance(pad, Py) and pad.kind == "str" and pad.known:
            pv = pad.v
        else:
            raise TranslateError("padding_option must be a compile-time string")
        elem = p.base.elem
        if pv == "":
            other = NONE
        elif pv == "zero":
            other = self.py_const(0.0) if D.is_float(elem) else self.py_const(0)
        elif pv == "nan":
            if not D.is_float(elem):
                raise TranslateError("Triton rejects padding_option nan for an integer block pointer")
            other = self.py_const(float("nan"))
        else:
            raise TranslateError(f"padding_option {pv}")
        ptrs, mask = self.bp_materialize(p, a.get("boundary_check", NONE), env, getattr(self, "cur_lineno", 0))
        if self.is_none(mask) and not self.is_none(other):
            raise TranslateError("Triton rejects `other` without `mask` (padding_option without boundary_check)")
        return self.load_ptr(ptrs, mask, other)

    def bp_store(self, p, a, env):
        """`_block_ptr.store`: no `mask`; a store through the materialized pointers with the boundary mask."""
        if not self.is_none(a.get("mask", NONE)):
            raise TranslateError("Triton rejects mask on a block pointer store")
        line = getattr(self, "cur_lineno", 0)
        ptrs, mask = self.bp_materialize(p, a.get("boundary_check", NONE), env, line)
        return self.store_ptr(ptrs, a["value"], mask)

    def tl_expand_dims(self, n, env, first):
        """`core.expand_dims`: `to_tensor`, the axes normalised for the new rank (distinct), inserted in order."""
        a = self.args(n, env, ["input", "axis"], first)
        x, ax = a["input"], a["axis"]
        if isinstance(x, Py):
            x = self.py_to_rt(x)
        axes = list(ax.v) if isinstance(ax, Py) and ax.kind == "tuple" else [ax]
        if not all(isinstance(v, Py) and v.kind == "int" and v.known for v in axes):
            raise TranslateError("tl.expand_dims: axes must be compile-time ints")
        nd = (0 if x.scalar else len(x.shape)) + len(axes)
        norm = []
        for v in axes:
            if not -nd <= v.v < nd:
                raise TranslateError("tl.expand_dims: axis out of range")
            norm.append(v.v + nd if v.v < 0 else v.v)
        if len(set(norm)) != len(norm):
            raise TranslateError("tl.expand_dims: repeated axes")
        for v in sorted(norm):
            x = self.expand_one(x, v)
        return x

    def expand_one(self, x, axis):
        """`semantic.expand_dims(x, axis)`: a new axis of size 1 at `axis` (a scalar is splat to `[1]`). Rank 1 to 2
        is the library's `unsqueeze0`/`unsqueeze1`; otherwise the exact reshape (the same elements, in order)."""
        if x.scalar:
            # `semantic.expand_dims`: `[].insert(axis, 1)` is `[1]` for any axis, then a splat
            return RT(self.bcast(x, ["1"]), x.dt, ["1"], x.prod)
        r = len(x.shape)
        if not 0 <= axis <= r:
            raise TranslateError("expand_dims: axis out of range")
        if r == 1 and axis == 0:
            return RT(App("Tensor.unsqueeze0", x.e), x.dt, ["1", x.shape[0]], x.prod)
        if r == 1 and axis == 1:
            return RT(App("Tensor.unsqueeze1", x.e), x.dt, [x.shape[0], "1"], x.prod)
        return self.reshape(x, x.shape[:axis] + ["1"] + x.shape[axis:])

    def tl_broadcast(self, n, env, first):
        """`tl.broadcast(input, other)`: both made tensors, then broadcast to their common shape
        (`broadcast_impl_value`); no dtype changes."""
        a = self.args(n, env, ["input", "other"], first)
        x, y = (self.py_to_rt(v) if isinstance(v, Py) else v for v in (a["input"], a["other"]))
        shape = self.bshape(x.shape, y.shape)
        if shape is None:
            return Py("tuple", (x, y))
        return Py("tuple", (RT(self.bcast(x, shape), x.dt, shape, x.prod), RT(self.bcast(y, shape), y.dt, shape, y.prod)))

    def tl_zeros_like(self, n, env, first):
        """`tl.zeros_like(input)` (standard.py): `zeros(input.shape, input.dtype)`."""
        a = self.args(n, env, ["input"], first)
        x = a["input"]
        if isinstance(x, Py) or x.is_ptr:
            raise TranslateError("tl.zeros_like of a Python value or a pointer")
        if x.scalar:
            return RT(f"{Paren(App('tl.zeros', '[]', D.ctor(x.dt)))}.item", x.dt)
        r = RT(App("tl.zeros", shape_lean(x.shape), D.ctor(x.dt)), x.dt, x.shape)
        r.zero = True
        return r

    def tl_broadcast_to(self, n, env, first):
        self.no_kw(n)
        a = [self.eval(v, env) for v in (n.args[1:] if first is not None else n.args)]
        x = first if first is not None else a.pop(0)
        shp = a[0] if len(a) == 1 and a[0].kind == "tuple" else Py("tuple", tuple(a))
        return self.broadcast_to(x, self.shape_of(shp))

    def reshape(self, x, shape, sym_permute=False):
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
                if sym_permute:
                    # the reductions' flattening of a permuted tensor (symbolic sizes need `ring`)
                    h = "(by first | (simp only [List.prod_cons, List.prod_nil]; ring1) | (simp [Shape.dim]; done) " \
                        "| (simp [Shape.dim]; ring1) | decide)"
        return RT(App("Tensor.reshape", x.e, shape_lean(shape), Lit(h)), x.dt, shape, x.prod)

    def tl_permute(self, n, env, first):
        self.no_kw(n)
        a = [self.eval(v, env) for v in (n.args[1:] if first is not None else n.args)]
        x = first if first is not None else a.pop(0)
        dims = a[0].v if len(a) == 1 and a[0].kind == "tuple" else tuple(a)
        ds = [d.v for d in dims]
        shape = [x.shape[d] for d in ds]
        if ds == [1, 0]:
            return self.trans(x)
        return RT(App("Tensor.permute", x.e, f"[{', '.join(map(str, ds))}]"), x.dt, shape, x.prod)

    def tl_split(self, n, env, first):
        self.no_kw(n)
        if len(n.args) != 1:  # `tl.split(x)`, or the method form's placeholder
            raise TranslateError("tl.split takes one argument")
        x = first if first is not None else self.eval(n.args[0], env)
        if x.shape[-1] != "2":
            raise TranslateError("tl.split of a last dimension that is not 2")
        s = x.shape[:-1]
        t = self.let(App("Tensor.split", Lit(f"(s := {shape_lean(s)})"), x.e))
        return Py("tuple", (RT(f"{t}.1", x.dt, s, x.prod), RT(f"{t}.2", x.dt, s, x.prod)))

    def tl_join(self, n, env, first):
        self.no_kw(n)
        a = [self.eval(v, env) for v in (n.args[1:] if first is not None else n.args)]
        x = first if first is not None else a.pop(0)
        y = a[0]
        x = self.py_to_rt(x) if isinstance(x, Py) else x
        y = self.py_to_rt(y) if isinstance(y, Py) else y
        # semantic.join: the two broadcast to one shape (`broadcast_impl_value`); two scalars become a `[2]`
        shape = self.bshape(x.shape, y.shape)
        if shape is None:
            raise TranslateError("tl.join of two scalars is not modelled")
        if x.dt != y.dt or x.is_ptr or y.is_ptr:
            raise TranslateError(f"tl.join of {x.dt} and {y.dt} is not modelled")
        # the result's type written out (the library's is `s ++ [2]`, which a reshape's size proof does not unfold)
        out = shape + ["2"]
        name = self.let(App("tl.join", self.bcast(x, shape), self.bcast(y, shape)),
                        f"Tensor {shape_lean(out)} {par(val_type(x.dt))}")
        return RT(name, x.dt, out, prod_or(x.prod, y.prod))

    def tl_reshape(self, n, env, first, reorder=None):
        self.no_kw(n, ("input", "shape", "can_reorder"))
        kw = {k.arg: self.eval(k.value, env) for k in n.keywords}
        a = [self.eval(v, env) for v in (n.args[1:] if first is not None else n.args)]
        x = first if first is not None else (kw.pop("input") if "input" in kw else a.pop(0))
        shp = (a[0] if len(a) == 1 and a[0].kind == "tuple" else Py("tuple", tuple(a))) if a else kw["shape"]
        ro = kw.get("can_reorder", py_bool(False)) if reorder is None else py_bool(reorder)
        if not isinstance(ro, Py) or ro.kind not in ("bool", "int") or not ro.known:
            raise TranslateError("can_reorder must be a compile-time bool")
        if isinstance(x, Py) or x.scalar:
            raise TranslateError("tl.reshape of a scalar")
        shape = self.shape_of(shp)
        if not shape:
            raise TranslateError("tl.reshape to a scalar")
        if ro.v:
            return self.reshape_reorder(x, shape)
        if all(str(d).isdigit() for d in list(x.shape) + list(shape)) and not self.same_numel(x.shape, shape):
            # numeric shapes: Triton's check, decided here. A symbolic one is the model's proof obligation (the
            # reshape's size equality, proved in Lean from the claim's facts, e.g. `BLOCK_N` even)
            raise TranslateError(f"Triton rejects tl.reshape from {x.shape} to {shape}: the element counts differ")
        return self.reshape(x, shape)

    def tl_view(self, n, env, first):
        """`tl.view` (deprecated): `reshape(..., can_reorder=True)`."""
        return self.tl_reshape(n, env, first, reorder=True)

    @staticmethod
    def same_numel(a, b):
        """Whether two shapes surely have the same number of elements: the numeric factors' products and the
        symbolic factors (as multisets) agree."""
        def factors(d):
            d = str(d).strip()
            while d.startswith("(") and d.endswith(")") and Translator.balanced(d[1:-1]):
                d = d[1:-1].strip()
            out, depth, cur = [], 0, ""
            for ch in d:
                depth += ch == "("
                depth -= ch == ")"
                if ch == "*" and depth == 0:
                    out.append(cur)
                    cur = ""
                else:
                    cur += ch
            out.append(cur)
            out = [f.strip() for f in out]
            if len(out) == 1:
                return out
            return [g for f in out for g in factors(f)]

        def split(sh):
            num, sym = 1, collections.Counter()
            for d in sh:
                for f in factors(d):
                    if f.isdigit():
                        num *= int(f)
                    else:
                        sym[f] += 1
            return num, sym
        return split(a) == split(b)

    @staticmethod
    def balanced(t):
        depth = 0
        for ch in t:
            depth += ch == "("
            depth -= ch == ")"
            if depth < 0:
                return False
        return depth == 0

    @staticmethod
    def dims_product(dims):
        """The Lean product of block dimensions (a literal when they all are)."""
        if all(str(d).isdigit() for d in dims):
            p = 1
            for d in dims:
                p *= int(d)
            return str(p)
        return " * ".join(str(d) if str(d).isidentifier() or str(d).isdigit() else f"({d})" for d in dims)

    def reshape_reorder(self, x, shape):
        """`tl.reshape(x, shape, can_reorder=True)`: the same elements in an order the compiler picks
        (`tl.reshape_any`). Triton rejects a reshape that changes the number of elements."""
        if not self.same_numel(x.shape, shape):
            raise TranslateError(f"tl.reshape from {x.shape} to {shape}: sizes not provably equal")
        return self.prog_tensor(App("tl.reshape_any", x.e, shape_lean(shape)), x.dt, shape, prod=x.prod)

    def trans(self, x):
        if len(x.shape) != 2:
            raise TranslateError("trans of rank != 2")
        return RT(App("Tensor.trans", x.e), x.dt, [x.shape[1], x.shape[0]], x.prod)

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
        # `semantic.dot`'s operand checks
        if not (isinstance(x, RT) and isinstance(y, RT)) or x.scalar or y.scalar:
            raise TranslateError("Triton rejects a dot of scalars")
        if len(x.shape) != 2 or len(y.shape) != 2:
            raise TranslateError("a dot of rank 3 (batched): not modelled")
        if not (D.is_fp8(x.dt) and D.is_fp8(y.dt)):
            ok = ("i8", "u8", "f16", "bf16", "f32", "f64")
            if x.dt not in ok or y.dt not in ok:
                raise TranslateError(f"Triton rejects a dot of {x.dt} and {y.dt}")
            if x.dt != y.dt:
                raise TranslateError(f"Triton rejects a dot of {x.dt} by {y.dt} (both operands must be the same dtype)")
        prec = a.get("input_precision", NONE)
        allow = a.get("allow_tf32", NONE)
        out = a.get("out_dtype", Py("dtype", "f32"))
        if D.is_int(x.dt):
            out = Py("dtype", "i32")
        # core.dot / semantic._str_to_dot_input_precision: one of the two; a string from the backend's list
        # (lower-cased); without one, "tf32" unless allow_tf32=False (default compiler knobs)
        if prec.kind != "none" and allow.kind != "none":
            raise TranslateError("Triton rejects a dot with both input_precision and allow_tf32")
        if prec.kind not in ("none", "str"):
            raise TranslateError("Triton rejects a dot's input_precision that is not a string")
        if allow.kind not in ("none", "bool", "int") or (allow.kind != "none" and not allow.known):
            raise TranslateError("allow_tf32 must be a compile-time value")
        p = ".tf32"
        if prec.kind == "str":
            pv = prec.v.lower()
            if pv not in ("tf32", "tf32x3", "ieee", "bf16x3", "bf16x6"):
                raise TranslateError(f"Triton rejects input_precision {prec.v!r}")
            p = "." + pv
        elif allow.kind != "none" and not allow.v:
            p = ".ieee"  # `allow_tf32 or allow_tf32 is None` (core.dot): a false value (False, 0) is "ieee"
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
            acc_e = App("tl.zeros", f"[{M}, {N}]", D.ctor(od))
        else:
            acc_e = acc.e
        r = self.prog_tensor(App("tl.dot", Lit(cfg), x.e, y.e, acc_e), od, [M, N], prod=True)
        if zero and "maxImpreciseAcc := 0 }" in cfg:
            # Triton's CombineDotAdd{F,I}Pattern: `add(d, dot(a, b, 0))` -> `dot(a, b, d)` when the dot's result has
            # one use and maxNumImpreciseAcc is 0: marked here, decided on the finished text (`combine_dots`)
            k = len(self.dot_cands)
            self.dot_cands.append((cfg, par(x.e), par(y.e)))
            self.out.lines[-1] = self.out.lines[-1].with_(dotc=k)
        return r

    def dot_add(self, cfg, x, y, c):
        cfg_e, od, _ = cfg
        M, N = x.shape[0], y.shape[1]
        c2 = self.to_dtype(c, od)
        return self.prog_tensor(App("tl.dot_add", Lit(cfg_e), x.e, y.e, self.bcast(c2, [M, N])), od,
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
            return self.prog_tensor(App("tl.desc_load", Lit(f"(bs := {shape_lean(dsc.block)})"), Lit(dsc.e), Lit(o)), dsc.elem,
                                    list(dsc.block))
        if name in ("store", "atomic_add", "atomic_min", "atomic_max", "atomic_and", "atomic_or", "atomic_xor"):
            v = a[1] if len(a) > 1 else kw["value"]
            o = self.desc_offsets(offs)
            v = self.to_dtype(v, dsc.elem)
            if v.shape != dsc.block:
                v = RT(self.bcast(v, dsc.block), v.dt, dsc.block, v.prod)
            if name == "store":
                self.act(App("tl.desc_store", Lit(dsc.e), Lit(o), v.e))
            else:
                op = {"atomic_add": ".add", "atomic_min": ".min", "atomic_max": ".max", "atomic_and": ".and",
                      "atomic_or": ".or", "atomic_xor": ".xor"}[name]
                self.act(App("tl.desc_atomic", Lit(op), Lit(dsc.e), Lit(o), v.e))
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
        return self.prog_tensor(App("tl.histogram", x.e, bins, *([Lit(extra.strip())] if extra else [])), "i32", [bins])

    def tl_argmax(self, n, env, first, is_max=True):
        a = self.args(n, env, ["input", "axis", "tie_break_left", "keep_dims"], first,
                      {"tie_break_left": py_bool(True), "keep_dims": py_bool(False)})
        x = a["input"]
        return self.index_reduce(x, self.reduce_axis(a, None if x.scalar else len(x.shape)), is_max,
                                 a["tie_break_left"], a["keep_dims"])[1]

    def index_reduce(self, x, ax, is_max, tie, keep):
        """`core._reduce_with_indices` (`tl.argmax`, `tl.max(.., return_indices=True)`): bfloat16 widened to float32
        (`standard.max`); the value and index along `axis` (`axis=None` fails in Triton: `input.shape[None]`)."""
        if isinstance(x, Py) or x.scalar:
            raise TranslateError("an index reduction of a scalar")
        for v, nm in ((tie, "tie_break_left"), (keep, "keep_dims")):
            if not isinstance(v, Py) or v.kind not in ("bool", "int") or not v.known:
                raise TranslateError(f"{nm} must be a compile-time bool")
        if x.dt == "bf16":
            x = self.convert(x, "f32")
        if ax is None:
            raise TranslateError("Triton rejects an index reduction with axis=None")
        flags = f"{'true' if is_max else 'false'} {bool_lean(tie)}"
        if len(x.shape) == 1 and ax == 0:
            self.red_tag(0, x.shape)
            t = self.prog_pair(App("tl.argmaxAll", Lit(flags), x.e), f"{val_type(x.dt)} × I32")
            val, idx = RT(f"{t}.1", x.dt), RT(f"{t}.2", "i32")
        elif len(x.shape) == 2 and ax in (0, 1):
            self.red_tag(ax, x.shape)
            t = self.prog_pair(App(f"tl.argmax{ax}", Lit(flags), x.e),
                               f"Tensor [{x.shape[1 - ax]}] {par(val_type(x.dt))} × Tensor [{x.shape[1 - ax]}] I32")
            val, idx = RT(f"{t}.1", x.dt, [x.shape[1 - ax]]), RT(f"{t}.2", "i32", [x.shape[1 - ax]])
        else:
            raise TranslateError(f"an index reduction of rank {len(x.shape)}")
        if keep.v:
            val, idx = self.expand_one(val, ax), self.expand_one(idx, ax)
        return val, idx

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
        # semantic.dot_scaled's static checks (the symbolic shape checks stay the model's guard)
        for v, nm in ((x, "lhs"), (y, "rhs")):
            if not isinstance(v, RT) or v.scalar or v.is_ptr:
                raise TranslateError(f"Triton rejects tl.dot_scaled: {nm} must be a block tensor")
            if len(v.shape) != 2:
                raise TranslateError("tl.dot_scaled of rank-3 operands is not modelled")
        stored = {"e2m1": ("u8",), "e4m3": ("f8e4nv", "u8"), "e5m2": ("f8e5", "u8"), "bf16": ("bf16", "u16"),
                  "fp16": ("f16", "u16")}
        for fmt, v, kp in ((lf, x, a["lhs_k_pack"]), (rf, y, a["rhs_k_pack"])):
            if fmt not in stored:
                raise TranslateError(f"Triton rejects tl.dot_scaled format {fmt}")
            if v.dt not in stored[fmt] and not self.path:
                # unconditional: Triton rejects the kernel. Under a symbolic constexpr branch only the configurations
                # taking it are rejected, and the library's guard (`ScaledCfg.TypesOk`) makes that branch undefined
                raise TranslateError(f"Triton rejects tl.dot_scaled: {fmt} operand of {v.dt} (_bitcast_to_fp_type)")
            if not (isinstance(kp, Py) and kp.kind == "bool" and kp.known):
                raise TranslateError("tl.dot_scaled k_pack must be a compile-time bool")
            if not kp.v and fmt != "e2m1":
                raise TranslateError("Triton rejects tl.dot_scaled: only e2m1 may be packed along another dimension")
        for v in (sx, sy):
            if isinstance(v, RT) and not (v.dt in ("u8", "i8") or (D.is_float(v.dt) and not D.is_fp8(v.dt))) \
                    and not self.path:
                raise TranslateError(f"tl.dot_scaled scale of {v.dt} is not modelled")
            if isinstance(v, Py) and v.kind != "none":
                raise TranslateError("tl.dot_scaled scale must be a tensor or None")
        od = a["out_dtype"]
        if not (isinstance(od, Py) and od.kind == "dtype" and od.v == "f32"):
            raise TranslateError("tl.dot_scaled out_dtype other than float32 is not modelled")
        if isinstance(a["acc"], RT) and a["acc"].dt != "f32":
            raise TranslateError("Triton rejects tl.dot_scaled: the accumulator's dtype must be out_dtype")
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
            acc_e = App("tl.zeros", f"[{M}, {N}]", ".f32")
        else:
            acc_e = acc.e
        dts = (f"(dl := {D.ctor(x.dt)}) (dr := {D.ctor(y.dt)})"
               + (f" (dsl := {D.ctor(sx.dt)})" if isinstance(sx, RT) else "")
               + (f" (dsr := {D.ctor(sy.dt)})" if isinstance(sy, RT) else ""))
        return self.prog_tensor(App("tl.dot_scaled", Lit(cfg), M, N, K, Lit(dts), x.e, Lit(opt(sx)), y.e, Lit(opt(sy)),
                                    acc_e), "f32", [M, N], prod=True)

    def tl_static_assert(self, n, env, first):
        a = self.args(n, env, ["cond", "msg"])
        c = a["cond"]
        if isinstance(c, Py):
            t = self.truth(c)
            if t.known:
                if not t.v:
                    self.act(App("tl.static_assert", "false"))
                return NONE
            self.act(App("tl.static_assert", bool_lean(t)))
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
        self.no_kw(n)
        return self.eval(n.args[0], env)

    def tl_assume(self, n, env, first):
        a = self.args(n, env, ["cond"])
        c = a["cond"]
        if isinstance(c, Py):
            raise TranslateError("tl.assume of a Python value")
        self.act(App("tl.assume", c.e))
        return NONE


TL_MODULES = ("tl", "triton.language", "tl.math", "triton.language.math", "tl.extra.cuda.libdevice")
# triton/language/math.py's functions (3.8.0), re-exported as `tl.<name>`
MATH_ALIASES = {"umulhi", "exp", "exp2", "log", "log2", "cos", "sin", "sqrt", "sqrt_rn", "rsqrt", "abs", "fdiv",
                "div_rn", "erf", "floor", "ceil", "fma"}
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


def added_to(l, name):
    """When statement `l` is an addition with `name` as one operand (`tl.add`/`tl.addc`, bound or a block's last
    statement), the other operand; else None."""
    r = getattr(l, "rhs", None)
    if isinstance(l, Line) and l.kind in ("bind", "tail") and head(r) in ("tl.add", "tl.addc") and len(r.args) == 2:
        a, b = (str(x).strip().strip("()") for x in r.args)
        if a == name:
            return r.args[1]
        if b == name:
            return r.args[0]
    return None


def combine_dots(lines, cands):
    """Triton's combine pass (`CombineDotAddPattern`) on the translation: a dot marked as a candidate (zero
    accumulator, maxImpreciseAcc 0) whose result has exactly one use, that use an addition (`tl.add`/`tl.addc`),
    becomes `tl.dot_add cfg a b other` at the addition. Uses are counted in the binding's scope (until the block
    ends or the name is bound again). A case this cannot decide (added on some paths only, a pure integer `+`, a dead
    extra use the canonicaliser would drop) stops the translation instead of guessing."""
    lines = list(lines)
    for k, (cfg, xa, xb) in enumerate(cands):
        idx = next((i for i, l in enumerate(lines) if isinstance(l, Line) and l.tags.get("dotc") == k), None)
        if idx is None:
            continue
        lines[idx] = lines[idx].with_(dotc=None)
        name = lines[idx].name if lines[idx].kind == "bind" else None
        if name is None:
            raise TranslateError("dot-add combine: unbound dot")
        uses = _scope_uses(lines, idx, name)
        if len(uses) > 1:
            # added to on some paths only (e.g. in one arm of a runtime `if`): Triton folds it when its canonicaliser
            # removes the other uses (a branch whose condition folds, such as `x % 1 == 0`), which the translator
            # cannot decide in general
            for j in uses:
                if added_to(lines[j], name) is not None:
                    raise TranslateError(f"dot-add combine: `{name}` is added on some paths only; whether Triton "
                                         "folds the addition into the dot depends on its canonicaliser")
        if len(uses) != 1:
            for j in set(uses):
                b = _bound(lines[j])
                if b and _uses(b, "\n".join(_code(x) for x in lines[j + 1:])) == 0 and \
                        not re.search(r"tl\.(load|store|atomic|desc_)", lines[j]):
                    raise TranslateError(f"dot-add combine: `{name}` has a dead use the canonicaliser would drop")
            continue
        j = uses[0]
        other = added_to(lines[j], name)
        if other is not None:
            # the fused dot at the addition (where the pass rebuilds it)
            lines[j] = lines[j].with_(rhs=App("tl.dot_add", Lit(cfg), Lit(xa), Lit(xb), Lit(par(str(other)))))
            del lines[idx]
            continue
        if re.search(r"(?<![\w.'])" + re.escape(name) + r"(?![\w'])\s*\+|\+\s*\(?" + re.escape(name) + r"(?![\w'])",
                     _code(lines[j])):
            raise TranslateError(f"dot-add combine: `{name}` feeds an addition the translator does not bind")
    return lines


def _idents(e):
    return set(re.findall(r"(?<![\w.'])([A-Za-z_][\w']*)", e)) - {"bc", "Tensor", "F32", "F16", "BF16", "fun"}


def fuse_muls(lines, alts):
    """At each addition marked `mula` (k, a): `tl.mul_add p q c` for the product `let m ← tl.mul p q` marked `mulc` k
    (each such addition fused or not, independently: LLVM's contraction), when every use of `m` in its scope is such
    an addition (e.g. one per arm of a symbolic constexpr `if`) and `p`, `q` mean the same there; the `tl.mul` line
    goes. Otherwise every marked addition of `m` is `alts[a]` (`tl.addc m c`) as before."""
    lines = list(lines)
    sites = {}
    for i, l in enumerate(lines):
        for k, a in getattr(l, "tags", {}).get("mula", []):
            sites.setdefault(k, []).append((i, a))
    drop = set()
    for k, adds in sites.items():
        j = next((t for t, l in enumerate(lines) if getattr(l, "tags", {}).get("mulc") == k), None)
        idxs = sorted(i for i, _ in adds)
        ok = j is not None and all(j < i for i in idxs)
        if ok:
            name = lines[j].name if lines[j].kind == "bind" else None
            mul = lines[j].rhs if head(lines[j].rhs) == "tl.mul" else None
            frees = _idents(" ".join(str(a) for a in mul.args)) if mul is not None else set()
            ok = name is not None and mul is not None and sorted(set(_scope_uses(lines, j, name))) == idxs and \
                len(_scope_uses(lines, j, name)) == len(idxs)
            for i in idxs if ok else []:
                for t in range(j + 1, i):
                    c = _code(lines[t])
                    if (_bound(lines[t]) in frees and _cont_end(lines, t) < i) or any(re.search(r"fun [^=]*(?<![\w.'])" + re.escape(f) +
                                                                  r"(?![\w'])[^=]*=>", c) for f in frees):
                        ok = False
        for i, a in adds:
            if not ok:
                if head(lines[i].rhs) != "tl.mul_add":
                    raise TranslateError("mul fusion: unexpected addition line: " + lines[i].strip()[:200])
                lines[i] = lines[i].with_(rhs=alts[a])
        if ok:
            if lines[j].ev:
                # traced: the product stays where the source computes it (TTIR's `arith.mulf` is there; LLVM contracts
                # it with the addition later), so a comment marks its place and the additions report only their add
                lines[j] = Line(lines[j].ind, "mark", ev=" --@ev @fmulty=" + lines[j].typ.replace(" ", "_"))
                for i in idxs:
                    lines[i] = lines[i].with_(ev=lines[i].ev + " @nofmul")
            else:
                drop.add(j)
    return [l for t, l in enumerate(lines) if t not in drop]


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
