#!/usr/bin/env python3
"""The translator against Triton itself: for a corpus signature with every compile-time value concrete, compare the
operations of the translation (in the order of its text) with the operations of Triton's TTIR for the same
signature (`ASTSource.make_ir`, the front end's output before any optimisation, `tt.call`s inlined).

Compared: every load, store and atomic; every conversion (source dtype, destination dtype, shape); every float
operation that rounds (`+ - * /`, math functions); integer `//` and `%`; float reductions and scans (combine and
dtype); dots. Not compared: exact operations (integer `+ - *`, comparisons, `where`, broadcasts, pointer
arithmetic, constants), which the Lean type checker already pins to their dtypes.

  ttir_check.py [CLAIM...] [-v]

A signature's constexprs that the corpus keeps symbolic get values from the spec's `"ttir"` map, else 64 for block
dimensions and 2 otherwise; Bool constexprs are checked at every combination (all-true and all-false when there
are more than three).
"""
import argparse
import ast
import difflib
import itertools
import json
import os
import re
import sys
import types

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from tvatrans import Translator, TranslateError  # noqa: E402
from tvatrans.translator import lean_name  # noqa: E402
from check import claim_dir  # noqa: E402

# ------------------------------------------------------------------ dtypes
TT = {"f32": "fp32", "f16": "fp16", "bf16": "bf16", "f64": "fp64", "i1": "i1", "i8": "i8", "i16": "i16",
      "i32": "i32", "i64": "i64", "u8": "u8", "u16": "u16", "u32": "u32", "u64": "u64",
      "fp8e4nv": "fp8e4nv", "fp8e5": "fp8e5", "f8e4nv": "fp8e4nv", "f8e5": "fp8e5", "f8e4m3": "fp8e4nv", "f8e5m2": "fp8e5"}
# one spelling for both sides: MLIR types and Lean value types
NORM = {"F32": "f32", "F16": "f16", "BF16": "bf16", "F64": "f64", "I32": "i32", "I64": "i64", "I16": "i16",
        "I8": "i8", "U8": "i8", "U16": "i16", "U32": "i32", "U64": "i64", "Bool": "i1", "I1": "i1",
        ".f32": "f32", ".f16": "f16", ".bf16": "bf16", ".f64": "f64", ".i32": "i32", ".i64": "i64", ".i16": "i16",
        ".i8": "i8", ".u8": "i8", ".u16": "i16", ".u32": "i32", ".u64": "i64", ".i1": "i1",
        ".fp8e4nv": "f8E4M3FN", ".fp8e5": "f8E5M2", "FP8E4": "f8E4M3FN", "FP8E5": "f8E5M2", "F8E5": "f8E5M2",
        "F8E4": "f8E4M3FN", "F8E4NV": "f8E4M3FN", ".f8e5": "f8E5M2", ".f8e4nv": "f8E4M3FN", ".f8e4": "f8E4M3FN",
        "F8E4M3": "f8E4M3FN", "F8E5M2": "f8E5M2"}


def norm(t):
    t = t.strip()
    return NORM.get(t, t)


# ------------------------------------------------------------------ the Triton side
def load_jit(src, extra):
    """The source's @triton.jit functions, without running its top-level code (tests, benchmarks): a module made of
    its imports, function and class definitions and simple assignments, each run on its own."""
    mod = types.ModuleType("ttsrc_" + re.sub(r"\W", "_", os.path.basename(src)))
    mod.__file__ = src
    sys.modules[mod.__name__] = mod
    for path in list(extra) + [src]:
        tree = ast.parse(open(path).read(), path)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign,
                                 ast.AnnAssign)):
                code = compile(ast.Module([node], []), path, "exec")
                try:
                    exec(code, mod.__dict__)
                except Exception:
                    pass
    return mod


def ttir(fn, signature, constexprs):
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from triton._C.libtriton import ir
    target = GPUTarget("cuda", 90, 32)
    backend = triton.compiler.make_backend(target)
    opts = backend.parse_options({"debug": False, "sanitize_overflow": False})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    mod = src.make_ir(target, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx)
    return str(mod)


def zero_acc_dots(text):
    """The additions of a TTIR text with an operand that is the result of a `tt.dot` whose accumulator is a zero
    constant: the additions Triton's combine pass may fold into the dot."""
    zeros = set(re.findall(r"(%[\w.$-]+) = arith\.constant dense<(?:0\.000000e\+00|0)>", text))
    dots = {m.group(1) for m in re.finditer(r"(%[\w.$-]+) = tt\.dot %[\w.$-]+, %[\w.$-]+, (%[\w.$-]+)", text)
            if m.group(2) in zeros}
    return sum(1 for m in re.finditer(r"= arith\.add[fi] (%[\w.$-]+), (%[\w.$-]+)", text)
               if m.group(1) in dots or m.group(2) in dots)


def combined_dots(fn, signature, constexprs):
    """How many dots Triton's combine pass folds an addition into (`add(d, dot(a, b, 0))` -> `dot(a, b, d)`): the
    zero-accumulator dots after make_ttir's inliner and canonicaliser, minus those left after its combine pass."""
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from triton._C.libtriton import ir, passes
    target = GPUTarget("cuda", 90, 32)
    backend = triton.compiler.make_backend(target)
    opts = backend.parse_options({"debug": False, "sanitize_overflow": False})
    ctx = ir.context()
    ir.load_dialects(ctx)
    backend.load_dialects(ctx)
    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    mod = src.make_ir(target, opts, backend.get_codegen_implementation(opts), backend.get_module_map(), ctx)
    pm = ir.pass_manager(mod.context)
    passes.common.add_inliner(pm)
    passes.common.add_canonicalizer(pm)
    pm.run(mod, "make_ttir")
    before = zero_acc_dots(str(mod))
    pm = ir.pass_manager(mod.context)
    passes.ttir.add_combine(pm)
    pm.run(mod, "make_ttir")
    return before - zero_acc_dots(str(mod))


def live_dot_adds(lean):
    """The translation's `tl.dot_add`s outside loops that run zero times by their literal bounds (`range(64, 64, 64)`):
    Triton's canonicaliser deletes such a loop before its combine pass, so a dot in it is never folded (nor run). A
    loop body lifted into its own def (a piece) is dead when only such loops call it."""
    zero = re.compile(r"tl\.forRange \(IntV\.ofInt (-?\d+) : \w+\) \(IntV\.ofInt (-?\d+) : \w+\) "
                      r"\(IntV\.ofInt (-?\d+) : \w+\)")
    defs, cur = {}, None
    for line in lean.splitlines():
        m = re.match(r"def (\S+)", line)
        if m:
            cur = m.group(1)
            defs[cur] = []
        defs.setdefault(cur, []).append(line)

    def is_zero(line):
        m = zero.search(line)
        if not m:
            return False
        lo, hi, st = (int(g) for g in m.groups())
        return (st > 0 and lo >= hi) or (st < 0 and lo <= hi)

    def live_lines(lines):
        """(lines outside zero-trip loop bodies, the zero-trip loop lines)"""
        live, dead, skip = [], [], None
        for line in lines:
            ind = len(line) - len(line.lstrip())
            if skip is not None:
                if ind > skip:
                    dead.append(line)
                    continue
                skip = None
            if is_zero(line):
                skip = ind
                dead.append(line)
                continue
            live.append(line)
        return live, dead

    split = {k: live_lines(v) for k, v in defs.items()}
    pieces = [k for k in defs if k]
    called = lambda lines: {p for p in pieces for ln in lines if re.search(r"(?<![\w.])" + re.escape(p) + r"\b", ln)
                            and not ln.startswith("def ")}
    # pieces reachable from the live code of the last def (the kernel) through live lines only
    roots = [k for k in defs if k][-1:] if defs else []
    seen, todo = set(roots), list(roots)
    while todo:
        k = todo.pop()
        for p in called(split[k][0]):
            if p not in seen:
                seen.add(p)
                todo.append(p)
    if None in defs:
        seen.add(None)
    return sum(ln.count("tl.dot_add ") for k in seen for ln in split[k][0])


USE_STYLE = True  # check the translation in the corpus's forms (the text that becomes the claim's model)
LIB_CALLS = {"sigmoid", "rand", "randn", "randint", "randint4x", "softmax", "sort"}  # library ops the model names whole
CONV = {"arith.extsi", "arith.extui", "arith.trunci", "arith.sitofp", "arith.uitofp", "arith.fptosi",
        "arith.fptoui", "arith.extf", "arith.truncf", "tt.fp_to_fp"}
FLOAT = {"arith.addf": "fadd", "arith.subf": "fsub", "arith.mulf": "fmul", "arith.divf": "fdiv",
         "arith.negf": "fneg", "arith.maxnumf": "fmax", "arith.maximumf": "fmax", "arith.minnumf": "fmin",
         "arith.minimumf": "fmin", "tt.precise_divf": "fdiv_rn", "tt.precise_sqrt": "sqrt_rn"}
MEM = {"tt.load": "load", "tt.store": "store", "tt.atomic_rmw": "atomic", "tt.atomic_cas": "atomic_cas",
       "tt.descriptor_load": "dload", "tt.descriptor_store": "dstore", "tt.descriptor_reduce": "datomic"}


def shape_of(t):
    """`tensor<64x32xf32>` -> ('64x32', 'f32'); `f32` -> ('', 'f32'); pointers -> their element."""
    t = t.strip()
    m = re.match(r"tensor<((?:\d+x)*)(.*)>$", t)
    shape, el = (m.group(1)[:-1], m.group(2)) if m else ("", t)
    pm = re.match(r"!tt\.ptr<([^,>]+)", el)
    if pm:
        el = pm.group(1)
    return shape, el


def func_bodies(text):
    """{function name: its body lines}."""
    funcs, cur, depth = {}, None, 0
    for line in text.splitlines():
        m = re.match(r"\s*tt\.func (?:public |private )?@([\w.$\"-]+|\"[^\"]+\")\(", line)
        if m and cur is None:
            cur = m.group(1).strip('"')
            funcs[cur] = []
            depth = line.count("{") - line.count("}")
            continue
        if cur is not None:
            depth += line.count("{") - line.count("}")
            if depth <= 0:
                cur = None
                continue
            funcs[cur].append(line)
    return funcs


def unreachable_blocks(lines):
    """The function's blocks (`^bbN:` at the function's top level) not reachable from its entry block through
    `cf.br` / `cf.cond_br`: code after an early `return`, which Triton still emits (the first such block has no
    predecessors, the blocks it branches to do). They never run: no events."""
    succ, cur, depth = {"entry": set()}, "entry", 0
    for raw in lines:
        line = re.sub(r"\s*loc\(.*$", "", raw).strip()
        mb = re.match(r"\^(bb\d+)", line)
        if mb and depth == 0:
            cur = mb.group(1)
            succ.setdefault(cur, set())
            continue
        if depth == 0 and re.match(r"cf\.(cond_)?br\b", line):
            succ[cur].update(re.findall(r"\^(bb\d+)", line))
        depth += line.endswith("{") - line.startswith("}")
    seen, todo = {"entry"}, ["entry"]
    while todo:
        for t in succ.get(todo.pop(), ()):
            if t not in seen:
                seen.add(t)
                todo.append(t)
    return set(succ) - seen


def ttir_events(text, entry):
    funcs = func_bodies(text)

    def ops_in(line, depth=0):
        """The arith/math operations of a line, through calls (a reduction's combine function)."""
        mm = re.search(r"= (arith\.\w+|math\.\w+)", line)
        if mm:
            return [mm.group(1)]
        mc = re.search(r"tt\.call @([\w.$-]+|\"[^\"]+\")", line)
        if mc and depth < 5:
            callee = mc.group(1).strip('"')
            return [o for l in funcs.get(callee, []) for o in ops_in(l, depth + 1)]
        return []

    consts = set()
    fconst = {}

    def exact_in(text, dst):
        """Whether the TTIR float constant `text` is exactly representable in `dst`."""
        import struct
        try:
            v = float.fromhex(text) if text.startswith("0x") and False else float(text)
        except ValueError:
            return False
        if v != v:
            return False
        if v in (float("inf"), float("-inf")) or v == 0:
            return True
        if dst in ("f32", "f64"):
            return struct.unpack("<f", struct.pack("<f", v))[0] == v
        if dst == "f16":
            try:
                return struct.unpack("<e", struct.pack("<e", v))[0] == v
            except OverflowError:
                return False
        if dst == "bf16":
            b = struct.unpack("<I", struct.pack("<f", v))[0]
            return b & 0xFFFF == 0 and struct.unpack("<f", struct.pack("<f", v))[0] == v
        return False

    class DotMark:
        """A dot's event while its position is open: Triton's combine pass rebuilds a zero-accumulator dot whose only
        use is an addition at that addition (`add(d, dot(a, b, 0))` -> `dot(a, b, d)`), so its event moves there."""
        def __init__(self, prec="ieee"):
            self.prec = prec

    zeros = set()

    def walk(name, out, stack=()):
        lines = funcs[name]
        body = "\n".join(lines)
        open_dots = {}  # result name -> its DotMark, for a foldable dot (zero accumulator, exactly one use)
        dead = unreachable_blocks(lines)
        # integer constants by SSA name, kept in textual order: MLIR reuses a name in sibling regions (`%3` a constant
        # in one arm, a call in the other), so a use sees the definition last printed before it
        iconsts = {}
        i = 0
        regions = []
        while i < len(lines):
            line = re.sub(r"\s*loc\(.*$", "", lines[i]).strip()
            i += 1
            mb = re.match(r"\^(bb\d+)", line)
            if mb and mb.group(1) in dead:
                # an unreachable block (code after an early `return`, which Triton still emits): never runs, no events
                depth = 0
                while i < len(lines):
                    nxt = re.sub(r"\s*loc\(.*$", "", lines[i]).strip()
                    if depth == 0 and (nxt.startswith("}") or nxt.startswith("^bb")):
                        break
                    depth += nxt.endswith("{") - nxt.startswith("}")
                    i += 1
                continue
            if line.startswith("}"):
                # `}` closes a region; `} else {` / `} do {` close one and open the next of the same op
                kind = regions.pop() if regions else None
                if line.endswith("{"):
                    regions.append(kind if kind != "loop" or "do {" not in line else "loop")
                    if kind == "loop" and "do {" in line:
                        regions[-1] = "loop"
                elif kind == "loop":
                    out.append(("end",))
                continue
            md_ = re.match(r"(%[\w.$-]+) = (.*)", line)
            if md_:
                mc = re.match(r"arith\.constant (-?\d+) : i(?:32|64)\b", md_.group(2))
                mcast = re.match(r"arith\.(?:bitcast|extsi) (%[\w.$-]+) : i\d+ to i(?:32|64)\b", md_.group(2))
                if mc:
                    iconsts[md_.group(1)] = int(mc.group(1))
                elif mcast and mcast.group(1) in iconsts:
                    iconsts[md_.group(1)] = iconsts[mcast.group(1)]
                else:
                    iconsts.pop(md_.group(1), None)
            mf = re.search(r"scf\.for %[\w.$-]+ = (%[\w.$-]+) to (%[\w.$-]+) step (%[\w.$-]+)", line)
            if mf and line.endswith("{") and all(g in iconsts for g in mf.groups()) and iconsts[mf.group(3)] > 0:
                # constant bounds: make_ttir's canonicaliser inlines a loop of one iteration (no loop events) and
                # deletes one of none (no events at all), as the translation does (`trivial_loop`)
                lo_, hi_, st_ = (iconsts[g] for g in mf.groups())
                trips = len(range(lo_, hi_, st_))
                if trips == 0:
                    depth = 1
                    while i < len(lines) and depth > 0:
                        nxt = re.sub(r"\s*loc\(.*$", "", lines[i]).strip()
                        depth += nxt.endswith("{") - nxt.startswith("}")
                        i += 1
                    continue
                if trips == 1:
                    regions.append("inline")
                    continue
            if line.endswith("{") and not re.search(r'"?tt\.(reduce|scan)"?', line):
                regions.append("loop" if re.search(r"\bscf\.(for|while)\b", line) else "other")
                if regions[-1] == "loop":
                    out.append(("loop",))
            m = re.match(r'(?:%[^=]+= )?"?([a-z_]+\.[a-z_0-9.]+)"?', line)
            if not m:
                continue
            op = m.group(1)
            if op in ("arith.addf", "arith.addi") and open_dots:
                ma = re.match(r"(%[\w.$-]+) = arith\.add[fi] (%[\w.$-]+), (%[\w.$-]+)", line)
                for operand in (ma.group(2), ma.group(3)) if ma else ():
                    mk = open_dots.pop(operand, None)
                    if mk is not None:
                        out.remove(mk)  # removes this very object (DotMark has identity equality)
                        out.append(mk)
                        break
            if op == "arith.constant":
                if re.search(r"arith\.constant dense<(?:0\.000000e\+00|0)>", line):
                    zeros.add((name, line.split(" = ")[0].strip()))
                consts.add((name, line.split(" = ")[0].strip()))
                mv = re.search(r"arith\.constant (?:dense<)?([-+0-9.eEinfa-fx]+)>? : (?:tensor<[^>]*x)?(f32|f64)", line)
                if mv:
                    fconst[(name, line.split(" = ")[0].strip())] = mv.group(1)
                continue
            if op == "tt.call":
                callee = re.search(r"@([\w.$-]+|\"[^\"]+\")", line).group(1).strip('"')
                base = re.sub(r"__.*$", "", callee.split(".")[-1])
                if base in LIB_CALLS and ".language." in callee:
                    out.append(("lib", base))
                elif callee not in stack:
                    walk(callee, out, stack + (name,))
                continue
            if op in ("tt.reduce", "tt.scan"):
                # the combine region: the next lines up to its `tt.reduce.return`/`tt.scan.return`
                comb, j = [], i
                while j < len(lines) and (op + ".return") not in lines[j]:
                    comb.extend(ops_in(lines[j]))
                    j += 1
                i = j + 1
                tail = lines[j + 1] if j + 1 < len(lines) else ""
                tys = re.findall(r"tensor<[^>]*>|\b[fi]\d+\b|bf16", tail)
                el = shape_of(tys[0])[1] if tys else "?"
                # the axis and the input's shape: the translation states both (`red=` in its trace)
                ax_m = re.search(r"axis = (\d+)", line)
                red = f"{ax_m.group(1) if ax_m else '?'}:{shape_of(tys[0])[0] if tys else '?'}"
                if "arith.select" in comb or any(c.endswith("f") or c.startswith("math.") or c in ("arith.maxnumf", "arith.maximumf",
                                                                         "arith.minnumf", "arith.minimumf")
                       for c in comb):
                    kind = "arg" if "arith.select" in comb else "add" if "arith.addf" in comb else "max" if any("max" in c for c in comb) else \
                        "min" if any("min" in c for c in comb) else "+".join(comb)
                    out.append(("scan" if op == "tt.scan" else "reduce", kind, el, red))
                elif op == "tt.scan" and comb == ["arith.addi"]:
                    # an integer prefix sum (`tl.icumsum`): exact, but its axis and shape are still compared
                    out.append(("scan", "iadd", el, red))
                continue
            ty = line.rsplit(" : ", 1)[-1] if " : " in line else ""
            if op in CONV:
                a, _, b = ty.partition(" to ") if " to " in ty else ty.partition(" -> ")
                sa, ea = shape_of(a)
                sb, eb = shape_of(b)
                operand = re.search(op.replace(".", r"\.") + r" (%[\w#]+)", line)
                key = operand and (name, operand.group(1))
                const = operand and key in consts and op in ("arith.extsi", "arith.extui") or \
                    (operand and key in fconst and op in ("arith.truncf", "arith.extf", "tt.fp_to_fp")
                     and exact_in(fconst[key], norm(eb)))
                # an integer constant widened (a loop bound, …): exact; the model may write the constant in the wider
                # type directly, so the event is optional
                out.append(("conv?" if const else "conv", norm(ea), norm(eb), sb))
            elif op == "tt.bitcast" and "ptr" not in ty:
                # a bit cast between same-width dtypes (`bitcast=True`); pointer casts are not events
                a_t, _, b_t = ty.partition(" -> ")
                sa, ea = shape_of(a_t)
                sb, eb = shape_of(b_t)
                out.append(("bitcast", norm(ea), norm(eb), sb))
            elif op in FLOAT:
                s, e = shape_of(ty.split(",")[-1])
                out.append((FLOAT[op], e, s))
            elif op.startswith("math."):
                s, e = shape_of(ty.split(",")[-1])
                out.append(("math", op[5:], e, s))
            elif op in ("arith.divsi", "arith.remsi", "arith.divui", "arith.remui"):
                s, e = shape_of(ty)
                out.append(("idiv" if "div" in op else "irem", s))
            elif op in MEM:
                ptr_t = ty.split(",")[0] if ty else ""
                s, e = shape_of(ptr_t) if op != "tt.descriptor_load" else shape_of(ty.split("->")[-1])
                out.append((MEM[op],) if op in ("tt.store", "tt.descriptor_store", "tt.atomic_rmw", "tt.atomic_cas",
                                                "tt.descriptor_reduce") else (MEM[op], norm(e), s))
            elif op in ("arith.shrsi", "arith.shrui", "arith.shli"):
                out.append(("shift",))
            elif op == "tt.dot":
                md = re.match(r"(%[\w.$-]+) = tt\.dot %[\w.$-]+, %[\w.$-]+, (%[\w.$-]+)", line)
                # the input precision (`inputPrecision = …`, absent for IEEE: the enum's default)
                mp = re.search(r"inputPrecision = (\w+)", line)
                mk = DotMark(mp.group(1).lower() if mp else "ieee")
                out.append(mk)
                if md and (name, md.group(2)) in zeros and not re.search(r"maxNumImpreciseAcc = [1-9]", line):
                    res = md.group(1)
                    if len(re.findall(re.escape(res) + r"(?![\w.$-])", body)) == 2:  # its definition and one use
                        open_dots[res] = mk
            elif op == "tt.dot_scaled":
                out.append(("dot_scaled",))
            elif op in ("tt.histogram",):
                out.append(("histogram",))
        return out

    evs = walk(entry, [])
    return [("dot", e.prec) if isinstance(e, DotMark) else e for e in evs]


# ------------------------------------------------------------------ the translation side
LEAN_FLOAT = {"tl.add": ["fadd"], "tl.addc": ["fadd"], "tl.sub": ["fsub"], "tl.subc": ["fsub"], "tl.mul": ["fmul"],
              "tl.div": ["fdiv"], "tl.mul_add": ["fmul", "fadd"], "tl.neg": ["fneg"], "tl.maximum": ["fmax"],
              "tl.minimum": ["fmin"], "tl.div_rn": ["fdiv_rn"],
              "tl.sqrt_rn": ["sqrt_rn"]}
LEAN_MATH = {"tl.exp": "exp", "tl.log": "log", "tl.sqrt": "sqrt", "tl.exp2": "exp2", "tl.log2": "log2",
             "tl.rsqrt": "rsqrt", "tl.sin": "sin", "tl.cos": "cos", "tl.abs": "absf", "tl.fabs": "absf",
             "tl.erf": "erf", "tl.floor": "floor", "tl.ceil": "ceil", "tl.fma": "fma", "tl.tanh": "tanh"}


def lean_type(t):
    t = t.strip()
    m = re.match(r"Tensor \[([^\]]*)\] \(?([^()]*?)\)?$", t)
    if m:
        dims = [d.strip() for d in m.group(1).split(",") if d.strip()]
        el = m.group(2).strip()
        pm = re.match(r"Ptr (\.\w+)", el)
        return "x".join(dims), norm(pm.group(1) if pm else el)
    pm = re.match(r"\(?Ptr (\.\w+)\)?", t)
    return "", norm(pm.group(1) if pm else t)


def split_defs(text):
    """{name: lines} of the definitions of a translation (its pieces and the kernel), and the kernel's name (the
    last definition)."""
    defs, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"def (\S+)", line)
        if m:
            cur = m.group(1)
            defs[cur] = []
        elif cur is not None:
            defs[cur].append(line)
    return defs, cur


def lean_events(text):
    """The events of a translation in execution order: a piece's (a lifted loop body's) events where the loop calls
    it."""
    defs, main = split_defs(text)
    if main is None:
        return lean_events_lines(text.splitlines(), {}, {})
    return lean_events_lines(defs[main], defs, set())


def lean_events_lines(lines, defs, active):
    out = []
    for line in lines:
        out.extend(line_events(line))
        for name in re.findall(r"\((\S+_L\d+(?:_cond)?(?:_\d+)?)[ )]", line.partition(" --@ev")[0]):
            if name in defs and name not in active:
                out.extend(lean_events_lines(defs[name], defs, active | {name}))
    return out


def line_events(line):
    out = []
    # `tl.randint` is pure in the model (no binding of its own): each occurrence in a line's code is the library call
    # Triton makes there, before the line's own operation
    code = line.split(" --", 1)[0]
    out.extend(("lib", "randint") for _ in re.findall(r"(?<![\w.])tl\.randint\b", code))
    for line in [line]:
        if "--@ev" not in line:
            continue
        body, _, tag = line.partition(" --@ev")
        src = re.search(r"src=(\S+)", tag)
        rt = re.search(r"red=(\S+)", tag)
        rtag = rt.group(1) if rt else "?"  # a reduction without its axis and shape: differs from every TTIR one
        body = body.strip()
        if "@loop" in tag:
            out.append(("loop",))
            continue
        ends = tag.count("@end")
        mo = re.search(r"@op=(\w+)", tag)
        if mo:
            # an operation the translation writes as a pure term (integer `abs`: TTIR's `math.absi`)
            m2 = re.match(r"let \S+ : (.*?) :=", body.strip())
            s_, e_ = lean_type(m2.group(1)) if m2 else (None, None)
            out.append(("math", mo.group(1), e_, s_))
            continue
        fm = re.search(r"@fmulty=(\S+)", tag)
        if fm:
            # the place of a product the translation contracts into a later `tl.mul_add` (translator.fuse_muls)
            s_, e_ = lean_type(fm.group(1).replace("_", " "))
            out.append(("fmul", e_, s_))
            continue
        if "@nop" in tag:
            out.extend([("end",)] * ends)
            continue
        m = re.match(r"let \S+ : (.*?) (?:←|:=) (.*)$", body) or re.match(r"let \S+ ← (.*)$", body)
        if m and m.lastindex == 2:
            typ, prog = m.group(1), m.group(2)
        elif m:
            typ, prog = "", m.group(1)
        else:
            typ, prog = "", body
        prog = prog.lstrip("(")
        head = prog.split()[0]
        s, e = lean_type(typ.split(" × ")[0].lstrip("(")) if typ else (None, None)  # None: not annotated
        if src and "bitcast" in tag.split():
            out.append(("bitcast", norm(src.group(1)), e, s))
        elif src and norm(src.group(1)) == e:
            pass  # a conversion to the same dtype: the identity (ConvRel: the same value, the same bits)
        elif src and e == "i1":
            pass  # to int1 is `x != 0` (Convert/Rel.lean), TTIR's `arith.cmpi ne`: a comparison, not tracked
        elif src:
            # a conversion of an integer literal (`tl.full [..] (IntV.ofInt k : T)`, `Tensor.scalar (..)`): Triton's
            # canonicaliser folds it into the constant (the same value), so the event is optional on this side too
            lit = re.search(r"\((?:tl\.full \[[^\]]*\]|Tensor\.scalar) \(IntV\.of(?:Int|Nat) \(?-?\d+\)? : \w+\)\)\s*$",
                            prog)
            out.append(("conv?" if lit else "conv", norm(src.group(1)), e, s))
        elif head in LEAN_FLOAT:
            out.extend((k, e, s) for k in LEAN_FLOAT[head] if not (k == "fmul" and "@nofmul" in tag))
        elif head in LEAN_MATH:
            out.append(("math", LEAN_MATH[head], e, s))
        elif head in ("tl.idiv", "tl.irem"):
            out.append((head[3:], s))
        elif head in ("tl.load", "tl.load1"):
            out.append(("load", "i8" if e == "i1" else e, s))  # Triton loads int1 through an int8 pointer
        elif head in ("tl.store", "tl.store1"):
            out.append(("store",))
        elif head in ("tl.shl", "tl.ashr", "tl.lshr", "tl.shr"):
            out.append(("shift",))
        elif head.startswith("tl.argmax") or head.startswith("tl.argmin"):
            out.append(("reduce", "arg", e, rtag))
        elif head.startswith("tl.multiple_of") or head.startswith("tl.max_contiguous") or \
                head.startswith("tl.max_constancy"):
            continue  # hints: attributes in TTIR, no operation
        elif head == "tl.reshape_any":
            continue  # a reshape (`tt.reshape {allow_reorder}`): moves no value, not compared
        elif head == "if" and "Shape.bcastOk" in prog:
            continue  # `tl.broadcast_to`'s shape check around `Tensor.broadcastTo`: a broadcast, not compared
        elif head.startswith("tl.atomic"):
            am = re.search(r"atom=(max|min):(f32|f64):(\S*)", tag)
            if am:
                # Triton's float max/min (semantic.atomic_max/min): the value's bits as an integer twice and for the
                # sign bit (a shift), a signed max (min) on the non-negative lanes and an unsigned min (max) on the
                # negative ones, the result's bits back as a float
                it = "i32" if am.group(2) == "f32" else "i64"
                out.extend([("bitcast", am.group(2), it, am.group(3))] * 3 + [("shift",), ("atomic",), ("atomic",),
                                                                             ("bitcast", it, am.group(2), am.group(3))])
            else:
                out.append(("atomic_cas",) if "cas" in head else ("atomic",))
        elif head == "tl.desc_load":
            out.append(("dload", e, s))
        elif head == "tl.desc_store":
            out.append(("dstore",))
        elif head == "tl.desc_atomic":
            out.append(("datomic",))
        elif head in ("tl.sum", "tl.sum1", "tl.sum0", "tl.sumc", "tl.sum1c", "tl.sum0c"):
            out.append(("reduce", "add", e, rtag))
        elif head in ("tl.maxAll", "tl.max1", "tl.max0"):
            out.append(("reduce", "max" if "true" in prog.split()[1:2] or head != "tl.maxAll" and "true" in prog
                        else "min", e, rtag))
        elif head in ("tl.cumsum", "tl.cumsumc"):
            out.append(("scan", "add", e, rtag))
        elif head == "tl.icumsum":
            out.append(("scan", "iadd", e, rtag))
        elif head in ("tl.dot", "tl.dot_add", "tl.dot_bf16"):
            mp = re.search(r"precision := \.(\w+)", prog)
            out.append(("dot", mp.group(1).lower() if mp else None))
            if head == "tl.dot_add":
                out.append(("fadd", "f32", s))
        elif head == "tl.dot_scaled":
            out.append(("dot_scaled",))
        elif head == "tl.histogram":
            out.append(("histogram",))
        elif head in ("tl.sigmoid",):
            out.append(("lib", "sigmoid"))
        elif head == "tl.sort":
            out.append(("lib", "sort"))
        elif head in ("tl.rand",):
            out.append(("lib", "rand"))
        elif head in ("tl.static_assert", "tl.assume"):
            pass
        else:
            out.append(("?", head))
        out.extend([("end",)] * ends)
    return out


def align(a, b):
    """Drop the optional events (`conv?`, a conversion of a constant: TTIR's surviving one, or the translation's of
    a literal, which Triton folds) that the other side does not have where they occur (by a diff of the two
    sequences). Where a required event was left unmatched beside a matched optional twin (no memory operation or loop
    boundary between them), the required one takes the match."""
    norm_ = lambda x: ("conv",) + x[1:] if x[0] == "conv?" else x
    fa, fb = [norm_(x) for x in a], [norm_(x) for x in b]
    ka, kb = [False] * len(a), [False] * len(b)
    sm = difflib.SequenceMatcher(None, [repr(x) for x in fa], [repr(x) for x in fb], autojunk=False)
    for blk in sm.get_matching_blocks():
        for t in range(blk.size):
            ka[blk.a + t] = kb[blk.b + t] = True

    def swap(orig, f, k):
        for j_, x in enumerate(orig):
            if x[0] == "conv?" or k[j_]:
                continue
            for i_ in sorted(range(len(orig)), key=lambda i_: abs(i_ - j_)):
                if orig[i_][0] == "conv?" and k[i_] and f[i_] == f[j_] and \
                        not any(orig[t][0] in BARRIER for t in range(min(i_, j_), max(i_, j_))):
                    k[i_], k[j_] = False, True
                    break
    swap(a, fa, ka)
    swap(b, fb, kb)
    keep_a = [ka[i] or a[i][0] != "conv?" for i in range(len(a))]
    keep_b = [kb[i] or b[i][0] != "conv?" for i in range(len(b))]
    return [x for x, k in zip(fa, keep_a) if k], [x for x, k in zip(fb, keep_b) if k]


BARRIER = {"load", "store", "atomic", "atomic_cas", "dload", "dstore", "datomic", "loop", "end"}


def canon(evs):
    """The events up to reordering of pure operations: the memory operations and loop boundaries in order, and
    between two of them the multiset of the pure operations (conversions, float operations, reductions, …), which
    have no effect and commute (any one may be undefined, but then the whole program is)."""
    out, seg = [], []
    for e in evs:
        if e[0] in BARRIER:
            out.append(tuple(sorted(seg)))
            out.append(e)
            seg = []
        else:
            seg.append(e)
    out.append(tuple(sorted(seg)))
    return out


def segments(evs):
    """[(pure events before the barrier, barrier), …, (pure events at the end, None)]."""
    out, seg = [], []
    for e in evs:
        if e[0] in BARRIER:
            out.append((seg, e))
            seg = []
        else:
            seg.append(e)
    out.append((seg, None))
    return out


def explain(a, b):
    """The first segment where `same_upto_reorder` fails."""
    from collections import Counter
    sa, sb = segments(a), segments(b)
    for i, ((pa, ba), (pb, bb)) in enumerate(zip(sa, sb)):
        req = Counter(x for x in pa if x[0] != "conv?")
        opt = Counter(("conv",) + x[1:] for x in pa if x[0] == "conv?")
        got = Counter(pb)
        if ba != bb or req - got or (got - req) - opt:
            return (f"segment {i} (before {ba} / {bb}): TTIR only {dict(req - got)}; "
                    f"translation only {dict((got - req) - opt)}")
    return f"{len(sa)} vs {len(sb)} segments"


def explain_reorder(a, b):
    """For a `reordered` result: per segment (the pure operations between two memory operations or loop boundaries)
    whose order differs, only the operations that moved, and how many optional constant widenings (`conv?`: an integer
    constant the model writes already widened) the translation does not write. A pure operation reads only its
    operands, so the order of those between the same two memory events cannot change a result."""
    def short(e):
        return ":".join(str(f) for f in e if f is not None)
    out = []
    for i, ((pa, ba), (pb, bb)) in enumerate(zip(segments(a), segments(b))):
        ta = [short(("conv",) + x[1:]) if x[0] == "conv?" else short(x) for x in pa]
        tb = [short(x) for x in pb]
        if ta == tb:
            continue
        sm = difflib.SequenceMatcher(None, ta, tb, autojunk=False)
        moved = [x for tag, i1, i2, j1, j2 in sm.get_opcodes() if tag in ("insert", "replace") for x in tb[j1:j2]]
        dropped = sum(1 for x in pa if x[0] == "conv?") - (len(pb) - (len(pa) - sum(1 for x in pa if x[0] == "conv?")))
        parts = []
        if moved:
            parts.append(f"moved {', '.join(moved)}")
        if dropped > 0:
            parts.append(f"{dropped} optional constant widening(s) not written")
        out.append(f"seg {i} (before {short(ba) if ba else 'end'}): " + "; ".join(parts or ["same operations"]))
    return "; ".join(out)


MEMORY = BARRIER - {"loop", "end"}


def same_upto_hoist(a, b):
    """Weaker than `same_upto_reorder`: the memory operations and loop boundaries equal and in order, and between two
    loop boundaries the same pure operations, which may sit on either side of a memory operation (Triton's
    canonicaliser hoists e.g. a widening out of a `select`, and the translation keeps a contracted product at its
    addition): a pure operation does not touch memory, so where it sits among loads and stores cannot change a
    result. Loop boundaries still bound them (moving an operation into or out of a loop changes how often it runs)."""
    ma, mb = [x for x in a if x[0] in BARRIER], [x for x in b if x[0] in BARRIER]
    if len(ma) != len(mb) or not all(x[0] == y[0] and len(x) == len(y) and all(f is None or f == x[j]
                                                                         for j, f in enumerate(y))
                                     for x, y in zip(ma, mb)):
        return False
    return same_upto_reorder([x for x in a if x[0] not in MEMORY], [x for x in b if x[0] not in MEMORY])


def same_upto_reorder(a, b):
    """The barriers (memory operations, loop boundaries) equal and in order (a translation field left empty matches
    anything), and between two barriers the translation's pure operations are the TTIR's required ones plus some of
    its optional ones (`conv?`), in any order."""
    from collections import Counter
    sa, sb = segments(a), segments(b)
    if len(sa) != len(sb):
        return False
    for (pa, ba), (pb, bb) in zip(sa, sb):
        if (ba is None) != (bb is None):
            return False
        if ba is not None and not (ba[0] == bb[0] and len(ba) == len(bb)
                                   and all(f is None or f == ba[j] for j, f in enumerate(bb))):
            return False
        req = Counter(x for x in pa if x[0] != "conv?")
        opt = Counter(("conv",) + x[1:] for x in pa if x[0] == "conv?")
        got = Counter(pb)
        # a Lean event with empty fields matches the TTIR event of its kind
        for x in list(got):
            if any(f is None for f in x[1:]) and x not in req:
                cands = [y for y in req if y[0] == x[0] and len(y) == len(x) and req[y] > 0
                         and all(f is None or f == y[j] for j, f in enumerate(x))]
                if cands:
                    n = got.pop(x)
                    got[cands[0]] += n
        if req - got:
            return False
        if (got - req) - opt:
            return False
    return True


def fill(a, b):
    """A translation event without a type annotation (`let x ← p`) takes its fields from the TTIR event at the same
    position when its kind matches: only the kind is compared there."""
    out = list(b)
    for i, (x, y) in enumerate(zip(a, b)):
        if x[0] == y[0] and len(x) == len(y) and all(f is None or f == x[j] for j, f in enumerate(y)):
            out[i] = x
    return out


# ------------------------------------------------------------------ symbolic translations (tl.staticRange)
class LeanEvalError(Exception):
    pass


LEAN_TOK = re.compile(r"\s*(?:(\d+)|(«[^»]*»|[A-Za-z_][\w'.]*)|(≤|≥|≠|¬|∧|∨|ℤ|ℕ|↑|[-+*/%^()<>=:,]))")


def lean_eval(text, env):
    """The value, at `env` ({Lean name: int or bool}), of a compile-time Lean term of a translation: an `Int`/`Nat`
    expression or a condition over the symbolic constexprs and `tl.staticRange` variables (`(x : ℤ)`, `+ - * / % ^`,
    `tl.py.floordiv/mod/cdiv`, comparisons, `¬ ∧ ∨`, `decide`, `if … then … else …`), with Lean's meaning (`Nat`
    subtraction truncates, `/` and `%` on `Int` are Euclidean). Anything else raises LeanEvalError."""
    toks, i = [], 0
    while i < len(text):
        if text[i:].strip() == "":
            break
        m = LEAN_TOK.match(text, i)
        if not m or m.end() == i:
            raise LeanEvalError(f"token at {text[i:i + 20]!r}")
        toks.append(m.group(1) or m.group(2) or m.group(3))
        i = m.end()
    pos = [0]
    NAT, INT, BOOL = "Nat", "Int", "Bool"

    def peek():
        return toks[pos[0]] if pos[0] < len(toks) else None

    def take(t=None):
        x = peek()
        if x is None or (t is not None and x != t):
            raise LeanEvalError(f"expected {t!r}, got {x!r} in {text!r}")
        pos[0] += 1
        return x

    def typ(a, b):
        return a[1] if a[1] is not None else b[1]

    def arith(op, a, b):
        x, y, t = a[0], b[0], typ(a, b)
        if isinstance(x, bool) or isinstance(y, bool):
            raise LeanEvalError(f"arithmetic on a Bool in {text!r}")
        if op == "+":
            r = x + y
        elif op == "-":
            r = x - y
            if t == NAT and r < 0:
                r = 0
        elif op == "*":
            r = x * y
        elif op in ("/", "%"):
            q = 0 if y == 0 else (x // y if y > 0 else -(x // -y))  # Euclidean (Nat: floor)
            r = q if op == "/" else x - y * q
        elif op == "^":
            if y < 0:
                raise LeanEvalError("negative exponent")
            r = x ** y
        return (r, t)

    def atom():
        t = peek()
        if t == "(":
            take("(")
            v = expr()
            if peek() == ":":
                take(":")
                ty = take()
                if ty not in ("ℤ", "ℕ", "Int", "Nat"):
                    raise LeanEvalError(f"type {ty}")
                take(")")
                if v[1] == BOOL:
                    raise LeanEvalError("a Bool as a number")
                if ty in ("ℕ", "Nat") and v[0] < 0:
                    raise LeanEvalError("a negative Int as a Nat")
                return (v[0], NAT if ty in ("ℕ", "Nat") else INT)
            take(")")
            return v
        if t is not None and t.isdigit():
            take()
            return (int(t), None)
        if t in ("true", "True"):
            take()
            return (True, BOOL)
        if t in ("false", "False"):
            take()
            return (False, BOOL)
        if t is not None and (t[0].isalpha() or t[0] in "_«"):
            take()
            if t in env:
                v = env[t]
                return (v, BOOL if isinstance(v, bool) else env.get(("type", t)))
            raise LeanEvalError(f"unknown name {t} in {text!r}")
        raise LeanEvalError(f"unexpected {t!r} in {text!r}")

    def app():
        t = peek()
        if t in ("tl.py.floordiv", "tl.py.mod", "tl.py.cdiv"):
            take()
            x, y = atom(), atom()
            a, b = x[0], y[0]
            if t == "tl.py.cdiv":
                a = a + (b - 1)
            q = 0 if b == 0 else a // b  # Int.fdiv: floor (x / 0 = 0)
            return (q if t != "tl.py.mod" else (a if b == 0 else a - b * q), INT)
        if t == "decide":
            take()
            return atom()
        if t == "↑":
            take()
            v = atom()
            return (v[0], INT)
        return atom()

    def unary():
        if peek() == "-":
            take()
            v = power()
            return (-v[0], v[1] if v[1] != NAT else INT)
        return power()

    def power():
        b = app()
        if peek() == "^":
            take()
            e = unary()
            return arith("^", b, e)
        return b

    def mul():
        v = unary()
        while peek() in ("*", "/", "%"):
            op = take()
            v = arith(op, v, unary())
        return v

    def add():
        v = mul()
        while peek() in ("+", "-"):
            op = take()
            v = arith(op, v, mul())
        return v

    def cmp():
        v = add()
        if peek() in ("<", ">", "≤", "≥", "=", "≠"):
            op = take()
            w = add()
            x, y = v[0], w[0]
            r = {"<": lambda: x < y, ">": lambda: x > y, "≤": lambda: x <= y, "≥": lambda: x >= y,
                 "=": lambda: x == y, "≠": lambda: x != y}[op]()
            return (r, BOOL)
        return v

    def neg():
        if peek() == "¬":
            take()
            v = neg()
            return (not v[0], BOOL)
        return cmp()

    def conj():
        v = neg()
        if peek() == "∧":
            take()
            w = conj()
            return (bool(v[0]) and bool(w[0]), BOOL)
        return v

    def disj():
        v = conj()
        if peek() == "∨":
            take()
            w = disj()
            return (bool(v[0]) or bool(w[0]), BOOL)
        return v

    def expr():
        if peek() == "if":
            take()
            c = expr()
            take("then")
            a = expr()
            take("else")
            b = expr()
            return a if c[0] else b
        return disj()

    v = expr()
    if pos[0] != len(toks):
        raise LeanEvalError(f"trailing {toks[pos[0]:]} in {text!r}")
    return v[0]


def lean_subst(line, env):
    """`line` with each name of `env` written as its value, and each `Tensor [dims]` dimension evaluated: the text
    a translation at those values would have."""
    code, sep, tag = line.partition(" --@ev")
    for k, v in env.items():
        if isinstance(k, tuple):
            continue
        lit = ("true" if v else "false") if isinstance(v, bool) else (str(v) if v >= 0 else f"({v})")
        code = re.sub(r"(?<![\w.'])" + re.escape(k) + r"(?![\w'])", lit, code)

    def dims(m):
        out = []
        for d in m.group(1).split(","):
            d = d.strip()
            try:
                out.append(str(lean_eval(d, {})) if d and not d.isdigit() else d)
            except LeanEvalError:
                out.append(d)
        return "Tensor [" + ", ".join(out) + "]"
    code = re.sub(r"Tensor \[([^\[\]]*)\]", dims, code)
    return code + sep + tag


def unroll(text, env):
    """The lines of a translation (pieces inlined) as Triton compiles it at `env` (the symbolic constexprs' values):
    each `tl.staticRange` loop replaced by its copies (its body at each value of Python's range), each compile-time
    `if` by the branch the values choose, every name of `env` written as its value. A translation without those two
    constructs gives its lines, pieces after the line that calls them (`lean_events`)."""
    defs, main = split_defs(text)
    ind = lambda l: len(l) - len(l.lstrip())

    def walk(lines, env, active):
        out, k = [], 0
        while k < len(lines):
            l = lines[k]
            code, _, tag = l.partition(" --@ev")
            m = ind(l)
            if "@sfold" in tag:
                f = re.search(r"@sfold iv=(\S+) lo=(.*?) hi=(.*?) step=(.*?) @@", tag)
                lo, hi, st = (lean_eval(x, env) for x in f.groups()[1:])
                e = k + 1
                while e < len(lines) and lines[e].strip() and ind(lines[e]) > m:
                    e += 1
                body = lines[k + 1:e]
                if not body:
                    pc = re.findall(r"\((\S+_L\d+(?:_\d+)?)[ )]", code)
                    if len(pc) != 1 or pc[0] not in defs:
                        raise LeanEvalError(f"the body of a tl.staticRange: {code.strip()[:80]}")
                    body = defs[pc[0]]
                for v in range(lo, hi, st):
                    e2 = dict(env)
                    e2[f.group(1)], e2[("type", f.group(1))] = v, "Int"
                    out.extend(walk(body, e2, active))
                k = e
                continue
            if "@cif" in tag:
                c = re.match(r"\s*(?:let [^←]*← )?\(?if (.*) then do\s*$", code)
                if not c:
                    raise LeanEvalError(f"a compile-time if: {code.strip()[:80]}")
                j = k + 1
                while j < len(lines) and not (ind(lines[j]) in (m, m + 2) and lines[j].strip().startswith("else do")):
                    j += 1
                e = j + 1
                while e < len(lines) and (not lines[e].strip() or ind(lines[e]) >= m + 4):
                    e += 1
                if j >= len(lines):
                    raise LeanEvalError(f"no else of {code.strip()[:80]}")
                taken = lines[k + 1:j] if lean_eval(c.group(1), env) else lines[j + 1:e]
                out.extend(walk(taken, env, active))
                k = e
                continue
            out.append(lean_subst(l, env))
            for name in re.findall(r"\((\S+_L\d+(?:_cond)?(?:_\d+)?)[ )]", code):
                if name in defs and name not in active:
                    out.extend(walk(defs[name], env, active | {name}))
            k += 1
        return out
    if main is None:
        return walk(text.splitlines(), env, set())
    return walk(defs[main], env, set())


def unrolled_dot_adds(lines):
    """`live_dot_adds` of unrolled lines (one definition, pieces already inlined)."""
    zero = re.compile(r"tl\.forRange \(IntV\.of(?:Int|Nat) \(?(-?\d+)\)? : \w+\) \(IntV\.of(?:Int|Nat) \(?(-?\d+)\)? "
                      r": \w+\) \(IntV\.of(?:Int|Nat) \(?(-?\d+)\)? : \w+\)")
    n, skip = 0, None
    for line in lines:
        i = len(line) - len(line.lstrip())
        if skip is not None:
            if i > skip:
                continue
            skip = None
        m = zero.search(line)
        if m:
            lo, hi, st = (int(g) for g in m.groups())
            if (st > 0 and lo >= hi) or (st < 0 and lo <= hi):
                skip = i
                continue
        n += line.split(" --", 1)[0].count("tl.dot_add ")
    return n


# ------------------------------------------------------------------ one signature
def concrete(params, sp, dims):
    """The spec with every symbolic constexpr fixed, and the Triton signature/constexprs for it."""
    vals = dict(sp.get("ttir", {}))
    out, sig, cex, bools = [], {}, {}, []
    for py, ln, spec in params:
        k = spec.split()[0]
        if k == "bool":
            bools.append((py, ln))
        out.append([py, ln, spec])
    combos = list(itertools.product([True, False], repeat=len(bools))) if len(bools) <= 3 else \
        [tuple([True] * len(bools)), tuple([False] * len(bools))]
    for combo in combos or [()]:
        bmap = dict(zip([b[0] for b in bools], combo))
        ps, sig, cex = [], {}, {}
        for py, ln, spec in out:
            s = spec.split()
            k = s[0]
            if k == "ptr":
                sig[py] = "*" + TT[s[1]]
                ps.append((py, ln, spec))
            elif k in TT and k != "ptr":
                sig[py] = "fp32" if k == "f32" else TT[k]
                ps.append((py, ln, spec))
            elif k in ("nat", "int"):
                v = vals.get(py, 64 if ln in dims or py in dims else 2)
                sig[py], cex[py] = "constexpr", v
                ps.append((py, ln, f"= {v}"))
            elif k == "bool":
                sig[py], cex[py] = "constexpr", bmap[py]
                ps.append((py, ln, f"= {bmap[py]}"))
            elif k == "=":
                v = ast.literal_eval(spec.split("=", 1)[1].strip())
                sig[py], cex[py] = "constexpr", v
                ps.append((py, ln, spec))
            elif k == "none":
                sig[py], cex[py] = "constexpr", None
                ps.append((py, ln, spec))
            elif k == "dtype":
                import triton.language as tl
                name = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "i32": "int32", "i64": "int64",
                        "u8": "uint8", "fp8e4nv": "float8e4nv", "fp8e5": "float8e5"}[s[1]]
                sig[py], cex[py] = "constexpr", getattr(tl, name)
                ps.append((py, ln, spec))
            elif k == "desc":
                block = [x.strip() for x in spec.split("[", 1)[1].rsplit("]", 1)[0].split(",")]
                bl = [int(eval(b, {}, {kk: (vals.get(kk, 64)) for kk in re.findall(r"[A-Za-z_]\w*", b)}))
                      for b in block]
                sig[py] = f"tensordesc<{TT[s[1]]}[{', '.join(map(str, bl))}]>"
                ps.append((py, ln, f"desc {s[1]} [{', '.join(map(str, bl))}]"))
            elif k == "dropped":
                sig[py] = "*fp32"
                ps.append((py, ln, spec))
            elif k == "proof":
                ps.append((py, ln, spec))
            else:
                raise SystemExit(f"spec {spec}")
        yield combo, ps, sig, cex


def compare(text, a_raw, b, n_ir, n_lean, lean=None, verbose=False):
    """The verdict of one translation against one TTIR: (status, message)."""
    if n_ir != n_lean:
        return "differs", f"dot-add combine: Triton folds {n_ir} additions into dots, the translation {n_lean}"
    raw = a_raw
    a, b = align(a_raw, b)
    b = fill(a, b)
    if a == b:
        return "same", f"{len(a)} events"
    if same_upto_reorder(raw, b):
        return "reordered", f"{len(a)} events, pure operations reordered: " + explain_reorder(raw, b)
    if same_upto_hoist(raw, b):
        nm = lambda evs: [x for x in evs if x[0] not in MEMORY]
        return "reordered", (f"{len(a)} events, pure operations moved across memory operations (within the same "
                             "loop level): " + explain_reorder(nm(raw), nm(b)))
    diff = [l for l in difflib.unified_diff([repr(x) for x in a], [repr(x) for x in b],
                                            "ttir", "translation", n=1, lineterm="")]
    if verbose and lean is not None:
        print(lean)
    return "differs", explain(raw, b) + "\n" + "\n".join(diff[2:40])


def check_claim(k, verbose=False):
    if k.endswith(".json") and os.path.exists(k):  # a translator input outside the corpus (tva-spec's `translate.json`)
        cfg = json.load(open(k))
        d = os.path.dirname(os.path.abspath(k))
    else:
        cfg = json.load(open(os.path.join(HERE, "corpus", k + ".json")))
        d = claim_dir(k)
    src = os.path.join(d, cfg["source"])
    extra = [os.path.join(d, x) for x in cfg.get("extra_sources", [])]
    mod = load_jit(src, extra)
    tr = Translator(src, extra)
    results = []
    for kern in cfg["kernels"]:
        fn = getattr(mod, kern["py"], None)
        for sp in kern["specs"]:
            params = [tuple(p) for p in sp["params"]]
            # the block dimensions: from a symbolic translation
            try:
                tr.kernel(kern["py"], params, "probe", sp.get("facts"))
                dims = set(tr.dims_seen)
            except TranslateError:
                dims = set()
            style = dict(cfg.get("style", {}), **sp.get("style", {})) if USE_STYLE else None
            # a symbolic translation with `tl.staticRange` (a `tl.static_range` whose bound the spec leaves symbolic) is
            # also checked itself: unrolled at each value set (`unroll`), against Triton's TTIR at those values
            sym = None
            if any(p[2].split()[0] in ("nat", "int", "bool") for p in params):
                try:
                    sym = tr.kernel(kern["py"], params, "s", sp.get("facts"), style=style, trace=True)
                except TranslateError:
                    sym = None
                if sym is not None and "tl.staticRange" not in sym:
                    sym = None
            # `ttir_more`: further value sets (e.g. a `range_split` constexpr in each of its ranges), each checked too
            vsets = [sp.get("ttir", {})] + list(sp.get("ttir_more", []))
            for vi, combo, ps, sig, cex in [(vi, *c) for vi, vs in enumerate(vsets)
                                            for c in concrete(params, dict(sp, ttir=vs), dims)]:
                tag = f"{sp['def']}{'' if not combo else ' ' + ''.join('T' if c else 'F' for c in combo)}" + \
                    (f" @{vi}" if vi else "")
                # Python defaults of constexprs not in the spec
                if fn is not None:
                    import inspect
                    for name, prm in inspect.signature(fn.fn).parameters.items():
                        if name not in sig and prm.default is not inspect.Parameter.empty:
                            sig[name], cex[name] = "constexpr", prm.default
                try:
                    lean = tr.kernel(kern["py"], ps, "t", sp.get("facts"), style=style, trace=True)
                except TranslateError as e:
                    results.append((tag, "untranslated", str(e)))
                    lean = None
                if lean is None and sym is None:
                    continue
                try:
                    text = ttir(fn, sig, cex)
                except Exception as e:
                    msg = str(e).strip().splitlines()
                    results.append((tag, "no-ttir", (msg[-1] if msg else type(e).__name__)[:300]))
                    continue
                entry = re.search(r"tt\.func public @([\w.$-]+)", text).group(1)
                # the dot-add combine the translator models (translator.combine_dots), checked against Triton's pass
                n_ir = combined_dots(fn, sig, cex)
                a = ttir_events(text, entry)
                if lean is not None:
                    results.append((tag,) + compare(text, a, lean_events(lean), n_ir, live_dot_adds(lean), lean,
                                                    verbose))
                if sym is not None:
                    env = {}
                    for py, ln, spec in params:
                        kd = spec.split()[0]
                        if kd in ("nat", "int", "bool"):
                            env[lean_name(ln)] = cex[py]
                            env[("type", lean_name(ln))] = {"nat": "Nat", "int": "Int", "bool": "Bool"}[kd]
                    try:
                        lines = unroll(sym, env)
                    except LeanEvalError as e:
                        results.append((tag + " sym", "differs", f"unrolling the symbolic translation: {e}"))
                        continue
                    results.append((tag + " sym",) + compare(text, a, lean_events_lines(lines, {}, set()), n_ir,
                                                             unrolled_dot_adds(lines), sym, verbose))
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("claims", nargs="*")
    ap.add_argument("-v", action="store_true")
    ap.add_argument("--out", default=os.path.join(HERE, "out_ttir"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ks = a.claims or sorted(f[:-5] for f in os.listdir(os.path.join(HERE, "corpus")) if f.endswith(".json"))
    allres = {}
    for k in ks:
        try:
            res = check_claim(k, a.v)
        except Exception as e:
            res = [("*", "crash", f"{type(e).__name__}: {e}"[:300])]
        allres[k] = res
        st = sorted({r[1] for r in res})
        print(f"{k}: " + ", ".join(f"{s} {sum(r[1] == s for r in res)}" for s in st), flush=True)
        for tag, s, msg in res:
            if s != "same" and (a.v or len(ks) == 1):
                print(f"  [{tag}] {s}\n    " + msg.replace("\n", "\n    "))
    json.dump(allres, open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
