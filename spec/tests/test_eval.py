"""The test's evaluation agrees with the Lean meaning on each construct of tests/constructs/spec.tvs
(the values `Meaning.lean` pins down, computed here on concrete inputs).

Run: python -I tests/test_eval.py (from spec/)."""
import json
import math
import re
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tvaspec.evalnp import Evaluator, Unsupported, V      # noqa: E402
from tvaspec.syntax import Call, Name, Num, SpecError, parse       # noqa: E402
from fractions import Fraction                    # noqa: E402

spec = parse(open(os.path.join(HERE, "constructs", "spec.tvs")).read())
x = np.array([1.0, np.inf, -np.inf, np.nan, -0.0, 2.0])
y = np.array([1.0, np.inf, 5.0, np.nan, 0.0, 2.0 + 2.0 * 2.0])
m = np.array([1, 0, 1, 1, 0, 0])
idx = np.array([5, 3, 3, -2, 0, 9])
params = {"n": 6, "flag": 0, "eps": 1e-6, "T": -7, "S": -3, "W": 2 ** 40, "idx_t": "i32"}
ev = Evaluator(spec, params, {"x": x, "y": y, "m": m, "idx": idx},
               {"x": [1], "y": [1], "m": [1], "idx": [1]},
               raw={"x": x.view(np.int64), "y": y.view(np.int64)}, bases={"x": 4096, "y": 8192})


def call(fn, *args):
    r = ev.call(Call(fn, [Num(Fraction(a)) for a in args]), {})
    return r.a if isinstance(r, V) else r


checks = [
    ("a - b on naturals is an integer", call("sub_nat", 2, 5) == -3),
    ("/ is real division", math.isclose(call("div_real", 1, 4), 0.25)),
    ("x / 0 = 0", call("div_real", 1, 0) == 0),
    ("// floors", call("div_int", 7, 2) == 3),
    ("n // 0 = 0", call("div_int", 7, 0) == 0),
    ("n % 0 = n", call("mod_int", 7, 0) == 7),
    ("2^-17 is real", math.isclose(call("pow_neg", 3), 3 * 2.0 ** -17)),
    ("sum then + 1", call("sum_prec", 4) == 0 + 1 + 2 + 3 + 1),
    ("sum of k + 1", call("sum_body", 4) == 1 + 2 + 3 + 4),
    ("max over an empty range is 0", call("max_range", 0) == 0),
    ("max over a range", call("max_range", 4) == 3),
    ("// widened stays integer division", call("wide_div", 7) == 3 * 1.5),
    ("chain", bool(call("chain", 1, 2, 3)) and not bool(call("chain", 1, 3, 3))),
    ("forall", bool(call("all_lt", 5)) and not bool(call("all_lt", 6))),
    ("forall over an empty range", bool(call("all_lt", 0))),
    ("exists", bool(call("some_lt", 1)) and not bool(call("some_lt", 0))),
    ("nat(-3) = 0", call("to_nat", -3) == 0),
    ("cdiv", call("cdiv_", 7, 2) == 4),
    ("if", call("ite", 1) == 1 and call("ite", 7) == 3),
    ("implication", bool(call("imp", 5, 3)) and not bool(call("imp", 3, 12))),
    ("a finite element compares", bool(call("float_le", 0))),
    ("inf is not <= 3", not bool(call("float_le", 1))),
    ("-inf is not <= 3 (not finite)", not bool(call("float_le", 2))),
    ("NaN is not <= 3", not bool(call("float_le", 3))),
    ("a sum over a non-finite element compares false", not bool(call("float_sum", 2))),
    ("a sum over finite elements", bool(call("float_sum", 1))),
    ("if: -inf takes the 0 branch, no finiteness needed", bool(call("float_ite", 2))),
    ("if: NaN in the used branch", not bool(call("float_ite", 3))),
    ("== up to NaN payload", bool(call("float_eq", 3))),
    ("== distinguishes -0 and +0", not bool(call("float_eq", 4))),
    ("== on equal values", bool(call("float_eq", 0))),
    ("identical: same bits", bool(call("float_bits", 0)) and not bool(call("float_bits", 4))),
    ("fadd(x, fmul(x, x))", bool(call("float_ops", 5))),
    ("finite / isnan / == inf", bool(call("float_class", 1)) and bool(call("float_class", 3))
     and not bool(call("float_class", 2))),
    ("a real def's finiteness reaches the comparison", not bool(call("uses_real_of", 1))),
    ("a real def compares", bool(call("uses_real_of", 4))),
    ("wrap(i32): 2^31 is -2^31", call("wrap_i32", 2 ** 31) == -2 ** 31),
    ("wrap(i32): -1 stays", call("wrap_i32", -1) == -1),
    ("wrap(i32): 2^32 + 5 is 5", call("wrap_i32", 2 ** 32 + 5) == 5),
    ("wrap(u8): -1 is 255", call("wrap_u8", -1) == 255),
    ("a bool element is a condition", bool(call("bool_cond", 0)) and not bool(call("bool_cond", 1))
     and not bool(call("bool_cond", 3))),
    ("a bool param is a condition", not bool(call("flag_or", 5)) and bool(call("flag_or", 1))),
    ("an integer to a float is its exact rounding (no double rounding)", call("itof_f32", 16777217) == 16777216.0
     and call("itof_f32", 16777219) == 16777220.0 and call("itof_f32", -5) == -5.0),
    ("real(e) is the number as a real", call("real_cast", 3, 5) == 5.0),
    ("a bool element as a number", call("bool_num", 0) == 2 and call("bool_num", 1) == 1),
]


def val(name):
    """A `let`: its value."""
    return ev.num(Name(name), {}).a


def raises(fn):
    try:
        fn()
    except Unsupported:
        return True
    return False


checks += [
    ("a double is its value", val("eps_real") == 1e-6),
    ("f32(eps) is the float32 value", val("eps_f32") == float(np.float32(1e-6))),
    ("f32(eps) is not the double", val("eps_f32") != 1e-6),
    ("f32(eps) <= 1", bool(call("eps_le"))),
    ("f32 of a huge double is not finite: the comparison fails",
     not bool(Evaluator(spec, {**params, "eps": 1e300}).num(Name("eps_f32"), {}).ok)),
    ("an element of a dtype-valued tensor reads as an integer", call("idx_int", 1) == 3),
    ("a negative integer element", call("idx_int", 3) == -2),
    ("an integer element compares", bool(call("idx_lt", 3)) and not bool(call("idx_lt", 0))),
    ("identical on elements of one dtype parameter", bool(call("idx_same", 1)) and not bool(call("idx_same", 0))),
    ("a dtype test", not bool(ev.prop(Name("idx_is64"), {}))
     and bool(Evaluator(spec, {**params, "idx_t": "i64"}).prop(Name("idx_is64"), {}))),
    ("a pyint is an integer, negative included", val("t_plus") == -6),
    ("exp2", math.isclose(call("exp2_", 3), 8.0) and math.isclose(call("exp2_", -1), 0.5)),
    ("log2", math.isclose(call("log2_", 8), 3.0) and call("log2_", 0) == 0),
    ("log2 of a negative number is log2 |x|", math.isclose(call("log2_", -4), 2.0)),
    ("tanh", math.isclose(call("tanh_", 1), math.tanh(1))),
    ("pow", math.isclose(call("pow_", 2, 10), 1024.0)),
    ("pow: 0 ^ 0 = 1, 0 ^ y = 0", call("pow_", 0, 0) == 1 and call("pow_", 0, 2) == 0),
    ("pow of a negative base is Real.rpow's", math.isclose(call("pow_", -2, 2), 4.0 * math.cos(2 * math.pi))
     and math.isclose(call("pow_", -2, 1), 2.0 * math.cos(math.pi))),
    ("clog2", [call("clog_", k) for k in (0, 1, 2, 3, 4, 5, 1024, 1025)] == [0, 0, 1, 2, 2, 3, 10, 11]),
    ("flog2", [call("flog_", k) for k in (0, 1, 2, 3, 4, 5, 1024, 1025)] == [0, 0, 1, 1, 2, 2, 10, 10]),
    ("sum over a..b", call("sum_range", 2, 5) == 2 + 3 + 4),
    ("sum over an empty a..b", call("sum_range", 5, 5) == 0 and call("sum_range", 6, 5) == 0),
    ("prod over k < m", call("prod_lt", 4) == 24),
    ("prod over an empty range is 1", call("prod_lt", 0) == 1 and call("prod_range", 4, 4) == 1),
    ("prod over a..b", call("prod_range", 2, 5) == 24),
    ("max over a..b", call("max_in", 2, 5) == 4 and call("min_in", 2, 5) == 2),
    ("max/min over an empty a..b is 0", call("max_in", 5, 5) == 0 and call("min_in", 6, 5) == 0),
    ("forall over a..b", bool(call("all_in", 2, 5)) and not bool(call("all_in", 2, 7))
     and bool(call("all_in", 7, 7))),
    ("exists over a..b", bool(call("some_in", 2, 7)) and not bool(call("some_in", 2, 5))),
    ("forall x in real (a body that holds everywhere)", bool(call("all_real", 1)) and not bool(call("all_real", -1))),
    ("exists x in int: a witness among the integers is found", bool(call("some_int", 3))),
    ("exists x in int: none found is not tested", raises(lambda: call("int_ex", 3)) and bool(call("int_ex", 4))),
    ("base(t) is the storage's address", val("x_base") == 4096),
]


# batch 2
def ref_philox(seed, j):
    """Triton's `tl.rand` for one offset, in plain Python integers."""
    M = 2 ** 32 - 1
    k0, k1 = seed % 2 ** 32, (seed % 2 ** 64) // 2 ** 32
    c = [j % 2 ** 32, 0, 0, 0]
    for _ in range(10):
        p0, p1 = 0xD2511F53 * c[0], 0xCD9E8D57 * c[2]
        c = [(p1 >> 32) ^ c[1] ^ k0, p1 & M, (p0 >> 32) ^ c[3] ^ k1, p0 & M]
        k0, k1 = (k0 + 0x9E3779B9) & M, (k1 + 0xBB67AE85) & M
    r = c[0]
    r = r if r < 2 ** 31 else 2 ** 32 - 1 - r
    return float(np.float32(np.float32(r) * np.float32(4.6566127342e-10)))


ev_nr = Evaluator(spec, params, {"x": x, "y": y, "m": m, "idx": idx}, {"x": [1], "y": [1], "m": [1], "idx": [1]})


def call_nr(fn, *args):
    r = ev_nr.call(Call(fn, [Num(Fraction(a)) for a in args]), {})
    return r.a if isinstance(r, V) else r


u = lambda p_: 2.0 ** -p_
checks += [
    ("recursion on a nat argument", call("rec_sum", 3) == 1.5 and call("rec_sum", 0) == 0),
    ("recursion reading a tensor", call("rec_x", 2, 0) == 3.0),
    ("device.relDot16, absDot16", math.isclose(call("dev_rel", 14), 16 * 2.0 ** -22 + 16 * 2.0 ** -126, rel_tol=1e-12)),
    ("device.stepRel, stepAbs", math.isclose(call("dev_step", 14), 16 * u(22) + 3 * u(24) * (1 + 16 * u(22)) + 16 * u(126)
                                             * (1 + 3 * u(24)) + 4 * u(150), rel_tol=1e-12)),
    ("device chunk constants", val("dev_c") == u(7) + u(12) + u(126) + 2 + u(12)),
    ("device.u, device.eta", call("dev_u") == u(11) + u(134)),
    ("device.e8m0Dom, scaledDomBF16", bool(call("dev_dom", 1, 1)) and not bool(call("dev_dom", 0, 1))
     and not bool(call("dev_dom", 255, 1)) and not bool(call("dev_dom", 1, 2.0 ** -130)) and bool(call("dev_dom", 1, 0))),
    ("a real power with an integer exponent", call("zpow", -3) == 0.125 and call("zpow", 5) == 32),
    ("bits(x) of a float32 element", call_nr("bits_f", 0) == 0x3F800000),
    ("fval of an e2m1 pattern", [call("fval4", n) for n in (0, 1, 2, 3, 4, 5, 6, 7, 11)] ==
     [0, 0.5, 1, 1.5, 2, 3, 4, 6, -1.5]),
    ("fval of an e4m3 pattern", call("fval4", 0) == 0 and math.isclose(
        float(ev.call(Call("fval", [Name("e4m3"), Num(Fraction(56))]), {}).a), 1.0)),
    ("ffin of an e4m3 pattern (the NaN is not finite)", bool(call("ffin8", 0x7E)) and not bool(call("ffin8", 0x7F))),
    ("flt is ordered: false on NaN", [bool(call("ord_lt", i)) for i in range(6)] == [False, False, True, False, False, True]),
    ("fle: -0 <= +0, inf <= inf, false on NaN", [bool(call("ord_le", i)) for i in range(6)] ==
     [True, True, True, False, True, True]),
    ("fgt", not any(bool(call("ord_gt", i)) for i in range(6))),
    ("feq: -0 == +0, NaN matches nothing", [bool(call("ord_eq", i)) for i in range(6)] ==
     [True, True, False, False, True, False]),
    ("infinity operands: -inf <= x < inf", [bool(call("ord_inf", i)) for i in range(4)] == [True, False, True, False]),
    ("cvtsat saturates, cvt overflows to NaN", bool(call("sat_big")) and bool(call("cvt_big"))),
    ("sum with a where filter", call("filt_sum", 5) == 6 and call("filt_in", 0, 6) == 12),
    ("max with a where filter (0 when empty)", call("filt_max", 5) == 4 and call("filt_max", 1) == 0 and call("filt_max", 0) == 0),
    ("rand is Philox 4x32-10 (tl.rand)", all(math.isclose(float(call("rand_u", s_, j_)), ref_philox(s_, j_), rel_tol=0, abs_tol=0)
                                              for s_ in (123, 512, -1) for j_ in range(6))),
    ("a function-valued existential is not tested", raises(lambda: call("fn_ex"))),
    ("forall s in real: premises and a conclusion about s", bool(call("real_cont", 5)) and bool(call("real_cont", 1))
     and not bool(call("real_cont2", 5)) and bool(call("real_cont2", 1))),
    ("a double used as a number must be finite", bool(call("dbl_ok")) and
     not bool(Evaluator(spec, {**params, "eps": float("inf")}).call(Call("dbl_ok", []), {}).a)),
]


# the generator: translator options, signatures, `omit`
import contextlib, io                                         # noqa: E402
from tvaspec.lean import emit                                 # noqa: E402
from tvaspec.syntax import SpecError                          # noqa: E402
from tvaspec.translated import Translated                     # noqa: E402

tr = Translated(spec, os.path.join(HERE, "constructs"))
src = open(os.path.join(HERE, "constructs", "spec.tvs")).read()
err = io.StringIO()
with contextlib.redirect_stderr(err):
    text_omit = emit(parse(src + '\nomit y_x_disj "a deliberately false claim"\n'), "")
text_full = emit(parse(src), "")


def rejected(extra):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            emit(parse(src + extra), "")
    except SpecError:
        return True
    return False


checks += [
    ("translate style goes to translate.json", tr.cfg.get("style") == {"if_value": "do", "other_conv": "fold"}),
    ("a dtype param and a pyint give one signature per combination",
     [sp["def"] for sp in tr.cfg["kernels"][0]["specs"]] ==
     ["noop_kernel_i32_i32", "noop_kernel_i32_i64", "noop_kernel_i64_i32", "noop_kernel_i64_i64"]),
    ("the dispatcher has the dtype as an implicit binder and a Sum for the pyint",
     tr.cfg["kernels"][0]["binders"].startswith("{dt_idx_t : DType} ")
     and "(T : Sum I32 I64)" in tr.cfg["kernels"][0]["binders"]
     and "(eps : F32)" in tr.cfg["kernels"][0]["binders"]),
    ("omit removes the condition, warns, and leaves no trace in the claim",
     "y_x_disj :" in text_full and "y_x_disj :" not in text_omit and "y_m_disj :" in text_omit
     and "omit y_x_disj" in err.getvalue() and not re.search(r"(?i)omit|deliberately|false claim", text_omit)),
    ("omit of a condition that does not exist is an error", rejected("\nomit no_such_condition\n")),
    ("omit of a require is an error", rejected("\nomit x_aligned\n")),
]

# launch-level constructs: a float literal, `tdesc`, a boolean literal and a bool constexpr (one signature per value),
# `blocks if`, `only` (a dtype combination), a Lean keyword as a name
src2 = """spec c2
title "launch"
namespace Spec.C2
source "source/noop2.py" kernel "noop2_kernel"
param n : int32
param flag : bool
param kd : dtype {bf16, f8e4nv}
param cd : dtype {bf16, f8e4nv}
only (kd, cd) in {(bf16, bf16), (f8e4nv, f8e4nv)}
tensor x : f32[n, 4] in
tensor y : kd[n] out
tensor do : cd[n] in
launch noop2_kernel(x, y, n, 1.0, tdesc(x, block=[4, 4]), flag, 2.0, do) grid (1) blocks if flag then [[4]] else [[4], [8]]
instance t { n = 8, flag = true, kd = bf16, cd = bf16 }
"""
sp2 = parse(src2)
tr2 = Translated(sp2, os.path.join(HERE, "constructs"))
text2 = emit(sp2, "", "spec.tvs", tr2)
specs2 = tr2.cfg["kernels"][0]["specs"]
checks += [
    ("a float literal for a runtime scalar is a float32 argument", "(scale : F32)" in tr2.cfg["kernels"][0]["binders"]
     and "(FloatV.hostF32 (FloatV.ofPat 0x3FF0000000000000))" in text2),
    ("a float literal for a constexpr is that constexpr", any(["BETA", "BETA", "= 2.0"] in sp["params"] for sp in specs2)),
    ("tdesc is a TensorDescriptor of the tensor, with its block", "(desc : TensorDesc .f32)".replace("desc", "x_desc") in
     tr2.cfg["kernels"][0]["binders"] and "⟨d.x.ptr 0, [d.n, 4], [4, 1], [4, 4], .zero⟩" in text2
     and "x_desc : TensorDesc.Valid" in text2),
    ("a bool constexpr and `only` choose the signatures: (flag) x (kd, cd) combinations",
     len(specs2) == 4 and len({sp["def"] for sp in specs2}) == 4
     and sum("_no_flag_" in sp["def"] for sp in specs2) == 2),
    ("blocks may depend on the instance", "def blockShapes (d : Inst) : List Shape := if d.flag = true then [[4]] else [[4], [8]]" in text2),
    ("`only` is a generated condition", "dtypes :" in text2),
    ("a Lean keyword as a tensor name gets a trailing underscore", "do_ : Buf" in text2),
]
src3 = src2.replace("flag, 2.0, do)", "flag, 2.0, if not flag then some(do) else none)")
tr3 = Translated(parse(src3), os.path.join(HERE, "constructs"))
sp3 = tr3.cfg["kernels"][0]["specs"]
checks += [
    ("a flag and the presence of an optional pointer are one selector (`not flag` swaps the values)",
     len(sp3) == 4 and all(("none" in [p[2] for p in sp["params"] if p[0] == "do"]) == ("_no_flag_" not in sp["def"])
                           for sp in sp3)),
]

# hygiene: a name the generated Lean binds itself must not be chosen by the spec (it would capture silently)
mini = """spec nm
namespace Spec.Nm
source "source/noop2.py" kernel "noop2_kernel"
param n : int32
tensor dv : f32[n] out
launch k(dv, n) grid (1) blocks [[1]]
"""


def mini_err(extra):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            emit(parse(mini + extra), "")
    except SpecError as ex:
        return str(ex)
    return None


for nm in ["d", "init", "fin", "q_dev", "i0", "j2", "h1", "k_", "x_init", "fun", "Nat", "abs"]:
    r = mini_err(f"def f(a : nat) : prop := forall {nm} < a: {nm} < 5\n")
    checks.append((f"reserved binder `{nm}` is rejected with a clear error", r is not None and "reserved name" in r))
checks += [
    ("the set variable `e` as a writes binder is rejected", "reserved name" in (mini_err("writes dv[e] for e < n\n") or "")),
    ("`e` under pow2 is rejected", "reserved name" in (mini_err("def f(a : nat) : prop := pow2(sum(e < a: e))\n") or "")),
    ("a tensor `z` beside `writes` is rejected", "reserved name" in (mini_err(
        "tensor z : i32[n] in\nwrites dv[f] for f < n\n") or "")),
    ("a reserved def argument is rejected", "reserved name" in (mini_err("def f(init : nat) : nat := init\n") or "")),
    ("a non-reserved binder gives the right set", mini_err("writes dv[f] for f < n\n") is None),
]
checks.append(("a clause named like a Lean keyword (`local`) is rejected with a clear error",
               "Lean keyword" in (mini_err("ensure local : n <= n\n") or "")))

# a real comparison's slack: never in a condition (`<` stays strict), withheld in a premise, allowed in a conclusion
pol = parse(mini + """def cond_lt(a : int) : int := if -89 < a / 1 then 1 else 0
def prem_lt(a : int) : prop := -89 < a / 1 -> a < -100
def concl_lt(a : int) : prop := a / 1 < -89 + 2^-60
""")
evp = Evaluator(pol, {"n": 1}, {}, {})


def callp(fn, *args):
    r = evp.call(Call(fn, [Num(Fraction(a_)) for a_ in args]), {})
    return r.a if isinstance(r, V) else r


checks += [
    ("`if -89 < g` at g = -89 takes the else branch (exact, as in Lean)", int(callp("cond_lt", -89)) == 0
     and int(callp("cond_lt", -88)) == 1),
    ("a premise `-89 < g` at g = -89 is false, so the implication holds", bool(callp("prem_lt", -89))
     and not bool(callp("prem_lt", -88))),
    ("a conclusion within the slack holds", bool(callp("concl_lt", -89))),
]

# `a or b`: a side's bounds count only where the other side fails (`|g - ref| <= tol or g == -inf`)
orp = parse(mini + """def or_mask(a : int) : prop := |a / 1 - 1| <= 1 / 10 or 100 <= a / 1
""")
evo = Evaluator(orp, {"n": 1}, {}, {})
evo.pend = []
evo.clause = "or_mask"      # ratios are noted only while a clause is evaluated
r_or = evo.call(Call("or_mask", [Num(Fraction(200))]), {})
r_or = r_or.a if isinstance(r_or, V) else r_or
ratio_or = evo.finish_ratio(None)
# a deep self-recursive def (`maxTo(n)` over `n` lengths): evaluated bottom-up, not by recursing 20000 levels
deepp = parse(mini + """def deepd(k : nat) : int := if k == 0 then 0 else deepd(k - 1) + 2
""")
evd = Evaluator(deepp, {"n": 1}, {}, {})
try:
    r_deep = evd.call(Call("deepd", [Num(Fraction(20000))]), {})
    r_deep = int(r_deep.a if isinstance(r_deep, V) else r_deep)
except RecursionError:
    r_deep = None
checks.append(("a recursive def 20000 levels deep evaluates (bottom-up, no recursion error)", r_deep == 40000))
checks.append(("`or`: where the right side holds, the left side's bound does not count (no huge ratio)",
               bool(r_or) and (ratio_or is None or ratio_or <= 1)))
# sums whose bounds vary with other variables (`part(i, j, t) = sum(e < 64 t: ...)`): summed in blocks between the
# distinct bounds, each block once. The result must equal the direct masked sum, also where the running sums are
# huge (`dv[0] = 2^60`) and a difference of running sums would lose the small integers (`ps`, whose ranges all start
# at 0, without it: a sum of 2^60 and 63 small integers rounds by the order of its additions).
psp = parse(mini + """def ps(t : nat) : real := sum(e < 16 * t: dv[e])
def psd(t : nat) : real := sum(e < n: if e < 16 * t then dv[e] else 0)
def rs(a : nat, b : nat) : real := sum(e in a..b: dv[e])
def rsd(a : nat, b : nat) : real := sum(e < n: if a <= e and e < b then dv[e] else 0)
def rsp(a : nat, b : nat) : real := sum(e in a..b: dv[e] * dv[e])
def rspd(a : nat, b : nat) : real := sum(e < n: if a <= e and e < b then dv[e] * dv[e] else 0)
""")
_dv = np.array([2.0 ** 60] + [float(k) for k in range(1, 64)])
_dvbad = _dv.copy(); _dvbad[7] = np.inf
_used = []
_orig_ps = Evaluator.prefix_sum
def _count_ps(self, *a, **k):
    r = _orig_ps(self, *a, **k)
    _used.append(r is not None)
    return r
Evaluator.prefix_sum = _count_ps
def _two(fast, slow, dv):
    ev = Evaluator(psp, {"n": 64}, {"dv": dv}, {"dv": [1]})
    ev.depth = 2
    env = {"a": V(np.arange(6), "nat"), "b": V(5 * np.arange(13).reshape(13, 1), "nat"), "t": V(np.arange(5), "nat")}
    args = [Name("t")] if fast == "ps" else [Name("a"), Name("b")]
    r1, r2 = ev.call(Call(fast, args), env), ev.call(Call(slow, args), env)
    ok1 = np.broadcast_to(np.asarray(r1.ok), np.shape(r1.a)); ok2 = np.broadcast_to(np.asarray(r2.ok), np.shape(r2.a))
    keep = (np.arange(6) >= 1) if fast != "ps" else np.ones(5, bool)     # ranges from 0 include 2^60: order-dependent
    keep = np.broadcast_to(keep, np.shape(r1.a))
    return bool(np.all(np.where(keep, r1.a == r2.a, True))) and bool(np.all(ok1 == ok2))
try:
    _r_ps, _r_rs, _r_rsp = _two("ps", "psd", np.where(np.arange(64) == 0, 0.0, _dv)), _two("rs", "rsd", _dv), _two("rsp", "rspd", _dv)
    _r_bad = _two("rs", "rsd", _dvbad)
    _n_used = sum(_used)
finally:
    Evaluator.prefix_sum = _orig_ps
checks += [
    ("a sum with a varying upper bound (`sum(e < 16 * t: ...)`) equals the direct masked sum", _r_ps),
    ("a sum over `a..b` with varying bounds equals the direct masked sum, exactly, beside a 2^60 element", _r_rs and _r_rsp),
    ("a varying-bound sum is finite (`ok`) exactly where its range avoids a non-finite element", _r_bad),
    ("the varying-bound sums take the block path", _n_used >= 4),
]
# a spread bound `forall k, k2: P(k) and P(k2) -> |g(k) - g(k2)| <= c` (topk_log_softmax's row condition, n^2 for a
# vocabulary): evaluated as `forall k: P(k) -> |g(k) - min(k2 where P(k2): g(k2))| <= c`, the same verdict
spp = parse(mini + """def spread(c : real) : prop := forall k < n, k2 < n: finite(dv[k]) and finite(dv[k2]) -> |dv[k] - dv[k2]| <= c
def spreadlt(c : real) : prop := forall k < n, k2 < n: finite(dv[k]) and finite(dv[k2]) -> |dv[k] - dv[k2]| < c
def prem(c : real) : prop := spread(c) -> 0 < 1
""")
def _spread(dv, fn, c, alt=True):
    ev = Evaluator(spp, {"n": len(dv)}, {"dv": np.asarray(dv, float)}, {"dv": [1]})
    if not alt:
        ev._pairwise = {id(ev.defs[x].body.body): None for x in ("spread", "spreadlt")}
    r = ev.call(Call(fn, [Num(Fraction(c))]), {})
    return bool(np.all(r.a if isinstance(r, V) else r)), ev
_inf = float("inf")
_cases = [([1.0, 5.0, -2.0, 3.0], 7), ([1.0, 5.0, -2.0, 3.0], Fraction(69999, 10000)), ([1.0, _inf, -2.0, -_inf, 4.0], 6),
          ([1.0, _inf, -2.0, -_inf, 4.0], 5), ([_inf, -_inf, float("nan")], 0), ([2.0 ** 127, -(2.0 ** 127), 0.0], 2 ** 128),
          ([2.0 ** 127, -(2.0 ** 127), 0.0], 2 ** 127)]
_same_all = all(_spread(dv, fn, c)[0] == _spread(dv, fn, c, alt=False)[0] for dv, c in _cases for fn in ("spread", "spreadlt"))
_took = _spread([1.0, 5.0], "spread", 4)[1]._pairwise
checks += [
    ("a spread bound over pairs has the verdict of its min form (at, under and over the bound, with infinities, empty)",
     _same_all and [_spread(dv, "spread", c)[0] for dv, c in _cases] == [True, False, True, False, True, True, False]),
    ("the spread bound takes the min form (n evaluations, not n^2)", any(v is not None for v in _took.values())),
]
# a sum of a product over a range that varies (`sum(j in p..cend(p): A(p, j) * dO[j])`): the range folded into one
# factor of the contraction; equal to the direct masked sum, `ok` exactly where its range reads no non-finite element
msp = parse(mini + """def wv(p : nat, j : nat) : real := (p + 1) * (j + 2)
def ms(p : nat) : real := sum(j in p..min(p + 3, 8): wv(p, j) * dv[j])
def msd(p : nat) : real := sum(j < n: if p <= j and j < min(p + 3, 8) then wv(p, j) * dv[j] else 0)
def wq(p : nat, q : nat, j : nat) : real := (p + q + 1) * (j + 2)
def mq(p : nat, q : nat) : real := sum(j in p..min(p + 3, 8): wq(p, q, j) * dv[j])
def mqd(p : nat, q : nat) : real := sum(j < n: if p <= j and j < min(p + 3, 8) then wq(p, q, j) * dv[j] else 0)
def winf(p : nat, j : nat) : real := if 8 <= j then exp(2000) else (p + 1) * (j + 2)
def mi(p : nat) : real := sum(j in p..min(p + 3, 8): dv[j] * winf(p, j))
def mid(p : nat) : real := sum(j < n: if p <= j and j < min(p + 3, 8) then dv[j] * winf(p, j) else 0)
""")
_mused = []
_orig_sp = Evaluator.sum_product
def _count_sp(self, fa, fb, valid):
    r = _orig_sp(self, fa, fb, valid)
    _mused.append(r is not None and not bool(np.all(valid)))
    return r
Evaluator.sum_product = _count_sp
def _msum(dv, f="ms", fd="msd"):
    ev = Evaluator(msp, {"n": 12}, {"dv": dv}, {"dv": [1]})
    if f == "mq":       # two outer variables: the range (by `p`) folds into `dv[j]`, the smaller array
        ev.depth = 2
        env, args = {"p": V(np.arange(10).reshape(10, 1), "nat"), "q": V(np.arange(4), "nat")}, [Name("p"), Name("q")]
    else:
        ev.depth = 1
        env, args = {"p": V(np.arange(10), "nat")}, [Name("p")]
    r1, r2 = ev.call(Call(f, args), env), ev.call(Call(fd, args), env)
    o1 = np.broadcast_to(np.asarray(r1.ok), np.shape(r1.a)); o2 = np.broadcast_to(np.asarray(r2.ok), np.shape(r2.a))
    return bool(np.all(r1.a == r2.a)) and bool(np.all(o1 == o2)), o1
try:
    _m1, _ = _msum(np.arange(12, dtype=float) - 5)
    _dvi = np.arange(12, dtype=float); _dvi[7] = np.inf
    _m2, _o2 = _msum(_dvi)
    _dv9 = np.arange(12, dtype=float); _dv9[9] = np.inf          # read only outside every range
    _m3, _o3 = _msum(_dv9)
    _m4, _ = _msum(np.arange(12, dtype=float) - 5, "mq", "mqd")
    _m5, _ = _msum(np.arange(12, dtype=float) - 5, "mi", "mid")
finally:
    Evaluator.sum_product = _orig_sp
checks += [
    ("a sum of a product over a varying range (`j in p..min(p + 3, 8)`) equals the direct masked sum", _m1),
    ("... and is finite (`ok`) exactly where its range avoids a non-finite element",
     _m2 and list(_o2) == [True] * 5 + [False] * 3 + [True] * 2),
    ("... and a non-finite element read only outside every range does not count (`ok` everywhere)",
     _m3 and bool(np.all(_o3))),
    ("... the range folded into the second factor (two outer variables) equals the direct masked sum", _m4),
    ("... an infinite factor outside the range is masked, not multiplied by 0 (no `nan`)", _m5),
    ("the varying-range product takes the masked contraction", any(_mused)),
]
# reads and def calls broadcast over a window (`dO[j, hv, e]`, `j in p..cend(p)`): gathered from their distinct
# index combinations. Same values, `ok`, out-of-range count and branch notes as the plain evaluation, also with the
# window running past the end (out-of-range reads) and with a def whose `if` notes a branch (not compressed)
cps = parse(mini + """def dm(j : nat, c : nat) : real := liftmag(bf16, dv[j]) * (c + 1)
def dc(j : nat) : real := if j < 5 then dv[j] else 0
def win(p : nat, c : nat) : real := sum(j in p..p + 16: dm(min(j, n - 1), c) * dv[j] + dc(j) + liftmag(bf16, dv[j]) + (if liftmag(bf16, dv[j]) < 2^-130 then 1000 else 0))
""")
def _cwin(compress):
    old = Evaluator.COMPRESS_MIN
    Evaluator.COMPRESS_MIN = 0 if compress else 1 << 60
    used = []
    oc, orr = Evaluator.call_compressed, Evaluator.distinct
    def cc(self, d, vals):
        r = oc(self, d, vals); used.append(("call", d.name, r is not None)); return r
    Evaluator.call_compressed = cc
    try:
        dvv = np.linspace(-3, 3, 64); dvv[10] = 0.0; dvv[11] = 1e-40
        ev = Evaluator(cps, {"n": 64}, {"dv": dvv}, {"dv": [1]})
        ev.clause = "win"
        ev.depth = 2
        env = {"p": V(np.arange(64).reshape(64, 1), "nat"), "c": V(np.arange(4), "nat")}
        r = ev.call(Call("win", [Name("p"), Name("c")]), env)
        return np.asarray(r.a), np.broadcast_to(np.asarray(r.ok), np.shape(r.a)), ev.oob, dict(ev.cover), used
    finally:
        Evaluator.COMPRESS_MIN = old
        Evaluator.call_compressed = oc
_cw1, _cw0 = _cwin(True), _cwin(False)
checks += [
    ("a read / def call gathered from its distinct index combinations: the same values, `ok`, out-of-range count, "
     "branch notes", bool(np.array_equal(_cw1[0], _cw0[0])) and bool(np.array_equal(_cw1[1], _cw0[1]))
     and _cw1[2] == _cw0[2] > 0 and _cw1[3] == _cw0[3]),
    ("... `dm` is gathered; `dc` (its `if` notes a branch) is evaluated plainly",
     ("call", "dm", True) in _cw1[4] and ("call", "dc", True) not in _cw1[4]),
]
# a `forall` evaluated in chunks (no array past CHUNK_ELEMS): the same verdict, and the failure reported
# at its real indices (`p` counted from 0, not from its chunk's start)
chp = parse(mini + """ensure nest : forall p < n: forall q < 8: dv[p] + q < 69.5
ensure nest_ok : forall p < n: forall q < 8: dv[p] + q < 80
""")
def _chunked(limit):
    old = Evaluator.CHUNK_ELEMS
    Evaluator.CHUNK_ELEMS = limit
    try:
        ev = Evaluator(chp, {"n": 64}, {"dv": np.arange(64, dtype=float)}, {"dv": [1]})
        out = []
        for c in chp.clauses:
            ev.clause = c.name
            out.append(bool(np.all(ev.prop(c.body, {}))))
        return out, ev.stats.get("_witness", {}).get("nest")
    finally:
        Evaluator.CHUNK_ELEMS = old
_ch_big, _ch_small = _chunked(1 << 24), _chunked(4)
_w = _ch_small[1]
checks += [
    ("`forall`s in chunks of 4 elements: the same verdicts", _ch_big[0] == _ch_small[0] == [False, True]),
    ("... and the reported failure is a real one, at its absolute indices",
     _w is not None and len(_w) >= 2 and 0 <= _w[0] < 64 and 0 <= _w[1] < 8 and _w[0] + _w[1] >= 70),
]
_t = emit(parse(mini + "writes dv[f] for f < n\n"), "")
checks.append(("the writes set binds its own `e` and the user's `f`", "{e | ∃ f, f < d.n ∧ e = dvIdx d f}" in _t))

# a string constexpr chosen by a bool param: one signature per value, the bool is a dispatcher argument
src4 = src2.replace("tdesc(x, block=[4, 4]), flag, 2.0, do)", 'tdesc(x, block=[4, 4]), if flag then "swish" else "sigmoid", 2.0, do)')
sp4 = parse(src4)
tr4 = Translated(sp4, os.path.join(HERE, "constructs"))
text4 = emit(sp4, "", "spec.tvs", tr4)
s4 = tr4.cfg["kernels"][0]["specs"]
checks += [
    ("a string constexpr chosen by a bool param: one signature per string, named by it",
     len(s4) == 4 and sum("_swish_" in sp["def"] for sp in s4) == 2 and sum("_sigmoid_" in sp["def"] for sp in s4) == 2
     and ["FLAG", "FLAG", "= 'swish'"] in [p_ for sp in s4 for p_ in sp["params"]] ),
    ("the dispatcher takes the bool as a last argument, the model passes `d.flag`",
     tr4.cfg["kernels"][0]["binders"].endswith("(flag : Bool)") and tr4.extra_bools == ["flag"]
     and all(sp["hand_call"].endswith(("true", "false")) for sp in s4) and " d.flag" in text4),
]

# `exists v in f32` decided: through `cvt` / `cvtsat` inside `identical` (as `==` reads it), and pinned by an equation
src5 = """spec ex
namespace Spec.Ex
source "source/noop2.py" kernel "noop2_kernel"
param n : int32
param p : double
tensor c : f16[n] in
tensor q : f8e4nv[n] in
launch k(c, q, n) grid (1) blocks [[1]]
ensure idc : forall i < n: exists v in f32: identical(c[i], cvt(f16, v))
ensure idq : forall i < n: exists v in f32: identical(q[i], cvtsat(f8e4nv, v))
ensure pin : exists P in f32: f32(p) == P and P <= 1
ensure pin2 : exists P in f32: f32(p) == P and P <= 0.25
ensure cd : exists E in int: cdiv(n, E) == 1
ensure fm : forall i < n: exists u in f32: |u - 1| <= 0.25 and c[i] == cvt(f16, fmul(u, c[i]))
ensure fm2 : forall i < n: exists u in f32: |u - 2| <= 0.25 and c[i] == cvt(f16, fmul(u, c[i]))
"""
sp5 = parse(src5)
ev5 = Evaluator(sp5, {"n": 3, "p": 0.5}, {"c": np.array([1.0, 0.5, 2.0]), "q": np.array([448.0, 1.0, -448.0])},
                {"c": [1], "q": [1]})
checks += [
    ("exists v in f32: identical(c, cvt(f16, v)) is decided", bool(np.all(ev5.prop(sp5.clauses[0].body, {})))),
    ("exists v in f32: identical(q, cvtsat(f8e4nv, v)) is decided", bool(np.all(ev5.prop(sp5.clauses[1].body, {})))),
    ("exists P in f32 pinned by f32(p) == P is decided", bool(np.all(ev5.prop(sp5.clauses[2].body, {})))
     and not bool(np.all(ev5.prop(sp5.clauses[3].body, {})))),
    ("exists E in int: cdiv(n, E) searches for a witness (the variable is not an argument of cdiv)",
     bool(np.all(ev5.prop(sp5.clauses[4].body, {})))),
    ("exists u in f32 with fmul(u, w): the interval of u that rounds to the stored value (rounding of the product not applied)",
     bool(np.all(ev5.prop(sp5.clauses[5].body, {}))) and not bool(np.all(ev5.prop(sp5.clauses[6].body, {})))),
]

# `host` functions, a family's elements, `specnorm`
class _St:
    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float64)
        self.size = self.a.size

    def __getitem__(self, pos):
        return self.a[np.asarray(pos)]


x2 = np.array([3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
members = [np.arange(2 * (h + 1), dtype=np.float64) for h in [1, 0, 2, 0, 0, 0]]     # member g: (hostf(g) + 1) x 2 rows
evh = Evaluator(spec, {**params, "hostf": [1, 0, 2], "hosti": [0, -3]},
                {"x": x2, "fam": [_St(m_) for m_ in members]},
                {"x": [1], "fam": [[2, 1]] * 6})


def callh(fn, *args):
    r = evh.call(Call(fn, [Num(Fraction(a)) for a in args]), {})
    return r.a if isinstance(r, V) else r


checks += [
    ("a host function is its list, `0` beyond it", callh("host_f", 0) == 2 and callh("host_f", 2) == 3 and callh("host_f", 9) == 1),
    ("an integer host function may be negative", callh("host_i", 1) == -3 and callh("host_i", 5) == 0),
    ("a family's element is member g's storage at its own strides", bool(callh("fam_elem", 0, 1)) and not bool(callh("fam_elem", 2, 2))),
    ("a family's element out of its member's shape is not read", evh.oob == 0),
    ("specnorm is the largest singular value (a 1 x 2 matrix: its norm)", math.isclose(callh("spec_n", 1), 5.0)),
    ("specnorm of a 2 x 2 matrix", math.isclose(callh("spec_n", 2), np.linalg.norm(np.array([[3, 4], [4, 0]], float), 2))),
    ("specnorm of a def applied to its leading arguments", math.isclose(callh("spec_q", 1, 1), 4.0)),
]

# family and host: what is rejected
fam_ok = "tensor tab : u64[n] in\nfamily f : f32[4] for g < n via tab\n"
checks += [
    ("a family element needs the member group `f[g][i]`", "family" in (mini_err(fam_ok + "def q(g : nat) : prop := f[g] <= 1\n") or "")),
    ("`t[i][j]` of a plain tensor is rejected", "not a family" in (mini_err("tensor w : f32[n, n] in\ndef q(i : nat) : prop := w[i][i] <= 1\n") or "")),
    ("a family's table is a one-dimensional u64 tensor", "table" in (mini_err("tensor tab : f32[n] in\nfamily f : f32[4] for g < n via tab\n") or "")),
    ("a family's member variable is not reserved", "reserved" in (mini_err("tensor tab : u64[n] in\nfamily f : f32[4] for e < n via tab\n") or "")),
    ("a well-formed family is accepted", mini_err(fam_ok + "def q(g : nat, i : nat) : prop := f[g][i] <= 1\n") is None),
    ("a host function named like a reserved name is rejected", "reserved" in (mini_err("host init : nat -> nat\n") or "")),
    ("specnorm of a def that is not a matrix is rejected", "specnorm" in (mini_err("def v(a : nat) : real := a\ndef q() : real := specnorm(v, 2, 2)\n") or "")),
]

# `if c then <tensor> else <int param>`: a pointer or a scalar, one signature per value of the selector
src6 = src2.replace("flag, 2.0, do)", "flag, 2.0, if flag then do else n)")
sp6 = parse(src6)
tr6 = Translated(sp6, os.path.join(HERE, "constructs"))
text6 = emit(sp6, "", "spec.tvs", tr6)
s6 = tr6.cfg["kernels"][0]["specs"]
checks += [
    ("a pointer or a scalar is a sum-typed argument (the pointer's dtype param is an implicit binder)",
     "(do_ : Sum (Ptr dt_cd) I32)" in tr6.cfg["kernels"][0]["binders"]
     and "if d.flag then Sum.inl (d.do_.ptr 0) else Sum.inr (IntV.ofNat d.n)" in text6),
    ("one signature per dtype of the pointer and one for the scalar, the constexpr following the selector",
     len(s6) == 4 and sum(any(p_[2] == "i32" and p_[0] == "do" for p_ in sp_["params"]) for sp_ in s6) == 2
     and sum(sp_["def"].endswith("_int") for sp_ in s6) == 2),
]

# the printed ratio and the verdict come from the same comparisons: a premise, an `if` and a bound variable's range mask it
src7 = """spec rt
namespace Spec.Rt
source "source/noop2.py" kernel "noop2_kernel"
param n : int32
tensor a : f32[n] in
launch k(a, n) grid (1) blocks [[1]]
ensure prem : forall i < n: i < 2 -> |a[i]| <= 1
ensure cond : forall i < n: (if i < 2 then |a[i]| else 0) <= 1
ensure rng : forall j < 2, i < j + 1: i < j -> |a[i]| <= 1
ensure bad : forall i < n: |a[i]| <= 1
ensure prem_real : forall i < n: |a[i]| <= 1 -> |a[i]| <= 2
ensure cond_real : forall i < n: (if |a[i]| <= 1 then |a[i]| else 0) <= 1
"""
sp7 = parse(src7)
ev7 = Evaluator(sp7, {"n": 3}, {"a": np.array([0.5, 0.25, 100.0])}, {"a": [1]})


def verdict(name):
    c = next(c_ for c_ in sp7.clauses if c_.name == name)
    ev7.clause = name
    r = bool(np.all(ev7.prop(c.body, {})))
    return r, ev7.finish_ratio(name)


vp, vc, vr, vb = verdict("prem"), verdict("cond"), verdict("rng"), verdict("bad")
vpr, vcr = verdict("prem_real"), verdict("cond_real")
checks += [
    ("a premise that does not hold masks the ratio (the element 100 is not tested)", vp[0] and math.isclose(vp[1], 0.5)),
    ("an `if` masks the ratio of the branch not taken", vc[0] and math.isclose(vc[1], 0.5)),
    ("a bound variable's range masks the ratio (padded values of `i` are not tested)", vr[0] and vr[1] is not None and vr[1] <= 0.5 + 1e-12),
    ("a failing clause has a ratio above 1: verdict and ratio agree", (not vb[0]) and vb[1] == 100.0),
    ("a premise's own comparison is not a tested bound (`|a| <= 1` fails at 100: the clause holds, ratio 0.25)",
     vpr[0] and math.isclose(vpr[1], 0.25)),
    ("an `if` condition's own comparison is not a tested bound (ratio 0.5, not 100)", vcr[0] and math.isclose(vcr[1], 0.5)),
]

# a bound that uses an earlier binder of the same quantifier; a recursive def applied to an empty range
_t8 = emit(parse(mini + "def q(m : nat) : prop := forall a < m, b < a + 1: b <= a\n"
              "def rr(k : nat) : int := if k == 0 then 0 else rr(k - 1) + 1\n"
              "ensure rec : forall k < n: rr(k) == k\n"), "")
sp8 = parse(mini + "def rr(k : nat) : int := if k == 0 then 0 else rr(k - 1) + 1\nensure rec : forall k < n: rr(k) == k\n")
checks += [
    ("a bound may use an earlier binder of the same quantifier", "∀ a, a < m → ∀ b, b < (a + 1) → b ≤ a" in _t8),
    ("a recursive def over an empty range evaluates", bool(np.all(Evaluator(sp8, {"n": 0}, {"dv": np.zeros(1)}, {"dv": [1]}).prop(
        sp8.clauses[0].body, {}))) and bool(np.all(Evaluator(sp8, {"n": 4}, {"dv": np.zeros(4)}, {"dv": [1]}).prop(sp8.clauses[0].body, {})))),
    ("a name used by `gen` (`np`, `rng`, `shape`) is not a param", "reserved" in (mini_err('param np : nat\ngen dv := "np"\n') or "")),
]

# a constexpr from a finite set: one signature per value
src9 = src2.replace("param n : int32", "param n : int32\nparam BSD : const {16, 32}").replace("flag, 2.0, do)", "flag, BSD, do)").replace("instance t { n = 8,", "instance t { BSD = 16, n = 8,")
sp9 = parse(src9)
tr9 = Translated(sp9, os.path.join(HERE, "constructs"))
text9 = emit(sp9, "", "spec.tvs", tr9)
s9 = tr9.cfg["kernels"][0]["specs"]
checks += [
    ("a const from a finite set: one signature per value, the value fixed in each",
     len(s9) == 8 and {p_[2] for sp_ in s9 for p_ in sp_["params"] if p_[0] == "BETA"} == {"= 16", "= 32"}),
    ("the dispatcher takes the Nat and matches its literals; the value is a generated condition",
     "(BETA : Nat)" in tr9.cfg["kernels"][0]["binders"] and "| 16" in text9 or " 16," in text9 and "BSD_const : d.BSD = 16 ∨ d.BSD = 32" in text9),
]

# a pointer of one of two tensors (different pointee types): a sum of pointers
src10 = src2.replace("flag, 2.0, do)", "flag, 2.0, if flag then x else do)")
sp10 = parse(src10)
tr10 = Translated(sp10, os.path.join(HERE, "constructs"))
text10 = emit(sp10, "", "spec.tvs", tr10)
checks += [
    ("two tensors of different pointee types are a Sum of pointers",
     "(do_ : Sum (Ptr .f32) (Ptr dt_cd))" in tr10.cfg["kernels"][0]["binders"]
     and "if d.flag then Sum.inl (d.x.ptr 0) else Sum.inr (d.do_.ptr 0)" in text10 and len(tr10.cfg["kernels"][0]["specs"]) == 4),
]

# a function-valued existential into a float format: `Y(a, b)` is a float element (finiteness guards as for a tensor's)
_t11 = emit(parse(mini + "def ysum(Y : nat->nat->f32, k : nat) : real := sum(a < k: Y(a, 0))\n"
                  "ensure fx : exists Y : nat -> nat -> f32: forall a < n, b < 2: finite(Y(a, b)) and ysum(Y, 2) <= 3\n"), "")
checks += [
    ("exists Y : nat -> nat -> f32 is a function into F32", "∃ Y : ℕ → ℕ → F32, ∀ a, a < d.n → ∀ b, b < 2 →" in _t11),
    ("Y(a, b) is a float element: its use as a number carries a finiteness guard (`ysum_ok`)",
     "def ysum (d : Inst) (Y : ℕ → ℕ → F32) (k : Nat) : ℝ :=" in _t11 and "(∀ a, a < k → ((Y a 0).isFinite = true))" in _t11),
]
# `instance ... notest`: still proved covered in Lean, skipped by the GPU test
src12 = src2.replace("instance t {", "instance big { n = 8, flag = true, kd = bf16, cd = bf16 } notest \"too slow to evaluate\"\ninstance t {")
sp12 = parse(src12)
text12 = emit(sp12, "", "spec.tvs", Translated(sp12, os.path.join(HERE, "constructs")))
import io, contextlib
from tvaspec import gpu as _gpu
_ran = []
_old = (_gpu.load_kernel, _gpu.run_one)
_gpu.load_kernel, _gpu.run_one = (lambda *a: None), (lambda spec, k, ins, rng, torch, budget=None: _ran.append(ins.name) or True)
_buf = io.StringIO()
with contextlib.redirect_stdout(_buf):
    _gpu.run_tests(sp12, "", None, 0, 1)
    _ran_all = list(_ran); _ran.clear()
    _gpu.run_tests(sp12, "", ["big"], 0, 1)
_gpu.load_kernel, _gpu.run_one = _old
checks += [
    ("`notest` is parsed and keeps the instance's Lean coverage proof",
     [i.notest for i in sp12.instances] == [True, False] and "theorem inst_big_ok" in text12),
    ("the GPU test skips a `notest` instance with a note, unless `--instance` names it",
     _ran_all == ["t"] and _ran == ["big"] and "skipped (`notest`" in _buf.getvalue()),
]

# a recursive def with two self-calls is evaluated once per argument tuple (`fib` of 60 would take 2^60 steps without it)
sp13 = parse(mini + "def fib(k : nat) : int := if k < 2 then k else fib(k - 1) + fib(k - 2)\n"
             "ensure f60 : forall k < n: fib(60) == 1548008755920 and fib(10) == 55\n")
_ev13 = Evaluator(sp13, {"n": 2}, {"dv": np.zeros(2)}, {"dv": [1]})
checks += [
    ("a recursive def is memoised per argument tuple (fib(60) evaluates)", bool(np.all(_ev13.prop(sp13.clauses[0].body, {})))),
]

# `tdesc` of a tensor whose dtype is a param; `translate ttir K = if ... then ... else ...` per signature; `witness`
src14 = open(os.path.join(HERE, "witness", "spec.tvs")).read()
sp14 = parse(src14)
tr14 = Translated(sp14, os.path.join(HERE, "witness"))
text14 = emit(sp14, "", "spec.tvs", tr14)
specs14 = tr14.cfg["kernels"][0]["specs"]
checks += [
    ("tdesc of a tensor of a dtype param: one signature per dtype, the descriptor `TensorDesc dt`",
     "(x_desc : TensorDesc dt_kd)" in tr14.cfg["kernels"][0]["binders"] and len(specs14) == 4
     and {p_[2] for sp_ in specs14 for p_ in sp_["params"] if p_[0] == "x_desc"} == {"desc bf16 [4, 8]", "desc f16 [4, 8]"}
     and "⟨d.x.ptr 0, [d.n, 8], [8, 1], [4, 8], .zero⟩ : TensorDesc d.kd)" in text14),
    ("translate ttir K = if kd == bf16 then 2 else 1 is evaluated at each signature",
     all(sp_["ttir"] == {"BETA": 2 if "_bf16" in sp_["def"] else 1} for sp_ in specs14)),
    ("witness: claim_satisfiable at the all-zero memory, with the reading lemma proved in the claim",
     "theorem testMem_read" in text14 and "theorem claim_satisfiable" in text14 and "witness t" in text14 and "sorry" not in text14),
    ("a spec with assume and no witness says why claim_satisfiable is missing",
     "does not construct" in emit(parse(src14.replace("witness t\n", "")), "", "spec.tvs",
                                   Translated(parse(src14.replace("witness t\n", "")), os.path.join(HERE, "witness")))),
]

# `witness <instance> unfold`, `witness <instance> { tensor = value, ... }`: the witness memory (`wMem`), a family's table and members
src14v = open(os.path.join(HERE, "witness_values", "spec.tvs")).read()
sp14v = parse(src14v)
text14v = emit(sp14v, "", "spec.tvs", Translated(sp14v, os.path.join(HERE, "witness_values")))
def _wv(line):
    src_ = src14v.replace("witness small unfold { x = 1.5, z = 3 }", line)
    sp_ = parse(src_)
    return emit(sp_, "", "spec.tvs", Translated(sp_, os.path.join(HERE, "witness_values")))
def _wv_err(line):
    try:
        _wv(line)
    except SpecError as e_:
        return str(e_)
    return ""
_sp14u = parse(src14.replace("witness t\n", "witness t unfold\n"))
text14u = emit(_sp14u, "", "spec.tvs", Translated(_sp14u, os.path.join(HERE, "witness")))
checks += [
    ("witness values: the memory `wMem`, its reading lemmas and the values are generated, with no sorry",
     all(k_ in text14v for k_ in ("def wMem : Mem", "theorem wRead ", "theorem wMem_read_x ", "theorem wMem_read_z ", "def wf_z (j : Nat) : Nat := 3 % 256 ^ 8",
                                  "theorem wMem_read_fam_fam ")) and "sorry" not in text14v),
    ("witness values: a family's table holds the members' base addresses (`wf_tab`), the members `0`",
     "def wf_tab (j : Nat) : Nat := ((inst_small.fam j).base).toNat % 256 ^ 8" in text14v),
    ("witness values: a float literal is its exact pattern (1.5 in f32 is 1069547520), with its value fact",
     "def wf_x (j : Nat) : Nat := 1069547520 % 256 ^ 4" in text14v and "wv_toReal_f32_1069547520" in text14v and "= (3 : ℝ) / 2" in text14v),
    ("witness values: a list, rep(n, [...]) and a formula of the element index are Lean functions of it",
     "(List.getD [1, 2, 3] j 0)" in _wv("witness small { z = [1, 2, 3], x = 1.5 }")
     and "(List.getD [0, 7] (j % 4) 0)" in _wv("witness small { z = rep(4, [0, 7]), x = 1.5 }")
     and "(((e : Nat) : Int) % (2 : Int))" in _wv("witness small { z = (e => e % 2), x = 1.5 }")
     and "(if (((e : Nat) : Int) < (2 : Int)) then 1065353216 else 0)" in _wv("witness small { z = 3, x = (e => if e < 2 then 1.0 else 0.0) }")),
    ("witness values: a value that is not exactly representable, a table with a value and an output are rejected",
     "not exactly" in _wv_err("witness small { z = 3, x = 0.1 }")
     and "table of the family" in _wv_err("witness small { z = 3, x = 1.5, tab = [1] }")
     and "is an output" in _wv_err("witness small { z = 3, x = 1.5, y = 1.0 }")),
    ("witness unfold: the plain `witness` text is unchanged; `unfold` adds alternatives after it",
     text14u.split("theorem wz_")[0] == text14.split("theorem wz_")[0]
     and len(text14u) > len(text14) and "Finset.sum_const_zero" in text14u and "Finset.sum_const_zero" not in text14),
]

# more than MANY_SIGNATURES signatures: lemmas `<dispatcher> args = gen_<sig> args` and an unfold-first `translated` proof
src15 = open(os.path.join(HERE, "instances", "spec.tvs")).read()
def _many(n):
    old_n, Translated.MANY_SIGNATURES = Translated.MANY_SIGNATURES, n
    try:
        sp_ = parse(src15)
        return emit(sp_, "", "spec.tvs", Translated(sp_, os.path.join(HERE, "instances")))
    finally:
        Translated.MANY_SIGNATURES = old_n
text15, text15b = _many(32), _many(0)
checks += [
    ("at most MANY_SIGNATURES signatures: no per-signature lemma, `translated` proved by one norm_num",
     "_eq_gen_" not in text15 and "  translated := by norm_num [" in text15),
    ("more than MANY_SIGNATURES signatures: a lemma `<dispatcher> args = gen_<sig> args` per signature (model and _ok), by rfl",
     text15b.count("theorem ") - text15.count("theorem ") == 2 * len(re.findall(r"(?m)^def gen_\w+_ok ", text15)) and ":= rfl" in text15b and "cases dt_od" in text15b),
    ("translate facts SL >= 2: the symbolic constexpr is a `SL + 2` pattern of its own signature (fact recorded), the constant 1 a literal row",
     "match dt_od, T, bias_ptr, SL with" in text15 and "| .bf16, .inl T, some bias_ptr, 1 => gen_noop3_kernel_i32_bf16_one" in text15
     and "| .bf16, .inl T, some bias_ptr, SL + 2 => gen_noop3_kernel_i32_bf16_sym" in text15
     and "gen_noop3_kernel_i32_bf16_sym x_ptr y_ptr n eps T tab_ptr bias_ptr S W (SL + 2)" in text15
     and all(sp_.get("facts") == {"SL": 2} for sp_ in Translated(parse(src15), os.path.join(HERE, "instances")).cfg["kernels"][0]["specs"]
             if sp_["def"].endswith("_sym"))),
    ("a shape `if sw > 0 then NW else 0`: the index proofs decide the `if` on a literal param (Nat.reduceGT) before omega",
     "Nat.reduceGT" in text15 and "if sw > 0 then NW else 0" in text15),
    ("a negative integer literal launch argument is a fixed argument (`= -1`), as a positive one",
     "= -1" in json.dumps(Translated(parse(src15), os.path.join(HERE, "instances")).cfg)),
    ("more than MANY_SIGNATURES signatures: `translated` unfolds the dispatcher first (dsimp only), then norm_num",
     "  translated := by\n    dsimp only [" in text15b and "  translated := by norm_num [" not in text15b),
]

# a host function given by a formula in an instance (`identity`, `(i => ...)`): evaluated, not listed
from tvaspec.evalnp import instance_params                    # noqa: E402
sp16 = parse(mini + "host f : nat -> nat\nensure e : forall k < n: f(k) == 2 * k + 1\n"
             "instance a { n = 4, f = (i => 2 * i + 1) }\ninstance b { n = 4, f = [1, 3, 5, 7] }\ninstance c { n = 4, f = identity }\n")
_pa, _pb = instance_params(sp16, sp16.instances[0]), instance_params(sp16, sp16.instances[1])
_va = Evaluator(sp16, _pa, {"dv": np.zeros(4)}, {"dv": [4]})
_vb = Evaluator(sp16, _pb, {"dv": np.zeros(4)}, {"dv": [4]})
_vc = Evaluator(sp16, instance_params(sp16, sp16.instances[2]), {"dv": np.zeros(4)}, {"dv": [4]})
checks += [
    ("a host function by a formula `(i => 2 * i + 1)` evaluates as the list it stands for",
     bool(np.all(_va.prop(sp16.clauses[0].body, {}))) and bool(np.all(_vb.prop(sp16.clauses[0].body, {})))
     and _pa["f"](1000) == 2001),
    ("a host function `identity` is `f(k) = k` (the claim `f(k) == 2 * k + 1` fails)",
     not bool(np.all(_vc.prop(sp16.clauses[0].body, {})))),
    ("a host function by a formula is `fun i => <body>` in the instance, for any number of arguments",
     "ident := fun i => (i : Nat)" in text15 and "ident := fun i => (((2 * i) / 2) : Nat)" in text15
     and "ident := fun i => ((i + (0 * 4)) : Nat)" in text15),
]

# the test's budget: an instance whose check would make an array past --max-elems, or take past --max-seconds, is
# reported as not tested (`TooLarge`), not as failing; the other runs are counted as before
from tvaspec.evalnp import TooLarge                     # noqa: E402
bgp = parse(mini + "def big(k : nat) : real := sum(e < 4096: e * k)\n")
def _budget(elems=None, past=False, k=V(np.arange(64), "nat")):
    ev = Evaluator(bgp, {"n": 1}, {}, {})
    ev.max_elems = elems
    ev.deadline = (0.0 if past else None)
    ev.depth = 1
    try:
        ev.call(Call("big", [Name("k")]), {"k": k})
        return "ran"
    except TooLarge:
        return "too large"
import io, contextlib                                    # noqa: E402
_old = (_gpu.load_kernel, _gpu.run_one)
def _raise(spec, k, ins, rng, torch, budget=None):
    if ins.name == "b":
        raise TooLarge("an array of 1e+12 elements")
    if ins.name == "c":
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 32.00 GiB")
    return True
_gpu.load_kernel, _gpu.run_one = (lambda *a: None), _raise
_buf = io.StringIO()
try:
    with contextlib.redirect_stdout(_buf):
        _rc = _gpu.run_tests(parse(mini + "instance a { n = 1 }\ninstance b { n = 2 }\ninstance c { n = 3 }\n"), "", None, 0, 1)
finally:
    _gpu.load_kernel, _gpu.run_one = _old
checks += [
    ("an array past --max-elems stops the check (TooLarge); a small one runs",
     _budget(elems=1000) == "too large" and _budget(elems=1 << 20) == "ran" and _budget() == "ran"),
    ("past --max-seconds the check stops (TooLarge)", _budget(past=True) == "too large"),
    ("a run past the budget, or too large for the GPU, is reported not tested, not failing (exit 0, counted)",
     _rc == 0 and "NOT TESTED: the check is too large" in _buf.getvalue()
     and "3 of 3 runs meet the spec (2 of them not fully tested" in _buf.getvalue()
     and "does not fit in the GPU's memory" in _buf.getvalue()),
]

# --mem-limit-gb: each instance in its own process under a memory limit; one killed past it (137) is not tested,
# one that fails (1) fails, one that passes (0) passes
import subprocess as _sp                                 # noqa: E402
class _P:
    def __init__(self, rc, out): self.returncode, self.stdout = rc, out
_rcs = {"a": _P(0, "== instance a\n   ok (kernel 1 ms)\nPASS: 1 of 1 runs meet the spec\n"),
        "b": _P(137, "== instance b\n"),
        "c": _P(1, "== instance c\n   FAILS (kernel 1 ms)\nFAIL: 0 of 1 runs meet the spec\n")}
_old_run = _sp.run
_sp.run = lambda cmd, **kw: _rcs[cmd[cmd.index("--instance") + 1]]
_buf = io.StringIO()
try:
    with contextlib.redirect_stdout(_buf):
        _rc2 = _gpu.run_tests(parse(mini + "instance a { n = 1 }\ninstance b { n = 2 }\ninstance c { n = 3 }\n"), "",
                              None, 0, 1, 1 << 28, 600, 4, "spec.tvs")
finally:
    _sp.run = _old_run
checks.append(("--mem-limit-gb: a killed instance is not tested, a failing one fails, the summary counts both",
               _rc2 == 1 and "stopped past the memory limit (4 GB)" in _buf.getvalue()
               and "FAIL: 2 of 3 runs meet the spec (1 of them not fully tested" in _buf.getvalue()))

# a recursive def on one integer, the others arrays (`err(i, j, t - 1)` over every output): each level once over the
# arrays (`call_rec_vec`), not once per tuple (`call_rec`); the same values, `ok` and branch notes. A recursive call
# that changes another argument (`g(i + 1, t - 1)`) goes the per-tuple way
rvp = parse(mini + """def acc(i : nat, t : nat) : real := if t == 0 then dv[i] else 2 * acc(i, t - 1) + dv[i]
def br(i : nat, t : nat) : real := if t == 0 then 0 else (if dv[i] > 0 then br(i, t - 1) + 1 else br(i, t - 1) - dv[i])
def sh(i : nat, t : nat) : real := if t == 0 then dv[i] else sh(min(i + 1, n - 1), t - 1) + 1
def inx(i : nat, t : nat) : prop := exists x in real: x <= 2 * acc(i, t) and acc(i, t) <= x
""")
def _rv(fn, vec):
    old = Evaluator.REC_VEC_MAX
    Evaluator.REC_VEC_MAX = 512 if vec else -1
    took = []
    orig = Evaluator.call_rec_vec
    def w(self, d, vals):
        r = orig(self, d, vals); took.append(r is not None); return r
    Evaluator.call_rec_vec = w
    try:
        dvv = np.array([1.5, -2.0, 0.0, 3.25, -0.5, 7.0, np.inf, 2.0])
        ev = Evaluator(rvp, {"n": 8}, {"dv": dvv}, {"dv": [1]})
        ev.clause = fn
        ev.depth = 1
        r = ev.call(Call(fn, [Name("i"), Num(Fraction(5))]), {"i": V(np.arange(8), "nat")})
        if fn == "inx":
            return np.asarray(r.a if isinstance(r, V) else r), np.ones(8, bool), dict(ev.cover), any(took)
        return np.asarray(r.a), np.broadcast_to(np.asarray(r.ok), np.shape(r.a)), dict(ev.cover), any(took)
    finally:
        Evaluator.REC_VEC_MAX = old
        Evaluator.call_rec_vec = orig
_rvs = {fn: (_rv(fn, True), _rv(fn, False)) for fn in ("acc", "br", "sh", "inx")}
def _rv_same(a, b):         # values where they are finite (`ok`); where not, a value is no number (`as_number`: 0)
    return bool(np.array_equal(a[1], b[1])) and bool(np.array_equal(a[0][a[1]], b[0][b[1]])) and \
        {k for k, v in a[2].items() if v} == {k for k, v in b[2].items() if v}
checks += [
    ("a recursive def over arrays, level by level: the per-tuple values, `ok` and branch notes (`t - 1` chain, "
     "a branch on the data)", _rv_same(*_rvs["acc"]) and _rv_same(*_rvs["br"])),
    ("... taken level by level; a call that changes another argument (`sh(i + 1, t - 1)`) goes per tuple, same value",
     _rvs["acc"][0][3] and _rvs["br"][0][3] and not _rvs["sh"][0][3] and _rv_same(*_rvs["sh"])),
    ("... inside `exists x in real` too (the body sees only its arguments): level by level, the per-tuple verdict",
     _rvs["inx"][0][3] and bool(np.array_equal(_rvs["inx"][0][0], _rvs["inx"][1][0]))),
]

bad = [name for name, ok in checks if not ok]
for name, ok in checks:
    print(("ok   " if ok else "FAIL ") + name)
print(f"{len(checks) - len(bad)} of {len(checks)} constructs evaluate as their Lean meaning")
sys.exit(1 if bad else 0)
