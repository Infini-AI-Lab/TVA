"""The test's evaluation agrees with the Lean meaning on each construct of tests/constructs/spec.tvs
(the values `Meaning.lean` pins down, computed here on concrete inputs).

Run: python -I tests/test_eval.py (from spec/)."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tvaspec.evalnp import Evaluator, Unsupported, V      # noqa: E402
from tvaspec.syntax import Call, Name, Num, parse       # noqa: E402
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
    ("omit removes the condition and warns",
     "y_x_disj :" in text_full and "y_x_disj :" not in text_omit and "y_m_disj :" in text_omit
     and "omit y_x_disj" in err.getvalue() and "Omitted conditions" in text_omit),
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
bad = [name for name, ok in checks if not ok]
for name, ok in checks:
    print(("ok   " if ok else "FAIL ") + name)
print(f"{len(checks) - len(bad)} of {len(checks)} constructs evaluate as their Lean meaning")
sys.exit(1 if bad else 0)
