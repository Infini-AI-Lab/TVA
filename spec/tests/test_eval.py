"""The test's evaluation agrees with the Lean meaning on each construct of tests/constructs/spec.tvs
(the values `Meaning.lean` pins down, computed here on concrete inputs).

Run: python -I tests/test_eval.py (from spec/)."""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tvaspec.evalnp import Evaluator, V          # noqa: E402
from tvaspec.syntax import Call, Num, parse       # noqa: E402
from fractions import Fraction                    # noqa: E402

spec = parse(open(os.path.join(HERE, "constructs", "spec.tvs")).read())
x = np.array([1.0, np.inf, -np.inf, np.nan, -0.0, 2.0])
y = np.array([1.0, np.inf, 5.0, np.nan, 0.0, 2.0 + 2.0 * 2.0])
m = np.array([1, 0, 1, 1, 0, 0])
ev = Evaluator(spec, {"n": 6, "flag": 0}, {"x": x, "y": y, "m": m}, {"x": [1], "y": [1], "m": [1]},
               raw={"x": x.view(np.int64), "y": y.view(np.int64)})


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
bad = [name for name, ok in checks if not ok]
for name, ok in checks:
    print(("ok   " if ok else "FAIL ") + name)
print(f"{len(checks) - len(bad)} of {len(checks)} constructs evaluate as their Lean meaning")
sys.exit(1 if bad else 0)
