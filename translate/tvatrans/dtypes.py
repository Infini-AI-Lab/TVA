"""Triton's dtypes and its promotion rules: a port of `TVA.Triton.Promote` (lean/TVA/Triton/Promote.lean),
which is the one statement of them. Each function names the Lean definition it follows."""
import struct

# name: (Lean constructor, Lean value type, Triton name)
TABLE = {
    "i1": (".i1", "Bool", "int1"), "i8": (".i8", "I8", "int8"), "i16": (".i16", "I16", "int16"),
    "i32": (".i32", "I32", "int32"), "i64": (".i64", "I64", "int64"),
    "u8": (".u8", "U8", "uint8"), "u16": (".u16", "U16", "uint16"), "u32": (".u32", "U32", "uint32"),
    "u64": (".u64", "U64", "uint64"),
    "f16": (".f16", "F16", "float16"), "bf16": (".bf16", "BF16", "bfloat16"), "f32": (".f32", "F32", "float32"),
    "f64": (".f64", "F64", "float64"), "f8e5": (".f8e5", "F8E5", "float8e5"), "f8e4nv": (".f8e4nv", "F8E4", "float8e4nv"),
}
# the Triton spellings of each dtype in a source (`tl.float32`, `tl.fp32`, ...)
SOURCE_NAMES = {
    "int1": "i1", "int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
    "uint8": "u8", "uint16": "u16", "uint32": "u32", "uint64": "u64",
    "float16": "f16", "fp16": "f16", "half": "f16", "bfloat16": "bf16", "float32": "f32", "fp32": "f32",
    "float": "f32", "float64": "f64", "fp64": "f64", "double": "f64", "float8e5": "f8e5", "float8e4nv": "f8e4nv",
}
FORMAT = {"f16": "Format.binary16", "bf16": "Format.bfloat16", "f32": "Format.binary32", "f64": "Format.binary64",
          "f8e5": "Format.e5m2", "f8e4nv": "Format.e4m3"}
WIDTH = {"i1": 1, "i8": 8, "u8": 8, "i16": 16, "u16": 16, "i32": 32, "u32": 32, "i64": 64, "u64": 64,
         "f16": 16, "bf16": 16, "f32": 32, "f64": 64, "f8e5": 8, "f8e4nv": 8}


def ctor(d):
    return TABLE[d][0]


def val(d):
    return TABLE[d][1]


def is_int(d):  # DType.isTritonInt (int1 included)
    return d[0] in "iu"


def is_float(d):
    return not is_int(d)


def is_signed(d):  # DType.isSigned: int1 is unsigned
    return d in ("i8", "i16", "i32", "i64")


def is_fp8(d):
    return d in ("f8e5", "f8e4nv")


def is_std_float(d):
    return d in ("f16", "bf16", "f32", "f64")


def int_width(d):
    return WIDTH[d] if is_int(d) else 0


def kind(d):  # DType.kind
    return 0 if d == "i1" else 1 if is_int(d) else 2


def int_min(d):
    return -(2 ** (int_width(d) - 1)) if is_signed(d) else 0


def int_max(d):
    return 2 ** (int_width(d) - 1) - 1 if is_signed(d) else 2 ** int_width(d) - 1


def f32_range(x):
    """Operand.f32Range of a Python float."""
    if x == 0 or x != x or x in (float("inf"), float("-inf")):
        return True
    a = abs(x)
    return 2.0 ** -126 <= a <= (2 - 2.0 ** -23) * 2.0 ** 127


def own_type(o):
    """Operand.ownType?: o is ('tensor', d), ('int', v), ('float', x), ('bool', b); v may be None (symbolic int,
    taken to be an int32: the translation records the assumption)."""
    k = o[0]
    if k == "tensor":
        return o[1]
    if k == "bool":
        return "i1"
    if k == "int":
        v = o[1]
        if v is None and len(o) > 2:  # a symbolic int whose dtype the path settles (`range_split`)
            return o[2]
        if v is None or -2 ** 31 <= v < 2 ** 31:
            return "i32"
        if 2 ** 31 <= v < 2 ** 32:
            return "u32"
        if -2 ** 63 <= v < 2 ** 63:
            return "i64"
        if 2 ** 63 <= v < 2 ** 64:
            return "u64"
        return None
    if k == "float":
        return "f32" if o[1] is None or f32_range(o[1]) else "f64"
    raise ValueError(o)


def int_promote(a, b):  # intPromote
    if is_signed(a) == is_signed(b):
        return a if int_width(a) > int_width(b) else b
    if not is_signed(a):
        return a if int_width(a) >= int_width(b) else b
    return b if int_width(b) >= int_width(a) else a


def computation_type(a, a_py, b, b_py, div_mod):  # computationType?
    if a_py != b_py:
        sc, tn = (a, b) if a_py else (b, a)
        if kind(sc) <= kind(tn):
            return "f32" if div_mod and tn in ("f16", "bf16") else tn
    if "f64" in (a, b):
        return "f64"
    if "f32" in (a, b):
        return "f32"
    if "f16" in (a, b):
        return "f32" if div_mod else "f16"
    if a == "bf16" and b == "bf16":
        return "f32" if div_mod else "bf16"
    if "bf16" in (a, b):
        return "f32"
    if is_fp8(a) and is_fp8(b):
        return a if a == b else "f16"
    if not is_int(a) or not is_int(b):
        return None
    if div_mod and is_signed(a) != is_signed(b):
        return None
    return int_promote(a, b)


def is_py(o):
    return o[0] != "tensor"


def common(x, y, div_mod):  # common? (a symbolic Python int is assumed in range)
    a, b = own_type(x), own_type(y)
    if a is None or b is None:
        return None
    r = computation_type(a, is_py(x), b, is_py(y), div_mod)
    if r is None:
        return None
    for o in (x, y):
        if o[0] in ("int", "float") and o[1] is not None:
            v = o[1]
            if is_int(r) and not is_signed(r) and v < 0:
                return None
            if o[0] == "int" and is_int(r) and not (int_min(r) <= v <= int_max(r)):
                return None
    return r


BINOPS = ("add", "sub", "mul", "div", "floordiv", "mod", "band", "bor", "bxor", "shl", "shr",
          "lt", "le", "gt", "ge", "eq", "ne", "minimum", "maximum")


def to_tensor(o):
    d = own_type(o)
    return None if d is None else ("tensor", d)


def binop_typing(op, x, y):
    """BinOp.typing?: (operand dtype, result dtype) or None (rejected). x, y as in own_type."""
    if is_py(x) and is_py(y):
        return None
    if op in ("add", "sub", "mul"):
        r = common(x, y, False)
        return None if r is None else (r, r)
    if op == "div":
        r = common(x, y, True)
        return None if r is None else (("f32", "f32") if is_int(r) else (r, r))
    if op == "floordiv":
        r = common(x, y, True)
        return (r, r) if r is not None and is_int(r) else None
    if op == "mod":
        r = common(x, y, True)
        return None if r is None else (r, r)
    if op in ("band", "bor", "bxor", "shl", "shr"):
        r = common(x, y, False)
        return (r, r) if r is not None and is_int(r) else None
    if op in ("lt", "le", "gt", "ge", "eq", "ne"):
        x2, y2 = to_tensor(x), to_tensor(y)
        if x2 is None or y2 is None:
            return None
        r = common(x2, y2, False)
        return None if r is None else (r, "i1")
    if op in ("minimum", "maximum"):
        x2, y2 = to_tensor(x), to_tensor(y)
        if x2 is None or y2 is None:
            return None
        f = lambda o: ("tensor", "f32") if o == ("tensor", "bf16") else o
        r = common(f(x2), f(y2), False)
        return None if r is None else (r, r)
    raise ValueError(op)


def where_typing(x, y):
    r = common(x, y, False)
    return None if r is None else (r, r)


# ---- Python floats as Lean constants (TVA.Base.Float.Literal) ----

def f64_pat(x):
    """The float64 bit pattern of a Python float, as Lean writes it (`0x...`, `0` for +0)."""
    n = struct.unpack("<Q", struct.pack("<d", x))[0]
    return "0" if n == 0 else f"0x{n:016X}"


LIT = {"f64": "FloatV.litF64", "f32": "FloatV.litF32", "f16": "FloatV.litF16", "bf16": "FloatV.litBF16"}
