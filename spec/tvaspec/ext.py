"""Tables of the second batch of constructs: device facts, element comparisons, dtype-parameter helpers."""
from __future__ import annotations

import dataclasses

# `device.<name>`: the TVA.Device facts a tolerance may use, by name. (Lean term, arity, argument kind, result)
# arguments: "nat" (a natural number), "fmt" (a float dtype name). A result of "q" is a ℚ, read as a real.
DEVICE_FUNS = {
    "relDot16": ("Device.relDot16", 1, "nat", "q"),
    "absDot16": ("Device.absDot16", 1, "nat", "q"),
    "stepRel": ("DotLoop.stepRel Device.relDot16", 1, "nat", "q"),
    "stepAbs": ("DotLoop.stepAbs Device.absDot16", 1, "nat", "q"),
    "u": ("Format.{fmt}.u", 1, "fmt", "q"),
    "eta": ("Format.{fmt}.eta", 1, "fmt", "q"),
    "e8m0Dom": ("Device.e8m0Dom", 1, "nat", "prop"),
    "scaledDomBF16": ("Device.scaledDomBF16", 1, "real", "prop"),
    "relChunk16": ("Device.relChunk16", 1, "nat", "q"),
    "absChunk16": ("Device.absChunk16", 1, "nat", "q"),
}
DEVICE_CONSTS = {n: f"Device.{n}" for n in ("rhoChunk8", "sigmaChunk8", "alphaChunk8", "kappaChunk8",
                                              "rhoLossChunk8", "rhoChunk16", "sigmaChunk16", "alphaChunk16",
                                              "kappaChunk16", "rhoLossChunk16")}
FMT_ELEMS = {"e2m1": "e2m1", "e4m3": "e4m3", "e5m2": "e5m2", "f16": "binary16", "bf16": "bfloat16",
             "f32": "binary32", "f64": "binary64", "f8e5": "e5m2", "f8e4nv": "e4m3"}

# element operations that are helpers for a dtype parameter: fn -> (helper suffix, Lean op, arity, result)
DYN_OPS = {"fadd": ("Add", "FloatV.add", 2, "val"), "fsub": ("Sub", "FloatV.sub", 2, "val"),
           "fmul": ("Mul", "FloatV.mul", 2, "val"), "fdiv": ("Div", "FloatV.div", 2, "val"),
           "ffma": ("Fma", "FloatV.fma", 3, "val"), "fneg": ("Neg", "FloatV.neg", 1, "val"),
           "flt": ("Lt", "FloatV.lt", 2, "bool"), "fle": ("Le", "FloatV.le", 2, "bool"),
           "feq": ("Eq", "FloatV.eq", 2, "bool")}
CMP_OPS = {"flt": "FloatV.lt", "fle": "FloatV.le", "feq": "FloatV.eq",
           "fgt": "FloatV.lt", "fge": "FloatV.le"}        # fgt(x, y) is flt(y, x)


def nodes(obj):
    """Every dataclass node and list entry below `obj`."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        yield obj
        for f in dataclasses.fields(obj):
            yield from nodes(getattr(obj, f.name))
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            yield from nodes(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from nodes(x)


def used_calls(spec) -> set:
    from .syntax import Call
    return {n.fn for n in nodes(spec) if isinstance(n, Call)}
