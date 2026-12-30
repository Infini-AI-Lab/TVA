"""The translator's target language: every Lean construct a translation may name (`dsl_check.py` checks that each
exists in the library and that no translation uses anything else; `DSL.md` lists them with their Lean types and
docstrings). Adding a name here is a deliberate change: review the Lean definition it names (its docstring cites the
Triton source it models). Dynamic templates in the translator (`tl.{op}`, `tl.sum{c}`, `tl.atomic_{op}{_unused}`, ...)
are listed expanded."""

GROUPS = [
    ("Program structure", [
        "tl.program_id", "tl.num_programs", "tl.forRange", "tl.staticRange", "tl.pyRange", "tl.whileLoop", "tl.assume", "tl.static_assert",
    ]),
    ("Memory", [
        "tl.load", "tl.load1", "tl.store", "tl.store1", "tl.desc_load", "tl.desc_store", "tl.desc_atomic",
        "tl.atomic_add", "tl.atomic_add_unused", "tl.atomic_max", "tl.atomic_max_unused", "tl.atomic_min",
        "tl.atomic_min_unused", "tl.atomic_xchg", "tl.atomic_xchg_unused", "tl.atomic_cas", "tl.atomic_cas_unused", "tl.atomic_and", "tl.atomic_and_unused", "tl.atomic_or", "tl.atomic_or_unused", "tl.atomic_xor", "tl.atomic_xor_unused",
        "tl.intToPtr", "Ptr.mk",
    ]),
    ("Compiler hints", [
        "tl.multiple_of", "tl.multiple_ofN", "tl.multiple_of1", "tl.max_contiguous", "tl.max_contiguousN",
        "tl.max_contiguous_multiple_of", "tl.max_contiguous_multiple_ofN", "tl.max_constancy", "tl.max_constancyN",
    ]),
    ("Creation", [
        "tl.arange", "tl.zeros", "tl.full", "Tensor.scalar",
    ]),
    ("Float arithmetic (rounding)", [
        "tl.add", "tl.addc", "tl.sub", "tl.subc", "tl.mul", "tl.div", "tl.mul_add", "tl.fma", "tl.div_rn", "tl.sqrt_rn", "tl.neg", "tl.abs",
        "tl.maximum", "tl.minimum", "tl.exp", "tl.exp2", "tl.log", "tl.log2", "tl.sin", "tl.cos", "tl.sqrt",
        "tl.rsqrt", "tl.erf", "tl.sigmoid",
    ]),
    ("Integer arithmetic", [
        "tl.idiv", "tl.irem", "tl.py.floordiv", "tl.py.mod", "tl.shl", "tl.ashr", "tl.lshr", "tl.imaximum", "tl.iminimum",
        "IntV.ofInt", "IntV.ofNat", "IntV.cast", "IntV.and", "IntV.or", "IntV.xor", "IntV.not", "IntV.max",
        "IntV.min", "IntV.eq", "IntV.lt", "IntV.le",
    ]),
    ("Conversions", [
        "tl.convert", "tl.cvt", "tl.cvt8", "tl.cvtFrom8", "tl.itof", "tl.ftoi", "tl.bitcast", "Tensor.castInt",
    ]),
    ("Float constants", [
        "FloatV.ofPat", "FloatV.ofRat", "FloatV.litF32", "FloatV.litF16", "FloatV.litBF16", "FloatV.eq", "FloatV.ne", "FloatV.lt", "FloatV.le",
        "Operand.f32Range",
    ]),
    ("Comparisons and logic (exact)", [
        "Tensor.lt", "Tensor.le", "Tensor.eq", "Tensor.flt", "Tensor.fle", "Tensor.feq", "Tensor.fne",
        "Tensor.and", "Tensor.or", "Tensor.not", "tl.where",
    ]),
    ("Shapes and layout (exact)", [
        "Tensor.map", "Tensor.map2", "Tensor.row", "Tensor.bcastRows", "Tensor.bcastCols", "Tensor.broadcastTo",
        "Shape.bcastOk", "Shape.dim", "Tensor.unsqueeze0", "Tensor.unsqueeze1", "Tensor.reshape", "Tensor.permute",
        "Tensor.trans", "Tensor.split", "tl.join", "tl.reshape_any",
    ]),
    ("Reductions and scans", [
        "tl.sum", "tl.sumc", "tl.sum0", "tl.sum0c", "tl.sum1", "tl.sum1c", "tl.maxAll", "tl.max0", "tl.max1",
        "tl.argmaxAll", "tl.argmax0", "tl.argmax1", "tl.cumsum", "tl.cumsumc", "tl.icumsum", "tl.sort", "tl.histogram",
        "Tensor.foldAll", "Tensor.foldRows", "Tensor.foldCols",
    ]),
    ("Dots", [
        "tl.dot", "tl.dot_add", "tl.dot_scaled",
    ]),
    ("Random numbers", [
        "tl.rand", "tl.randint",
    ]),
]

NAMES = {n for _, ms in GROUPS for n in ms}
