# `wo_a_partial_bf16`: DeepSeek-V4 WO-A split-K partial products (bf16 inputs, float32 partials), SGLang

DeepSeek-V4 WO-A split-K partial products, SGLang: a program takes one tile of 64 output columns (axis 0), one of the 2 groups (axis 1) and one of 8 parts of 512 consecutive `k` (axis 2), multiplies the 16-row tile of `x` (rows from `M` on load as zero) by the group's weight rows over its part in four `bfloat16` `tl.dot`s of 128 `k` added into a `float32` accumulator, and stores rows `m < M`. Every covered launch ends normally; each element `(s, m, g, n)` of `p` is, when the two rows' 512 elements of part `s` are finite and their lifted magnitude `mag` is at most `2^120`, finite and within `(2^-13 + 2^-18) mag + 2^-112` of the exact sum `S` over the part; every other byte is unchanged.

The kernel is `_wo_a_partial` of `source/dsv4_wo_a.py` (lines 49-67); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.WoAPartial.claim` in `Claim.lean`.

`Claim.lean` is generated from the spec below by TVA's spec tool (`tva-spec lean`; `spec/README.md` of
TVA) and is its meaning: where the spec and `Claim.lean` seem to disagree, `Claim.lean` is the claim. How the
one maps to the other:

- the model is the kernel's machine translation (`## The translation` in `Claim.lean`), at the signature the
  `launch` gives;
- each `param` and `tensor` is a field of `Inst` (a tensor is its storage, a `Buf`); element `t[i, j]` of a
  tensor is element `tIdx d i j` of its storage (strides as declared, contiguous by default);
- `Inst.ok` holds the spec's `require` clauses and the conditions every launch needs, marked "(auto)": each
  `int32`/`int64` param's range, each storage holding its tensor (`_fits`), distinct output elements at distinct
  storage elements (`_inj`), outputs sharing no byte with other tensors (`_disj`), the grid within CUDA's
  limits, Triton's block shapes (`blocks`), the translation's own side conditions (`translated`);
- `Pre`: every storage valid, and the `assume` clauses (`Assumes`) on the initial values;
- `Post`: the tensors' values, as functions (`x : Nat → Nat → F32`): an input's initial values, an output's
  final ones (an `inout`'s initial ones are `t_init`); they satisfy the `ensure` clauses (`Ensures`); every
  byte outside the elements the launch writes is unchanged;
- a comparison that uses a float element as a number holds only where that element is finite (`isFinite`
  conjuncts, and `<def>_ok` for a `def` whose value uses elements); `==` between float elements is
  `FloatV.NaNEq`, `identical` is equality of the bits; `a - b` of naturals is an integer subtraction;
- each `instance` is a covered launch (`inst_<name>`, `inst_<name>_ok`); `claim_satisfiable` shows the
  conditions can hold together (at the `witness` instance when the spec has an `assume`).

## The spec

```
spec wo_a_partial_bf16
  "DeepSeek-V4 WO-A split-K partial products, SGLang: a program takes one tile of 64 output columns (axis 0), one of the 2
   groups (axis 1) and one of 8 parts of 512 consecutive `k` (axis 2), multiplies the 16-row tile of `x` (rows from `M` on
   load as zero) by the group's weight rows over its part in four `bfloat16` `tl.dot`s of 128 `k` added into a `float32`
   accumulator, and stores rows `m < M`. Every covered launch ends normally; each element `(s, m, g, n)` of `p` is, when the
   two rows' 512 elements of part `s` are finite and their lifted magnitude `mag` is at most `2^120`, finite and within
   `(2^-13 + 2^-18) mag + 2^-112` of the exact sum `S` over the part; every other byte is unchanged."
title "DeepSeek-V4 WO-A split-K partial products (bf16 inputs, float32 partials), SGLang"
namespace Claims.WoAPartial
source "source/dsv4_wo_a.py" lines "49-67" kernel "_wo_a_partial"

param M : const   "`M`: the tokens, `x.shape[0]` (the host asserts `2 <= m <= 8`), a `tl.constexpr`"
param SX : const  "`SX`: `x.stride(0)` in elements (the host asserts `>= 8192`), a `tl.constexpr`"

tensor x : bf16[M, 2, 4096] strides [SX, 4096, 1] in  "`X`: the attention output viewed as `[m, 2, 4096]`, `stride(1) = 4096`, `stride(2) = 1`"
tensor w : bf16[2, 1024, 4096] in                     "`W`: the WO-A weight `[2, 1024, 4096]`, contiguous"
tensor p : f32[8, M, 2, 1024] out                     "`P`: the partial sums `[8, m, 2, 1024]`, contiguous, allocated by the host"

launch wo_a_partial(x, w, p, M, SX)
  grid (16, 2, 8)
  blocks [[16], [64], [128], [16, 64], [16, 1], [1, 128], [16, 128], [1, 64], [128, 1], [128, 64]]
  num_warps = 4  num_stages = 3

translate ttir M = 4, SX = 8192

require M_range : 1 <= M and M <= 16
  "a limit of the kernel: one tile of 16 rows holds every token (the host passes `2 <= M <= 8`)"
require x_wrap : (M - 1) * SX + 8192 <= 2^31
  "a limit of the kernel: the `int32` offsets `m * SX + group * 4096 + k` of the rows `m < M` do not wrap"

def S(s : nat, m : nat, g : nat, n : nat) : real := sum(k < 512: x[m, g, 512 * s + k] * w[g, n, 512 * s + k])
  "the exact sum of part `s`: row `m` of group `g` of `x` times row `n` of group `g` of `w`, over `k` in `[512 s, 512 s + 512)`"
def mag(s : nat, m : nat, g : nat, n : nat) : real :=
    sum(k < 512: liftmag(bf16, x[m, g, 512 * s + k]) * liftmag(bf16, w[g, n, 512 * s + k]))
  "the sum of the products' lifted magnitudes (`Device.liftMag`: a subnormal counts as `2^-126`)"
def tol(s : nat, m : nat, g : nat, n : nat) : real := (2^-13 + 2^-18) * mag(s, m, g, n) + 2^-112
  "the tolerance: four steps `acc += tl.dot` of 128 `k` (`Device.DotBF16`: `130 * 2^-22` of each step's `|acc|` and lifted
   magnitude, then the `float32` addition) give `DotLoop.bound (stepRel relDot16 128) (stepAbs absDot16 128) 4 mag`, below
   `1.2470 * 10^-4 mag + 2^-116`; `2^-13 + 2^-18` is `1.2589 * 10^-4`"

ensure out : forall s < 8, m < M, g < 2, n < 1024:
    (forall k < 512: finite(x[m, g, 512 * s + k]) and finite(w[g, n, 512 * s + k])) and mag(s, m, g, n) <= 2^120 ->
      finite(p[s, m, g, n]) and |p[s, m, g, n] - S(s, m, g, n)| <= tol(s, m, g, n)
  "each partial sum is finite and within the tolerance of the exact sum of its part, when the two rows' elements of the
   part are finite and their lifted magnitude has room"

instance setup_m2 { M = 2, SX = 8192 }  "verify with 2 tokens, contiguous `o`"
instance setup_m3 { M = 3, SX = 8192 }
instance setup_m4 { M = 4, SX = 8192 }
instance setup_m5 { M = 5, SX = 8192 }
instance setup_m6 { M = 6, SX = 8192 }
instance setup_m7 { M = 7, SX = 8192 }
instance setup_m8 { M = 8, SX = 8192 }  "verify with 8 tokens, contiguous `o`"
instance setup_m4_heads64 { M = 4, SX = 32768 }  "`o[:, tp_slice, :]` of a 64-head attention output (`stride(0) = 64 * 512`)"
instance setup_m8_heads128 { M = 8, SX = 65536 }  "`o[:, tp_slice, :]` of a 128-head attention output (`stride(0) = 128 * 512`)"
instance setup_m2_heads128 { M = 2, SX = 65536 }
```
