# `gdn_gating_bf16`: Gated DeltaNet gating, SGLang

Every covered launch ends normally; for every token `i < batch` and head `h < num_heads`, with `A = A_log[h]`, `x = a[i, h] + dt_bias[h]` and `bb = b[i, h]` read from the initial memory, `g[i, h]` is a finite `float32` within `gTol(A, x)` of `-e^A * softplus(x)`, or `-inf` where the exact value is at the top of `float32`'s range, `beta_output[i, h]` is a finite `float32` within `bTol(bb)` of `sigmoid(bb)`, and every other byte is unchanged.

The kernel is `fused_gdn_gating_kernel` of `source/fused_gdn_gating.py` (lines 53-84); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.GdnGating.claim` in `Claim.lean`.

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
spec gdn_gating_bf16
  "Every covered launch ends normally; for every token `i < batch` and head `h < num_heads`, with `A = A_log[h]`,
   `x = a[i, h] + dt_bias[h]` and `bb = b[i, h]` read from the initial memory, `g[i, h]` is a finite `float32`
   within `gTol(A, x)` of `-e^A * softplus(x)`, or `-inf` where the exact value is at the top of `float32`'s range,
   `beta_output[i, h]` is a finite `float32` within `bTol(bb)` of `sigmoid(bb)`, and every other byte is unchanged."
title "Gated DeltaNet gating, SGLang"
namespace Claims.GdnGating
source "source/fused_gdn_gating.py" lines "53-84" kernel "fused_gdn_gating_kernel"

param batch : nat         "`a.shape[0]`, the grid's first axis (the number of tokens)"
param H : const           "`num_heads` (`a.shape[1]`), the constexpr `NUM_HEADS`"
param stride_a : int32    "`a.stride(0)`, in elements"
param stride_b : int32    "`b.stride(0)`, in elements"

tensor A_log : f32[H] in                       "`A_log`: `float32`, `[num_heads]`"
tensor a : bf16[batch, H] strides [stride_a, 1] in
  "`a`: `bfloat16`, `[batch, num_heads]` at row stride `stride_a`, unit stride along heads"
tensor b : bf16[batch, H] strides [stride_b, 1] in    "`b`: `bfloat16`, `[batch, num_heads]` at row stride `stride_b`"
tensor dt_bias : bf16[H] in                    "`dt_bias`: `bfloat16`, `[num_heads]`"
tensor g : f32[batch, H] out                   "`g`: `float32`, `[1, batch, num_heads]`, contiguous"
tensor bout : f32[batch, H] out                "`beta_output`: `float32`, `[1, batch, num_heads]`, contiguous"

launch fused_gdn_gating_kernel(g, bout, A_log, a, b, dt_bias, 1, stride_a, stride_b, H, 1.0, 20.0, 8)
  grid (batch, 1, cdiv(H, 8))
  blocks [[8]]
  num_warps = 1  num_stages = 3

require batch_ctx : batch <= 2^22  "`batch` is the number of tokens of the extend batch: a context length"
require flat_le : batch * H <= 2^31
  "the `int32` output offset `i_b * num_heads + h` of every written element is below `2^31`"
require arow_le : (batch - 1) * stride_a + H <= 2^31
  "the `int32` offset `i_b * stride_a + h` of every element of `a` read is below `2^31`"
require brow_le : (batch - 1) * stride_b + H <= 2^31
  "the `int32` offset `i_b * stride_b + h` of every element of `b` read is below `2^31`"

def ExpRoom(t : real) : prop :=
  (1 + (2^-22 + 2^-23 * |t|)) * exp(t) + 2^-140 <= maxval(f32)
  "`tl.exp` of `t` has room in `float32` by the device fact `Device.ExpF32` taken at `X = |t|`"
def spRef(x : real) : real := if x <= 20 then log(1 + exp(x)) else x
  "the exact softplus with the kernel's constants (`beta = 1`, `threshold = 20`)"
def gRef(A : real, x : real) : real := -(exp(A) * spRef(x))  "the exact decay `-e^A * softplus(x)`"
def sigRef(bb : real) : real := 1 / (1 + exp(-bb))  "the exact write strength `sigmoid(b)`"
def gMag(A : real, x : real) : real := (exp(A) + 2^-121) * (spRef(x) + 2^-6)
  "the scale of `g`'s tolerance"
def gEps(A : real) : real := 2^-23 * (64 + min(|A|, 128))
  "the relative tolerance of `g`: `2^-23 * (64 + |A|)`, `|A|` capped at `128`"
def gTol(A : real, x : real) : real := gEps(A) * gMag(A, x)  "the tolerance of `g`"
def bTol(bb : real) : real := 2^-7 * |sigRef(bb)| + 2^-133
  "the tolerance of `beta_output`: twice the `bfloat16` rounding and `2^-133`"

assume A_ok : forall h < H: finite(A_log[h]) and ExpRoom(A_log[h])
  "every `A_log` is finite and `exp(A_log[h])` does not overflow (`A_log[h] <= 88.72282`)"
assume ab_ok : forall i < batch, h < H:
    finite(a[i, h]) and finite(dt_bias[h]) and a[i, h] + dt_bias[h] < 2^128 - 2^103
  "`a` and `dt_bias` are finite, and the `float32` sum does not round to `+inf`"
assume b_ok : forall i < batch, h < H: finite(b[i, h]) and ExpRoom(-b[i, h])
  "every `b` is finite and `exp(-b)` does not overflow"

ensure g_ok : forall i < batch, h < H:
    (|g[i, h] - gRef(A_log[h], a[i, h] + dt_bias[h])| <= gTol(A_log[h], a[i, h] + dt_bias[h]))
    or (g[i, h] == -inf and
        maxval(f32) <= |gRef(A_log[h], a[i, h] + dt_bias[h])| + gTol(A_log[h], a[i, h] + dt_bias[h]))
  "`g` is a finite `float32` within `gTol` of `gRef`, or `-inf` where the exact value is at the edge of the range"
ensure beta_ok : forall i < batch, h < H: |bout[i, h] - sigRef(b[i, h])| <= bTol(b[i, h])
  "`beta_output` is a finite `float32` within `bTol` of `sigRef`"

instance b1_h32 { batch = 1, H = 32, stride_a = 32, stride_b = 32 }
instance b1_h48_split { batch = 1, H = 48, stride_a = 96, stride_b = 96 }
instance b4_h8_split { batch = 4, H = 8, stride_a = 16, stride_b = 16 }
instance b16_h48_split { batch = 16, H = 48, stride_a = 96, stride_b = 96 }
instance b32_h24_split { batch = 32, H = 24, stride_a = 48, stride_b = 48 }
instance b7_h4 { batch = 7, H = 4, stride_a = 4, stride_b = 4 }
instance b513_h16 { batch = 513, H = 16, stride_a = 16, stride_b = 16 }
instance b8192_h32 { batch = 8192, H = 32, stride_a = 32, stride_b = 32 }
instance b32768_h32_split { batch = 32768, H = 32, stride_a = 64, stride_b = 64 }
instance qwen3next_tp1 { batch = 65536, H = 32, stride_a = 64, stride_b = 64 }
instance qwen3next_tp2 { batch = 65536, H = 16, stride_a = 16, stride_b = 16 }
instance qwen3next_tp4 { batch = 32768, H = 8, stride_a = 16, stride_b = 16 }
instance qwen3next_tp8 { batch = 65536, H = 4, stride_a = 8, stride_b = 8 }
instance qwen35_tp1 { batch = 65536, H = 48, stride_a = 96, stride_b = 96 }
instance qwen35_tp2 { batch = 32768, H = 24, stride_a = 24, stride_b = 24 }

witness b7_h4 unfold
```
