# `quant_mla_fp8_stage1_bf16`: per-tensor fp8 quantization for absorbed MLA, stage 1 (the scale), SGLang

Every covered launch ends normally; with at least one row, the scale `xs[0]` (`x_s_out`) ends finite and within `2^-22 * ref + 2^-148` of `max(init, ref)`, where `ref = max(amax, eps) / fp8_max` is exact (`amax` the largest `|x|` of the tensor; `eps`, `fp8_max` the `float32` values the kernel receives) and `init` is the scale's initial value; with no row it is unchanged; every other byte is unchanged.

The kernel is `_per_tensor_quant_mla_fp8_stage1` of `source/fp8_mla_stage1.py` (lines 51-71); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.QuantMlaFp8Stage1.claim` in `Claim.lean`.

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
spec quant_mla_fp8_stage1_bf16
  "Every covered launch ends normally; with at least one row, the scale `xs[0]` (`x_s_out`) ends finite and within
   `2^-22 * ref + 2^-148` of `max(init, ref)`, where `ref = max(amax, eps) / fp8_max` is exact (`amax` the
   largest `|x|` of the tensor; `eps`, `fp8_max` the `float32` values the kernel receives) and `init` is the
   scale's initial value; with no row it is unchanged; every other byte is unchanged."
title "per-tensor fp8 quantization for absorbed MLA, stage 1 (the scale), SGLang"
namespace Claims.QuantMlaFp8Stage1
source "source/fp8_mla_stage1.py" lines "51-71"

param H : nat         "`num_head = x.shape[0]`, the grid's second dimension"
param S : nat         "`num_seq = x.shape[1]` (the tokens), the grid's first dimension"
param D : int32       "`head_size = x.shape[2]`"
param BLOCK : const   "`BLOCK_SIZE`: the host passes `triton.next_power_of_2(head_size)`"
param sh : int32      "`x.stride(0)`, the stride between heads"
param ss : int32      "`x.stride(1)`, the stride between tokens"
param eps : double    "`eps` (the host's default `1e-12`)"
param fmax : double   "`fp8_max`, `torch.finfo(torch.float8_e4m3fn).max = 448.0`"

tensor x : bf16[H, S, D] strides [sh, ss, 1] in
  "`x`, a view `[num_head, num_seq, head_size]` with last stride `1` (`q_nope.transpose(0, 1)`)"
tensor xs : f32[1] inout
  "`x_s_out`, the one-element scale (the callers pass zeros; any finite initial value is covered)"

launch _per_tensor_quant_mla_fp8_stage1(x, xs, D, sh, ss, eps, fmax, BLOCK)
  grid (S, H)
  blocks [[BLOCK]]

translate style other_conv = "fold"

require block : D <= BLOCK  "a row fits in the block (the host's `BLOCK_SIZE` is the next power of two)"
require seqs : S <= 2^22    "the tokens of a batch: at most `2^22`"
require offsets : H * S > 0 -> (H - 1) * sh + (S - 1) * ss < 2^31
  "the kernel's `int32` row offset `head_id * x_stride_h + seq_id * x_stride_s` does not wrap (a kernel limit:
   it wraps on a view spanning more than `2^31` elements, far beyond the callers' batches)"
require eps_pos : 0 < f32(eps)  "a positive `float32` `eps`"
require fmax_range : 4 <= f32(fmax)
  "`fp8_max` at least `4` (the host's is `448`), so every quotient is at most `2^126`, the domain of the
   division's accuracy"

assume x_finite : forall h < H, s < S, j < D: finite(x[h, s, j])  "every input is a finite `bfloat16`"
assume xs_finite : finite(init(xs[0]))  "the scale starts finite"

def amax() : real := max(h < H: max(s < S: max(j < D: |x[h, s, j]|)))  "the tensor's largest absolute value, exact"
def ref() : real := max(amax(), f32(eps)) / f32(fmax)
  "the exact scale: the largest of `amax` and `eps`, divided by `fp8_max` (each row's quotient is
   `max(amax(row), eps) / fp8_max`, and the largest of them is this)"

ensure scale : if H * S == 0 then identical(xs[0], init(xs[0]))
    else |xs[0] - max(init(xs[0]), ref())| <= 2^-22 * ref() + 2^-148
  "with no row the scale keeps its bits; otherwise it is the largest of its initial value and the rows'
   `float32` quotients (`tl.atomic_max`, in any order), each the platform's division (`div.full.f32`,
   within `2^-22` relative plus `2^-148` of the exact quotient, `Device.DivFull`), so it is within that
   bound, taken at the largest quotient `ref`, of `max(init, ref)`"

gen x := "np.zeros(shape) if S == 7 else rng.standard_normal(shape) * 2.0 ** rng.integers(-6, 7, shape)"
  "values across several binades; the instance with `S = 7` has all zeros, so `eps` is the scale"
gen xs := "rng.choice(np.array([0.0, 0.0, 0.0, 1.5, 2.0 ** -45, -3.0]), shape)"
  "zero as the callers pass it, and initial values above and below the rows' quotients"

instance setup_dsv3_q_tp8_s1 { H = 16, S = 1, D = 128, BLOCK = 128, sh = 192, ss = 3072, eps = 1e-12, fmax = 448.0 }
  "DeepSeek-V3 at TP 8, `q_nope.transpose(0, 1)` of `q` `[1, 16, 192]`: one decode token"
instance setup_dsv3_q_tp8_s300 { H = 16, S = 300, D = 128, BLOCK = 128, sh = 192, ss = 3072, eps = 1e-12, fmax = 448.0 }
  "the same, `300` tokens"
instance setup_dsv3_o_tp8_s64 { H = 16, S = 64, D = 512, BLOCK = 512, sh = 512, ss = 8192, eps = 1e-12, fmax = 448.0 }
  "DeepSeek-V3 at TP 8, `attn_output.transpose(0, 1)` of `[64, 16, 512]` (`kv_lora_rank = 512`)"
instance setup_dsv3_q_tp1_s4096 { H = 128, S = 4096, D = 128, BLOCK = 128, sh = 192, ss = 24576, eps = 1e-12, fmax = 448.0 }
  "DeepSeek-V3 at TP 1 (`128` heads), `4096` tokens"
instance setup_dsv3_o_tp1_s1024 { H = 128, S = 1024, D = 512, BLOCK = 512, sh = 512, ss = 65536, eps = 1e-12, fmax = 448.0 }
  "DeepSeek-V3 at TP 1, the attention output of `1024` tokens"
instance setup_v2lite_q_s33 { H = 16, S = 33, D = 128, BLOCK = 128, sh = 192, ss = 3072, eps = 1e-12, fmax = 448.0 }
  "DeepSeek-V2-Lite (`16` heads), `33` tokens"
instance setup_contig_s5_d100 { H = 3, S = 5, D = 100, BLOCK = 128, sh = 500, ss = 100, eps = 1e-12, fmax = 448.0 }
  "a contiguous `[3, 5, 100]` tensor: a masked tail of `28` lanes"
instance setup_zeros { H = 4, S = 7, D = 128, BLOCK = 128, sh = 192, ss = 768, eps = 1e-12, fmax = 448.0 }
  "an all-zero tensor: the scale is `eps / 448`"
instance setup_empty { H = 16, S = 0, D = 128, BLOCK = 128, sh = 192, ss = 3072, eps = 1e-12, fmax = 448.0 }
  "no token: the empty grid"

witness setup_dsv3_q_tp8_s1
```
