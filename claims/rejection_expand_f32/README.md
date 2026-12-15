# `rejection_expand_f32`: per-request values expanded to tokens, vLLM rejection sampler

Every covered launch ends normally; for each request `r` and each position `j` from the request's first position `start_r` up to `cu[r] - 1`, output element `j` holds `x[r]` bit for bit, or the replacement (`replace_to` converted to the dtype) when `x[r]` equals `replace_from` (converted likewise, an ordered float comparison); every other byte is unchanged.

The kernel is `expand_kernel` of `source/rejection_expand.py` (lines 107-128); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.RejectionExpand.claim` in `Claim.lean`.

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
spec rejection_expand_f32
  "Every covered launch ends normally; for each request `r` and each position `j` from the request's
   first position `start_r` up to `cu[r] - 1`, output element `j` holds `x[r]` bit for bit, or the
   replacement (`replace_to` converted to the dtype) when `x[r]` equals `replace_from` (converted
   likewise, an ordered float comparison); every other byte is unchanged."
title "per-request values expanded to tokens, vLLM rejection sampler"
namespace Claims.RejectionExpand
source "source/rejection_expand.py" lines "107-128" kernel "expand_kernel"
translate style if_value = "do"

param dt : dtype {f32, i32}  "the dtype of `x` and of the output (`x.new_empty`): `float32` (`temperature`, `top_p`) or `int32` (`top_k`)"
param B : nat                "`batch_size = x.shape[0]`: the grid, one program per request"
param N : nat                "`num_tokens`: the output's length"
param rf : sint32            "`replace_from`: an `int32` argument"
param rt : sint32            "`replace_to`: an `int32` argument"

tensor out : dt[N] inout  "`expanded_x`, the output: a contiguous `[num_tokens]` tensor (written at the requests' positions only)"
tensor inp : dt[B] in     "`x`: a contiguous `[batch_size]` tensor"
tensor cu : i32[B] in     "`cu_num_tokens`: a contiguous `[batch_size]` `int32` tensor"

launch expand_kernel(out, inp, cu, rf, rt, 128)
  grid (B)
  blocks [[128]]
  num_warps = 4  num_stages = 3

require b_pos : 1 <= B  "at least one request"
require b_le : B <= 8192  "`batch_size` is a batch size: at most `8192`"

require rf_exact : dt == f32 -> -2^24 < rf < 2^24
  "on `float32`, `replace_from` is exactly representable (the language cannot say \"the `float32` nearest to `replace_from`\"; vLLM passes `0`)"
require rt_exact : dt == f32 -> -2^24 < rt < 2^24
  "on `float32`, `replace_to` is exactly representable (vLLM passes `0` and `1`)"

def start(r : nat) : int := if r == 0 then 0 else cu[nat(r - 1)]
  "request `r`'s first position: `0` for the first request, else `cu[r-1]`"
def count(r : nat) : int := cu[r] - start(r)
  "request `r`'s number of tokens `n_r`"
def repl(r : nat) : prop :=
  inp[r] == rf
  "request `r`'s value equals `replace_from` (on `float32`: the ordered float comparison, `-0` equals `+0`, a NaN equals nothing)"

assume counts : forall r < B: 0 <= count(r) <= 128
  "`cu` holds the inclusive running sums of the token counts, each in `[0, 128]` (`MAX_SPEC_LEN`)"
assume total : cu[nat(B - 1)] <= N  "the number of tokens is at most the output's length"

writes out[nat(start(r) + p)] for r < B, p < 128 if p < count(r)  "request `r`'s positions of the output"

ensure expand : forall r < B: forall j in nat(start(r))..nat(cu[r]):
    (if repl(r) then
       (out[j] == rt and (rt == 0 -> bits(out[j]) == 0))
     else identical(out[j], inp[r]))
  "the request's value, replaced by `replace_to` when it equals `replace_from`"

gen inp := "np.where(rng.random(shape) < 0.3, rf, rng.integers(-3, 4, shape)).astype(np.float32 if dt == 'f32' else np.int32)"
  "small values, many equal to `replace_from`"
gen cu := "np.cumsum(np.minimum(rng.integers(0, 129, shape), N // max(B, 1))).astype(np.int32)"
  "running sums of counts in `[0, 128]` whose total is at most `N`"

instance setup_docstring { dt = f32, B = 3, N = 6, rf = 0, rt = 0 }
instance setup_b1_k1_temperature { dt = f32, B = 1, N = 1, rf = 0, rt = 1 }
instance setup_b1_k1_top_k { dt = i32, B = 1, N = 1, rf = 0, rt = 0 }
instance setup_b1_k1_top_p { dt = f32, B = 1, N = 1, rf = 0, rt = 0 }
instance setup_b8_k3_temperature { dt = f32, B = 8, N = 24, rf = 0, rt = 1 }
instance setup_b8_k3_top_k { dt = i32, B = 8, N = 24, rf = 0, rt = 0 }
instance setup_b8_k3_top_p { dt = f32, B = 8, N = 24, rf = 0, rt = 0 }
instance setup_b64_k5_temperature { dt = f32, B = 64, N = 176, rf = 0, rt = 1 }
instance setup_b64_k5_top_k { dt = i32, B = 64, N = 176, rf = 0, rt = 0 }
instance setup_b64_k5_top_p { dt = f32, B = 64, N = 176, rf = 0, rt = 0 }
instance setup_b256_k4_temperature { dt = f32, B = 256, N = 481, rf = 0, rt = 1 }
instance setup_b256_k4_top_k { dt = i32, B = 256, N = 481, rf = 0, rt = 0 }
instance setup_b256_k4_top_p { dt = f32, B = 256, N = 481, rf = 0, rt = 0 }
instance setup_b1024_k8_temperature { dt = f32, B = 1024, N = 4022, rf = 0, rt = 1 }
instance setup_b1024_k8_top_k { dt = i32, B = 1024, N = 4022, rf = 0, rt = 0 }
instance setup_b1024_k8_top_p { dt = f32, B = 1024, N = 4022, rf = 0, rt = 0 }
instance setup_b37_k128_temperature { dt = f32, B = 37, N = 2245, rf = 0, rt = 1 }
instance setup_b37_k128_top_k { dt = i32, B = 37, N = 2245, rf = 0, rt = 0 }
instance setup_b37_k128_top_p { dt = f32, B = 37, N = 2245, rf = 0, rt = 0 }
instance setup_b16_k2_temperature { dt = f32, B = 16, N = 32, rf = 0, rt = 1 }
instance setup_b16_k2_top_k { dt = i32, B = 16, N = 32, rf = 0, rt = 0 }
instance setup_b16_k2_top_p { dt = f32, B = 16, N = 32, rf = 0, rt = 0 }
instance setup_serving_max_temperature { dt = f32, B = 1024, N = 131072, rf = 0, rt = 1 }
instance setup_serving_max_top_k { dt = i32, B = 1024, N = 131072, rf = 0, rt = 0 }
instance setup_serving_max_top_p { dt = f32, B = 1024, N = 131072, rf = 0, rt = 0 }

witness setup_b1_k1_top_k
```
