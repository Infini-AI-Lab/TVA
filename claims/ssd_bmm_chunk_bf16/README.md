# `ssd_bmm_chunk_bf16`: Mamba-2 SSD chunked C.B^T (bf16 inputs, float32 output), SGLang

Every covered launch ends normally; for every element `(c, g, m, n)` of `out` (`nchunks x ngroups x chunk_size x chunk_size`) it holds a `float32` value `v`; if positions `tm = c*C + m` and `tn = c*C + n` are tokens of the sequence with the same `seq_idx`, then whenever row `tm` of `a` and row `tn` of `b` (group `g`) are finite and `dotMag <= 2^120`, `v` is finite and `|v - S| <= T*2^-16*dotMag + 2^-112` with `S` the exact dot product of the two rows, `dotMag = sum liftMag(a)*liftMag(b)` and `T = cdiv(dstate, 32)`; otherwise `v` is exactly `+0.0`; every other byte is unchanged.

The kernel is `_bmm_chunk_fwd_kernel` of `source/ssd_bmm.py` (lines 80-190); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SsdBmm.claim` in `Claim.lean`.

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
spec ssd_bmm_chunk_bf16
  "Every covered launch ends normally; for every element `(c, g, m, n)` of `out` (`nchunks x ngroups x chunk_size x
   chunk_size`) it holds a `float32` value `v`; if positions `tm = c*C + m` and `tn = c*C + n` are tokens of the
   sequence with the same `seq_idx`, then whenever row `tm` of `a` and row `tn` of `b` (group `g`) are finite and
   `dotMag <= 2^120`, `v` is finite and `|v - S| <= T*2^-16*dotMag + 2^-112` with `S` the exact dot product of the two
   rows, `dotMag = sum liftMag(a)*liftMag(b)` and `T = cdiv(dstate, 32)`; otherwise `v` is exactly `+0.0`; every
   other byte is unchanged."
title "Mamba-2 SSD chunked C.B^T (bf16 inputs, float32 output), SGLang"
namespace Claims.SsdBmm
source "source/ssd_bmm.py" lines "80-190" kernel "_bmm_chunk_fwd_kernel"

param T : int32     "`seqlen` (`a.shape[1]`): the packed prefill tokens (also `seq_idx.stride(0)`)"
param G : int32     "`ngroups` (`a.shape[2]`)"
param K : int32     "`K = dstate` (`a.shape[3]`)"
param C : int32     "`chunk_size`"
param aS, aH, aK : int32  "`a.stride(1)`, `a.stride(2)`, `a.stride(3)`, in elements"
param bS, bH, bK : int32  "`b.stride(1)`, `b.stride(2)`, `b.stride(3)`, in elements"
param aB : pyint    "`a.stride(0)`: a Python int, an `int32` argument below `2^31`, else an `int64`"
param bB : pyint    "`b.stride(0)`"
param oB : pyint    "`out.stride(0) = cdiv(T, C) * ngroups * C^2`"
param IS_CAUSAL : bool    "`IS_CAUSAL`: the covered launches pass `False`"
param HAS_SEQ_IDX : bool  "`HAS_SEQ_IDX`: the covered launches pass `seq_idx`"
param dot_dtype : dtype {bf16}  "`dot_dtype`: `tl.bfloat16` (the inputs are `bfloat16`)"

tensor a : bf16[T, G, K] strides [aS, aH, aK] in   "`a_ptr` (`C`): element `(0, t, g, k)`"
tensor b : bf16[T, G, K] strides [bS, bH, bK] in   "`b_ptr` (`B`)"
tensor seq_idx : i32[T] in  "`seq_idx_ptr`: `[1, seqlen]`, contiguous"
tensor out : f32[cdiv(T, C), G, C, C] out  "`out_ptr`: `[1, cdiv(T, C), ngroups, chunk_size, chunk_size]`, allocated by the host"

launch bmm_chunk_fwd_kernel(a, b, out, seq_idx, T, C, K, G, aB, aS, aH, aK, bB, bS, bH, bK, oB,
    int32(G * C * C), int32(C * C), int32(C), int32(1), T, 1,
    IS_CAUSAL, dot_dtype, HAS_SEQ_IDX, 64, 128, 32)
  grid (cdiv(C, 64) * cdiv(C, 128), 1, cdiv(T, C) * G)
  blocks [[64], [128], [32], [64, 32], [32, 128], [64, 128]]
  num_warps = 4  num_stages = 4

require not_causal : not IS_CAUSAL  "`IS_CAUSAL = False` (`ssd_combined.py:165`): every element of each chunk's block is computed"
require has_seq : HAS_SEQ_IDX  "`HAS_SEQ_IDX = True`: `seq_idx` is always built for an extend batch"
require T_pos : 0 < T  "at least one token"
require G_pos : 0 < G  "at least one group"
require K_pos : 0 < K  "at least one state element"
require C_pow2 : pow2(C)  "`chunk_size` is a power of two (the code base asserts it)"
require C_ge : 2 <= C  "`chunk_size` is at least `2`"
require K_le : K <= 2^10  "`dstate <= 2^10`: at most `32` steps, so the tolerance stays below `2^-11` of the products' magnitudes"
require T_le : T <= 2^22  "`seqlen`, the packed prefill tokens, is a context length"
require aB_range : 0 <= aB and aB < 2^63  "`a.stride(0)` is an `int32` or `int64` argument"
require bB_range : 0 <= bB and bB < 2^63  "`b.stride(0)` is an `int32` or `int64` argument"
require oB_eq : oB == cdiv(T, C) * (G * (C * C))  "`out.stride(0)` of the host's contiguous `out`"
require oC_lt : G * (C * C) < 2^31  "`out.stride(1) = ngroups * C^2` is an `int32` (it bounds `chunk_size`, `C*C` and the store offsets)"
require a_fit : (C - 1) * aS + 31 * aK < 2^31  "the `int32` lane offsets of lines 143-144 do not wrap"
require b_fit : 31 * bK + (C - 1) * bS < 2^31  "the `int32` lane offsets of lines 143-144 do not wrap"
require aK_step : 32 * aK < 2^31  "the `int32` step `32 * stride_ak` of lines 162-163 does not wrap"
require bK_step : 32 * bK < 2^31  "the `int32` step `32 * stride_bk` of lines 162-163 does not wrap"

assume seq_nonneg : forall t < T: 0 <= seq_idx[t]  "every `seq_idx` entry is a non-negative `int32` (the request of each token)"

def same(c : nat, m : nat, n : nat) : prop :=
    c * C + m < T and c * C + n < T and seq_idx[c * C + m] == seq_idx[c * C + n]
  "positions `m`, `n` of chunk `c` are tokens of the sequence, of the same request"
def dsum(c : nat, g : nat, m : nat, n : nat) : real := sum(k < K: a[c * C + m, g, k] * b[c * C + n, g, k])
  "the exact dot product of row `tm` of `a` and row `tn` of `b` (group `g`)"
def dmag(c : nat, g : nat, m : nat, n : nat) : real :=
    sum(k < K: liftmag(bf16, a[c * C + m, g, k]) * liftmag(bf16, b[c * C + n, g, k]))
  "the sum of the products' lifted magnitudes (`Device.liftMag`: a subnormal counts as `2^-126`)"
def tolv(c : nat, g : nat, m : nat, n : nat) : real := cdiv(K, 32) / 2^16 * dmag(c, g, m, n) + 1 / 2^112
  "the tolerance: `T * 2^-16 * dotMag + 2^-112`, `T = cdiv(dstate, 32)` the loop's steps"

ensure out : forall c < cdiv(T, C), g < G, m < C, n < C:
    if same(c, m, n) then
      ((forall k < K: finite(a[c * C + m, g, k]) and finite(b[c * C + n, g, k])) and dmag(c, g, m, n) <= 2^120
        -> finite(out[c, g, m, n]) and |out[c, g, m, n] - dsum(c, g, m, n)| <= tolv(c, g, m, n))
    else out[c, g, m, n] == lit(f32, 0)
  "within the tolerance of the exact dot product for a same-request pair, exactly `+0.0` otherwise"

gen seq_idx := "np.sort(rng.integers(0, 4, shape))"

instance setup_single_g3_k5 { T = 112, G = 3, K = 5, C = 16, aB = 1680, aS = 15, aH = 5, aK = 1, bB = 1680, bS = 15, bH = 5, bK = 1, oB = 5376, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "SGLang's single-example test: 112 tokens, chunks of 16, 3 groups, dstate 5, contiguous"
instance setup_single_g32_k128 { T = 112, G = 32, K = 128, C = 16, aB = 458752, aS = 4096, aH = 128, aK = 1, bB = 458752, bS = 4096, bH = 128, bK = 1, oB = 57344, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the single-example test at 32 groups, dstate 128"
instance setup_single_g11_k19_c32 { T = 128, G = 11, K = 19, C = 32, aB = 26752, aS = 209, aH = 19, aK = 1, bB = 26752, bS = 209, bH = 19, bK = 1, oB = 45056, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the single-example test's other sizes outside CI: 128 tokens in chunks of 32"
instance setup_inter_g16_k64_c64 { T = 256, G = 16, K = 64, C = 64, aB = 262144, aS = 1024, aH = 64, aK = 1, bB = 262144, bS = 1024, bH = 64, bK = 1, oB = 262144, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the intermediate-states test: 256 tokens in chunks of 64"
instance setup_cont_c8_g4_k5 { T = 64, G = 4, K = 5, C = 8, aB = 1280, aS = 20, aH = 5, aK = 1, bB = 1280, bS = 20, bH = 5, bK = 1, oB = 2048, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the continuous-batch test: 64 tokens in chunks of 8"
instance setup_cont_c256_g13_k32 { T = 64, G = 13, K = 32, C = 256, aB = 26624, aS = 416, aH = 32, aK = 1, bB = 26624, bS = 416, bH = 32, bK = 1, oB = 851968, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the continuous-batch test: 64 tokens in chunks of 256"
instance setup_cont_c128_g13_k32 { T = 768, G = 13, K = 32, C = 128, aB = 319488, aS = 416, aH = 32, aK = 1, bB = 319488, bS = 416, bH = 32, bK = 1, oB = 1277952, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the continuous-batch test: 768 tokens in chunks of 128"
instance setup_chunking_c8 { T = 773, G = 16, K = 64, C = 8, aB = 791552, aS = 1024, aH = 64, aK = 1, bB = 791552, bS = 1024, bH = 64, bK = 1, oB = 99328, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the prefill-chunking test: 773 tokens in chunks of 8"
instance setup_chunking_c256 { T = 773, G = 16, K = 64, C = 256, aB = 791552, aS = 1024, aH = 64, aK = 1, bB = 791552, bS = 1024, bH = 64, bK = 1, oB = 4194304, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the prefill-chunking test: 773 tokens in chunks of 256"
instance setup_mamba2_g8_c256 { T = 32768, G = 8, K = 128, C = 256, aB = 335544320, aS = 10240, aH = 128, aK = 1, bB = 335544320, bS = 10240, bH = 128, bK = 1, oB = 67108864, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the Mamba-2 mixer at a 32768-token prefill, 8 groups, dstate 128, chunks of 256"
instance setup_mamba2_g8_c128 { T = 32768, G = 8, K = 128, C = 128, aB = 335544320, aS = 10240, aH = 128, aK = 1, bB = 335544320, bS = 10240, bH = 128, bK = 1, oB = 33554432, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "the same with chunks of 128"
instance setup_g1_k128 { T = 32768, G = 1, K = 128, C = 256, aB = 142606336, aS = 4352, aH = 128, aK = 1, bB = 142606336, bS = 4352, bH = 128, bK = 1, oB = 8388608, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "one group per rank, dstate 128, chunks of 256"
instance setup_g1_k256 { T = 32768, G = 1, K = 256, C = 256, aB = 150994944, aS = 4608, aH = 256, aK = 1, bB = 150994944, bS = 4608, bH = 256, bK = 1, oB = 8388608, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "one group per rank, dstate 256 (Falcon-H1)"
instance setup_long_g8_c256 { T = 262144, G = 8, K = 128, C = 256, aB = 2684354560, aS = 10240, aH = 128, aK = 1, bB = 2684354560, bS = 10240, bH = 128, bK = 1, oB = 536870912, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 }
  "a long prefill (chunked prefill disabled): a.stride(0) = b.stride(0) = seqlen*conv_dim are int64 arguments"
instance setup_longest_g8_c256 { T = 2096896, G = 8, K = 128, C = 256, aB = 21472215040, aS = 10240, aH = 128, aK = 1, bB = 21472215040, bS = 10240, bH = 128, bK = 1, oB = 4294443008, IS_CAUSAL = false, HAS_SEQ_IDX = true, dot_dtype = bf16 } notest
  "the longest prefill SGLang accepts with chunked prefill disabled (2,096,896 tokens); `a.stride(0) = b.stride(0)` are int64 arguments"

witness setup_cont_c8_g4_k5
```
