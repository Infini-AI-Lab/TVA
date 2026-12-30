# `dcp_local_seq_lens_i32`: vLLM `_dcp_local_seq_lens_kernel`

Every covered launch ends normally; for each request `r < num_reqs` (and `r < max_num_reqs`), element `r` of `dcp_local_seq_lens` holds the number of the request's `seq_lens[r]` tokens that live on rank `dcp_rank` when the KV cache is dealt round-robin to `dcp_size` ranks in runs of `cp_interleave` tokens (token `p` on rank `(p // cp_interleave) % dcp_size`); the elements `num_reqs <= r < max_num_reqs` hold `0`; every other byte is unchanged.

The kernel is `_dcp_local_seq_lens_kernel` of `source/cp_utils.py` (lines 74-100); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.DcpLocalSeqLens.claim` in `Claim.lean`.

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
spec dcp_local_seq_lens_i32
  "Every covered launch ends normally; for each request `r < num_reqs` (and `r < max_num_reqs`), element `r` of
   `dcp_local_seq_lens` holds the number of the request's `seq_lens[r]` tokens that live on rank `dcp_rank` when
   the KV cache is dealt round-robin to `dcp_size` ranks in runs of `cp_interleave` tokens (token `p` on rank
   `(p // cp_interleave) % dcp_size`); the elements `num_reqs <= r < max_num_reqs` hold `0`; every other byte is
   unchanged."
title "vLLM `_dcp_local_seq_lens_kernel`"
namespace Claims.DcpLocalSeqLens
source "source/cp_utils.py" lines "74-100" kernel "_dcp_local_seq_lens_kernel"

param M : int32  "`max_num_reqs = dcp_local_seq_lens.shape[0]`: the grid is `cdiv(max_num_reqs, 128)`"
param N : int32  "`num_reqs`, the batch's requests"
param D : int32  "`dcp_size`, the number of DCP ranks"
param R : int32  "`dcp_rank`, this rank"
param I : int32  "`cp_interleave`, the tokens of one run on one rank"

tensor out : i32[M] out       "`dcp_local_seq_lens`: each request's local length, then zeros up to `max_num_reqs`"
tensor seq_lens : i32[N] in   "`seq_lens`: each request's KV length (the first `num_reqs` entries of the buffer)"

launch dcp_local_seq_lens_kernel(out, seq_lens, D, R, I, N, M, 128)
  grid (cdiv(M, 128))
  blocks [[128]]

require d_pos : 1 <= D
  "at least one rank (the host asserts `dcp_size > 1`), so the divisor `dcp_size * cp_interleave` is not `0`"
require i_pos : 1 <= I  "a run has at least one token"
require di_le : D * I < 2^31
  "the `int32` product `dcp_size * cp_interleave` does not wrap (a limit of the kernel)"
require r_lt : R < D  "`dcp_rank` is one of the ranks"
require m_le : M + 128 <= 2^31
  "the `int32` index `pid * 128 + 127` of the last program does not wrap (a limit of the kernel)"

def owned(s : int) : int := sum(p < nat(s) where (p // I) % D == R: 1)
  "how many of the tokens `0 .. s - 1` of a request lie on rank `dcp_rank`: token `p` lies on rank
   `(p // cp_interleave) % dcp_size`"

assume lens : forall r < N: 0 <= seq_lens[r]
  "every sequence length is nonnegative (any `int32` from `0` to `2^31 - 1`)"

ensure local_len : forall r < M: r < N -> out[r] == owned(seq_lens[r])
  "each request's tokens on this rank, exactly"
ensure pad : forall r < M: N <= r -> out[r] == 0
  "the padding entries: their lanes load nothing (a masked `tl.load` without `other` gives each such lane an
   unspecified `int32`, any value, as the library's `pick` does), and the kernel's `tl.where` stores `0` there
   whatever that value is"

gen seq_lens := "rng.integers(0, max(2**22 // max(N, 1), 64), shape)"
  "lengths up to `2^22 / num_reqs` (at least `64`): long contexts in small batches"
gen out := "np.full(shape, -7)"

instance setup_decode_dcp2_rank0 { M = 256, N = 8, D = 2, R = 0, I = 1 }
  "a decode batch of 8 in vLLM's default 256 slots, two ranks, the default interleave `1`"
instance setup_decode_dcp2_rank1 { M = 256, N = 37, D = 2, R = 1, I = 1 }
  "37 requests on rank `1` (Triton specialises `dcp_rank = 1` and `cp_interleave = 1` to constants)"
instance setup_dcp4_i16 { M = 1024, N = 1000, D = 4, R = 3, I = 16 }
  "four ranks, runs of 16 tokens (a block of 16), the last rank"
instance setup_dcp8_i64 { M = 1024, N = 513, D = 8, R = 5, I = 64 }
  "eight ranks, runs of 64 tokens (FlashMLA's block of 64)"
instance setup_full_batch { M = 128, N = 128, D = 2, R = 0, I = 1 }
  "one full block, no padding"
instance setup_one_request { M = 1, N = 1, D = 2, R = 1, I = 1 }
  "one slot and one request (`max_num_reqs = num_reqs = 1`, constants in Triton)"
instance setup_capture_empty { M = 512, N = 0, D = 2, R = 0, I = 1 }
  "no request: every entry is padding"
instance setup_long_context { M = 256, N = 3, D = 4, R = 2, I = 128 }
  "three requests of contexts up to `2^20` tokens, runs of 128"
instance setup_serving_max { M = 8192, N = 8191, D = 8, R = 7, I = 1 }
  "8191 requests in 8192 slots (64 blocks), eight ranks"

witness setup_one_request
```
