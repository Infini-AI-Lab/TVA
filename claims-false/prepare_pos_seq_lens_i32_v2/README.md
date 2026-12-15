# `prepare_pos_seq_lens_i32_v2`: vLLM `_prepare_pos_seq_lens_kernel`

Every covered launch ends normally; with `c_r = num_computed_tokens[idx_mapping[r]]`, `s_r = query_start_loc[r]` and `q_r = query_start_loc[r + 1] - s_r`, `seq_lens[r]` holds `c_r + q_r` for `r < num_reqs`, `pos[s_r + j]` holds `c_r + j` for `j <= q_r`, `seq_lens[r]` holds `0` for `num_reqs <= r < max_num_reqs`, and every other byte is unchanged.

The kernel is `_prepare_pos_seq_lens_kernel` of `source/prepare_pos_seq_lens.py` (lines 54-87); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.PreparePosSeqLensV2.claim` in `Claim.lean`.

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
spec prepare_pos_seq_lens_i32_v2
  "Every covered launch ends normally; with `c_r = num_computed_tokens[idx_mapping[r]]`,
   `s_r = query_start_loc[r]` and `q_r = query_start_loc[r + 1] - s_r`, `seq_lens[r]` holds
   `c_r + q_r` for `r < num_reqs`, `pos[s_r + j]` holds `c_r + j` for `j <= q_r`, `seq_lens[r]` holds `0`
   for `num_reqs <= r < max_num_reqs`, and every other byte is unchanged."
title "vLLM `_prepare_pos_seq_lens_kernel`"
namespace Claims.PreparePosSeqLensV2
source "source/prepare_pos_seq_lens.py" lines "54-87" kernel "_prepare_pos_seq_lens_kernel"

param N : nat      "`num_reqs = idx_mapping.shape[0]`: the grid is `num_reqs + 1`"
param M : int32    "`max_num_reqs`, the launch's `seq_lens.shape[0]`"
param T : nat      "the length of `pos` (`max_num_tokens`)"
param C : nat      "the length of `num_computed_tokens`"

tensor pos : i64[T] inout                          "`pos`: the positions, written at the requests' tokens"
tensor seq_lens : i32[max(N, M)] out               "`seq_lens`: request entries, then zeros up to `max_num_reqs`"
tensor idx_mapping : i64[N] in                     "each request's state slot"
tensor query_start_loc : i32[N + 1] in             "the requests' first tokens, and the batch's total"
tensor num_computed_tokens : i32[C] in             "the computed tokens, by slot"

launch prepare_pos_seq_lens_kernel(pos, seq_lens, idx_mapping, query_start_loc, num_computed_tokens, M, 1024)
  grid (N + 1)
  blocks [[1024]]

require M_le : M + 1024 <= 2^31
  "`max_num_reqs + 1023` is within `int32` (the zeroing loop's bound)"

def slot(r : nat) : int := idx_mapping[r]  "request `r`'s state slot"
def computed(r : nat) : int := num_computed_tokens[nat(slot(r))]  "request `r`'s computed tokens"
def qsl(r : nat) : int := query_start_loc[r]  "request `r`'s first token in the batch"
def qlen(r : nat) : int := qsl(r + 1) - qsl(r)  "request `r`'s query length"

assume qsl_start : 0 <= qsl(0)  "`query_start_loc` starts at a nonnegative offset"
assume qsl_mono : forall r < N: qsl(r) <= qsl(r + 1)  "nondecreasing on the batch"
assume qsl_end : qsl(N) <= T and qsl(N) <= 2^22  "the batch's tokens fit `pos` and are at most `2^22`"
assume slots : forall r < N: 0 <= slot(r) < C  "every slot is an element of `num_computed_tokens`"
assume computed_ok : forall r < N: 0 <= computed(r) <= 2^22  "a computed value is a context length"

writes pos[nat(qsl(r) + j)] for r < N, j < T if j < qlen(r)  "request `r`'s tokens"

ensure seq : forall r < N: seq_lens[r] == computed(r) + qlen(r)  "request `r`'s sequence length"
ensure positions : forall r < N: forall j < nat(qlen(r)) + 1: pos[nat(qsl(r) + j)] == computed(r) + j
  "the position of each token"
ensure zeros : forall r < max(N, M): N <= r -> seq_lens[r] == 0  "the padding entries"

gen query_start_loc := "np.concatenate([[0], np.cumsum(rng.integers(0, T // max(N, 1) + 1, N))])"
  "running sums from `0`: the requests' windows tile a prefix of `pos`"
gen idx_mapping := "rng.integers(0, C, shape)"  "slots of `num_computed_tokens`, repeats allowed"
gen num_computed_tokens := "rng.integers(0, 2**20, shape)"  "context lengths"

instance setup_decode { N = 8, M = 256, T = 8192, C = 256 }
instance setup_prefill { N = 7, M = 16, T = 8192, C = 16 }
instance setup_full_batch { N = 128, M = 128, T = 512, C = 128 }
instance setup_one_request { N = 1, M = 1, T = 16, C = 1 }
instance setup_long_padding { N = 3, M = 4096, T = 64, C = 4096 }
instance setup_spec_decode { N = 64, M = 1024, T = 8192, C = 1024 }
instance setup_serving { N = 1024, M = 1024, T = 8192, C = 1024 }
instance setup_long_prefill { N = 1, M = 256, T = 1048576, C = 256 }
instance setup_serving_max { N = 8192, M = 8192, T = 4194304, C = 8192 }

witness setup_one_request
```
