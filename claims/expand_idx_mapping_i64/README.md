# `expand_idx_mapping_i64`: vLLM `_expand_idx_mapping_kernel`

Every covered launch ends normally; for every request `r < B` and every `j < n_r`, with `n_r = cu_num_logits[r + 1] - cu_num_logits[r]`, `expanded_idx_mapping[cu_num_logits[r] + j]` holds `idx_mapping[r]` and `expanded_local_pos[cu_num_logits[r] + j]` holds `j`; every other byte is unchanged.

The kernel is `_expand_idx_mapping_kernel` of `source/expand_idx_mapping.py` (lines 50-67); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ExpandIdxMapping.claim` in `Claim.lean`.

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
spec expand_idx_mapping_i64
  "Every covered launch ends normally; for every request `r < B` and every `j < n_r`, with
   `n_r = cu_num_logits[r + 1] - cu_num_logits[r]`, `expanded_idx_mapping[cu_num_logits[r] + j]` holds
   `idx_mapping[r]` and `expanded_local_pos[cu_num_logits[r] + j]` holds `j`; every other byte is unchanged."
title "vLLM `_expand_idx_mapping_kernel`"
namespace Claims.ExpandIdxMapping
source "source/expand_idx_mapping.py" lines "50-67" kernel "_expand_idx_mapping_kernel"

param B : nat        "`num_reqs = idx_mapping.shape[0]`: the grid, one program per request"
param BLOCK : const  "`BLOCK_SIZE` (the host's `next_power_of_2(max_expand_len)`)"
param L : nat        "`total_num_logits`: the length of both outputs"

tensor idx_mapping : i64[B] in                "`idx_mapping`: each request's state slot"
tensor expanded_idx_mapping : i64[L] inout    "`expanded_idx_mapping`: written at the requests' logits"
tensor expanded_local_pos : i32[L] inout      "`expanded_local_pos`: written at the requests' logits"
tensor cu_num_logits : i32[B + 1] in          "`cu_num_logits`: the requests' first logits, and the batch's end"

launch expand_idx_mapping_kernel(idx_mapping, expanded_idx_mapping, expanded_local_pos, cu_num_logits, BLOCK)
  grid (B)
  blocks [[BLOCK]]

def cu(r : nat) : int := cu_num_logits[r]  "`cu_num_logits[r]`: request `r`'s first logit"
def cnt(r : nat) : int := cu(r + 1) - cu(r)  "request `r`'s number of logits `n_r`"

assume counts : forall r < B: 0 <= cnt(r) <= BLOCK
  "`cu_num_logits` is nondecreasing, each request with at most `BLOCK_SIZE` logits (the host's
   `max_expand_len` bounds every request's logits, and `BLOCK_SIZE = next_power_of_2(max_expand_len)`)"
assume ends : 0 <= cu(0) and cu(B) <= L
  "the running sums start at a nonnegative offset (the host's start at `0`) and end within the outputs"

writes expanded_idx_mapping[nat(cu(r) + j)] for r < B, j < BLOCK if j < cnt(r)  "request `r`'s logits"
writes expanded_local_pos[nat(cu(r) + j)] for r < B, j < BLOCK if j < cnt(r)  "request `r`'s logits"

ensure slots : forall r < B: forall j < nat(cnt(r)):
    expanded_idx_mapping[nat(cu(r) + j)] == idx_mapping[r]
  "each logit of request `r` gets the request's state slot"
ensure positions : forall r < B: forall j < nat(cnt(r)):
    expanded_local_pos[nat(cu(r) + j)] == j
  "each logit of request `r` gets its position `j` within the request"

gen cu_num_logits := "(lambda c: np.concatenate([[0], np.cumsum(c)]) + rng.integers(0, L - c.sum() + 1))(rng.integers(0, min(BLOCK, L // max(B, 1)) + 1, B))"
  "running sums of `0` to `BLOCK_SIZE` logits per request, from a random offset, ending within `L`"
gen idx_mapping := "rng.integers(-2**62, 2**62, shape)"  "any `int64` values (vLLM's are slots, but the copy is bit for bit)"
gen expanded_idx_mapping := "np.full(shape, -7)"
gen expanded_local_pos := "np.full(shape, -9)"

instance setup_b1_s1 { B = 1, BLOCK = 2, L = 2 }
  "one request, one speculative token (`max_expand_len = 2`)"
instance setup_b8_s1 { B = 8, BLOCK = 2, L = 16 }
instance setup_b64_s3 { B = 64, BLOCK = 4, L = 256 }
instance setup_b256_s4 { B = 256, BLOCK = 8, L = 1280 }
instance setup_b1024_s7 { B = 1024, BLOCK = 8, L = 8192 }
instance setup_b37_s15 { B = 37, BLOCK = 16, L = 592 }
instance setup_b8192_s3 { B = 8192, BLOCK = 4, L = 32768 }
instance setup_b64_s127 { B = 64, BLOCK = 128, L = 8192 }
  "long drafts (`max_expand_len = 128`)"
instance setup_serving_max { B = 8192, BLOCK = 16, L = 131072 }
  "8192 requests with 15 speculative tokens each"

witness setup_b1_s1
```
