# `flatten_sampled_i64`: flatten the sampled tokens of speculative decoding, vLLM `_flatten_sampled_kernel`

Every covered launch ends normally; for each request `r < B` and each `i < num_sampled[r]`, `flat_sampled[cu_num_logits[r] + i]` holds `sampled[r, i]`; every other element of `flat_sampled` keeps its initial value, and every other byte is unchanged.

The kernel is `_flatten_sampled_kernel` of `source/flatten_sampled.py` (lines 53-70); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.FlattenSampled.claim` in `Claim.lean`.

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
spec flatten_sampled_i64
  "Every covered launch ends normally; for each request `r < B` and each `i < num_sampled[r]`,
   `flat_sampled[cu_num_logits[r] + i]` holds `sampled[r, i]`; every other element of `flat_sampled`
   keeps its initial value, and every other byte is unchanged."
title "flatten the sampled tokens of speculative decoding, vLLM `_flatten_sampled_kernel`"
namespace Claims.FlattenSampled
source "source/flatten_sampled.py" lines "53-70" kernel "_flatten_sampled_kernel"

param B : nat         "`num_reqs = cu_num_logits.shape[0] - 1`: the grid, one program per request"
param stride : int32
  "`sampled.stride(0)`, the runtime `sampled_stride`: the row length `num_speculative_steps + 1` of
   the contiguous `sampled`"
param L : nat         "`num_logits = logits.shape[0]`: the length of `flat_sampled`"

tensor flat : i64[L] inout
  "`flat_sampled`, allocated by the host and filled with `0`: written at the requests' sampled slots
   only"
tensor sampled : i64[B, stride] in  "`sampled`: `[num_reqs, num_speculative_steps + 1]`, contiguous"
tensor cu_num_logits : i32[B + 1] in
  "`cu_num_logits`: request `r`'s logits rows are `cu_num_logits[r] .. cu_num_logits[r + 1] - 1`"
tensor num_sampled : i32[B] in      "`num_sampled`: each request's number of sampled tokens"

launch _flatten_sampled_kernel(flat, sampled, stride, num_sampled, cu_num_logits)
  grid (B)
  blocks []
  num_warps = 1

require B_le : B <= 8192  "`num_reqs` is a batch size: at most `8192`"
require off : (B - 1) * stride < 2^31
  "the `int32` product `req_idx * sampled_stride` (at most `(num_reqs - 1) * sampled_stride`) does not
   wrap (a limit of the kernel)"

def cu(r : nat) : int := cu_num_logits[r]  "`cu_num_logits[r]`"
def ns(r : nat) : int := num_sampled[r]    "request `r`'s number of sampled tokens"

assume first : 0 <= cu(0)  "the running sums start nonnegative (the host's start at `0`)"
assume sorted : forall r < B: cu(r) <= cu(r + 1)  "the running sums do not decrease"
assume counts : forall r < B: ns(r) <= cu(r + 1) - cu(r) and ns(r) <= stride
  "a request has at most as many sampled tokens as logits rows, and at most a row of `sampled`
   (a count `<= 0` copies nothing)"
assume total : cu(B) <= L  "the logits rows lie inside `flat_sampled`"

writes flat[nat(cu(r) + i)] for r < B, i < stride if i < ns(r)
  "request `r`'s first `num_sampled[r]` logits rows"

ensure copied : forall r < B: forall i < nat(ns(r)):
    flat[nat(cu(r) + i)] == sampled[r, i]
  "request `r`'s sampled tokens, in order, at the start of its logits rows"

gen cu_num_logits := "np.concatenate([[0], np.cumsum(rng.integers(1, stride + 1, B))])"
  "`0`, then running sums of between `1` and `stride` logits rows per request"
gen num_sampled := "np.where(rng.random(shape) < 0.1, rng.integers(-3, 1, shape),
                     rng.integers(1, np.diff(cu_num_logits) + 1, size=shape))"
  "between `1` and the request's logits rows; rarely `<= 0` (no copy)"
gen sampled := "rng.integers(-2**63, 2**63, shape, dtype=np.int64)"  "any `int64`"
gen flat := "rng.integers(-2**40, 2**40, shape)"  "initial values the kernel must keep where it does not copy"

instance setup_single { B = 1, stride = 2, L = 2 }  "one request, MTP (`num_speculative_steps = 1`)"
instance setup_mtp1 { B = 8, stride = 2, L = 16 }  "MTP, 8 requests"
instance setup_eagle3 { B = 64, stride = 4, L = 256 }  "EAGLE, `num_speculative_steps = 3`"
instance setup_eagle7 { B = 256, stride = 8, L = 2048 }  "EAGLE, `num_speculative_steps = 7`"
instance setup_ngram8 { B = 1024, stride = 9, L = 9216 }  "n-gram, `num_speculative_steps = 8`, 1024 requests"
instance setup_spec128 { B = 37, stride = 129, L = 4773 }  "long drafts, `num_speculative_steps = 128`"
instance setup_b8192 { B = 8192, stride = 9, L = 73728 }  "the largest covered batch"
instance setup_empty { B = 0, stride = 4, L = 4 }  "an empty batch"

witness setup_single
```
