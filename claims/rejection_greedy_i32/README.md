# `rejection_greedy_i32`: greedy rejection sampling for speculative decoding, vLLM

Every covered launch ends normally; for each greedy request `r` (`is_greedy[r]` true) with drafts `st(r) .. st(r) + nd(r) - 1`, column `c < nd(r)` of row `r` of the output holds the target's token (`target_argmax`, wrapped to `int32`) at draft `c` when every earlier draft equalled the target's token, column `nd(r)` holds the bonus token when every draft did, and every other element of the output (all of a non-greedy request's row) keeps its initial value; every other byte is unchanged.

The kernel is `rejection_greedy_sample_kernel` of `source/rejection_greedy.py` (lines 67-122); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.RejectionGreedy.claim` in `Claim.lean`.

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
spec rejection_greedy_i32
  "Every covered launch ends normally; for each greedy request `r` (`is_greedy[r]` true) with drafts
   `st(r) .. st(r) + nd(r) - 1`, column `c < nd(r)` of row `r` of the output holds the target's
   token (`target_argmax`, wrapped to `int32`) at draft `c` when every earlier draft equalled the
   target's token, column `nd(r)` holds the bonus token when every draft did, and every other
   element of the output (all of a non-greedy request's row) keeps its initial value; every other
   byte is unchanged."
title "greedy rejection sampling for speculative decoding, vLLM"
namespace Claims.RejectionGreedy
source "source/rejection_greedy.py" lines "67-122"
translate style if_value = "do"

param B : nat    "the number of requests, the grid (`output_token_ids.shape[0]`)"
param num_tokens : nat    "the length of `draft_token_ids` and `target_argmax` (the host: `sum_r n_r`)"
param use_mask : bool
  "`is_greedy` is a mask (a mixed batch), not `None` (an all-greedy batch)"
param S : int32
  "the row length minus one (the host: `max_r n_r`); `do_not_specialize`, so always an `int32`"

tensor out : i32[B, S + 1] inout
  "the host allocates it fresh, filled with `PLACEHOLDER_TOKEN_ID = -1`"
tensor cu : i32[B] in  "the inclusive prefix sums of the draft counts"
tensor draft : i32[num_tokens] in      "the drafts, request after request"
tensor target : i64[num_tokens] in        "the target model's argmax at each draft"
tensor bonus : i32[B, 1] in   "one bonus token per request, contiguous"
tensor greedy : i1[B] in when use_mask  "`temperature == 0`, one `bool` per request"
tensor uniform_probs : f32[num_tokens] extra
  "passed by the host in a mixed batch; not read with `SYNTHETIC_MODE = False` (not a model argument)"

launch rejection_greedy_sample_kernel(out, cu, draft,
    target, bonus, if use_mask then some(greedy) else none, S)
  grid (B)
  blocks []
  python (out, cu, draft, target, bonus,
    if use_mask then greedy else None, S, uniform_probs, None, SYNTHETIC_MODE = False)
  num_warps = 4  num_stages = 3

require batch_pos : 0 < B  "the host launches only for a non-empty batch"
require B_le : B <= 8192
  "a batch size (the claim covers real batch sizes only)"
require out_off : B * (S + 1) <= 2^31
  "the `int32` offsets `req_idx * (max_spec_len + 1) + pos` (at most `batch_size * (max_spec_len + 1) - 1`) do not wrap"

def st(r : nat) : int := if r == 0 then 0 else cu[nat(r - 1)]
  "request `r`'s first draft (`start_idx`)"
def nd(r : nat) : int := cu[r] - st(r)
  "request `r`'s number of drafts (`num_draft_tokens`)"
def isg(r : nat) : prop := not use_mask or greedy[r]
  "request `r` is greedy: every request of an all-greedy batch, else as the mask says"
def tgt(k : nat) : int := wrap(i32, target[k])
  "the target's token at draft `k`, as the kernel compares and stores it"
def acc(r : nat, c : nat) : prop :=
  forall k < c: draft[nat(st(r) + k)] == tgt(nat(st(r) + k))
  "request `r`'s drafts before column `c` all equal the target's tokens"

assume cu_sorted : forall r < B: 0 <= st(r) <= cu[r] <= num_tokens
  "the prefix sums are non-negative, non-decreasing and inside the drafts"
assume cu_total : cu[nat(B - 1)] <= 2^22
  "the packed drafts are a context length, at most `2^22`"
assume cu_le : forall r < B: nd(r) <= S
  "each request has at most `max_spec_len` drafts (the host: `max_spec_len = max_r n_r`)"

ensure out : forall r < B, c < S + 1:
    out[r, c] ==
      (if isg(r) and c < nd(r) and acc(r, c) then tgt(nat(st(r) + c))
       else if isg(r) and c == nd(r) and acc(r, c) then bonus[r, 0]
       else init(out[r, c]))
  "the target's tokens up to the first rejection, the bonus token after a full acceptance,
   the initial value elsewhere"

gen out := "np.full(shape, -1)"
gen greedy := "rng.random(shape) < 0.7"
gen cu := "np.cumsum(rng.integers(0, S + 1, shape))"
gen target := "rng.integers(-2, 2, shape) * 2**32
                        + (rng.random(shape) < 1 / (4 * S + 4)) * (2**31 + 1)"
  "high bits the `int32` conversion drops; rarely `2^31 + 1`, which wraps to `-2^31 + 1`"
gen draft := "(rng.random(shape) < 1 / (4 * S + 4)) * (-2**31 + 1)"
  "`0` or (rarely) `-2^31 + 1`: a draft is rejected with probability about `1 / (2 S)`,
   so full acceptances, early and late rejections all occur"
gen bonus := "rng.integers(-2**31, 2**31, shape)"

instance vllm_small { use_mask = true, B = 2, num_tokens = 6, S = 3 }
  "vLLM's hand-written cases: two requests of up to three drafts"
instance single { use_mask = true, B = 1, num_tokens = 1, S = 1 }  "one request, one draft"
instance batch8_k3 { use_mask = true, B = 8, num_tokens = 24, S = 3 }
instance batch64_k5 { use_mask = true, B = 64, num_tokens = 320, S = 5 }
instance batch1024_k8 { use_mask = true, B = 1024, num_tokens = 8192, S = 8 }
  "a serving batch, `num_speculative_tokens = 8`"
instance batch37_k128 { use_mask = true, B = 37, num_tokens = 4736, S = 128 }
  "`MAX_SPEC_LEN = 128`"
instance no_drafts { use_mask = true, B = 16, num_tokens = 0, S = 0 }
  "no request has a draft: every greedy request gets its bonus token at column `0`"
instance all_greedy_k3 { use_mask = false, B = 8, num_tokens = 24, S = 3 }
  "an all-greedy batch (`is_greedy = None`)"
instance all_greedy_k8 { use_mask = false, B = 1024, num_tokens = 8192, S = 8 }
  "an all-greedy serving batch"

witness single
```
