# `pad_expert_counts_i32`: expert token counts padded to the DeepGEMM contiguous layout, SGLang

Every covered launch ends normally; element `e` of `out` is `cdiv(counts[e], BLOCK_E) * BLOCK_E` for every expert `e` but the last, and the last element is its own padded count plus `all_tokens` minus the sum of all the padded counts, exactly; the elements add up to `all_tokens`; with the host's `all_tokens` (or a larger one) the last element is at least its own padded count, so no element is negative; every other byte is unchanged.

The kernel is `_pad_expert_counts_kernel` of `source/triton_pad_expert_counts.py` (lines 31-49); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.PadExpertCounts.claim` in `Claim.lean`.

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
spec pad_expert_counts_i32
  "Every covered launch ends normally; element `e` of `out` is `cdiv(counts[e], BLOCK_E) * BLOCK_E` for every
   expert `e` but the last, and the last element is its own padded count plus `all_tokens` minus the sum of
   all the padded counts, exactly; the elements add up to `all_tokens`; with the host's `all_tokens` (or a
   larger one) the last element is at least its own padded count, so no element is negative; every other
   byte is unchanged."
title "expert token counts padded to the DeepGEMM contiguous layout, SGLang"
namespace Claims.PadExpertCounts
source "source/triton_pad_expert_counts.py" lines "31-49" kernel "_pad_expert_counts_kernel"

param E : int32  "`num_experts = counts.numel()`, the local experts"
param A : int32  "`all_tokens`, the rows of the contiguous buffer"
param B : const  "`BLOCK_E = block_e`, the layout's alignment (DeepGEMM's, `128` on the H200)"
param P : const  "`NE_POW2`, the host's `next_power_of_2(num_experts)`"
param N : nat    "`num_assignments = topk_ids.numel()`, the routed (token, expert) pairs the counts come from
                  (not a kernel argument)"

tensor cnt : i32[E] in   "`counts` (`tokens_per_expert`): the number of pairs routed to each local expert"
tensor out : i32[E] out  "`out`, allocated fresh by the host"

launch pad_expert_counts_kernel(cnt, out, E, A, B, P)
  grid (1)
  blocks [[P]]
  num_warps = 4  num_stages = 3

require e_pos : 1 <= E  "at least one local expert"
require e_le : E <= P  "the block holds every expert"
require b_pos : 1 <= B  "the alignment is positive"
require room : N + E * B < 2^31
  "a limit of the kernel: the `int32` sums `counts[e] + BLOCK_E` and the sum of the padded counts do not wrap
   (the counts add up to at most `num_assignments`)"

def pad(e : nat) : int := cdiv(cnt[e], B) * B
  "expert `e`'s count rounded up to a multiple of `BLOCK_E`"
def padSum() : int := sum(e < E: pad(e))
  "the sum of the padded counts"
def rows(n : int) : int := B * (min(n, E) + (n - min(n, E)) // B)
  "the host's `all_tokens` for `n` pairs, `_get_compact_all_tokens(n, num_experts, block_e)`
   (`srt/layers/moe/moe_runner/deep_gemm.py:255-262`)"

assume cnt_nonneg : forall e < E: 0 <= cnt[e]  "every count is nonnegative"
assume cnt_sum : sum(e < E: cnt[e]) <= N
  "the counts come from the `num_assignments` pairs: they add up to at most that (pairs routed to other ranks'
   experts, or to none, are not counted)"

ensure padded : forall e < E: e + 1 < E -> out[e] == pad(e)
  "every expert but the last: its count rounded up to a multiple of `BLOCK_E`"
ensure last : out[nat(E - 1)] == pad(nat(E - 1)) + A - padSum()
  "the last expert: its padded count plus the slack `all_tokens - padSum()`"
ensure total : sum(e < E: out[e]) == A
  "the entries add up to `all_tokens`"
ensure no_negative : rows(N) <= A -> out[nat(E - 1)] >= pad(nat(E - 1))
  "with the host's `all_tokens = rows(num_assignments)` (or a larger one) the slack is not negative: the last
   entry is at least its own padded count, so every entry is nonnegative"

gen cnt := "rng.multinomial(N, np.full(E + 1, 1.0 / (E + 1)))[:E] if N > 0 else np.zeros(E, dtype=np.int64)"
  "`num_assignments` pairs dealt at random over the local experts and one bin of pairs routed elsewhere"
gen out := "np.full(shape, -7)"

instance setup_dsv3_ep8_bs1 { E = 32, A = 1024, B = 128, P = 32, N = 8 }
  "DeepSeek-V3 (256 experts, top-8) at EP 8, one token: `all_tokens = 128 * min(8, 32)`"
instance setup_dsv3_ep8_bs64 { E = 32, A = 4480, B = 128, P = 32, N = 512 }
  "DeepSeek-V3 at EP 8, 64 tokens (512 pairs): `128 * (32 + 480 // 128) = 4480`"
instance setup_dsv3_ep8_bs4096 { E = 32, A = 36736, B = 128, P = 32, N = 32768 }
  "DeepSeek-V3 at EP 8, 4096 tokens"
instance setup_dsv3_ep1_bs256 { E = 256, A = 34560, B = 128, P = 256, N = 2048 }
  "DeepSeek-V3 on one rank (256 local experts), 256 tokens"
instance setup_qwen3_ep4_bs100 { E = 32, A = 4864, B = 128, P = 32, N = 800 }
  "Qwen3-235B-A22B (128 experts, top-8) at EP 4, 100 tokens"
instance setup_mixtral_e8_bs7 { E = 8, A = 1024, B = 128, P = 8, N = 14 }
  "Mixtral (8 experts, top-2), 7 tokens"
instance setup_e6_bs33 { E = 6, A = 768, B = 128, P = 8, N = 66 }
  "six local experts (a non-power-of-two count: lanes past the experts), 33 tokens of top-2"
instance setup_align64_e72 { E = 72, A = 41344, B = 64, P = 128, N = 36864 }
  "72 local experts with a 64-row alignment, 4608 tokens of top-8"
instance setup_one_expert { E = 1, A = 1024, B = 128, P = 1, N = 1000 }
  "one local expert (Triton specialises `num_experts = 1` to a constant)"
instance setup_empty { E = 32, A = 0, B = 128, P = 32, N = 0 }
  "no pairs: every count `0`, `all_tokens = 0`"
instance setup_test_1 { E = 1, A = 32, B = 16, P = 1, N = 0 }
  "the source test's `([0], 16, 32)` (any counts summing to at most `N`)"
instance setup_test_2 { E = 4, A = 48, B = 8, P = 4, N = 18 }
  "the source test's `([1, 8, 9, 0], 8, 48)` shape"
instance setup_test_3 { E = 7, A = 160, B = 16, P = 8, N = 88 }
  "the source test's `([0, 1, 7, 8, 9, 31, 32], 16, 160)` shape"

witness setup_empty
```
