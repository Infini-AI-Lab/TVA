# `combine_draft_tokens_i32`: vLLM `_combine_sampled_and_draft_tokens_kernel`

Every covered launch ends normally; for every request `b < B`, `logits_indices[cu_num_logits[b] + j]` holds `query_end - num_logits + j` for `j < num_logits`; past its prefill, `input_ids` holds the `int32` truncation of the last sampled token at `query_end - num_logits` (when `N = 1` and the first logit is past the prefill) and of the draft tokens at `query_end - num_drafts + j`; every other byte is unchanged.

The kernel is `_combine_sampled_and_draft_tokens_kernel` of `source/combine_draft_tokens.py` (lines 60-118); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.CombineDraftTokens.claim` in `Claim.lean`.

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
spec combine_draft_tokens_i32
  "Every covered launch ends normally; for every request `b < B`, `logits_indices[cu_num_logits[b] + j]`
   holds `query_end - num_logits + j` for `j < num_logits`; past its prefill, `input_ids` holds the `int32`
   truncation of the last sampled token at `query_end - num_logits` (when `N = 1` and the first logit is past
   the prefill) and of the draft tokens at `query_end - num_drafts + j`; every other byte is unchanged."
title "vLLM `_combine_sampled_and_draft_tokens_kernel`"
namespace Claims.CombineDraftTokens
source "source/combine_draft_tokens.py" lines "60-118" kernel "_combine_sampled_and_draft_tokens_kernel"

param B : nat        "`num_reqs = idx_mapping.shape[0]`: the grid, one program per request"
param BLOCK : const  "`BLOCK_SIZE` (the host's `next_power_of_2(num_speculative_steps + N)`)"
param N : const      "`NUM_NEW_SAMPLED_TOKENS` (the host's `num_new_sampled_tokens`, `0` or `1`)"
param dstride : int32  "`draft_tokens.stride(0)`, the runtime `draft_tokens_stride`"
param PL : nat       "the length of `prefill_len` (`max_num_reqs`)"
param LS : nat       "the length of `last_sampled_tokens`"
param D : nat        "the length of `draft_tokens`"
param T : nat        "the length of `input_ids` (`max_num_tokens`)"
param L : nat        "the length of `logits_indices` (the host's `num_logits`)"

tensor cu_num_logits : i32[B + 1] in      "`cu_num_logits`"
tensor query_start_loc : i32[B + 1] in    "`query_start_loc`"
tensor idx_mapping : i64[B] in            "`idx_mapping`: each request's row in the request state"
tensor seq_lens : i32[B] in               "`seq_lens`"
tensor prefill_len : i32[PL] in           "`prefill_len`"
tensor last_sampled : i64[LS] in          "`last_sampled_tokens` (`[rows, 1]`)"
tensor draft_tokens : i64[D] in           "`draft_tokens` (`[rows, S]`, row stride `dstride`)"
tensor input_ids : i32[T] inout           "`input_ids`: written at the requests' last query slots"
tensor logits_indices : i64[L] inout      "`logits_indices`: written at the requests' logit slots"

launch combine_sampled_and_draft_tokens_kernel(input_ids, idx_mapping, last_sampled, query_start_loc,
    seq_lens, prefill_len, draft_tokens, dstride, cu_num_logits, logits_indices, BLOCK, N)
  grid (B)
  blocks [[BLOCK]]

require N_le : N <= 1  "the host asserts `num_new_sampled_tokens in (0, 1)`"

def ridx(b : nat) : int := idx_mapping[b]  "request `b`'s request-state row"
def cu(b : nat) : int := cu_num_logits[b]  "`cu_num_logits[b]`"
def nl(b : nat) : int := cu(b + 1) - cu(b)  "request `b`'s number of logits"
def nd(b : nat) : int := nl(b) - N  "request `b`'s number of draft tokens"
def qsl(b : nat) : int := query_start_loc[b]  "`query_start_loc[b]`"
def qend(b : nat) : int := qsl(b + 1)  "request `b`'s query end"
def seqv(b : nat) : int := seq_lens[b]  "`seq_lens[b]`"
def plv(b : nat) : int := prefill_len[nat(ridx(b))]  "request `b`'s prefill length"
def decode(b : nat) : prop := plv(b) < seqv(b)
  "request `b` is past its prefill (the programs that do not return at line 96)"
def laston(b : nat) : prop := decode(b) and 0 < N and plv(b) <= seqv(b) - nl(b)
  "request `b` gets its last sampled token: past its prefill, `N = 1`, and its first logit's position at least the prefill length"

assume req : forall b < B:
    0 <= ridx(b) and ridx(b) < PL and ridx(b) < LS and 0 <= seqv(b) and
    N <= nl(b) and nl(b) <= BLOCK and qsl(b) + nl(b) <= qend(b) and
    (0 < nd(b) -> ridx(b) * dstride + nd(b) <= D)
  "request `b`'s entries are in range: its row lies in `prefill_len` and `last_sampled_tokens`, its `seq_lens`
   entry is a length, it has between `N` and `BLOCK_SIZE` logits among its query rows, and its drafts lie in `draft_tokens`"
assume starts : 0 <= cu(0) and cu(B) <= L and 0 <= qsl(0) and qsl(B) <= T
  "both running sums start nonnegative and end within the buffers they index"

writes logits_indices[nat(cu(b) + j)] for b < B, j < BLOCK if j < nl(b)  "request `b`'s logit slots"
writes input_ids[nat(qend(b) - nl(b))] for b < B if laston(b)  "request `b`'s last sampled token's slot"
writes input_ids[nat(qend(b) - nd(b) + j)] for b < B, j < BLOCK if decode(b) and j < nd(b)
  "request `b`'s draft slots"

ensure logits : forall b < B: forall j < nat(nl(b)):
    logits_indices[nat(cu(b) + j)] == qend(b) - nl(b) + j
  "the request's last `nl` query rows"
ensure last : forall b < B: laston(b) -> input_ids[nat(qend(b) - nl(b))] == wrap(i32, last_sampled[nat(ridx(b))])
  "the `int32` truncation of the last sampled token"
ensure drafts : forall b < B: decode(b) -> forall j < nat(nd(b)):
    input_ids[nat(qend(b) - nd(b) + j)] == wrap(i32, draft_tokens[nat(ridx(b) * dstride + j)])
  "the `int32` truncation of each draft token"

gen cu_num_logits := "np.concatenate([[0], np.cumsum(rng.integers(N, BLOCK + 1, B))])"
  "running sums of between `N` and `BLOCK` logits per request"
gen query_start_loc := "np.concatenate([[0], np.cumsum(np.diff(cu_num_logits) + rng.integers(0, 3, B))])"
  "query windows at least as long as the logits (padded by up to two prompt rows)"
gen idx_mapping := "rng.integers(0, min(PL, LS), shape)"  "request-state rows, repeats allowed"
gen seq_lens := "rng.integers(0, 40, shape)"
gen prefill_len := "rng.integers(0, 24, shape)"
gen last_sampled := "rng.integers(-2**40, 2**40, shape)"  "high bits the `int32` store drops"
gen draft_tokens := "rng.integers(-2**40, 2**40, shape)"  "high bits the `int32` store drops"
gen input_ids := "np.full(shape, -7)"
gen logits_indices := "np.full(shape, -9)"

instance setup_single { B = 1, BLOCK = 1, N = 1, dstride = 1, PL = 4, LS = 4, D = 4, T = 64, L = 4 }
  "decoding without drafts (`S = 0`)"
instance setup_decode_b256 { B = 256, BLOCK = 1, N = 1, dstride = 1, PL = 256, LS = 256, D = 257, T = 4096, L = 256 }
instance setup_mtp1 { B = 8, BLOCK = 2, N = 1, dstride = 1, PL = 16, LS = 16, D = 18, T = 256, L = 16 }
  "MTP (`S = 1`)"
instance setup_eagle3 { B = 64, BLOCK = 4, N = 1, dstride = 3, PL = 64, LS = 64, D = 196, T = 1024, L = 256 }
  "EAGLE (`S = 3`)"
instance setup_ngram8 { B = 32, BLOCK = 16, N = 1, dstride = 8, PL = 32, LS = 32, D = 272, T = 2048, L = 512 }
  "n-gram (`S = 8`)"
instance setup_spec128 { B = 8, BLOCK = 256, N = 1, dstride = 128, PL = 8, LS = 8, D = 1280, T = 8192, L = 2048 }
  "long drafts (`S = 128`)"
instance setup_n0_s7 { B = 16, BLOCK = 8, N = 0, dstride = 7, PL = 16, LS = 16, D = 120, T = 512, L = 128 }
  "`N = 0`, `S = 7`"
instance setup_empty { B = 0, BLOCK = 4, N = 1, dstride = 3, PL = 4, LS = 4, D = 12, T = 16, L = 4 }
  "an empty batch"

witness setup_empty
```
