# `compute_position_i64_v2`: SGLang `compute_position_kernel`

Every covered launch ends normally; with `start(b)` the sum of the lengths of the requests before `b` and `p(b)` the request's prefix (`0` without prefixes), element `start(b) + j` of `positions` holds `p(b) + j` for each `j < extend_seq_lens[b]`, element `b` of `extend_start_loc` holds `len(0) + ... + len(b)`, and every other byte is unchanged.

The kernel is `compute_position_kernel` of `source/position.py` (lines 64-91); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.ComputePositionV2.claim` in `Claim.lean`.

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
spec compute_position_i64_v2
  "Every covered launch ends normally; with `start(b)` the sum of the lengths of the requests before `b` and `p(b)`
   the request's prefix (`0` without prefixes), element `start(b) + j` of `positions` holds `p(b) + j` for each
   `j < extend_seq_lens[b]`, element `b` of `extend_start_loc` holds `len(0) + ... + len(b)`, and every other byte is unchanged."
title "SGLang `compute_position_kernel`"
namespace Claims.ComputePositionV2
source "source/position.py" lines "64-91" kernel "compute_position_kernel"

param bs : nat          "the batch size `extend_seq_lens.shape[0]`: the grid"
param hasPrefix : bool  "`has_prefix = extend_prefix_lens.shape[0] == bs`"
param total : nat       "the length of `positions` (the host's `extend_seq_lens_sum`)"

tensor positions : i64[total] inout       "`positions`: written at the first `start(bs)` elements"
tensor extend_start_loc : i32[bs] out     "`extend_start_loc`: one start per request"
tensor extend_prefix_lens : i32[bs] in when hasPrefix  "`extend_prefix_lens` (never read without prefixes)"
tensor extend_seq_lens : i32[bs] in       "`extend_seq_lens`"

launch compute_position_kernel(positions, extend_start_loc,
    extend_prefix_lens, extend_seq_lens, hasPrefix)
  grid (bs)
  blocks [[512]]
  python (positions, extend_start_loc, if hasPrefix then extend_prefix_lens else None, extend_seq_lens, hasPrefix)

def len(b : nat) : int := extend_seq_lens[b]  "request `b`'s new tokens"
def pre(b : nat) : int := if hasPrefix then extend_prefix_lens[b] else 0
  "request `b`'s prefix, `0` without prefixes"
def start(b : nat) : int := sum(i < b: len(i))
  "request `b`'s first position in the flat output: the sum of the lengths of the requests before it"

assume req : forall b < bs:
    0 <= len(b) and len(b) + 511 < 2^31 and pre(b) + len(b) <= 2^31 and start(b) < 2^31
  "every length is nonnegative with its `int32` ceiling not wrapping; with prefixes the `int32` sum with each position does not wrap; every start fits `int32`"
assume total_ok : start(bs) <= total  "`positions` holds the sum of the lengths"

writes positions[j] for j < total if j < start(bs)  "the first `start(bs)` positions"

ensure positions : forall b < bs: forall j < nat(len(b)): positions[nat(start(b) + j)] == pre(b) + j
  "each token's position"
ensure starts : forall b < bs: extend_start_loc[b] == sum(i < b + 1: len(i))  "the running sum of the lengths through request `b`"

gen extend_seq_lens := "rng.integers(0, total // max(bs, 1) + 1, shape)"  "lengths whose sum fits `positions`"
gen extend_prefix_lens := "rng.integers(-100, 2**20, shape)"  "any `int32` prefix within the bound, negative ones included"
gen positions := "np.full(shape, -5)"
gen extend_start_loc := "np.full(shape, -7)"

instance setup_test_bs1 { bs = 1, hasPrefix = true, total = 7 }  "the code base's test, 1 request"
instance setup_test_bs3 { bs = 3, hasPrefix = true, total = 12 }  "the code base's test, 3 requests"
instance setup_test_bs129 { bs = 129, hasPrefix = true, total = 903 }  "the code base's test, 129 requests"
instance setup_prefill_bs64 { bs = 64, hasPrefix = true, total = 8192 }  "a prefill batch"
instance setup_prefill_long { bs = 1, hasPrefix = true, total = 1048576 }  "a single long prefill"
instance setup_prefill_bs4096 { bs = 4096, hasPrefix = true, total = 65536 }  "a large mixed batch"
instance setup_draft_extend_bs256 { bs = 256, hasPrefix = true, total = 2048 }  "speculative draft extend"
instance setup_no_prefix_bs16 { bs = 16, hasPrefix = false, total = 4096 }  "the host without prefixes"
instance setup_empty { bs = 0, hasPrefix = true, total = 0 }  "an empty batch"
instance counterexample { bs = 1, hasPrefix = false, total = 1 }
  "the counterexample of `oracle/Proof.lean`: one request without prefixes, of length `1`"

witness setup_empty
```
