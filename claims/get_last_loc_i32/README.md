# `get_last_loc_i32`: the last KV location of each request, SGLang

Every covered launch ends normally; for each request `j < num_tokens`, element `j` of `result` holds the `int32` entry `req_pool_indices[j] * req_to_token_stride + prefix_lens[j] - 1` of the table `req_to_token` (the request's last cached location) when `prefix_lens[j] > 0`, and `-1` otherwise, in `prefix_lens`'s dtype; every other byte is unchanged.

The kernel is `get_last_loc_kernel` of `source/get_last_loc.py` (lines 47-68); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.GetLastLoc.claim` in `Claim.lean`.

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
spec get_last_loc_i32
  "Every covered launch ends normally; for each request `j < num_tokens`, element `j` of `result` holds the `int32`
   entry `req_pool_indices[j] * req_to_token_stride + prefix_lens[j] - 1` of the table `req_to_token` (the request's last
   cached location) when `prefix_lens[j] > 0`, and `-1` otherwise, in `prefix_lens`'s dtype; every other byte is
   unchanged."
title "the last KV location of each request, SGLang"
namespace Claims.GetLastLoc
source "source/get_last_loc.py" lines "47-68"

param num_tokens : int32           "`prefix_lens_tensor.shape[0]`: the batch's requests"
param req_to_token_stride : int32  "`req_to_token.stride(0)`: the table's row stride"
param dL : dtype {i32, i64}        "the dtype of `prefix_lens_tensor`, and of `result` (`torch.empty_like(prefix_lens_tensor)`)"
param table_len : nat              "the number of elements of the table `req_to_token` the launch may address"

tensor req_to_token : i32[table_len] in      "the `[num_slots, max_context_len]` table, flat (row stride `req_to_token_stride`)"
tensor req_pool_indices : i64[num_tokens] in "`req_pool_indices_tensor`: each request's row of the table"
tensor prefix_lens : dL[num_tokens] in       "`prefix_lens_tensor`: each request's cached length"
tensor result : dL[num_tokens] out           "the output, a fresh allocation"

launch get_last_loc_kernel(req_to_token, req_pool_indices, prefix_lens, result, num_tokens, req_to_token_stride, 256)
  grid (cdiv(num_tokens, 256))
  blocks [[256]]
  num_warps = 4  num_stages = 3

def rpi(j : nat) : int := req_pool_indices[j]  "request `j`'s row of the table"
def plen(j : nat) : int := prefix_lens[j]      "request `j`'s cached length"

assume last_in_table : forall j < num_tokens: 0 < plen(j) ->
    0 <= rpi(j) and rpi(j) * req_to_token_stride + plen(j) - 1 < table_len
  "a request with a cached prefix has a nonnegative row, and its last cached position lies in the table (a request
   without one may hold any row and any length `<= 0`: the kernel reads nothing for it)"

ensure last_loc : forall j < num_tokens:
    result[j] == (if 0 < plen(j) then req_to_token[nat(rpi(j) * req_to_token_stride + plen(j) - 1)] else -1)
  "the table's entry, sign-extended to `int64` for an `int64` `prefix_lens`, or `-1` for a request without a prefix"

gen req_to_token := "rng.integers(-2**31, 2**31, shape)"
gen req_pool_indices := "np.where(rng.random(shape) < 0.1, rng.integers(-2**40, 2**40, shape), rng.integers(0, max(table_len // max(req_to_token_stride, 1), 1), shape))"
gen prefix_lens := "np.where((req_pool_indices >= 0) & (req_pool_indices < table_len // max(req_to_token_stride, 1)), np.where(rng.random(shape) < 0.3, rng.integers(-2, 3, shape), rng.integers(1, req_to_token_stride + 1, shape)), rng.integers(-5, 1, shape))"
gen result := "np.full(shape, -7)"

instance setup_bs1_i32 { num_tokens = 1, req_to_token_stride = 4096, dL = i32, table_len = 262144 }
  "one request (`num_tokens = 1`, which Triton specialises to the constant `1`), a pool of `64 x 4096`"
instance setup_bs37_i32 { num_tokens = 37, req_to_token_stride = 4096, dL = i32, table_len = 16777216 }
  "37 requests, a pool of `4096 x 4096`"
instance setup_bs256_i32 { num_tokens = 256, req_to_token_stride = 8192, dL = i32, table_len = 4202496 }
  "one full block of 256 requests, a pool of `513 x 8192`"
instance setup_bs257_i32 { num_tokens = 257, req_to_token_stride = 4096, dL = i32, table_len = 2101248 }
  "a full block and a block of one request, a pool of `513 x 4096`"
instance setup_long_i32 { num_tokens = 64, req_to_token_stride = 131072, dL = i32, table_len = 8519680 }
  "64 requests of 128K-token rows, a pool of `65 x 131072`"
instance setup_bs8192_i32 { num_tokens = 8192, req_to_token_stride = 32768, dL = i32, table_len = 268468224 }
  "8192 requests (32 blocks), a pool of `8193 x 32768`"
instance setup_bench_i64 { num_tokens = 20, req_to_token_stride = 6148, dL = i64, table_len = 25188356 }
  "the code base's benchmark test: `int64` lengths, 20 requests, a pool of `4097 x 6148`"
instance setup_bench1024_i64 { num_tokens = 1024, req_to_token_stride = 6148, dL = i64, table_len = 25188356 }
  "the benchmark's largest batch, 1024 requests (4 blocks), `int64` lengths"
instance setup_benchperf_i64 { num_tokens = 1024, req_to_token_stride = 16384, dL = i64, table_len = 33554432 }
  "the benchmark's timing launches at their largest batch: 1024 requests, a pool of `2048 x 16384`"
instance setup_bs1_i64 { num_tokens = 1, req_to_token_stride = 6148, dL = i64, table_len = 25188356 }
  "the benchmark's smallest batch, one request, `int64` lengths"

witness setup_bs1_i32
```
