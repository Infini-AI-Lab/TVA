# `write_req_to_token_pool_i32`: a batch's KV indices written into `req_to_token`, SGLang

SGLang's extend step: each request `b` writes its first `prefix_lens[b]` cached locations (from its own prefix tensor, found through a table of data pointers) and then its `seq_lens[b] - prefix_lens[b]` new locations into its row of `req_to_token`.

The kernel is `write_req_to_token_pool_triton` of `source/write_req_to_token_pool.py` (lines 56-104); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.WriteReqToTokenPool.claim` in `Claim.lean`.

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
spec write_req_to_token_pool_i32
  "SGLang's extend step: each request `b` writes its first `prefix_lens[b]` cached locations (from its own prefix tensor, found
   through a table of data pointers) and then its `seq_lens[b] - prefix_lens[b]` new locations into its row of `req_to_token`."
title "a batch's KV indices written into `req_to_token`, SGLang"
namespace Claims.WriteReqToTokenPool
source "source/write_req_to_token_pool.py" lines "56-104" kernel "write_req_to_token_pool_triton"

param bs : nat                "the batch size: the grid's `x`"
param rows : nat              "the rows of `req_to_token` (`size + 1`)"
param max_context_len : const "`req_to_token.shape[1]`, the compile-time `req_to_token_ptr_stride`"
param nout : nat              "the entries of `out_cache_loc`: `sum(extend_lens)`"
host plen : nat -> nat        "request `b`'s prefix length: the host's `len(prefix_tensors[b])`, the elements the kernel reads"

tensor req_to_token : i32[rows, max_context_len] inout  "the table: row `req_pool_indices[b]` receives request `b`'s locations"
tensor req_pool_indices : i64[bs] in
tensor prefix_pointers : u64[bs] in   "the prefix tensors' data pointers"
tensor prefix_lens : i64[bs] in       "the kernel's `pre_lens`"
tensor seq_lens : i64[bs] in
tensor extend_lens : i64[bs] in
tensor out_cache_loc : i64[nout] in   "the new locations"
family prefixT : i64[plen(g)] for g < bs via prefix_pointers when plen(g) > 0
  "request `g`'s prefix tensor (`int64`): any buffer for a request without a prefix, whose pointer the kernel never follows"

launch write_req_to_token_pool_triton(req_to_token, req_pool_indices, prefix_pointers, prefix_lens, seq_lens, extend_lens,
                                      out_cache_loc, max_context_len)
  grid (bs) blocks [[512]] num_warps = 4 num_stages = 3

require bs_le : bs <= 8192             "`bs` is a batch size"
require mcl_le : max_context_len <= 2^22  "`max_context_len` is a context length"

def cum(b : nat) : int := sum(i < b: extend_lens[i])   "request `b`'s first element of `out_cache_loc`: `extend_lens[0] + ... + extend_lens[b - 1]`"

assume prefix_host : forall b < bs: prefix_lens[b] == plen(b)  "the prefix tensors hold the prefix lengths"
assume req_ok : forall b < bs: 0 <= prefix_lens[b] and prefix_lens[b] <= seq_lens[b] and seq_lens[b] <= max_context_len
                and (0 < seq_lens[b] -> 0 <= req_pool_indices[b] and req_pool_indices[b] < rows)
  "every request's lengths are in range, and the requests that write have a row of the table"
assume ext_ok : forall b < bs: 0 <= extend_lens[b] and extend_lens[b] <= 2^22   "a request's new tokens"
assume window : forall b < bs: cum(b) + (seq_lens[b] - prefix_lens[b]) <= nout    "each request's window of `out_cache_loc`"
assume rows_distinct : forall b < bs, c < bs: b != c -> 0 < seq_lens[b] -> 0 < seq_lens[c] -> req_pool_indices[b] != req_pool_indices[c]
  "the requests that write have distinct rows"

writes req_to_token[nat(req_pool_indices[b]), j] for b < bs, j < max_context_len if j < seq_lens[b]
  "positions `0 ... seq_lens[b] - 1` of row `req_pool_indices[b]`, for every request"

ensure prefix_part : forall b < bs, j < max_context_len: j < prefix_lens[b] ->
    req_to_token[nat(req_pool_indices[b]), j] == wrap(i32, prefixT[b][j])
  "the first `prefix_lens[b]` elements of the row are the low 32 bits of the prefix tensor's elements"
ensure new_part : forall b < bs, j < max_context_len: prefix_lens[b] <= j -> j < seq_lens[b] ->
    req_to_token[nat(req_pool_indices[b]), j] == wrap(i32, out_cache_loc[nat(cum(b) + (j - prefix_lens[b]))])
  "positions `prefix_lens[b] ... seq_lens[b] - 1` hold the low 32 bits of `out_cache_loc[cum(b) + j - prefix_lens[b]]`"

gen req_pool_indices := "rng.permutation(rows)[:bs].astype(np.int64)"
gen prefix_lens := "np.array(plen, dtype=np.int64)"
gen seq_lens := "prefix_lens + np.array([4, 0, 70, 20, 2])"
gen extend_lens := "seq_lens - prefix_lens"
gen out_cache_loc := "rng.integers(-2**40, 2**40, shape)"
gen prefixT := "rng.integers(-2**40, 2**40, shape)"

instance t { bs = 5, rows = 64, max_context_len = 1024, nout = 96, plen = [0, 3, 130, 1000, 7] }

witness t unfold { prefix_lens = [0, 3, 130, 1000, 7], seq_lens = [0, 3, 130, 1000, 7], req_pool_indices = [0, 1, 2, 3, 4] }
```
