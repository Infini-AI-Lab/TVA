# `slot_mappings_i64`: the KV-cache slots of a batch's tokens, vLLM

vLLM's slot mappings: program `(g, b)` computes the slots of request `b`'s tokens in KV-cache group `g`, program `(g, num_reqs)` fills the rest of group `g`'s row with `-1`; the groups' block tables are found through a table of data pointers.

The kernel is `_compute_slot_mappings_kernel` of `source/block_table.py` (lines 66-154); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SlotMappings.claim` in `Claim.lean`.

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
spec slot_mappings_i64
  "vLLM's slot mappings: program `(g, b)` computes the slots of request `b`'s tokens in KV-cache group `g`, program `(g, num_reqs)`
   fills the rest of group `g`'s row with `-1`; the groups' block tables are found through a table of data pointers."
title "the KV-cache slots of a batch's tokens, vLLM"
namespace Claims.SlotMappings
source "source/block_table.py" lines "66-154" kernel "_compute_slot_mappings_kernel"

param G : nat               "`num_kv_cache_groups`: the grid's `x`"
param R : nat               "`num_reqs = idx_mapping.shape[0]`: the grid's `y` is `R + 1`"
param N : int32             "`max_num_tokens = slot_mappings.shape[1]`"
param S : int32             "`slot_mappings.stride(0)`"
param npos : nat              "the length of `positions`"
param rows : nat            "the rows of every block table (`max_num_reqs`)"
param CP_SIZE : const
param CP_INTERLEAVE : const
param cp_rank : int32
host bsz : nat -> nat       "group `g`'s block size (`block_sizes[g]`)"
host cols : nat -> nat      "group `g`'s block table's columns (`max_num_blocks_g`)"
host bstride : nat -> nat   "group `g`'s block-table row stride (`block_table_strides[g]`)"
host en : nat -> nat        "`1` when group `g` uses slot mappings (`slot_mapping_enabled[g]`)"
host sh : nat -> nat        "`1` when group `g` is sharded across the decode context-parallel ranks (`dcp_sharded[g]`)"

tensor idx_mapping : i64[R] in          "request `b`'s row of the block tables (negative for a dummy request)"
tensor query_start_loc : i32[R + 1] in
tensor positions : i64[npos] in
tensor block_table_ptrs : u64[G] in     "the groups' block tables' addresses"
tensor block_table_strides : i64[G] in
tensor block_sizes : i32[G] in
tensor slot_mapping_enabled : i1[G] in
tensor dcp_sharded : i1[G] in
tensor slot_mappings : i64[G, N] strides [S, 1] inout  "the output"
family bt : i32[rows, cols(g)] for g < G via block_table_ptrs strides [bstride(g), 1]
  "group `g`'s block table, row `r` at `r * bstride(g)`"

launch compute_slot_mappings_kernel(N, idx_mapping, query_start_loc, positions, block_table_ptrs, block_table_strides,
                                     block_sizes, slot_mapping_enabled, dcp_sharded, slot_mappings, S, cp_rank,
                                     CP_SIZE, CP_INTERLEAVE)
  grid (G, R + 1) blocks [[1024]] PAD_ID = -1 TRITON_BLOCK_SIZE = 1024

require G_pos : 1 <= G
require R_le : R <= 8192                        "`num_reqs` is a batch size"
require N_le : N <= 2^22                        "`max_num_tokens` is a token count"
require N_S : N <= S                          "a row of `slot_mappings` holds `max_num_tokens` elements: its stride is at least that"
require GS_lt : (G - 1) * S < 2^31              "line 95's `group_id * stride` is an `int32` product"
require cp_pos : 1 <= CP_SIZE and 1 <= CP_INTERLEAVE
require il_cp : CP_INTERLEAVE * CP_SIZE < 2^31
require bsz_pos : forall g < G: 1 <= bsz(g) and bsz(g) * CP_SIZE < 2^31   "a block size, and line 131's `int32` virtual block size"
require bstride_lt : forall g < G: bstride(g) < 2^63
require bt_align : forall g < G: base(bt[g]) % 16 == 0   "each block table's address is a multiple of 16 (the kernel's `tl.multiple_of(ptr, 16)` hint)"

def cpLocal(g : nat, p : int) : prop := CP_SIZE == 1 or sh(g) != 1 or p % (bsz(g) * CP_SIZE) // CP_INTERLEAVE % CP_SIZE == cp_rank
  "group `g` stores position `p` on this rank"
def cpPos(g : nat, p : int) : int := if CP_SIZE == 1 or sh(g) != 1 then p
    else p // (bsz(g) * CP_SIZE) * bsz(g) + p % (bsz(g) * CP_SIZE) // (CP_INTERLEAVE * CP_SIZE) * CP_INTERLEAVE
         + p % (bsz(g) * CP_SIZE) % CP_INTERLEAVE
  "position `p`'s local position in group `g` (lines 131-139)"
def hasSlot(g : nat, b : nat, t : nat) : prop := en(g) == 1 and 0 <= idx_mapping[b] and cpLocal(g, positions[t])
  "token `t` of request `b` gets a slot in group `g`"
def slot(g : nat, b : nat, t : nat) : int := if en(g) == 1 and 0 <= idx_mapping[b]
      and (CP_SIZE == 1 or sh(g) != 1 or positions[t] % (bsz(g) * CP_SIZE) // CP_INTERLEAVE % CP_SIZE == cp_rank)
    then bt[g][nat(idx_mapping[b]), nat(cpPos(g, positions[t]) // bsz(g))] * bsz(g) + cpPos(g, positions[t]) % bsz(g)
    else -1
  "the slot of token `t` of request `b` in group `g`: block number times block size plus the offset, or `-1` (`hasSlot`, inlined)"

assume table_ok : forall g < G: block_table_strides[g] == bstride(g) and block_sizes[g] == bsz(g)
                  and (slot_mapping_enabled[g] <-> en(g) == 1) and (dcp_sharded[g] <-> sh(g) == 1)
  "the per-group tensors hold each group's row stride, block size and flags"
assume qsl_ok : 0 <= query_start_loc[0] and (forall b < R: query_start_loc[b] <= query_start_loc[b + 1])
                and query_start_loc[R] <= N and query_start_loc[R] <= npos
  "`query_start_loc` is nondecreasing from a nonnegative start, its last entry at most `max_num_tokens` and the positions"
assume row_ok : forall b < R, g < G: 0 <= idx_mapping[b] -> query_start_loc[b] < query_start_loc[b + 1] ->
                  idx_mapping[b] < rows and 0 < cols(g)
  "every real request with tokens has a row in each block table (lines 144-148 read it even for a token without a slot)"
assume tok_ok : forall g < G, b < R, t < npos: en(g) == 1 -> 0 <= idx_mapping[b] -> query_start_loc[b] <= t -> t < query_start_loc[b + 1] ->
                  0 <= positions[t] and (hasSlot(g, b, t) ->
                    cpPos(g, positions[t]) // bsz(g) < cols(g)
                    and -2^31 <= bt[g][nat(idx_mapping[b]), nat(cpPos(g, positions[t]) // bsz(g))] * bsz(g)
                    and bt[g][nat(idx_mapping[b]), nat(cpPos(g, positions[t]) // bsz(g))] * bsz(g) < 2^31)
  "a token of a real request in a group using slot mappings has a nonnegative position, and when it gets a slot the block it reads lies in the block table and the `int32` product `block_number * B` does not wrap"

writes slot_mappings[g, t] for g < G, t < N if query_start_loc[0] <= t
  "the elements `(g, t)` from `query_start_loc[0]` to `max_num_tokens`"

ensure tokens : forall g < G, b < R, t < N: query_start_loc[b] <= t -> t < query_start_loc[b + 1] -> slot_mappings[g, t] == slot(g, b, t)
  "every token's element holds its slot"
ensure padding : forall g < G, t < N: query_start_loc[R] <= t -> slot_mappings[g, t] == -1
  "every element from `query_start_loc[num_reqs]` to `max_num_tokens` holds `-1`"

gen idx_mapping := "np.array([2, -1, 4])"
gen query_start_loc := "np.array([0, 5, 9, 20])"
gen positions := "rng.integers(0, 100, shape)"
gen block_table_strides := "np.array(bstride)"
gen block_sizes := "np.array(bsz)"
gen slot_mapping_enabled := "np.array(en) == 1"
gen dcp_sharded := "np.array(sh) == 1"
gen bt := "rng.integers(0, 1000, shape)"

instance cp1 { G = 2, R = 3, N = 24, S = 30, npos = 24, rows = 6, CP_SIZE = 1, CP_INTERLEAVE = 1, cp_rank = 0,
               bsz = [16, 32], cols = [8, 4], bstride = [10, 6], en = [1, 1], sh = [0, 0] }
instance cp2 { G = 2, R = 3, N = 24, S = 24, npos = 24, rows = 6, CP_SIZE = 2, CP_INTERLEAVE = 4, cp_rank = 1,
               bsz = [16, 32], cols = [8, 4], bstride = [8, 4], en = [1, 1], sh = [1, 0] }

witness cp1 unfold { idx_mapping = [-1, -1, -1], query_start_loc = [0, 0, 0, 0], block_table_strides = [10, 6], block_sizes = [16, 32], slot_mapping_enabled = [1, 1] }
```
