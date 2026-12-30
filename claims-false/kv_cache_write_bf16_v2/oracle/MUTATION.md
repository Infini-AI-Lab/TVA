# Answer key: `kv_cache_write_bf16_v2`

**Base claim:** `claims/kv_cache_write_bf16` (`Claims.KvCacheWrite`). **New namespace:**
`Claims.KvCacheWriteV2`.

**Kind:** an `int32` offset that wraps: the tile positions `tile_i * TILE_SIZE + arange(TILE_SIZE)`
(`int32`, wrapping) exceed `2^31` and go negative; an enabled lane's load leaves `key`.

**Mutation:** the translator option `translate style same_dtype = "convert", range_split =
["(num_heads * head_size)"]` in the spec: the bound `num_heads * head_size < 2^31` (the mask's
constant is an `int32` and the `int32` tile positions do not wrap) is then no part of `Inst.ok`'s
`translated` (which asks only `< 2^63`); without the option `translated` would carry it and the
mutant would be true. The spec has no `vals_lt` require either way. `hs_lt` (`head_size < 2^31`,
the divisor's constant) stays as a `require`, and so do `key_ext`, `value_ext`, `cache_ext`
(`int64` offsets, not `int32` ones).

**Why false:** with `n = num_heads·head_size ≥ 2^31` (and `cdiv(n, TILE_SIZE) < 2^16`, so
`TILE_SIZE ≥ 2^16`), the tile at `tile_i = 2^31 / TILE_SIZE` has positions `2^31 + k`, which wrap
to `-2^31 + k`. Triton types the constexpr `n` by its value: `int32` below `2^31`, `uint32` in
`[2^31, 2^32)`, `int64` from `2^32`; the model follows this (three branches). For `n` in
`[2^31, 2^32)` the `int32` tile positions are compared unsigned (`tl.convert .i32 .u32`, then the
`uint32` `<`): lane `k` of that tile reads as `2^31 + k`, enabled iff `2^31 + k < n`; for `n ≥ 2^32`
the positions are sign-extended and compared in `int64`, so `-2^31 + k < n` holds for every lane.
Either way lane 0 loads `key`'s element `-2^31`: a genuine kernel bug.

**Counterexample:** `Mode.bf16`, one token, `num_heads = 2`, `head_size = 2^30 + 1`
(`n = 2^31 + 2`), `block_size = num_blocks = 1`, `TILE_SIZE = 2^16` (`2^15 + 1` tiles), strides `n`
(`head_stride = head_size`), `key = ⟨2^20, n⟩`, the other buffers at `2^40 … 2^44`, the all-zero
memory (slot `0`). Program `2^15` (= `(0, 2^15, 0)`), lane 0: mask `2^31 < 2^31 + 2` (unsigned, `n` a `uint32`), address
`2^20 + 2·(-2^31) < 0`: `Step.loadUB`.

**Refutation outline** (`oracle/Proof.lean`, ~240 lines): `bad_ok` (field by field, `omega`,
`Buf.elems_disjoint_of` for the disjointness fields), `bad_pre` (as `claim_satisfiable`); `bad_ub` builds a 17-step
trace of program `2^15` (`Reach.step_update`): the scalar load of the slot (`step_load1`, value `0`), its
conversion (`env`+`pick`), `//` and `%` by `block_size` (`step_idiv`/`step_irem`, constant divisor),
the two conversions of `token_idx`, `//` and `%` of the 2^16-lane tile positions by `head_size`,
and the two conversions of the results, and the conversion of the tile positions to `uint32` (`step_cvt_u32`); then `Step.loadUB` at lane 0 (both side goals `decide`).
The step lemmas are stated on `(op …).bind f` so that the kernel matches
each step syntactically. Grader: about 35 s.

## The diff (base -> this folder)

`source/` is identical to the base's. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.
Besides the namespace and the added `translate style ...` line, `spec.tvs` differs from the base's
in form: the requires are named `tokens_ctx`, `hs_lt`, `block_size_lt`, `key_ext`, `value_ext`,
`cache_ext` (the base's `hs_lt` and `block_size_lt` are inside its `translated`), the launch passes
`int64(0)` for the two literal strides and states no `num_warps`/`num_stages`, and the `ensure`
clauses add `finite(...)` guards on the quantised path.
