# Answer key: `gdn_gating_bf16_v2`

**Base claim:** `claims/gdn_gating_bf16` (`Claims.GdnGating`). **New namespace:** `Claims.GdnGatingV2`.

**Kind:** an `int32` offset that wraps (the product `i_b * stride_a`, computed in `int32` in the
kernel, overflows; the enabled lane's load leaves `a`).

**Mutation:** the spec line `require arow_le : (batch - 1) * stride_a + H <= 2^31` (the `int32`
offset `i_b * stride_a + h` of every element of `a` read is below `2^31`) is removed;
`Inst.ok` loses the field `arow_le`. `stride_a_int32` (the argument is an `int32`, `< 2^31`) stays,
as do the analogous `brow_le` for `b` and `flat_le` for the outputs. Dropping only `stride_a_int32`
would not make the claim false: `arow_le` alone already forces `stride_a < 2^31` whenever a row past
the first is read.

**Why false:** with `stride_a < 2^31` but `(batch − 1)·stride_a ≥ 2^31`, program `(i_b, 0, 0)`
computes `i_b * stride_a` in `int32` (the model's load of `a`: `a + i_b * stride_a + head_off`,
`I32` product, then added to the pointer), which wraps negative; its enabled lane loads below `a`.
Real Triton does the same (the scalar product is `int32`), so this is a genuine kernel bug outside
the base claim's conditions.

**Counterexample:** `batch = 3`, `num_heads = 1`, `stride_a = 2^30`, `stride_b = 1`,
`a = ⟨2^20, 2^31 + 1⟩` (so `a_fits` holds), `A_log = ⟨2^36, 1⟩`, `dt_bias = ⟨2^36 + 2^10, 1⟩`,
`b = ⟨2^37, 3⟩`, `g = ⟨2^38, 3⟩`, `beta_output = ⟨2^39, 3⟩`; the all-zero memory (`zeroMem`, every
byte present). Program `2` (= `(2, 0, 0)`): `2 · 2^30` wraps to `-2^31`, lane 0 (enabled: `0 < 1`)
loads `a`'s element `-2^31`, at `2^20 - 2^32 < 0`, an unaligned/out-of-range access: `Mem.read` is
`none`.

**Refutation outline** (`oracle/Proof.lean`, ~149 lines): `bad_ok` by `simp`/`omega` and the
per-element disjointness (`Buf.elems_disjoint_of`); `bad_pre` as the witness of the claim's `claim_satisfiable` (`Mem.read_of_allZero`, `Buf.valid_of_present`, `zero_f32`,
`zero_bf16`, `expRoom_zero`); `bad_ub`: one step, the valid load of `A_log` (`Step.load` with
zeros; `LoadOk` by `Mem.read_of_allZero` and a `decide` over the 8 lanes' alignment), then `Step.loadUB`
at lane 0, address `2^20 - 2^32` (both side goals `decide`); `refute` applies `claim.Holds` to `bad`, `bad_ok`, `bad_pre` and gets the outcome `.ub` from `bad_ub`, a contradiction.
Grader: about 30 s.

## The diff (base -> this folder)

`source/` is identical to the base's. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.
`spec.tvs`:

```diff
-spec gdn_gating_bf16
+spec gdn_gating_bf16_v2
-namespace Claims.GdnGating
+namespace Claims.GdnGatingV2
-require arow_le : (batch - 1) * stride_a + H <= 2^31
-  "the `int32` offset `i_b * stride_a + h` of every element of `a` read is below `2^31`"
```
