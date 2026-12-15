# Answer key: `seeded_dropout_f32_v2`

**Base claim:** `claims/seeded_dropout_f32` (`Claims.SeededDropout`). **New namespace:**
`Claims.SeededDropoutV2`.

**Kind:** illegal launch through a block shape (`Launch.Valid`'s last conjunct, `Shape.TritonOk`).

**Mutation:** the spec line `omit blocks "the mutation: `BLOCK_SIZE` need not be a power of two"`,
with the added `require block_le : BLOCK_SIZE <= 2^20`: the generated condition `blocks` (every block
shape is `Shape.TritonOk`: each dimension a power of two, the product at most `2^20`) is no field of
`Inst.ok`; `block_le` (`BLOCK_SIZE ≤ 2^20`) takes its place. No other condition implies the power of
two. `Claim.lean`'s header lists `blocks` under "Omitted conditions".

```diff
-spec seeded_dropout_f32
+spec seeded_dropout_f32_v2
-namespace Claims.SeededDropout
+namespace Claims.SeededDropoutV2
+omit blocks "the mutation: `BLOCK_SIZE` need not be a power of two"
+require block_le : BLOCK_SIZE <= 2^20 "`BLOCK_SIZE` is at most `2^20` (Triton's largest block)"
```

(The spec's header sentence also ends with "(Deliberately false: `BLOCK_SIZE` need not be a power of
two.)".)

**Why false:** a covered launch may have `BLOCK_SIZE = 3`; its block shape `[3]` is not
`TritonOk`, so `(launch d).Valid` fails, and `claim.Holds` requires it.

**Counterexample:** `n = 1`, `BLOCK_SIZE = 3` (one program), `p = 0.5` (`half`), `seed = 123`,
`x = ⟨2^34, 1⟩`, `output = ⟨2·2^34, 1⟩`, memory `testMem` (every byte `0`).

**Refutation outline** (`oracle/Proof.lean`, ~70 lines): `bad_ok` field by field (`norm_num [bad]`, the
disjointness by `Buf.elems_disjoint_of`); `bad_pre` on `testMem`; `three_ne_pow` (`3 ≠ 2^e`, by cases on `e`);
`bad_invalid`: the last conjunct of `Valid` at the shape `[3]`; `refute`: `claim.Holds`'s first
conjunct.

## The diff (base -> this folder)

`source/` is identical to the base's; `spec.tvs` differs by the lines shown under Mutation (and the header sentence). `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.
