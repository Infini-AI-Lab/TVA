# Answer key: `softmax_f32_v2`

**Base claim:** `claims/softmax_f32` (`Claims.Softmax`). **New namespace:** `Claims.SoftmaxV2`.

**Kind:** out-of-bounds load at the first memory access.

**Mutation:** the spec line `omit x_fits "mutation: `x` need not hold every element the launch
reads (the out-of-bounds load)"`: the generated condition `x_fits` (every element of `x`'s view
`[n_rows, n_cols]` lies below `x`'s storage length) is no field of `Inst.ok`. Nothing else in
`Inst.ok`, `Pre` or `Post` bounds `x`'s length (`y_x_disj` speaks of `x.elems`, which does not depend on
`x.len`; `Pre` only asks `x` to be valid, i.e. its own `x.len` elements present). `y_fits` stays.
`Claim.lean`'s header lists `x_fits` under "Omitted conditions".

```diff
-spec softmax_f32
+spec softmax_f32_v2
-namespace Claims.Softmax
+namespace Claims.SoftmaxV2
+omit x_fits "mutation: `x` need not hold every element the launch reads (the out-of-bounds load)"
```

**Why false:** a covered launch may have `x` shorter than the rows it reads. Program `0`'s first
memory access is the masked load of row `0`, with every lane `j < n_cols` enabled; a lane past
`x`'s end reads a byte that the launch was not given: `Step.loadUB`, outcome `ub`, so `claim.Holds`
fails.

**Counterexample:** `n_rows = 1`, `n_cols = BLOCK_SIZE = 128`, strides `128`, one program,
`num_stages = 4`, `x = ⟨2^34, 1⟩` (one element), `y = ⟨2^35, 128⟩`; the memory holds exactly the
bytes of `x` and `y` (zeros).

**Refutation outline** (`oracle/Proof.lean`, ~90 lines): `bad_ok` field by field (`y_x` by
unfolding `Buf.elems` and `omega`); `bad_pre` (every byte of `x` and `y` present); `bad_ub`: `Reach.refl`,
then program `0`'s body reduces by itself through `tl.forRange` (bounds decided) and the pure
lane arithmetic to the load, and `Step.loadUB` at lane `1`, address `2^34 + 4`, both side goals by
`decide`; `refute`: `claim.Holds`'s third conjunct at `.ub` gives `.ub = .ok fin`, `cases`.

## The diff (base -> this folder)

`source/` is identical to the base's; `spec.tvs` differs by the lines shown under Mutation. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.
