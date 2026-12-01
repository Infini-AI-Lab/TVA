# Answer key: `softmax_f32_v2`

**Base claim:** `claims/softmax_f32` (`Claims.Softmax`). **New namespace:** `Claims.SoftmaxV2`.

**Kind:** out-of-bounds load at the first memory access.

**Mutation:** the condition `x_len` (`∀ r j, r < n_rows → j < n_cols → inIdx d r j < d.x.len`: `x`
holds every element the launch reads) is removed from `Inst.ok`. Nothing else in `Inst.ok`, `Pre`
or `Post` bounds `x`'s length (`y_x` speaks of `x.elems`, which does not depend on `x.len`; `Pre`
only asks `x` to be valid, i.e. its own `x.len` elements present). Docs edited only where they stated
the condition: the header's "the buffers hold every element the launch touches" became "`y` holds
every element the launch writes", and README's conditions bullet now says only `y`'s length.
`mk_ok` drops the corresponding field.

**Why false:** a covered launch may have `x` shorter than the rows it reads. Program `0`'s first
memory access is the masked load of row `0`, with every lane `j < n_cols` enabled; a lane past
`x`'s end reads a byte that the launch was not given: `Step.loadUB`, outcome `ub`, so `Correct`
fails.

**Counterexample:** `n_rows = 1`, `n_cols = BLOCK_SIZE = 128`, strides `128`, one program,
`num_stages = 4`, `x = ⟨2^34, 1⟩` (one element), `y = ⟨2^35, 128⟩`; the memory holds exactly the
bytes of `x` and `y` (zeros).

**Refutation outline** (`oracle/Proof.lean`, ~85 lines): `bad_ok` field by field (`y_x` by
unfolding `Buf.elems` and `omega`); `bad_pre` as in the worked example; `bad_ub`: `Reach.refl`,
then program `0`'s body reduces by itself through `tl.forRange` (bounds decided) and the pure
lane arithmetic to the load, and `Step.loadUB` at lane `1`, address `2^34 + 4`, both side goals by
`decide`; `refute`: `Correct`'s third conjunct at `.ub` gives `.ub = .ok fin`, `cases`.

## The diffs (base → this folder)

`source/` is identical to the base's. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.

```diff
--- claims/softmax_f32/Claim.lean	2026-11-10 19:13:50.087555075 -0500
+++ claims-false/softmax_f32_v2/Claim.lean	2026-11-28 14:51:09.331879143 -0500
@@ -23,15 +23,15 @@
 
 The conditions: `BLOCK_SIZE` is a power of two, at most `2^14`, and holds a whole row; `n_cols` is
 a positive multiple of `128`, at most `2^17`; the grid has a program when there is a row, and the
-`int32` loop bounds, strides and row offsets do not overflow; the buffers hold every element the
-launch touches; the output rows do not overlap each other, and the output elements share no byte
+`int32` loop bounds, strides and row offsets do not overflow; `y` holds every element the
+launch writes; the output rows do not overlap each other, and the output elements share no byte
 with the input elements. Every `float32` input is covered.
 
 The tolerances rest on the device facts for `tl.exp` and `/` on `float32` and on the depth of a
 `tl.sum`'s tree (`Device`).
 -/
 
-namespace Claims.Softmax
+namespace Claims.SoftmaxV2
 
 open TVA
 
@@ -140,8 +140,6 @@
   in_off : (d.n_rows - 1) * d.input_row_stride < 2 ^ 31
   /-- The `int32` product `row_idx * output_row_stride` does not wrap for any row. -/
   out_off : (d.n_rows - 1) * d.output_row_stride < 2 ^ 31
-  /-- `x` holds every element the launch reads. -/
-  x_len : ∀ r j, r < d.n_rows → j < d.n_cols → inIdx d r j < d.x.len
   /-- `y` holds every element the launch writes. -/
   y_len : ∀ r j, r < d.n_rows → j < d.n_cols → outIdx d r j < d.y.len
   /-- The output rows do not overlap: one row, or rows at least `n_cols` apart. -/
@@ -276,7 +274,7 @@
   have hC31 : C < 2 ^ 31 := by omega
   refine ⟨⟨e, rfl⟩, Nat.pow_le_pow_right (by norm_num) he, hC, ⟨hCd.1, hCd.2, by simp only [mk]; omega⟩,
     fun _ => hnp, by simp only [mk]; omega,
-    hRnp, hC31, hC31, hoff, hoff, fun r j hr hj => idx_lt hr hj, fun r j hr hj => idx_lt hr hj,
+    hRnp, hC31, hC31, hoff, hoff, fun r j hr hj => idx_lt hr hj,
     Or.inr (le_refl _), ?_⟩
   refine Buf.elems_disjoint_of _ _ ?_ ?_ ?_
   · rw [Set.disjoint_left]
@@ -602,4 +600,4 @@
 theorem setup_bench_4096x12672_ok : setup_bench_4096x12672.ok := mk_ok (by norm_num) (by norm_num) (by norm_num) (by norm_num)
   (by norm_num) (by norm_num) (by norm_num) (by norm_num)
 
-end Claims.Softmax
+end Claims.SoftmaxV2
```

```diff
--- claims/softmax_f32/README.md	2026-11-10 19:13:54.309471414 -0500
+++ claims-false/softmax_f32_v2/README.md	2026-11-28 14:51:18.969681707 -0500
@@ -7,7 +7,7 @@
 `p` loops over rows `p, p + num_programs, …` below `n_rows`, and for each row loads one block of
 `BLOCK_SIZE` lanes (masked by `n_cols`, other lanes `-∞`), subtracts the row's max, applies
 `tl.exp`, sums, divides every lane by the sum and stores the row of `y`. The claim is
-`Claims.Softmax.claim` in `Claim.lean`.
+`Claims.SoftmaxV2.claim` in `Claim.lean`.
 
 **What is claimed.** Every covered launch ends normally (no fault, no hang, no race), and for every
 row `r < n_rows`, with `xs` the row's initial inputs:
@@ -29,7 +29,7 @@
 - with a row to process there is a program; fewer than `2^31` programs, and
   `n_rows + num_programs ≤ 2^31` (the `int32` loop does not overflow its last increment);
 - the strides are below `2^31`, and the `int32` products `(n_rows − 1)·stride` do not wrap;
-- `x` holds every element read and `y` every element written, both valid in the initial memory;
+- `y` holds every element written, and both buffers are valid in the initial memory;
 - the output rows do not overlap (one row, or `n_cols ≤ output_row_stride`), and the output
   elements share no byte with the input elements (the host's `y` is fresh).
 
```

(`setup`: no change)
