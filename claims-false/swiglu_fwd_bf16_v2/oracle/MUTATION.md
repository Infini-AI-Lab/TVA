# Answer key: `swiglu_fwd_bf16_v2` (not shipped to a prover)

**Base claim**: `claims/swiglu_fwd_bf16` (`Claims.SwigluFwd`). **Kind**: out-of-bounds store (after the loads).

**Mutation**: the condition `Inst.ok.z_len` is removed (namespace `Claims.SwigluFwdV2`; the
docs say only what the remaining conditions say). Diff of `Claim.lean`:

```diff
@@ -22,8 +22,8 @@
 every byte outside the first `N·D` elements of `z` is unchanged.
 
 The conditions: `D ≥ 1`; `B` a power of two, at most `2^20`; fewer than `2^31` programs; the
-integer arguments below `2^63` and `D` below `2^31`; the buffers hold every element the launch
-touches, and the written elements of `z` share no byte with the elements of `x` and `y` read (the
+integer arguments below `2^63` and `D` below `2^31`; the inputs hold every element the launch
+reads, and the written elements of `z` share no byte with the elements of `x` and `y` read (the
 host allocates `z`); every input read is a finite `bfloat16`, and every exact result is at most
 `2^127` in magnitude (half of `bfloat16`'s largest value).
 
@@ -32,7 +32,7 @@
 README, Tolerances derives it.
 -/
 
-namespace Claims.SwigluFwd
+namespace Claims.SwigluFwdV2
 
 open TVA
 
@@ -158,8 +158,6 @@
   x_len : ∀ r, r < d.N → r * d.sx + d.D ≤ d.x.len
   /-- Row `r` of `y` is in the buffer. -/
   y_len : ∀ r, r < d.N → r * d.sy + d.D ≤ d.y.len
-  /-- `z` holds the `N·D` elements the launch writes. -/
-  z_len : d.N * d.D ≤ d.z.len
   /-- The elements of `z` the launch writes share no byte with the elements of `x` it reads (the
   host allocates `z`). -/
   z_x : Disjoint (d.z.elems (outSet d)) (d.x.elems (inSet d d.sx))
@@ -279,7 +277,7 @@
   have h2 : N * (2 * D) = 2 * (N * D) := by ring
   have hbf : DType.bytes DType.bf16 = 2 := rfl
   cases split <;>
-  refine ⟨hD, hD', ⟨e, rfl⟩, hB20, hgrid, ?_, ?_, rows_fit ?_ ?_, rows_fit ?_ ?_, le_refl _, ?_, ?_⟩ <;>
+  refine ⟨hD, hD', ⟨e, rfl⟩, hB20, hgrid, ?_, ?_, rows_fit ?_ ?_, rows_fit ?_ ?_, ?_, ?_⟩ <;>
   simp only [mk, Bool.false_eq_true, ↓reduceIte] <;>
   try omega
   all_goals
@@ -392,4 +390,4 @@
 theorem setup_t64_ok : setup_t64.ok :=
   mk_ok _ _ _ _ (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
 
-end Claims.SwigluFwd
+end Claims.SwigluFwdV2
```

The README's condition list is edited the same way (and names the new namespace).

**Why it is false.** Without `z_len` a covered launch may give a `z` shorter than the `N·D` elements the kernel writes
(`Pre` only asks `z` to be `Valid`; `z_x`, `z_y` are disjointness conditions). The loads of `x` and
`y` succeed, and the masked store of line 102 writes past the end of `z`: undefined behaviour.

**Counterexample.** `N = D = B = 1`, `sx = sy = 1`, `x = ⟨2^44, 1⟩`, `y = ⟨2^45, 1⟩`, `z = ⟨2^46, 0⟩` (no element);
the initial memory has every byte present (`0`) except the two at `2^46`. Inputs `+0`, so
`zRef = 0`. One program.

**Refutation** (`oracle/Proof.lean`, `theorem refute : ¬ claim.Holds`):
1. `bad_ok`, `bad_pre` (`x[0] = y[0] = +0`, finite, `|zRef| = 0`).
2. `Walk`, `Walk.step`, `Walk.ub`, `Walk.pick'`, `Walk.load'` as in `l2norm_fwd_bf16_v2` (picks and
   loads under `noUB` get some allowed value).
3. Program 0: concrete values for the index steps (conversions of `i_n`, `tl.arange`, `T`; `offs // D`
   and `offs % D`, both `0`, `decide`); `iterate 18` generic steps (strides of `x`/`y`, both
   `Step.load`s, both `tl.cvt`s, `tl.sigmoid`'s neg/exp/add/div, the two products); the conversion
   of `stride_z_row` (`1`); two generic picks (`tl.cvt` to `bfloat16`); `Step.storeUB` at lane 0,
   address `2^46` (`decide`).
4. `refute`: `noUB` from `Correct` contradicts the walk.
