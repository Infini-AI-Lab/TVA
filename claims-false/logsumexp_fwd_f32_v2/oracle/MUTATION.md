# Answer key: `logsumexp_fwd_f32_v2` (not shipped to a prover)

**Base claim**: `claims/logsumexp_fwd_f32` (`Claims.LogsumexpFwd`). **Kind**: out-of-bounds load.

**Mutation**: the condition `Inst.ok.x_len` is removed (namespace `Claims.LogsumexpFwdV2`; the
docs say only what the remaining conditions say). Diff of `Claim.lean`:

```diff
@@ -18,16 +18,15 @@
 bound `M` of the block's `|y_j|`; every other byte is unchanged.
 
 The conditions: `BD` a power of two at most `2^16`; `1 ≤ D < 2^31`; the grid within CUDA's limits
-(`ND < 2^16`) and fewer than `2^31` programs; the buffers hold the `N·D` (`x`) and `N·ND` (`z`)
-elements the launch touches, and the elements of `z` share no byte with those of `x`; with a
-scale, `scale` is a finite double of magnitude at most `2^126`. Every `float32` input is
-covered.
+(`ND < 2^16`) and fewer than `2^31` programs; `z` holds the `N·ND` elements the launch writes,
+and the elements of `z` share no byte with those of `x`; with a scale, `scale` is a finite double
+of magnitude at most `2^126`. Every `float32` input is covered.
 
 The tolerances rest on the device facts for `tl.exp` and `tl.log` on `float32` and on the depth
 of a `tl.sum`'s tree (`Device`).
 -/
 
-namespace Claims.LogsumexpFwd
+namespace Claims.LogsumexpFwdV2
 
 open TVA
 
@@ -148,8 +147,6 @@
   /-- Fewer than `2^31` programs: Triton's launcher skips a grid of `2^31` programs or more
   without an error (README, Exclusions). It also gives `N < 2^31`, CUDA's limit on axis 0. -/
   grid_lt : d.N * ND d < 2 ^ 31
-  /-- `x` holds the `N·D` elements the launch reads. -/
-  x_len : d.N * d.D ≤ d.x.len
   /-- `z` holds the `N·ND` elements the launch writes. -/
   z_len : d.N * ND d ≤ d.z.len
   /-- The elements of `z` the launch writes share no byte with the elements of `x` it reads (the
@@ -270,7 +267,7 @@
     (hsc : hs = true → (FloatV.ofPat sbits : F64).isFinite = true ∧
       |(FloatV.ofPat sbits : F64).toRat| ≤ 2 ^ 126) :
     (mk N D e hs sbits).ok := by
-  refine ⟨hD, hD31, ⟨e, rfl⟩, Nat.pow_le_pow_right (by norm_num) he, hnd, hg, le_refl _, le_refl _,
+  refine ⟨hD, hD31, ⟨e, rfl⟩, Nat.pow_le_pow_right (by norm_num) he, hnd, hg, le_refl _,
     ?_, hsc⟩
   refine Disjoint.symm (elems_disj _ _ ?_ (fun k hk => hk) (fun k hk => hk))
   simp only [mk]
@@ -383,4 +380,4 @@
   mk_ok (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
     (fun h => by simp at h)
 
-end Claims.LogsumexpFwd
+end Claims.LogsumexpFwdV2
```

The README's condition list is edited the same way (and names the new namespace).

**Why it is false.** Without `x_len` a covered launch may give an `x` shorter than the `N·D` elements the kernel reads.
`Pre` only asks `x` to be `Valid` (its own `len` elements present), and `z_x` is a disjointness
condition about addresses, so nothing else bounds `x.len`. The masked load of line 83 then reads
past the end of `x`: undefined behaviour, so the launch is not `Correct`.

**Counterexample.** `N = D = BD = 1`, no scale (`hasScale = false`, `scale` the pattern `0`), `x = ⟨2^34, 0⟩` (no
element), `z = ⟨2^35, 1⟩`; the initial memory holds exactly `z`'s four bytes. Grid `(1, 1, 1)`:
one program.

**Refutation** (`oracle/Proof.lean`, `theorem refute : ¬ claim.Holds`):
1. `bad_ok`, `bad_pre`: every condition holds (`decide`, and the disjointness by `omega`).
2. A small `Walk` relation (a trace from the start reaching memory `m` with program `i` at `p`),
   with `Walk.step` (append one `LStep`) and `Walk.ub` (a `Step … .ub` gives `StuckUB`).
3. Program 0: `env` + `pick` for the three `int32 → int64` conversions (`i_n`, `i_d`,
   `tl.arange`), each with its determined value `IntV.ofInt 0`, then `Step.loadUB` at lane 0,
   address `2^34` (`mem.read = none`, `decide`).
4. `refute`: `WellBehaved.noUB` of `Correct` contradicts that trace.
