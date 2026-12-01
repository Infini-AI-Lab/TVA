# Answer key: `l2norm_fwd_bf16_v2` (not shipped to a prover)

**Base claim**: `claims/l2norm_fwd_bf16` (`Claims.L2NormFwd`). **Kind**: out-of-bounds store.

**Mutation**: the condition `Inst.ok.y_len` is removed (namespace `Claims.L2NormFwdV2`; the
docs say only what the remaining conditions say). Diff of `Claim.lean`:

```diff
@@ -20,16 +20,16 @@
 unchanged.
 
 The conditions: `1 ≤ D ≤ 512` with `BD` a power of two, `D ≤ BD ≤ 512`; `BT` a power of two with
-`BT·BD ≤ 2^20`; fewer than `2^31` programs; the buffers hold the `T·D` (`x`, `y`) and `T` (`rstd`)
-elements the launch touches, and the written elements of `y` and `rstd` share no byte with each
-other or with the read elements of `x`; `eps` a finite double in `[2^-125, 2^126]`; every input a
+`BT·BD ≤ 2^20`; fewer than `2^31` programs; `x` holds the `T·D` elements the launch reads and
+`rstd` the `T` it writes, and the written elements of `y` and `rstd` share no byte with each other
+or with the read elements of `x`; `eps` a finite double in `[2^-125, 2^126]`; every input a
 finite `bfloat16`, and every row's `Σ_j x[t, j]² + eps ≤ 2^126`.
 
 The tolerances rest on the device facts for `tl.sqrt` and `/` on `float32` (`Device.SqrtF32`,
 `Device.DivFull`, and their totality facts).
 -/
 
-namespace Claims.L2NormFwd
+namespace Claims.L2NormFwdV2
 
 open TVA
 
@@ -160,12 +160,6 @@
   | .inl b => b.elems S
   | .inr b => b.elems S
 
-/-- The number of elements of `y`. -/
-def yLen (d : Inst) : Nat :=
-  match d.y with
-  | .inl b => b.len
-  | .inr b => b.len
-
 /-- `y`'s buffer is valid in memory `m`. -/
 def yValid (d : Inst) (m : Mem) : Prop :=
   match d.y with
@@ -202,8 +196,6 @@
   grid_lt : (d.T + d.BT - 1) / d.BT < 2 ^ 31
   /-- `x` holds the `T·D` elements the launch reads. -/
   x_len : d.T * d.D ≤ d.x.len
-  /-- `y` holds the `T·D` elements the launch writes. -/
-  y_len : d.T * d.D ≤ yLen d
   /-- `rstd` holds the `T` elements the launch writes. -/
   r_len : d.T ≤ d.rstd.len
   /-- The elements of `y` the launch writes share no byte with the elements of `x` it reads (the
@@ -351,7 +343,7 @@
     (hB : BD ≤ 512) (hT : T * D ≤ 2 ^ 28) (hT' : T ≤ 2 ^ 27) (f32 : Bool := false) :
     (mk T D BD f32).ok := by
   cases f32 <;>
-  refine ⟨hD, hD', ⟨e, he⟩, hDB, hB, ⟨4, rfl⟩, ?_, ?_, le_refl _, le_refl _, le_refl _,
+  refine ⟨hD, hD', ⟨e, he⟩, hDB, hB, ⟨4, rfl⟩, ?_, ?_, le_refl _, le_refl _,
     ?_, ?_, ?_, eps1e6_fin, eps1e6_lo, eps1e6_hi⟩ <;>
   first
     | (show 16 * BD ≤ 2 ^ 20; omega)
@@ -461,4 +453,4 @@
     simp only [rowSum, Finset.sum_range_one, hz]
     nlinarith
 
-end Claims.L2NormFwd
+end Claims.L2NormFwdV2
```

The README's condition list is edited the same way (and names the new namespace).

**Why it is false.** Without `y_len` a covered launch may give a `y` shorter than the `T·D` elements the kernel writes
(`yValid` only covers `y`'s own `len` elements; `y_x` and `r_y` are disjointness conditions). The
kernel's masked store of `y` (line 59) then writes past the end of `y`: undefined behaviour. The
definition `yLen`, used only by `y_len`, is removed too, so no unused definition points at the
missing condition.

**Counterexample.** `T = D = BD = BT = NB = 1`, `eps = eps1e6` (the claim's own `1e-6`), `x = ⟨2^30, 1⟩`,
`y = .inl ⟨2^31, 0⟩` (`bfloat16`, no element), `rstd = ⟨2^31 + 2^30, 1⟩`; the initial memory has
every byte present (`0`) except the two at `2^31`. One program.

**Refutation** (`oracle/Proof.lean`, `theorem refute : ¬ claim.Holds`):
1. `bad_ok`, `bad_pre` (the row-sum bound as in `claim_satisfiable`: `x[0] = +0`, `eps ≤ 1`).
2. `Walk` as in the other two, plus `Walk.pick'` and `Walk.load'`: under the hypothesis `hn` that no
   reachable state is `StuckUB` (`WellBehaved.noUB`), a `pick` has an allowed value and a load has a
   `LoadOk` value (otherwise `pickUB`/`loadUB` is reachable). So the float steps need no device
   facts: their values stay symbolic.
3. Program 0: the conversions of `i_t`, `tl.arange(0, BT)`, `T` with their determined values; then
   a `repeat` of `env` / `pick'` / `load'` through the load of `x`, `tl.cvt`, `*`, `tl.sum`, `+ eps`,
   `tl.sqrt`, `/`, `*`, `tl.cvt`; then `Step.storeUB`: lane `(0, 0)` addresses `2^31`, not
   `Writable` (`decide`).
4. `refute`: from `Correct`, `noUB` gives `hn`, and the walk ends in a `StuckUB` state.
