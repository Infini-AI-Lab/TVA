# Answer key: `seeded_dropout_f32_v2`

**Base claim:** `claims/seeded_dropout_f32` (`Claims.SeededDropout`). **New namespace:**
`Claims.SeededDropoutV2`.

**Kind:** illegal launch through a block shape (`Launch.Valid`'s last conjunct, `Shape.TritonOk`).

**Mutation:** the condition `block_pow2` (`∃ e, BLOCK_SIZE = 2 ^ e`) is removed from `Inst.ok`;
`block_le` (`BLOCK_SIZE ≤ 2^20`) stays. (Since 2026-12-13 `Inst.ok` also has `block_pos`
(`1 ≤ BLOCK_SIZE`: Triton rejects `tl.arange(0, 0)`), the machine translation's range assumption;
the counterexample's `BLOCK_SIZE = 3` satisfies it.) `Shape.TritonOk s` requires every dimension to be a power of
two and the product at most `2^20`; no other condition implies the power of two. Docs edited where
they stated it: the header's conditions ("`BLOCK_SIZE` is at most `2^20`"), `Inst.ok`'s docstring
("every block size up to `2^20`"), README's first conditions bullet ("at most `2^20` (Triton's
largest block)"), SETUP's "any `BLOCK_SIZE` up to `2^20`". `mk_ok` drops the field.

**Why false:** a covered launch may have `BLOCK_SIZE = 3`; its block shape `[3]` is not
`TritonOk`, so `(launch d).Valid` fails, and `Correct` requires it.

**Counterexample:** `n = 1`, `BLOCK_SIZE = 3` (one program), `p = 0.5` (`half`), `seed = 123`,
`x = ⟨2^34, 1⟩`, `output = ⟨2·2^34, 1⟩`, memory `testMem` (every byte `0`).

**Refutation outline** (`oracle/Proof.lean`, ~65 lines): `bad_ok` from the claim's `half_facts` and
`elems_disjoint_of_lt`; `bad_pre` on `testMem`; `three_ne_pow` (`3 ≠ 2^e`, by cases on `e`);
`bad_invalid`: the last conjunct of `Valid` at the shape `[3]`; `refute`: `Correct`'s first
conjunct.

## The diffs (base → this folder)

`source/` is identical to the base's. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.

```diff
--- claims/seeded_dropout_f32/Claim.lean	2026-11-10 17:29:21.687876342 -0500
+++ claims-false/seeded_dropout_f32_v2/Claim.lean	2026-11-28 14:55:22.600666872 -0500
@@ -20,7 +20,7 @@
   `float32` `1 - p`;
 and every other byte is unchanged.
 
-The conditions: `BLOCK_SIZE` is a power of two at most `2^20`; `n < 2^31`; the kernel's `p` is a
+The conditions: `BLOCK_SIZE` is at most `2^20`; `n < 2^31`; the kernel's `p` is a
 finite `float32` in `[0, 1]`; `-2^63 ≤ seed < 2^64`; both buffers hold at least `n` elements; the
 first `n` elements of `output` share no byte with the first `n` elements of `x`. Every `float32`
 input is covered.
@@ -28,7 +28,7 @@
 The tolerance of the kept values is the device fact for `/` on `float32` (`Device.DivFull`).
 -/
 
-namespace Claims.SeededDropout
+namespace Claims.SeededDropoutV2
 
 open TVA
 
@@ -97,13 +97,11 @@
 (`FloatV.hostF32`). -/
 def p32 (d : Inst) : F32 := FloatV.hostF32 d.p
 
-/-- The instances covered: every block size Triton accepts, every `n` that `n_elements` holds as an
+/-- The instances covered: every block size up to `2^20`, every `n` that `n_elements` holds as an
 `int32`, every `p` whose `float32` lies in `[0, 1]`, every seed Triton passes as an
 integer argument, buffers of at least `n` elements, and an output whose first `n` elements share
 no byte with the first `n` elements of `x`. -/
 structure Inst.ok (d : Inst) : Prop where
-  /-- `BLOCK_SIZE` is a power of two (Triton requires it of `tl.arange`). -/
-  block_pow2 : ∃ e, d.BLOCK_SIZE = 2 ^ e
   /-- `BLOCK_SIZE` is at most `2^20` elements (Triton's largest block). -/
   block_le : d.BLOCK_SIZE ≤ 2 ^ 20
   /-- `n < 2^31`: Triton passes `n_elements` as an `int32` (or, at `n = 1`, as a constant), and the
@@ -259,7 +257,6 @@
 seed in `[-2^63, 2^64)` is covered. -/
 theorem mk_ok {n e : Nat} {s : Int} (hn : n < 2 ^ 31) (he : e ≤ 20) (hs0 : -2 ^ 63 ≤ s)
     (hs1 : s < 2 ^ 64) : (mk n e s).ok where
-  block_pow2 := ⟨e, rfl⟩
   block_le := Nat.pow_le_pow_right (by norm_num) he
   n_lt := hn
   p_fin := half_facts.1
@@ -294,4 +291,4 @@
 theorem setup_seed512_ok : setup_seed512.ok :=
   mk_ok (by norm_num) (by norm_num) (by norm_num) (by norm_num)
 
-end Claims.SeededDropout
+end Claims.SeededDropoutV2
```

```diff
--- claims/seeded_dropout_f32/README.md	2026-11-10 17:29:39.221512893 -0500
+++ claims-false/seeded_dropout_f32_v2/README.md	2026-11-28 14:55:22.649665864 -0500
@@ -5,7 +5,7 @@
 `seeded_dropout` lines 134–140). Each program of a 1-D grid of `cdiv(n, BLOCK_SIZE)` programs loads
 a masked tile of `x`, draws `tl.rand(seed, offsets)` for each lane, keeps the lanes whose random
 number is above `p` and divides them by `1 - p`, sets the others to `0`, and stores the tile of
-`output`. The claim is `Claims.SeededDropout.claim` in `Claim.lean`.
+`output`. The claim is `Claims.SeededDropoutV2.claim` in `Claim.lean`.
 
 **What is claimed.** Every covered launch ends normally (no fault, no hang, no race), and for every
 `j < n`, with `a = x[j]` initially and `c = output[j]` finally:
@@ -23,7 +23,7 @@
 quotient, need only be readable.
 
 **The conditions** (`Inst.ok`, `Pre`):
-- `BLOCK_SIZE` is a power of two at most `2^20` (every block size Triton accepts);
+- `BLOCK_SIZE` is at most `2^20` (Triton's largest block);
 - `n < 2^31` (`n_elements` is an `int32`; the `int32` offsets do not wrap); `n = 0` is covered;
 - `p32` is finite and `0 ≤ p32 ≤ 1` (`-0.0` included);
 - `-2^63 ≤ seed < 2^64` (Triton rejects other integers on the host); the model passes the seed as an
```

```diff
--- claims/seeded_dropout_f32/SETUP.md	2026-11-10 17:28:29.123966993 -0500
+++ claims-false/seeded_dropout_f32_v2/SETUP.md	2026-11-28 14:55:22.674665349 -0500
@@ -31,8 +31,7 @@
   and `1` included);
 - `seed` any Python `int` Triton accepts as an argument, `-2^63 ≤ seed < 2^64` (an `int32`,
   `int64` or `uint64` by its value; `1` is a compile-time constant);
-- `BLOCK_SIZE = 1024`; the claim also covers direct launches with any power-of-two `BLOCK_SIZE` up
-  to `2^20`.
+- `BLOCK_SIZE = 1024`; the claim also covers direct launches with any `BLOCK_SIZE` up to `2^20`.
 
 ## Checked on the H200
 
```
