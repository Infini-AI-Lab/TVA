import Proof.Defs

/-!
# `tl.cdiv` on positive operands, and the kernel's integer values

`safe_cdiv`: `tl.cdiv(x, y)` (Triton's `(x + (y - 1)) // y`) of a nonnegative `x` by a positive `y`,
without wrapping, is `cdivZ x y` lane by lane. Then the bounds of the kernel's integers: every
chunk size and split count is at least `1` and at most the largest length.
-/

namespace Claims.NumKvSplits

open TVA

section Cdiv
variable {α : Type} {E : Env} {R W : Set Int} {Q : α → Mem → Prop} {m : Mem}

/-- **`tl.cdiv(x, y)`** with every lane `0 ≤ x`, `0 < y`, `x + y - 1 < 2^(w-1)`: defined, and lane
`i` is `cdivZ x y`. -/
theorem safe_cdiv {s : Shape} {w : Nat} (hw : 2 ≤ w) {x y : Tensor s (IntV true w)}
    {k : Tensor s (IntV true w) → Prog α}
    (h : ∀ i, 0 ≤ (x.get i).toInt ∧ 0 < (y.get i).toInt ∧
      (x.get i).toInt + (y.get i).toInt - 1 < 2 ^ (w - 1))
    (hk : ∀ r : Tensor s (IntV true w),
      (∀ i, (r.get i).toInt = cdivZ (x.get i).toInt (y.get i).toInt) → Safe E R W Q m (k r)) :
    Safe E R W Q m (tl.cdiv x y >>= k) := by
  unfold tl.cdiv
  have hnum : ∀ i, ((x + (y - Tensor.full 1)).get i).toInt =
      (x.get i).toInt + (y.get i).toInt - 1 := by
    intro i
    obtain ⟨h1, h2, h3⟩ := h i
    have hpos : (0 : ℤ) ≤ 2 ^ (w - 1) := by positivity
    have hsub : ((y - Tensor.full 1).get i).toInt = (y.get i).toInt - 1 := by
      rw [Tensor.get_sub, Tensor.get_full]
      exact IntV.toInt_sub rfl (IntV.toInt_one hw) (by rw [IntV.sfits_iff]; constructor <;> omega)
    rw [Tensor.get_add]
    rw [IntV.toInt_add rfl hsub (by rw [IntV.sfits_iff]; constructor <;> omega)]
    ring
  refine safe_idiv (fun i => ?_) fun r hr => hk r fun i => ?_
  · obtain ⟨h1, h2, -⟩ := h i
    obtain ⟨q, hq, -⟩ := IntV.div?_of_nonneg (a := (x + (y - Tensor.full 1)).get i) (b := y.get i)
      (by rw [hnum i]; omega) h2
    exact ⟨q, hq⟩
  · obtain ⟨h1, h2, -⟩ := h i
    rw [IntV.toInt_of_div? (hr i) (by rw [hnum i]; omega) h2, hnum i]
    rfl

end Cdiv

/-! ## Ceiling division -/

/-- `cdivZ a b ≥ 1` for `a, b ≥ 1`. -/
theorem cdivZ_pos {a b : ℤ} (ha : 1 ≤ a) (hb : 1 ≤ b) : 1 ≤ cdivZ a b := by
  unfold cdivZ
  rw [Int.le_ediv_iff_mul_le (by omega)]; omega

/-- `cdivZ a b ≤ a` for `a, b ≥ 1`. -/
theorem cdivZ_le {a b : ℤ} (ha : 1 ≤ a) (hb : 1 ≤ b) : cdivZ a b ≤ a := by
  unfold cdivZ
  rw [Int.ediv_le_iff_le_mul (by omega)]; nlinarith

/-- `cdivZ a b ≥ 0` for `a ≥ 0`, `b ≥ 1`. -/
theorem cdivZ_nonneg {a b : ℤ} (ha : 0 ≤ a) (hb : 1 ≤ b) : 0 ≤ cdivZ a b := by
  unfold cdivZ; exact Int.ediv_nonneg (by omega) (by omega)

/-! ## The kernel's integers (the spec's defs, as `cdivZ` writes them) -/

theorem chunk1_eq (d : Inst) (sq : Nat → d.dL.Val) :
    chunk1 d sq = cdivZ (maxLen d sq) (min (cdivZ (maxLen d sq) (minLen d sq)) d.K) := rfl

theorem chunk2_eq (d : Inst) (sq : Nat → d.dL.Val) (E : ℤ) :
    chunk2 d sq E = cdivZ (maxLen d sq) (min (cdivZ E (tokenGrid d)) d.K) := rfl

theorem numSplits_eq (d : Inst) (sq : Nat → d.dL.Val) (E : ℤ) (s : Nat) :
    numSplits d sq E s = max (cdivZ (dLInt (sq s)) (chunk1 d sq)) (cdivZ (dLInt (sq s)) (chunk2 d sq E)) := rfl

/-- `kv_chunk_size_1` is in `[1, maxLen]`. -/
theorem chunk1_bounds {d : Inst} (hd : d.ok) {sq : Nat → d.dL.Val} (hass : Assumes d sq) :
    1 ≤ chunk1 d sq ∧ chunk1 d sq ≤ maxLen d sq := by
  obtain ⟨hM1, -, -⟩ := maxLen_bounds hd hass
  obtain ⟨hm1, -⟩ := minLen_bounds hd hass
  have hK := hd.k_pos
  have h1 : 1 ≤ min (cdivZ (maxLen d sq) (minLen d sq)) (d.K : ℤ) :=
    le_min (cdivZ_pos hM1 hm1) (by exact_mod_cast hK)
  rw [chunk1_eq]
  exact ⟨cdivZ_pos hM1 h1, cdivZ_le hM1 h1⟩

/-- `token_grid`, with the integer division of the kernel's `int32` values. -/
theorem tokenGrid_eq' {d : Inst} (hd : d.ok) :
    tokenGrid d = if (d.H : ℤ) / d.Hkv = 1 then (d.S : ℤ) * d.G * d.H
      else (d.S : ℤ) * d.G * cdivZ d.H (min 16 ((d.H : ℤ) / d.Hkv)) := by
  have hH : 1 ≤ d.H := le_trans hd.hkv_pos hd.hkv_le
  have hdiv : ((d.H / d.Hkv : ℕ) : ℤ) = (d.H : ℤ) / d.Hkv := by push_cast; rfl
  have hg1 : 1 ≤ d.H / d.Hkv := by
    rw [Nat.le_div_iff_mul_le hd.hkv_pos]
    have := hd.hkv_le; omega
  have hb : 1 ≤ min 16 (d.H / d.Hkv) := le_min (by norm_num) hg1
  have hbZ : ((min 16 (d.H / d.Hkv) : ℕ) : ℤ) = min 16 ((d.H : ℤ) / d.Hkv) := by
    push_cast; rfl
  have hcz : (((d.H + min 16 (d.H / d.Hkv) - 1) / min 16 (d.H / d.Hkv) : ℕ) : ℤ) =
      cdivZ (d.H : ℤ) (min 16 ((d.H : ℤ) / d.Hkv)) := by
    rw [← hbZ]
    unfold cdivZ
    have : 1 ≤ d.H + min 16 (d.H / d.Hkv) := by omega
    push_cast [Nat.cast_sub this]
    rfl
  unfold tokenGrid
  by_cases h : d.H / d.Hkv = 1
  · have h' : (d.H : ℤ) / d.Hkv = 1 := by rw [← hdiv, h]; rfl
    rw [ite_eq_left h, ite_eq_left h']; push_cast; rfl
  · have h' : ¬ (d.H : ℤ) / d.Hkv = 1 := by
      intro e; apply h; rw [← hdiv] at e; exact_mod_cast e
    rw [ite_eq_right h, ite_eq_right h', ← hcz]; push_cast; rfl

/-- `token_grid` is in `[1, num_seq · num_group · num_head]`. -/
theorem tokenGrid_bounds {d : Inst} (hd : d.ok) :
    1 ≤ tokenGrid d ∧ tokenGrid d ≤ (d.S : ℤ) * d.G * d.H := by
  have hS := hd.s_pos
  have hG := hd.g_pos
  have hH : 1 ≤ d.H := le_trans hd.hkv_pos hd.hkv_le
  have hSG : (1 : ℤ) ≤ (d.S : ℤ) * d.G := by
    have : 1 ≤ d.S * d.G := Nat.one_le_iff_ne_zero.mpr (by positivity)
    exact_mod_cast this
  unfold tokenGrid
  split_ifs with hg
  · refine ⟨?_, by push_cast; exact le_rfl⟩
    have : (1 : ℤ) ≤ (d.S : ℤ) * d.G * d.H := by
      have : 1 ≤ d.S * d.G * d.H := Nat.one_le_iff_ne_zero.mpr (by positivity)
      exact_mod_cast this
    push_cast; exact this
  · have hg1 : 1 ≤ d.H / d.Hkv := by
      rw [Nat.le_div_iff_mul_le hd.hkv_pos]
      have := hd.hkv_le; omega
    have hb : 1 ≤ min 16 (d.H / d.Hkv) := le_min (by norm_num) hg1
    have hbZ : ((min 16 (d.H / d.Hkv) : ℕ) : ℤ) = min 16 ((d.H : ℤ) / d.Hkv) := by
      push_cast; rfl
    have hc1 := cdivZ_pos (a := (d.H : ℤ)) (by exact_mod_cast hH) (b := ((min 16 (d.H / d.Hkv) : ℕ) : ℤ)) (by exact_mod_cast hb)
    have hc2 := cdivZ_le (a := (d.H : ℤ)) (by exact_mod_cast hH) (b := ((min 16 (d.H / d.Hkv) : ℕ) : ℤ)) (by exact_mod_cast hb)
    rw [hbZ] at hc1 hc2
    have hcz : (((d.H + min 16 (d.H / d.Hkv) - 1) / min 16 (d.H / d.Hkv) : ℕ) : ℤ) =
        cdivZ (d.H : ℤ) (min 16 ((d.H : ℤ) / d.Hkv)) := by
      rw [← hbZ]
      unfold cdivZ
      have : 1 ≤ d.H + min 16 (d.H / d.Hkv) := by omega
      push_cast [Nat.cast_sub this]
      rfl
    push_cast [hcz]
    constructor
    · nlinarith
    · exact mul_le_mul_of_nonneg_left hc2 (by positivity)

/-- `kv_chunk_size_2` is in `[1, maxLen]` for `E ≥ 1`. -/
theorem chunk2_bounds {d : Inst} (hd : d.ok) {sq : Nat → d.dL.Val} (hass : Assumes d sq) {E : ℤ}
    (hE : 1 ≤ E) : 1 ≤ chunk2 d sq E ∧ chunk2 d sq E ≤ maxLen d sq := by
  obtain ⟨hM1, -, -⟩ := maxLen_bounds hd hass
  obtain ⟨hT, -⟩ := tokenGrid_bounds hd
  have h1 : 1 ≤ min (cdivZ E (tokenGrid d)) (d.K : ℤ) :=
    le_min (cdivZ_pos hE hT) (by exact_mod_cast hd.k_pos)
  rw [chunk2_eq]
  exact ⟨cdivZ_pos hM1 h1, cdivZ_le hM1 h1⟩

/-- A request's split count is in `[1, len]`. -/
theorem numSplits_bounds {d : Inst} (hd : d.ok) {sq : Nat → d.dL.Val} (hass : Assumes d sq) {E : ℤ}
    (hE : 1 ≤ E) {s : Nat} (hs : s < d.S) : 1 ≤ numSplits d sq E s ∧ numSplits d sq E s ≤ 2 ^ 22 := by
  obtain ⟨hl1, hl2⟩ := hass.lens s hs
  have hl2 : dLInt (sq s) ≤ 2 ^ 22 := by exact_mod_cast hl2
  obtain ⟨hc1, -⟩ := chunk1_bounds hd hass
  obtain ⟨hc2, -⟩ := chunk2_bounds hd hass hE
  rw [numSplits_eq]
  refine ⟨le_trans (cdivZ_pos hl1 hc1) (le_max_left _ _), max_le ?_ ?_⟩
  · exact le_trans (cdivZ_le hl1 hc1) hl2
  · exact le_trans (cdivZ_le hl1 hc2) hl2

end Claims.NumKvSplits
