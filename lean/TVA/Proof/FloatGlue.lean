import TVA.Proof.Float

/-!
# Small facts about infinities, `max`, `AddRel` and reduction trees

Glue that proofs about masked rows (`−∞` lanes) and reductions keep re-proving:

* `FloatV.posInf_toRat` (the value `2^(bias+1)` of `+∞`, beside `FloatV.negInf_toRat`),
  `FloatV.isInf_of_not_isFinite` (not NaN, not finite: infinite), `FloatV.eq_negInf_of_isInf_sign`,
  `FloatV.eq_posInf_of_isInf_sign` (an infinity is `±∞` by its sign), and the pattern fact
  `Format.mag_eq_infMag_of_isInf`;
* `FloatV.max_negInf_right` (`max(x, −∞) = x`, beside `max_negInf_left`) and
  `FloatV.MaxRel.negInf_right` (`tl.maximum(x, −∞)` is `x`);
* `AddRel.to_fusion_true` (an `AddRel` under either fusion flag is one with fusion allowed),
  `Tree.Eval.imp` (a reduction tree evaluated along one relation is evaluated along any weaker
  one).
-/
namespace TVA

/-- The magnitude of an infinite pattern is `infMag`. -/
theorem Format.mag_eq_infMag_of_isInf {f : Format} (hs : f.specials = .ieee) {n : ℕ}
    (h : f.isInf n = true) : f.mag n = f.infMag := by
  unfold Format.isInf at h
  rw [hs] at h
  simp only [Bool.and_eq_true, beq_iff_eq] at h
  obtain ⟨h1, h2⟩ := h
  simp only [Format.expField, Format.fracField] at h1 h2
  have hdm := Nat.div_add_mod (f.mag n) (2 ^ f.m)
  rw [h1, h2] at hdm
  unfold Format.infMag
  rw [← hdm, Nat.add_zero]
  exact Nat.mul_comm _ _

namespace FloatV

variable {f : Format}

/-- **An infinity with the sign bit set is `−∞`** (a format with infinities). -/
theorem eq_negInf_of_isInf_sign (hs : f.specials = .ieee) {p : FloatV f}
    (hinf : p.isInf = true) (hsign : p.sign = true) : p = FloatV.negInf := by
  apply FloatV.ext_pat
  rw [FloatV.negInf_pat]
  have hmag := Format.mag_eq_infMag_of_isInf hs hinf
  have hsign' : f.sign p.pat = true := hsign
  have h1 : f.setSign (f.sign p.pat) (f.mag p.pat) = p.pat := by
    have hset : f.setSign (f.sign p.pat) (f.mag p.pat) = f.setSign (f.sign p.pat) p.pat := by
      simp [Format.setSign, Format.mag_mag]
    rw [hset, Format.eq_setSign (FloatV.pat_lt p)]
  calc p.pat = f.setSign (f.sign p.pat) (f.mag p.pat) := h1.symm
    _ = f.setSign true f.infMag := by rw [hsign', hmag]

/-- **An infinity with the sign bit clear is `+∞`** (a format with infinities). -/
theorem eq_posInf_of_isInf_sign (hs : f.specials = .ieee) {p : FloatV f}
    (hinf : p.isInf = true) (hsign : p.sign = false) : p = FloatV.posInf := by
  apply FloatV.ext_pat
  rw [FloatV.posInf_pat]
  have hmag := Format.mag_eq_infMag_of_isInf hs hinf
  have hsign' : f.sign p.pat = false := hsign
  have h1 : f.setSign (f.sign p.pat) (f.mag p.pat) = p.pat := by
    have hset : f.setSign (f.sign p.pat) (f.mag p.pat) = f.setSign (f.sign p.pat) p.pat := by
      simp [Format.setSign, Format.mag_mag]
    rw [hset, Format.eq_setSign (FloatV.pat_lt p)]
  calc p.pat = f.setSign (f.sign p.pat) (f.mag p.pat) := h1.symm
    _ = f.setSign false f.infMag := by rw [hsign', hmag]

/-- The value of `+∞`: `2^(bias+1)` (a format with infinities). -/
theorem posInf_toRat (hf : f.Regular) (hs : f.specials = .ieee) :
    (FloatV.posInf : FloatV f).toRat = (2 : ℚ) ^ (f.bias + 1) := by
  have hinf : f.isInf (f.setSign false f.infMag) = true := by
    rw [Format.isInf_setSign, Format.isInf_infMag hs]
  unfold FloatV.toRat
  rw [FloatV.posInf_pat, Format.toRat_of_isInf hf hinf, Format.sign_setSign]
  simp

/-- **A value that is neither NaN nor finite is infinite.** -/
theorem isInf_of_not_isFinite {x : FloatV f} (hn : x.isNaN = false) (hf : x.isFinite = false) :
    x.isInf = true := by
  by_contra h
  have h' : x.isInf = false := by cases hx : x.isInf <;> simp_all
  have hfin : x.isFinite = true := isFinite_iff.mpr ⟨hn, h'⟩
  rw [hfin] at hf
  exact Bool.false_ne_true hf.symm

/-- **`max(x, −∞) = x`** for `x` not NaN. -/
theorem max_negInf_right (hf : f.Regular) (hs : f.specials = .ieee) {x : FloatV f}
    (hx : x.isNaN = false) : FloatV.max x FloatV.negInf = x := by
  have hni : (FloatV.negInf : FloatV f).isNaN = false := FloatV.negInf_isNaN hs
  rcases FloatV.max_mem hx hni with h | h
  · exact h
  · have h1 : (FloatV.max x FloatV.negInf).toRat = x.toRat := by
      rw [FloatV.toRat_max hx hni]
      exact max_eq_left (FloatV.negInf_toRat_le hf hs hx).1
    rw [h] at h1
    rw [h, (FloatV.negInf_toRat_le hf hs hx).2 h1]

/-- **`tl.maximum(x, −∞)` is `x`** for `x` not NaN. -/
theorem MaxRel.negInf_right (hf : f.Regular) (hs : f.specials = .ieee) {x r : FloatV f}
    (h : MaxRel true x negInf r) (hx : x.isNaN = false) : r = x := by
  rcases h with h | ⟨-, hz, -⟩
  · simp only [ite_true] at h
    rw [max_negInf_right hf hs hx] at h
    exact h.eq hx
  · exfalso
    have := negInf_isInf (f := f) hs
    unfold isZero at hz; unfold isInf at this
    rw [negInf_pat] at hz this
    unfold Format.isZero at hz
    rw [Format.mag_setSign, Format.mag_of_lt infMag_lt_signBit] at hz
    have : 0 < f.infMag := infMag_pos hf
    simp at hz; omega

end FloatV

/-- **An addition allowed under either fusion flag is allowed with fusion** (`AddRel fusion x y r`
gives `AddRel true x y r`): lift a tree of additions to `enable_fp_fusion = true`. -/
theorem AddRel.to_fusion_true {f : Format} {fusion : Bool} {x y r : FloatV f}
    (h : AddRel fusion x y r) : AddRel true x y r := by
  unfold AddRel at h ⊢
  rcases h with h | ⟨hf, h⟩
  · exact Or.inl h
  · obtain rfl := hf
    exact Or.inr ⟨rfl, h⟩

/-- **A reduction tree evaluated along `op` is evaluated along any `op'` that `op` implies.** -/
theorem Tree.Eval.imp {α : Type} {op op' : α → α → α → Prop} {x : Nat → α}
    (h : ∀ a b c, op a b c → op' a b c) {t : Tree} {r : α} (he : t.Eval op x r) :
    t.Eval op' x r := by
  induction he with
  | leaf i => exact .leaf i
  | node _ _ hc ih1 ih2 => exact .node ih1 ih2 (h _ _ _ hc)

end TVA
