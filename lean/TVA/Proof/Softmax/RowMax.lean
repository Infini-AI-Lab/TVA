import TVA.Proof.Float

/-!
# Row maxima and running maxima of an online softmax

`TVA.Proof.Float.Max` has the `tl.max` of a row (`Tree.eval_maxRel_masked`: `n ≥ 1` finite
lanes padded with `−∞`). An online softmax also keeps a running maximum `m_new =
tl.maximum(m_old, tl.max(row))`, where `m_old` is `−∞` before the first block; and a combine
kernel takes the maximum of partial maxima, any of which (even all) may be `−∞`:

* `Softmax.max_new`: `tl.maximum(m_old, m)` of a finite `m` and an `m_old` that is `−∞` or
  finite: finite, `m` itself after `−∞`, the real maximum otherwise;
* `Softmax.running_max`: the same with `m = tl.max` of a padded row (`1 ≤ n ≤ B` finite lanes):
  finite, at least `m_old` and every lane, and equal to a lane or to `m_old`;
* `Softmax.row_max_padded`: `tl.max` of `n ≥ 1` lanes, each finite or `−∞`, padded with `−∞` to
  `B`: one of the `n` lanes, and no lane is larger; no finite lane is required (a row whose lanes
  are all `−∞` has the maximum `−∞`).
-/
namespace TVA.Softmax

/-- **The new running maximum** `tl.maximum(m_old, m)` (`float32`): for a finite `m` and `m_old`
`−∞` or finite, the result is finite, equal to `m` when `m_old = −∞`, and of value
`max m_old m` when `m_old` is finite. -/
theorem max_new {mi mij mnew : F32} (hmx : FloatV.MaxRel true mi mij mnew)
    (hmij : mij.isFinite = true) (hmi : mi = FloatV.negInf ∨ mi.isFinite = true) :
    mnew.isFinite = true ∧ (mi = FloatV.negInf → mnew = mij) ∧
      (mi.isFinite = true → mnew.toReal = max mi.toReal mij.toReal) := by
  have hs : Format.binary32.specials = .ieee := Format.binary32_ieee
  have hy := (FloatV.isFinite_iff.mp hmij).1
  have hx : mi.isNaN = false := by
    rcases hmi with h | h
    · rw [h]; exact FloatV.negInf_isNaN hs
    · exact (FloatV.isFinite_iff.mp h).1
  have hmem := hmx.mem hx hy
  refine ⟨?_, fun h => ?_, fun _ => hmx.toReal_eq_max hx hy⟩
  · rcases hmi with h' | h'
    · have := FloatV.MaxRel.negInf_left Format.binary32_regular hs (h' ▸ hmx) hy
      rw [this]; exact hmij
    · rcases hmem with h | h
      · rw [h]; exact h'
      · rw [h]; exact hmij
  · rw [h] at hmx
    exact FloatV.MaxRel.negInf_left Format.binary32_regular hs hmx hy

/-- **The running maximum after a padded row** (`float32`). The leaves `x i`, `i < B`, are finite
for `i < n` (`1 ≤ n ≤ B`) and `−∞` from `n` on; `mx` is their `tl.max` along a tree covering `B`,
and `mn = tl.maximum(mi, mx)` with `mi` `−∞` or finite. Then `mn` is finite, at least `mi` and
every valid lane, and equal (in value) to a valid lane or (as a value) to `mi`. -/
theorem running_max {n B : ℕ} (hn : 1 ≤ n) (hnB : n ≤ B) {x : ℕ → F32} {t : Tree}
    (hcov : t.Covers B) {mi mx mn : F32}
    (hfin : ∀ i, i < n → (x i).isFinite = true) (hpad : ∀ i, n ≤ i → i < B → x i = FloatV.negInf)
    (hmx : t.Eval (FloatV.MaxRel true) x mx) (hmi : mi = FloatV.negInf ∨ mi.isFinite = true)
    (hmn : FloatV.MaxRel true mi mx mn) :
    mn.isFinite = true ∧ (mi.isFinite = true → mi.toReal ≤ mn.toReal) ∧
      (∀ i, i < n → (x i).toReal ≤ mn.toReal) ∧
      ((∃ i, i < n ∧ mn.toReal = (x i).toReal) ∨ (mi.isFinite = true ∧ mn = mi)) := by
  obtain ⟨i0, hi0, hmxeq, hmxf, hle⟩ := Tree.eval_maxRel_masked Format.binary32_regular
    Format.binary32_ieee (by omega) hnB hcov hmx hfin hpad
  obtain ⟨hmnf, hnew, hval⟩ := max_new hmn hmxf hmi
  have hmxR : ∀ i, i < n → (x i).toReal ≤ mx.toReal := fun i hi => by
    have := hle i hi; unfold FloatV.toReal; exact_mod_cast this
  refine ⟨hmnf, fun h => ?_, fun i hi => ?_, ?_⟩
  · rw [hval h]; exact le_max_left _ _
  · rcases hmi with h | h
    · rw [hnew h]; exact hmxR i hi
    · rw [hval h]; exact (hmxR i hi).trans (le_max_right _ _)
  · rcases hmi with h | h
    · exact Or.inl ⟨i0, hi0, by rw [hnew h, hmxeq]⟩
    · have hx : mi.isNaN = false := (FloatV.isFinite_iff.mp h).1
      rcases hmn.mem hx (FloatV.isFinite_iff.mp hmxf).1 with h' | h'
      · exact Or.inr ⟨h, h'⟩
      · exact Or.inl ⟨i0, hi0, by rw [h', hmxeq]⟩

/-- **The maximum of partial maxima, all possibly `−∞`.** The leaves `mv j` are `pm j` for
`j < n` (`0 < n ≤ B`), each finite or `−∞`, and `−∞` for `n ≤ j < B`; `mx` is their `tl.max`
along a tree covering `B`. Then `mx` is one of the `pm j` (`j < n`) and no `pm j` is larger. -/
theorem row_max_padded {f : Format} (hf : f.Regular) (hs : f.specials = .ieee) {B n : ℕ}
    (hn : 0 < n) (hnB : n ≤ B) {mv pm : ℕ → FloatV f} {mx : FloatV f}
    (hlane : ∀ j, j < n → mv j = pm j) (hmask : ∀ j, n ≤ j → j < B → mv j = FloatV.negInf)
    (hev : ∃ t : Tree, t.Covers B ∧ t.Eval (FloatV.MaxRel true) mv mx)
    (hok : ∀ j, j < n → (pm j).isFinite = true ∨ pm j = FloatV.negInf) :
    (∃ j, j < n ∧ mx = pm j) ∧ (∀ j, j < n → FloatV.le (pm j) mx = true) := by
  obtain ⟨t, hcov, hev⟩ := hev
  have hmem : ∀ i, i ∈ t.leaves ↔ i < B := fun i => by rw [hcov.mem_iff, List.mem_range]
  have hnan : ∀ i, i < B → (mv i).isNaN = false := by
    intro i hi
    by_cases hin : i < n
    · rw [hlane i hin]
      rcases hok i hin with h | h
      · exact (FloatV.isFinite_iff.mp h).1
      · rw [h]; exact FloatV.negInf_isNaN hs
    · rw [hmask i (not_lt.mp hin) hi]; exact FloatV.negInf_isNaN hs
  obtain ⟨⟨i0, hi0, hmx⟩, hle⟩ := Tree.eval_maxRel hev (fun i hi => hnan i ((hmem i).mp hi))
  have hall : ∀ j, j < n → FloatV.le (pm j) mx = true := by
    intro j hj
    rw [← hlane j hj]
    have := hle j ((hmem j).mpr (lt_of_lt_of_le hj hnB))
    simpa using this
  refine ⟨?_, hall⟩
  have hi0B := (hmem i0).mp hi0
  by_cases hi0n : i0 < n
  · exact ⟨i0, hi0n, by rw [hmx, hlane i0 hi0n]⟩
  · have hm : mx = FloatV.negInf := by rw [hmx, hmask i0 (not_lt.mp hi0n) hi0B]
    refine ⟨0, hn, ?_⟩
    rcases hok 0 hn with h | h
    · exfalso
      have h1 := hall 0 hn
      rw [hm, FloatV.le_iff (FloatV.isFinite_iff.mp h).1 (FloatV.negInf_isNaN hs)] at h1
      exact absurd h1 (not_le.mpr (FloatV.negInf_toRat_lt hf hs h))
    · rw [hm, h]

end TVA.Softmax
