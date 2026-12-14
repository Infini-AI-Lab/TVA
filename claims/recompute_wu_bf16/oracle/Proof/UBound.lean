import Proof.Cfg
import TVA.Proof
import Proof.Steps

/-!
# The bound on one stored `u`

`u_lane_bound`: with the lanes `b_A` and `b_vb` the dot sees, the `bfloat16` rounding of its
element meets `CellU`'s bound (`uRef`, `uMag`, `tolU`).
-/

namespace Claims.RecomputeWU

open TVA

/-- Row `i < 64` of chunk `it` is in chunk `it`. -/
theorem div64 (it i : Nat) (hi : i < 64) : (it * 64 + i) / 64 = it := by omega

/-- Column `k` of the row, as a function on `Nat`. -/
def colOf (b : Tensor [64, 64] BF16) (n : Fin 64) (k : Nat) : BF16 :=
  if hk : k < 64 then b.get2 ⟨k, hk⟩ n else FloatV.ofPat 0

/-- In sequence `n` (first token `s0`, length `len`), the first token of the chunk of the flat token
`s0 + (it·64 + i)` is `s0 + it·64`. -/
theorem cs_eq {d : Inst} {init : Mem} {n s0 len it : Nat} (hch : Chunk d init n s0 len)
    (i : Fin 64) : cs d (cuF d init) n (s0 + (it * 64 + i)) = s0 + it * 64 := by
  unfold cs
  rw [hch.1]
  have := i.isLt
  omega

/-- The columns of the chunk's row that lie inside the sequence. -/
theorem col_mem {d : Inst} {init : Mem} {n s0 len it : Nat} (hch : Chunk d init n s0 len)
    (i : Fin 64) (k : Nat) :
    cs d (cuF d init) n (s0 + (it * 64 + i)) + k < hi d (cuF d init) n ↔ rowEn it len k = true := by
  rw [cs_eq hch, hch.2]
  unfold rowEn
  simp only [decide_eq_true_eq]
  omega

/-- The chunk's row of the generated reference `uRef` as the sum over the rows the dot sees. -/
theorem uRef_eq {d : Inst} {init : Mem} {n s0 len it h c : Nat} (hch : Chunk d init n s0 len)
    (i : Fin 64) (eb : Nat → BF16)
    (heb : ∀ k, k < 64 → rowEn it len k = true →
      (eb k).toRat = (vbE d init (tokOf s0 it k) h c).toRat) :
    uRef d (vF d init) (betaF d init) (AF d init) (cuF d init) n (s0 + (it * 64 + i)) h c =
      ((∑ k ∈ Finset.range 64, (if rowEn it len k = true then
        (bfV d.A init (AIdx d (tokOf s0 it i) h k)).toRat * (eb k).toRat else 0) : ℚ) : ℝ) := by
  unfold uRef
  rw [Finset.sum_filter]
  push_cast
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk' := Finset.mem_range.mp hk
  by_cases he : rowEn it len k = true
  · have hm := (col_mem hch i k (it := it)).mpr he
    simp only [hm, he, ite_true]
    rw [cs_eq hch]
    have e2 : AF d init (s0 + (it * 64 + i)) h k = bfV d.A init (AIdx d (tokOf s0 it i) h k) := by
      unfold AF tokOf; congr 2; omega
    have e3 : vbr d (vF d init) (betaF d init) (s0 + it * 64 + k) h c =
        ((vbE d init (tokOf s0 it k) h c).toRat : ℝ) := by
      unfold vbr vbE tokOf FloatV.toReal; rfl
    rw [e2, e3, ← heb k hk' he]
    unfold FloatV.toReal
    exact (Rat.cast_mul _ _).symm
  · have hm : ¬ (cs d (cuF d init) n (s0 + (it * 64 + i)) + k < hi d (cuF d init) n) :=
      fun h' => he ((col_mem hch i k (it := it)).mp h')
    simp [hm, he]

/-- The chunk's row of the generated magnitude `uMag`. -/
theorem uMag_eq {d : Inst} {init : Mem} {n s0 len it h c : Nat} (hch : Chunk d init n s0 len)
    (i : Fin 64) (eb : Nat → BF16)
    (heb : ∀ k, k < 64 → rowEn it len k = true →
      (eb k).toRat = (vbE d init (tokOf s0 it k) h c).toRat) :
    uMag d (vF d init) (betaF d init) (AF d init) (cuF d init) n (s0 + (it * 64 + i)) h c =
      ((∑ k ∈ Finset.range 64, (if rowEn it len k = true then
        Device.liftMag .bf16 (bfV d.A init (AIdx d (tokOf s0 it i) h k)).toRat *
          Device.liftMag .bf16 (eb k).toRat else 0) : ℚ) : ℝ) := by
  unfold uMag
  rw [Finset.sum_filter]
  push_cast
  refine Finset.sum_congr rfl fun k hk => ?_
  have hk' := Finset.mem_range.mp hk
  by_cases he : rowEn it len k = true
  · have hm := (col_mem hch i k (it := it)).mpr he
    simp only [hm, he, ite_true]
    rw [cs_eq hch]
    have e2 : AF d init (s0 + (it * 64 + i)) h k = bfV d.A init (AIdx d (tokOf s0 it i) h k) := by
      unfold AF tokOf; congr 2; omega
    have e3 : vbmag d (vF d init) (betaF d init) (s0 + it * 64 + k) h c =
        ((Device.liftMag .bf16 (vbE d init (tokOf s0 it k) h c).toRat : ℚ) : ℝ) := by
      unfold vbmag vbE tokOf; rfl
    rw [e2, e3, ← heb k hk' he]
    exact (Rat.cast_mul _ _).symm
  · have hm : ¬ (cs d (cuF d init) n (s0 + (it * 64 + i)) + k < hi d (cuF d init) n) :=
      fun h' => he ((col_mem hch i k (it := it)).mp h')
    simp [hm, he]

/-- **The stored `u`**: with the lanes `b_A` and `b_vb` the dot sees, the `bfloat16` rounding of its
element is finite and within the generated tolerance `tolU` of `uRef`. -/
theorem u_lane_bound {P : Platform} (hP : Device P) {d : Inst} {init : Mem} (hpre : Pre d init)
    {n s0 len it h t : Nat} (hch : Chunk d init n s0 len)
    (hs : s0 + len ≤ nTok d) (hh : h < d.HV)
    {b_A b_vb : Tensor [64, 64] BF16} {r : Tensor [64, 64] F32}
    (hr : P.dot cfgU b_A b_vb (tl.zeros [64, 64] .f32) r)
    (hA : ALane d init s0 len it h b_A) (hVb : VbLane d init s0 len it h t b_vb)
    (i cc : Fin 64) (hi : rowEn it len i = true) (hn : colEn t d.V cc = true) {o : BF16}
    (ho : (FloatV.cvt (r.get2 i cc)).NaNEq o) :
    o.isFinite = true ∧
      |o.toReal - uRef d (vF d init) (betaF d init) (AF d init) (cuF d init) n
          (s0 + (it * 64 + i)) h (t * 64 + cc)| ≤
        tolU d (vF d init) (betaF d init) (AF d init) (cuF d init) n
          (s0 + (it * 64 + i)) h (t * 64 + cc) := by
  have hrow : it * 64 + i < len := by simpa [rowEn] using hi
  have htok : tokOf s0 it i < nTok d := by unfold tokOf; omega
  have key := u_cell hP .ieee hr i cc (fun k => bfV d.A init (AIdx d (tokOf s0 it i) h k))
    (colOf b_vb cc) (rowEn it len) (fun k => ((hA i k).1 hi).symm ▸ rfl)
    (fun k => by simp only [colOf, k.isLt, ↓reduceDIte])
    (fun k hk => (A_ok hpre htok hh hk).1) (fun k hk => (A_ok hpre htok hh hk).2)
    (fun k hk => by simp only [colOf, hk, ↓reduceDIte]; exact (hVb ⟨k, hk⟩ cc hn).1)
    (fun k hk => by simp only [colOf, hk, ↓reduceDIte]; exact (hVb ⟨k, hk⟩ cc hn).2.1)
    (fun k hk he => by simp only [colOf, hk, ↓reduceDIte]; exact (hVb ⟨k, hk⟩ cc hn).2.2.2 he) rfl
  have heb : ∀ k, k < 64 → rowEn it len k = true →
      (colOf b_vb cc k).toRat = (vbE d init (tokOf s0 it k) h (t * 64 + cc)).toRat := by
    intro k hk he
    simp only [colOf, hk, ↓reduceDIte]
    exact (hVb ⟨k, hk⟩ cc hn).2.2.1 he
  have hS := uRef_eq (it := it) (h := h) (c := t * 64 + cc) hch i (colOf b_vb cc) heb
  have hM := uMag_eq (it := it) (h := h) (c := t * 64 + cc) hch i (colOf b_vb cc) heb
  rw [ho.eq_of_isFinite key.1]
  refine ⟨key.1, ?_⟩
  rw [hS]
  unfold tolU
  rw [hS, hM]
  have := (Rat.cast_le (K := ℝ)).mpr key.2
  push_cast at this ⊢
  unfold FloatV.toReal
  norm_num at this ⊢
  exact this

/-- `|k · beta| ≤ 2^40` for covered inputs. -/
theorem kbX_le {d : Inst} {init : Mem} (hd : d.ok) (hpre : Pre d init) {f h c : Nat}
    (hf : f < nTok d) (hh : h < d.HV) (hkd : hk d h < d.H) (hc : c < d.K) :
    |kbX d (kF d init) (betaF d init) f h c| ≤ 2 ^ 40 := by
  have hk0 := k_ok hpre hf hkd hc
  have hkb : |(bfV d.k init (kIdx d f (hk d h) c)).toReal| ≤ 2 ^ 32 := by
    unfold FloatV.toReal; exact_mod_cast hk0.2
  rcases hd.beta_t_dtype with hbt | hbt
  · obtain ⟨x, hx, hb⟩ := hpre.beta_vals32 hbt hf hh
    rw [kbX_f32 hbt hx]
    have hbb' : |x.toReal| ≤ 2 ^ 8 := by
      unfold FloatV.toReal; exact_mod_cast hb.2
    exact abs_kb_le hkb hbb'
  · obtain ⟨x, hx, hb⟩ := hpre.beta_vals16 hbt hf hh
    rw [kbX_bf16 hbt hx]
    have hbb' : |x.toReal| ≤ 2 ^ 8 := by
      unfold FloatV.toReal; exact_mod_cast hb.2
    exact abs_kb_le hkb hbb'

/-- `2^g` is positive and at most `2^8` for a covered `g`. -/
theorem gE_bounds {d : Inst} {init : Mem} (hpre : Pre d init) {f h : Nat} (hf : f < nTok d)
    (hh : h < d.HV) : 0 < gE d (gF d init) f h ∧ gE d (gF d init) f h ≤ 2 ^ 8 := by
  have hg := g_ok hpre hf hh
  have h8 : (f32V d.g init (hIdx d f h)).toReal ≤ 8 := by
    unfold FloatV.toReal; exact_mod_cast hg.2
  rw [gE_eq]
  exact ⟨two_rpow_pos _, two_rpow_le h8⟩

/-- The chunk's row of the generated reference `wRef`, and of `wMag` and `wFloor`. -/
theorem wRef_eq {d : Inst} {init : Mem} {n s0 len it h c : Nat} (hch : Chunk d init n s0 len)
    (i : Fin 64) :
    wRef d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n
        (s0 + (it * 64 + i)) h c = ∑ k ∈ Finset.range 64,
      (if rowEn it len k = true then (bfV d.A init (AIdx d (tokOf s0 it i) h k)).toReal *
        kbX d (kF d init) (betaF d init) (tokOf s0 it k) h c * gE d (gF d init) (tokOf s0 it k) h
        else 0) := by
  unfold wRef
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun k hk => ?_
  by_cases he : rowEn it len k = true
  · have hm := (col_mem hch i k (it := it)).mpr he
    simp only [hm, he, ite_true]
    rw [cs_eq hch]
    have e2 : AF d init (s0 + (it * 64 + i)) h k = bfV d.A init (AIdx d (tokOf s0 it i) h k) := by
      unfold AF tokOf; congr 2; omega
    rw [e2]
    unfold tokOf
    rfl
  · have hm : ¬ (cs d (cuF d init) n (s0 + (it * 64 + i)) + k < hi d (cuF d init) n) :=
      fun h' => he ((col_mem hch i k (it := it)).mp h')
    simp [hm, he]

theorem wMag_eq {d : Inst} {init : Mem} {n s0 len it h c : Nat} (hch : Chunk d init n s0 len)
    (i : Fin 64) :
    wMag d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n
        (s0 + (it * 64 + i)) h c = ∑ k ∈ Finset.range 64,
      (if rowEn it len k = true then
        (Device.liftMag .bf16 (bfV d.A init (AIdx d (tokOf s0 it i) h k)).toRat : ℝ) *
          |kbX d (kF d init) (betaF d init) (tokOf s0 it k) h c| *
          gE d (gF d init) (tokOf s0 it k) h else 0) := by
  unfold wMag
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun k hk => ?_
  by_cases he : rowEn it len k = true
  · have hm := (col_mem hch i k (it := it)).mpr he
    simp only [hm, he, ite_true]
    rw [cs_eq hch]
    have e2 : AF d init (s0 + (it * 64 + i)) h k = bfV d.A init (AIdx d (tokOf s0 it i) h k) := by
      unfold AF tokOf; congr 2; omega
    rw [e2]
    unfold tokOf
    rfl
  · have hm : ¬ (cs d (cuF d init) n (s0 + (it * 64 + i)) + k < hi d (cuF d init) n) :=
      fun h' => he ((col_mem hch i k (it := it)).mp h')
    simp [hm, he]

theorem wFloor_eq {d : Inst} {init : Mem} {n s0 len it h c : Nat} (hch : Chunk d init n s0 len)
    (i : Fin 64) :
    wFloor d (kF d init) (betaF d init) (AF d init) (cuF d init) n
        (s0 + (it * 64 + i)) h c = ∑ k ∈ Finset.range 64,
      (if rowEn it len k = true then
        (Device.liftMag .bf16 (bfV d.A init (AIdx d (tokOf s0 it i) h k)).toRat : ℝ) *
          (|kbX d (kF d init) (betaF d init) (tokOf s0 it k) h c| + 1) else 0) := by
  unfold wFloor
  rw [Finset.sum_filter]
  refine Finset.sum_congr rfl fun k hk => ?_
  by_cases he : rowEn it len k = true
  · have hm := (col_mem hch i k (it := it)).mpr he
    simp only [hm, he, ite_true]
    rw [cs_eq hch]
    have e2 : AF d init (s0 + (it * 64 + i)) h k = bfV d.A init (AIdx d (tokOf s0 it i) h k) := by
      unfold AF tokOf; congr 2; omega
    rw [e2]
    unfold tokOf
    rfl
  · have hm : ¬ (cs d (cuF d init) n (s0 + (it * 64 + i)) + k < hi d (cuF d init) n) :=
      fun h' => he ((col_mem hch i k (it := it)).mp h')
    simp [hm, he]

/-- **The stored `w`**: the `bfloat16` rounding of the dot's element is finite and within the
generated tolerance `tolW` of `wRef`. -/
theorem w_lane_bound {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {n s0 len it h t : Nat} (hch : Chunk d init n s0 len)
    (hs : s0 + len ≤ nTok d) (hh : h < d.HV)
    {b_A b_kbh : Tensor [64, 64] BF16} {r : Tensor [64, 64] F32}
    (hr : P.dot cfgW b_A b_kbh (tl.zeros [64, 64] .f32) r)
    (hA : ALane d init s0 len it h b_A) (hKb : KbLane d init s0 len it h t b_kbh)
    (i cc : Fin 64) (hi : rowEn it len i = true) (hn : colEn t d.K cc = true) {o : BF16}
    (ho : (FloatV.cvt (r.get2 i cc)).NaNEq o) :
    o.isFinite = true ∧
      |o.toReal - wRef d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n
          (s0 + (it * 64 + i)) h (t * 64 + cc)| ≤
        tolW d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n
          (s0 + (it * 64 + i)) h (t * 64 + cc) := by
  have hrow : it * 64 + i < len := by simpa [rowEn] using hi
  have htok : tokOf s0 it i < nTok d := by unfold tokOf; omega
  have hkc : t * 64 + cc < d.K := by simpa [colEn] using hn
  have htk : ∀ k : Nat, rowEn it len k = true → k < 64 → tokOf s0 it k < nTok d := by
    intro k hk hk64
    have : it * 64 + k < len := by simpa [rowEn] using hk
    unfold tokOf; omega
  have key := w_cell hP .tf32 hr i cc (fun k => bfV d.A init (AIdx d (tokOf s0 it i) h k))
    (colOf b_kbh cc) (rowEn it len)
    (fun k => kbX d (kF d init) (betaF d init) (tokOf s0 it k) h (t * 64 + cc))
    (fun k => gE d (gF d init) (tokOf s0 it k) h) (fun k => ((hA i k).1 hi).symm ▸ rfl)
    (fun k => by simp only [colOf, k.isLt, ↓reduceDIte])
    (fun k hk => (A_ok hpre htok hh hk).1) (fun k hk => (A_ok hpre htok hh hk).2)
    (fun k hk => by simp only [colOf, hk, ↓reduceDIte]; exact (hKb ⟨k, hk⟩ cc hn).1)
    (fun k hk he => by
      simp only [colOf, hk, ↓reduceDIte]; exact (hKb ⟨k, hk⟩ cc hn).2.1 he)
    (fun k hk he => kbX_le hd hpre (htk k he hk) hh (kHead_lt hd hh) hkc)
    (fun k hk he => gE_bounds hpre (htk k he hk) hh)
    (fun k hk he => by simp only [colOf, hk, ↓reduceDIte]; exact (hKb ⟨k, hk⟩ cc hn).2.2 he) rfl
  rw [ho.eq_of_isFinite key.1]
  refine ⟨key.1, ?_⟩
  unfold tolW
  rw [wRef_eq hch, wMag_eq hch, wFloor_eq hch]
  have := key.2
  norm_num at this ⊢
  exact this

end Claims.RecomputeWU
