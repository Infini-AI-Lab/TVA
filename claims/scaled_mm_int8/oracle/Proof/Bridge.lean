import Proof.Lane
import Proof.Value

/-!
# `scaled_mm_int8`: from the `ℚ` bounds of the chain to the generated `ℝ` quantities

`Num` bounds the `float32` chain over `ℚ`; the claim's `e1`, `e2`, `e3`, `mag`, `tol`, `outTol`,
`room`, `R` are the same expressions over `ℝ` of the values the inputs hold. For scalars
`S0 sa0 sb0 β0` that the generated quantities read as (`hS`, `hsa`, `hsb`, `hβ`), each is the cast
of its `Num` counterpart.
-/

namespace Claims.ScaledMmInt8

open TVA

/-- The value of an element of the output dtype, as a rational (meaningful when finite). -/
def odRat {dt : DType} (x : dt.Val) : ℚ :=
  match dt, x with
  | .bf16, y => y.toRat
  | .f16, y => y.toRat
  | _, _ => 0

/-- `odReal` is the cast of `odRat`. -/
theorem odReal_eq {dt : DType} (x : dt.Val) : odReal x = (odRat x : ℝ) := by
  cases dt <;> first | rfl | simp [odReal, odRat]

theorem u32_cast : ((Num.u32 : ℚ) : ℝ) = (2 : ℝ) ^ (-24 : ℤ) := by
  rw [Num.u32num]; norm_num

theorem eta32_cast : ((Num.eta32 : ℚ) : ℝ) = (2 : ℝ) ^ (-150 : ℤ) := by
  rw [Num.eta32, Format.binary32_eta]; push_cast; rfl

theorem outU_cast (x : DType) :
    ((Num.outU x : ℚ) : ℝ) = if x = DType.f16 then (2 : ℝ) ^ (-11 : ℤ) else (2 : ℝ) ^ (-8 : ℤ) := by
  cases x <;> simp [Num.outU, Format.binary16_u, Format.bfloat16_u] <;> norm_num

theorem outMax_cast' (x : DType) :
    ((Num.outMax x : ℚ) : ℝ) =
      if x = DType.f16 then ((Format.binary16.maxVal : ℚ) : ℝ) else ((Format.bfloat16.maxVal : ℚ) : ℝ) := by
  cases x <;> simp [Num.outMax]

section cast

variable {d : Inst} {a b : Nat → Nat → I8} {sa sb : Nat → F32} {bias : Nat → d.od.Val} {i j : Nat}
  {S0 : ℤ} {sa0 sb0 β0 : ℚ}

theorem e1_cast (hS : S d a b i j = S0) :
    e1 d a b i j = ((Num.e1 (S0 : ℚ) : ℚ) : ℝ) := by
  simp only [e1, Num.e1, hS]
  push_cast
  rw [u32_cast, eta32_cast]

theorem e2_cast (hS : S d a b i j = S0) (hsa : sca d sa i = (sa0 : ℝ)) :
    e2 d a b sa i j = ((Num.e2 sa0 (S0 : ℚ) : ℚ) : ℝ) := by
  have h1 := e1_cast hS
  simp only [e2, Num.e2, hsa, hS, h1]
  push_cast
  rw [u32_cast, eta32_cast]

theorem e3_cast (hS : S d a b i j = S0) (hsa : sca d sa i = (sa0 : ℝ))
    (hsb : scb d sb j = (sb0 : ℝ)) :
    e3 d a b sa sb i j = ((Num.e3 sa0 sb0 (S0 : ℚ) : ℚ) : ℝ) := by
  have h2 := e2_cast hS hsa
  simp only [e3, Num.e3, hsa, hsb, hS, h2]
  push_cast
  rw [u32_cast, eta32_cast]

theorem mag_cast (hS : S d a b i j = S0) (hsa : sca d sa i = (sa0 : ℝ))
    (hsb : scb d sb j = (sb0 : ℝ)) (hβ : beta d bias j = (β0 : ℝ)) :
    mag d a b sa sb bias i j = ((Num.mag sa0 sb0 (S0 : ℚ) β0 : ℚ) : ℝ) := by
  simp only [mag, Num.mag, hsa, hsb, hS, hβ]
  push_cast
  rfl

theorem tol_cast (hS : S d a b i j = S0) (hsa : sca d sa i = (sa0 : ℝ))
    (hsb : scb d sb j = (sb0 : ℝ)) (hβ : beta d bias j = (β0 : ℝ)) :
    tol d a b sa sb bias i j = ((Num.tol sa0 sb0 (S0 : ℚ) β0 : ℚ) : ℝ) := by
  have h := mag_cast (bias := bias) hS hsa hsb hβ
  simp only [tol, Num.tol, h]
  push_cast
  rfl

theorem outTol_cast (hS : S d a b i j = S0) (hsa : sca d sa i = (sa0 : ℝ))
    (hsb : scb d sb j = (sb0 : ℝ)) (hβ : beta d bias j = (β0 : ℝ)) :
    outTol d a b sa sb bias i j = ((Num.outTol d.od sa0 sb0 (S0 : ℚ) β0 : ℚ) : ℝ) := by
  have h := mag_cast (bias := bias) hS hsa hsb hβ
  have hu : outU d = ((Num.outU d.od : ℚ) : ℝ) := by
    rw [outU_cast]; rfl
  simp only [outTol, Num.outTol, h, hu]
  push_cast
  rfl

theorem R_cast (hS : S d a b i j = S0) (hsa : sca d sa i = (sa0 : ℝ))
    (hsb : scb d sb j = (sb0 : ℝ)) (hβ : beta d bias j = (β0 : ℝ)) :
    R d a b sa sb bias i j = ((sa0 * sb0 * (S0 : ℚ) + β0 : ℚ) : ℝ) := by
  simp only [R, hsa, hsb, hS, hβ]
  push_cast
  rfl

theorem room_to (hS : S d a b i j = S0) (hsa : sca d sa i = (sa0 : ℝ))
    (hsb : scb d sb j = (sb0 : ℝ)) (hβ : beta d bias j = (β0 : ℝ))
    (h : room d a b sa sb bias i j) : Num.Room32 sa0 sb0 (S0 : ℚ) β0 := by
  obtain ⟨⟨⟨-, h1⟩, ⟨-, -, -, h2⟩⟩, ⟨-, -, -, -, h3⟩⟩ := h
  have e1' := e1_cast (a := a) (b := b) (i := i) (j := j) hS
  have e2' := e2_cast (a := a) (b := b) (sa := sa) (i := i) (j := j) hS hsa
  have e3' := e3_cast (a := a) (b := b) (sa := sa) (sb := sb) (i := i) (j := j) hS hsa hsb
  rw [hsa, hS, e1'] at h1
  rw [hsb, hsa, hS, e2'] at h2
  rw [hsa, hsb, hS, e3', hβ, ← eta32_cast] at h3
  refine ⟨?_, ?_, ?_⟩
  · have h1' : (((|sa0| * (|(S0 : ℚ)| + Num.e1 (S0 : ℚ)) : ℚ)) : ℝ) ≤ ((Num.max32 : ℚ) : ℝ) := by
      push_cast; exact h1
    exact_mod_cast h1'
  · have h2' : (((|sb0| * (|sa0 * (S0 : ℚ)| + Num.e2 sa0 (S0 : ℚ)) : ℚ)) : ℝ) ≤ ((Num.max32 : ℚ) : ℝ) := by
      push_cast; exact h2
    exact_mod_cast h2'
  · have h3' : ((|sa0 * sb0 * (S0 : ℚ)| + Num.e3 sa0 sb0 (S0 : ℚ) + |β0| : ℚ) : ℝ) ≤
        (((Num.max32 / 2 - 2 * Num.eta32 : ℚ)) : ℝ) := by
      push_cast; exact h3
    exact_mod_cast h3'

end cast

theorem outMax_cast (d : Inst) : outMax d = ((Num.outMax d.od : ℚ) : ℝ) := by
  rw [outMax_cast' d.od]; rfl

/-- Every element of the matrix `A` reads as `vA` (the storage is valid and holds it). -/
theorem read_vA {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i k : Nat} (hi : i < d.M)
    (hk : k < d.K) : init.read .i8 (d.a.ptr (aIdx d i k)).addr = some (vA init d i k) := by
  obtain ⟨v, hv⟩ := Buf.read_some d.a hpre.1 (hd.a_fits i k hi hk)
  simp only [vA, hv, Option.getD_some]

/-- Every element of the matrix `B` reads as `vB`. -/
theorem read_vB {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {k j : Nat} (hk : k < d.K)
    (hj : j < d.N) : init.read .i8 (d.b.ptr (bIdx d k j)).addr = some (vB init d k j) := by
  obtain ⟨v, hv⟩ := Buf.read_some d.b hpre.2.1 (hd.b_fits k j hk hj)
  simp only [vB, hv, Option.getD_some]

/-- Every element of `scale_a`'s tensor reads as `vSA`. -/
theorem read_vSA' {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (if d.saVec = true then d.M else 1)) :
    init.read .f32 (d.sa.ptr (saIdx d i)).addr = some (vSA init d i) := by
  obtain ⟨v, hv⟩ := Buf.read_some d.sa hpre.2.2.1 (hd.sa_fits _ hi)
  simp only [vSA, hv, Option.getD_some]

/-- Every element of `scale_b`'s tensor reads as `vSB`. -/
theorem read_vSB' {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {j : Nat}
    (hj : j < (if d.sbVec = true then d.N else 1)) :
    init.read .f32 (d.sb.ptr (sbIdx d j)).addr = some (vSB init d j) := by
  obtain ⟨v, hv⟩ := Buf.read_some d.sb hpre.2.2.2.1 (hd.sb_fits _ hj)
  simp only [vSB, hv, Option.getD_some]

/-- The element of `scale_a` row `I` reads (`saSel`) reads as `vSA`. -/
theorem read_vSA {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {I : Nat} (hI : I < d.M) :
    init.read .f32 (d.sa.ptr (saSel d I)).addr = some (vSA init d (saSel d I)) := by
  have hlt : saSel d I < (if d.saVec = true then d.M else 1) := by
    by_cases hs : d.saVec = true <;> simp [saSel, hs, hI]
  obtain ⟨v, hv⟩ := Buf.read_some d.sa hpre.2.2.1 (hd.sa_fits _ hlt)
  simp only [vSA, saIdx] at hv ⊢
  simp only [hv, Option.getD_some]

/-- The element of `scale_b` column `J` reads reads as `vSB`. -/
theorem read_vSB {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {J : Nat} (hJ : J < d.N) :
    init.read .f32 (d.sb.ptr (sbSel d J)).addr = some (vSB init d (sbSel d J)) := by
  have hlt : sbSel d J < (if d.sbVec = true then d.N else 1) := by
    by_cases hs : d.sbVec = true <;> simp [sbSel, hs, hJ]
  obtain ⟨v, hv⟩ := Buf.read_some d.sb hpre.2.2.2.1 (hd.sb_fits _ hlt)
  simp only [vSB, sbIdx] at hv ⊢
  simp only [hv, Option.getD_some]

/-- With a bias, element `J < N` of the bias reads as `vBias`. -/
theorem read_vBias {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (hb : d.hasBias = true)
    {J : Nat} (hJ : J < d.N) :
    init.read d.od (d.bias.ptr (biasIdx d J)).addr = some (vBias init d J) := by
  obtain ⟨v, hv⟩ := Buf.read_some d.bias (hpre.2.2.2.2.2 hb) (hd.bias_fits hb J hJ)
  simp only [vBias, hv, Option.getD_some]

/-- A finite value of the output dtype: `odFin` and `odReal` read off `val?`. -/
theorem odFin_of_val {dt : DType} (hdt : dt = .bf16 ∨ dt = .f16) {c : dt.Val} {q : ℚ}
    (h : dt.val? c = some q) : odFin c = true ∧ odReal c = (q : ℝ) := by
  rcases hdt with rfl | rfl
  · have h' : (if c.isFinite = true then some c.toRat else none) = some q := h
    by_cases hf : c.isFinite = true
    · rw [ite_eq_left hf] at h'
      have hq := Option.some.inj h'
      exact ⟨hf, by rw [← hq]; rfl⟩
    · rw [ite_eq_right hf] at h'; exact absurd h' (by simp)
  · have h' : (if c.isFinite = true then some c.toRat else none) = some q := h
    by_cases hf : c.isFinite = true
    · rw [ite_eq_left hf] at h'
      have hq := Option.some.inj h'
      exact ⟨hf, by rw [← hq]; rfl⟩
    · rw [ite_eq_right hf] at h'; exact absurd h' (by simp)

/-- The element of `scale_a` row `I`'s scale reads, as a real. -/
theorem sca_eq (d : Inst) (init : Mem) (I : Nat) :
    sca d (vSA init d) I = (((vSA init d (saSel d I)).toRat : ℚ) : ℝ) := by
  by_cases hs : d.saVec = true <;> simp [sca, saSel, hs, FloatV.toReal]

/-- Column `J`'s scale, as a real. -/
theorem scb_eq (d : Inst) (init : Mem) (J : Nat) :
    scb d (vSB init d) J = (((vSB init d (sbSel d J)).toRat : ℚ) : ℝ) := by
  by_cases hs : d.sbVec = true <;> simp [scb, sbSel, hs, FloatV.toReal]

/-- **The lane's conclusion from the chain's.** `key` is what the `float32` chain gives for the
lane (`Num.value_nobias`, `Num.value_bias`); this turns it into `LaneQ`, the generated clause at
`(I, J)`, for the values the inputs hold. -/
theorem lane_of_value (d : Inst) (hd : d.ok) (init : Mem) (I J : Nat) (S0 : ℤ)
    (hS0 : S0 = Num.dotSum (fun k => vA init d I k) (fun k => vB init d k J) d.K)
    (β0 : ℚ) (hβ : beta d (vBias init d) J = (β0 : ℝ)) (c : d.od.Val)
    (key : (d.hasBias = true → odFin (vBias init d J) = true) →
      Num.Room32 (vSA init d (saSel d I)).toRat (vSB init d (sbSel d J)).toRat (S0 : ℚ) β0 →
      (vSA init d (saSel d I)).isFinite = true → (vSB init d (sbSel d J)).isFinite = true →
      ∃ v : F32, v.isFinite = true ∧
        |v.toRat - ((vSA init d (saSel d I)).toRat * (vSB init d (sbSel d J)).toRat * (S0 : ℚ) + β0)| ≤
          Num.tol (vSA init d (saSel d I)).toRat (vSB init d (sbSel d J)).toRat (S0 : ℚ) β0 ∧
        c = odCvt d.od v ∧
        (|(vSA init d (saSel d I)).toRat * (vSB init d (sbSel d J)).toRat * (S0 : ℚ) + β0| +
            Num.tol (vSA init d (saSel d I)).toRat (vSB init d (sbSel d J)).toRat (S0 : ℚ) β0 ≤
          Num.outMax d.od →
          ∃ q : ℚ, d.od.val? c = some q ∧
            |q - ((vSA init d (saSel d I)).toRat * (vSB init d (sbSel d J)).toRat * (S0 : ℚ) + β0)| ≤
              Num.outTol d.od (vSA init d (saSel d I)).toRat (vSB init d (sbSel d J)).toRat
                (S0 : ℚ) β0)) :
    LaneQ d (vA init d) (vB init d) (vSA init d) (vSB init d) (vBias init d) I J c := by
  unfold LaneQ
  intro hP
  obtain ⟨⟨⟨⟨hsaF', hsbF'⟩, hbF⟩, hroom⟩, -⟩ := (⟨hP, trivial⟩ : _ ∧ True)
  have hsaF : (vSA init d (saSel d I)).isFinite = true := by
    by_cases hs : d.saVec = true <;> simpa [saSel, hs] using hsaF'
  have hsbF : (vSB init d (sbSel d J)).isFinite = true := by
    by_cases hs : d.sbVec = true <;> simpa [sbSel, hs] using hsbF'
  have hsca := sca_eq d init I
  have hscb := scb_eq d init J
  have hS : S d (vA init d) (vB init d) I J = S0 := by rw [hS0]; rfl
  have hroomQ := room_to hS hsca hscb hβ hroom
  obtain ⟨v, hv, hvtol, hc, hrange⟩ := key hbF hroomQ hsaF hsbF
  have hRok : R_ok d (vA init d) (vB init d) (vSA init d) (vSB init d) (vBias init d) I J :=
    ⟨⟨fun h => by simpa [h] using hsaF', fun h => by simpa [h] using hsaF'⟩,
      ⟨fun h => by simpa [h] using hsbF', fun h => by simpa [h] using hsbF'⟩, hbF⟩
  have hTok : tol_ok d (vA init d) (vB init d) (vSA init d) (vSB init d) (vBias init d) I J := hRok
  have hOok : outTol_ok d (vA init d) (vB init d) (vSA init d) (vSB init d) (vBias init d) I J := hRok
  have hRc := R_cast (bias := vBias init d) hS hsca hscb hβ
  have hTc := tol_cast (bias := vBias init d) hS hsca hscb hβ
  have hOc := outTol_cast (bias := vBias init d) hS hsca hscb hβ
  refine ⟨v, ⟨⟨hv, hv, hRok, hTok, ?_⟩, hc⟩, ?_⟩
  · rw [hRc, hTc]
    have h' : (((|v.toRat - ((vSA init d (saSel d I)).toRat * (vSB init d (sbSel d J)).toRat *
        (S0 : ℚ) + β0)| : ℚ)) : ℝ) ≤ ((Num.tol (vSA init d (saSel d I)).toRat
          (vSB init d (sbSel d J)).toRat (S0 : ℚ) β0 : ℚ) : ℝ) := by exact_mod_cast hvtol
    simpa [FloatV.toReal] using h'
  · rintro ⟨-, -, hmax⟩
    rw [hRc, hTc, outMax_cast] at hmax
    have hmaxQ : |(vSA init d (saSel d I)).toRat * (vSB init d (sbSel d J)).toRat * (S0 : ℚ) + β0| +
        Num.tol (vSA init d (saSel d I)).toRat (vSB init d (sbSel d J)).toRat (S0 : ℚ) β0 ≤
          Num.outMax d.od := by
      have h' : ((|(vSA init d (saSel d I)).toRat * (vSB init d (sbSel d J)).toRat * (S0 : ℚ) + β0| +
        Num.tol (vSA init d (saSel d I)).toRat (vSB init d (sbSel d J)).toRat (S0 : ℚ) β0 : ℚ) : ℝ) ≤
          ((Num.outMax d.od : ℚ) : ℝ) := by push_cast at hmax ⊢; exact hmax
      exact_mod_cast h'
    obtain ⟨q, hq, hbd⟩ := hrange hmaxQ
    obtain ⟨hcf, hcr⟩ := odFin_of_val hd.od_ok hq
    refine ⟨hcf, hcf, hRok, hOok, ?_⟩
    rw [hcr, hRc, hOc]
    have h' : (((|q - ((vSA init d (saSel d I)).toRat * (vSB init d (sbSel d J)).toRat * (S0 : ℚ) + β0)| : ℚ)) : ℝ) ≤
        ((Num.outTol d.od (vSA init d (saSel d I)).toRat (vSB init d (sbSel d J)).toRat (S0 : ℚ) β0 : ℚ) : ℝ) := by
      exact_mod_cast hbd
    simpa using h'

end Claims.ScaledMmInt8
