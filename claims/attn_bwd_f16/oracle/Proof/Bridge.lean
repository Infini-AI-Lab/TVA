import Proof.Pair

/-!
# `attn_bwd_f16`: from the proof's facts to the claim's clauses

On a covered head the finiteness guards of the claim's numbers hold (`guards_of_headOk`), and a
stored value `c` with a rounding `v` of a `float32` within the tolerance of the exact value, and
within the room bound, satisfies the clause of `Ensures.dv` / `dk` / `dq` (`DvQ_of`, `DkQ_of`,
`DqQ_of`).
-/

namespace Claims.AttnBwd

open TVA

/-- On a covered head, the finiteness guards of the claim's numbers for the element `(r, j)` hold. -/
theorem guards_of_headOk {d : Inst} {Q K V DO : Nat → Nat → F16} {M D : Nat → F32} {b : Nat}
    (hsm : (FloatV.hostF32 d.sm_scale).isFinite = true)
    (h : headOk d Q K V DO M D b) {r j : Nat} (hr : r < d.N_CTX) (hj : j < d.HEAD_DIM) :
    (dvExact_ok d Q K DO M b r j ∧ dvTol_ok d Q K DO M b r j) ∧
    (dkExact_ok d Q K V DO M D b r j ∧ dkTol_ok d Q K V DO M D b r j) ∧
    (dqExact_ok d Q K V DO M D b r j ∧ dqTol_ok d Q K V DO M D b r j) := by
  obtain ⟨⟨hfin, hlse⟩, -⟩ := h
  have hQ : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (Q (b * d.N_CTX + r) c).isFinite = true :=
    fun r c hr hc => (hfin r hr c hc).1.1.1
  have hK : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (K (b * d.N_CTX + r) c).isFinite = true :=
    fun r c hr hc => (hfin r hr c hc).1.1.2
  have hV : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (V (b * d.N_CTX + r) c).isFinite = true :=
    fun r c hr hc => (hfin r hr c hc).1.2
  have hO : ∀ r c, r < d.N_CTX → c < d.HEAD_DIM → (DO (b * d.N_CTX + r) c).isFinite = true :=
    fun r c hr hc => (hfin r hr c hc).2
  have hM : ∀ r, r < d.N_CTX → (M (b * d.N_CTX + r)).isFinite = true := fun r hr => (hlse r hr).1.1
  have hD : ∀ r, r < d.N_CTX → (D (b * d.N_CTX + r)).isFinite = true := fun r hr => (hlse r hr).2.1
  simp (config := {contextual := true}) only [dvExact_ok, dvTol_ok, dkExact_ok, dkTol_ok, dqExact_ok, dqTol_ok,
    dkSum_ok, dkAcc_ok, dqSum_ok, dqAcc_ok, dotKQ_ok, magKQ_ok, dotVD_ok, magVD_ok, expE_ok, expErr_ok, dpE_ok,
    dpErr_ok, dpBound_ok, pBound_ok, pExact_ok, dsExact_ok, p16Error_ok, p16Bound_ok, p16Lift_ok, dsError_ok,
    dsBound_ok, ds16Error_ok, ds16Bound_ok, ds16Lift_ok, hQ, hK, hV, hO, hM, hD, hsm, hr, hj, and_self, implies_true,
    forall_const, true_and, and_true, imp_self, forall_true_left]


/-- The largest finite `float16` is `65504`. -/
theorem maxVal16 : ((Format.binary16.maxVal : ℚ) : ℝ) = 65504 := by
  have : (Format.binary16.maxVal : ℚ) = 65504 := by decide +kernel
  rw [this]; norm_num

/-- The shape of one `ensure` of the claim: its guards `P`, `Pt` hold, `c` is the stored value. -/
theorem ens_shape {c : F16} {E T : ℝ} {P Pt : Prop} (hP : P) (hPt : Pt)
    (h : ∃ v : F32, v.isFinite = true ∧ |v.toReal - E| ≤ T ∧ FloatV.NaNEq (FloatV.cvt v) c ∧
      (|E| + T ≤ 65504 → c.isFinite = true ∧ |c.toReal - E| ≤ T + (|E| + T) * u16 + eta16)) :
    ∃ v : F32, (((v.isFinite = true) ∧ (v.isFinite = true ∧ P ∧ Pt ∧ |v.toReal - E| ≤ T)) ∧
        FloatV.NaNEq c (v.cvt : F16)) ∧
      ((P ∧ Pt ∧ |E| + T ≤ ((Format.binary16.maxVal : ℚ) : ℝ)) →
        ((c.isFinite = true) ∧ (c.isFinite = true ∧ P ∧ Pt ∧
          |c.toReal - E| ≤ ((T + ((|E| + T) * ((Format.binary16.u : ℚ) : ℝ))) +
            ((Format.binary16.eta : ℚ) : ℝ))))) := by
  obtain ⟨v, hvf, hvb, hcvt, hroom⟩ := h
  refine ⟨v, ⟨⟨hvf, hvf, hP, hPt, hvb⟩, hcvt.symm⟩, fun hh => ?_⟩
  have hle := hh.2.2
  rw [maxVal16] at hle
  obtain ⟨hf, hb⟩ := hroom hle
  exact ⟨hf, hf, hP, hPt, by simpa [add_assoc] using hb⟩

/-- A rounding of a `float32` within `dvTol` of `dvExact`, and the room bound, give `DvQ`. -/
theorem DvQ_of {d : Inst} (hsm : (FloatV.hostF32 d.sm_scale).isFinite = true)
    {Q K V DO : Nat → Nat → F16} {M D : Nat → F32} {b r j : Nat} {c : F16} (hr : r < d.N_CTX)
    (hj : j < d.HEAD_DIM)
    (h : headOk d Q K V DO M D b →
      ∃ v : F32, v.isFinite = true ∧ |v.toReal - dvExact d Q K DO M b r j| ≤ dvTol d Q K DO M b r j ∧
        FloatV.NaNEq (FloatV.cvt v) c ∧
        (|dvExact d Q K DO M b r j| + dvTol d Q K DO M b r j ≤ 65504 →
          c.isFinite = true ∧ |c.toReal - dvExact d Q K DO M b r j| ≤
            dvTol d Q K DO M b r j + (|dvExact d Q K DO M b r j| + dvTol d Q K DO M b r j) * u16 + eta16)) :
    DvQ d Q K V DO M D b r j c := fun hH =>
  ens_shape (guards_of_headOk hsm hH hr hj).1.1 (guards_of_headOk hsm hH hr hj).1.2 (h hH)

/-- As `DvQ_of`, for `dk`. -/
theorem DkQ_of {d : Inst} (hsm : (FloatV.hostF32 d.sm_scale).isFinite = true)
    {Q K V DO : Nat → Nat → F16} {M D : Nat → F32} {b r j : Nat} {c : F16} (hr : r < d.N_CTX)
    (hj : j < d.HEAD_DIM)
    (h : headOk d Q K V DO M D b →
      ∃ v : F32, v.isFinite = true ∧ |v.toReal - dkExact d Q K V DO M D b r j| ≤ dkTol d Q K V DO M D b r j ∧
        FloatV.NaNEq (FloatV.cvt v) c ∧
        (|dkExact d Q K V DO M D b r j| + dkTol d Q K V DO M D b r j ≤ 65504 →
          c.isFinite = true ∧ |c.toReal - dkExact d Q K V DO M D b r j| ≤
            dkTol d Q K V DO M D b r j + (|dkExact d Q K V DO M D b r j| + dkTol d Q K V DO M D b r j) * u16 + eta16)) :
    DkQ d Q K V DO M D b r j c := fun hH =>
  ens_shape (guards_of_headOk hsm hH hr hj).2.1.1 (guards_of_headOk hsm hH hr hj).2.1.2 (h hH)

/-- As `DvQ_of`, for `dq`. -/
theorem DqQ_of {d : Inst} (hsm : (FloatV.hostF32 d.sm_scale).isFinite = true)
    {Q K V DO : Nat → Nat → F16} {M D : Nat → F32} {b r j : Nat} {c : F16} (hr : r < d.N_CTX)
    (hj : j < d.HEAD_DIM)
    (h : headOk d Q K V DO M D b →
      ∃ v : F32, v.isFinite = true ∧ |v.toReal - dqExact d Q K V DO M D b r j| ≤ dqTol d Q K V DO M D b r j ∧
        FloatV.NaNEq (FloatV.cvt v) c ∧
        (|dqExact d Q K V DO M D b r j| + dqTol d Q K V DO M D b r j ≤ 65504 →
          c.isFinite = true ∧ |c.toReal - dqExact d Q K V DO M D b r j| ≤
            dqTol d Q K V DO M D b r j + (|dqExact d Q K V DO M D b r j| + dqTol d Q K V DO M D b r j) * u16 + eta16)) :
    DqQ d Q K V DO M D b r j c := fun hH =>
  ens_shape (guards_of_headOk hsm hH hr hj).2.2.1 (guards_of_headOk hsm hH hr hj).2.2.2 (h hH)

end Claims.AttnBwd
