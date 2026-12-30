import Claim
import TVA.Proof
import Proof.Defs
import Proof.Link
import Proof.Foot

/-!
# The programs' local results give `Post`

Each `(t, h)` is the token and head of exactly one program, and the bytes that program touches
contain its lse elements and its rows. So the local postconditions `Qm` give `MergeRes` on the
merged tokens, `CopyRes` after them, and the frame elsewhere.
-/

namespace Claims.MergeAttnStates

open TVA

/-- The program that handles token `t` and head `h`. -/
def pidx (d : Inst) (t h : Nat) (ht : t < d.T) (hh : h < d.H) : Fin (launch d).size :=
  ⟨h * d.T + t, by
    rw [launch_size]
    have h1 : h * d.T + t < h * d.T + d.T := Nat.add_lt_add_left ht _
    have h2 : h * d.T + d.T = (h + 1) * d.T := by rw [Nat.add_mul, Nat.one_mul]
    have h3 : (h + 1) * d.T ≤ d.H * d.T := Nat.mul_le_mul_right _ hh
    rw [Nat.mul_comm d.T d.H]
    exact lt_of_lt_of_le (h2 ▸ h1) h3⟩

/-- The program `pidx d t h` handles token `t`. -/
theorem pidx_pidT (d : Inst) (t h : Nat) (ht : t < d.T) (hh : h < d.H) :
    pidT d (pidx d t h ht hh) = t := by
  have hT : 0 < d.T := Nat.lt_of_le_of_lt (Nat.zero_le _) ht
  simp only [pidT, pidx]
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt ht]

/-- The program `pidx d t h` handles head `h`. -/
theorem pidx_pidH (d : Inst) (t h : Nat) (ht : t < d.T) (hh : h < d.H) :
    pidH d (pidx d t h ht hh) = h := by
  have hT : 0 < d.T := Nat.lt_of_le_of_lt (Nat.zero_le _) ht
  simp only [pidH, pidx]
  rw [Nat.add_comm, Nat.add_mul_div_right t h hT, Nat.div_eq_of_lt ht, Nat.zero_add,
    Nat.mod_eq_of_lt hh]

/-! ## Reading through a pointwise agreement -/

/-- A `float32` read depends only on the bytes of its element's span. -/
theorem rdF_congr {m₁ m₂ : Mem} {b : Buf .f32} {i : Nat} {T : Set Int}
    (h : ∀ x ∈ T, m₁ x = m₂ x) (hsub : Mem.span .f32 (b.ptr (i : Int)).addr ⊆ T) :
    rdF m₁ b i = rdF m₂ b i := by
  unfold rdF
  exact Mem.read_congr (fun x hx => h x (hsub hx))

/-- A `bfloat16` read depends only on the bytes of its element's span. -/
theorem rdB_congr {m₁ m₂ : Mem} {b : Buf .bf16} {i : Nat} {T : Set Int}
    (h : ∀ x ∈ T, m₁ x = m₂ x) (hsub : Mem.span .bf16 (b.ptr (i : Int)).addr ⊆ T) :
    rdB m₁ b i = rdB m₂ b i := by
  unfold rdB
  exact Mem.read_congr (fun x hx => h x (hsub hx))

/-- Element `j < head_size` of the output row of `(t, h)` lies in that row. -/
theorem oIdx_mem_row (d : Inst) (t h j : Nat) (hj : j < d.head_size) :
    oIdx d t h j ∈ row d (oIdx d t h 0) := by
  have hidx : oIdx d t h j = oIdx d t h 0 + j := by
    simp only [oIdx]
    omega
  simp only [row, Set.mem_ofPred_eq]
  omega

/-- The `output_lse` element of `(t, h)` is in the write footprint, when passed. -/
theorem span_ol_Wf (d : Inst) (t h : Nat) (ho : d.outLse = true) :
    Mem.span .f32 (d.output_lse.ptr (olIdx d t h : Int)).addr ⊆ Wf d t h := by
  intro x hx
  have hRe : RlseOut d t h = Mem.span .f32 (d.output_lse.ptr (olIdx d t h : Int)).addr := by
    simp [RlseOut, ho]
  exact Or.inr (by rw [hRe]; exact hx)

/-- An `output` element of the row of `(t, h)` is in the write footprint. -/
theorem span_o_Wf (d : Inst) (t h j : Nat) (hj : j < d.head_size) :
    Mem.span .bf16 (d.output.ptr (oIdx d t h j : Int)).addr ⊆ Wf d t h :=
  fun _ hx => Or.inl (Buf.span_sub_elems d.output (oIdx_mem_row d t h j hj) hx)

/-- What a merged program leaves is what `fin` holds, when `fin` agrees with the program's memory
on its write footprint. -/
theorem MergeRes.congr {d : Inst} {init m fin : Mem} {t h : Nat}
    (hag : ∀ x ∈ Wf d t h, fin x = m x) (hM : MergeRes d init m t h) : MergeRes d init fin t h := by
  obtain ⟨p, s, hp, hs, hlse, hout⟩ := hM
  refine ⟨p, s, hp, hs, ?_, ?_⟩
  · intro ho
    obtain ⟨cl, hcl, hbe, hval⟩ := hlse ho
    exact ⟨cl, (rdF_congr hag (span_ol_Wf d t h ho)).trans hcl, hbe, hval⟩
  · intro j hj
    obtain ⟨w, hw, hbe, hval⟩ := hout j hj
    exact ⟨w, (rdB_congr hag (span_o_Wf d t h j hj)).trans hw, hbe, hval⟩

/-- The same for a copied program. -/
theorem CopyRes.congr {d : Inst} {init m fin : Mem} {t h : Nat}
    (hag : ∀ x ∈ Wf d t h, fin x = m x) (hC : CopyRes d init m t h) : CopyRes d init fin t h := by
  obtain ⟨hlse, hout⟩ := hC
  refine ⟨?_, ?_⟩
  · intro ho
    obtain ⟨s, hs1, hs2⟩ := hlse ho
    exact ⟨s, hs1, (rdF_congr hag (span_ol_Wf d t h ho)).trans hs2⟩
  · intro j hj
    obtain ⟨v, hv1, hv2⟩ := hout j hj
    exact ⟨v, hv1, (rdB_congr hag (span_o_Wf d t h j hj)).trans hv2⟩

/-- **The local results give `Post`.** -/
theorem post_of_local {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Qq d init i m ∧ ∀ x ∈ Rq d init i ∪ Wq d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wq d init i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨_, _, _, _, _, _, pl, sl, po, so, hpl, hsl, hpo, hso, hass⟩ := hpre
  -- the local result of the program of each `(t, h)`, as what `fin` holds there
  have hmem : ∀ (t h : Nat) (ht : t < d.T) (hh : h < d.H),
      (t < d.ptwc → MergeRes d init fin t h) ∧ (d.ptwc ≤ t → CopyRes d init fin t h) := by
    intro t h ht hh
    obtain ⟨m, hQ, hagr⟩ := hloc (pidx d t h ht hh)
    have h1 := pidx_pidT d t h ht hh
    have h2 := pidx_pidH d t h ht hh
    have hQ' : Qm d init t h m := by simpa [Qq, h1, h2] using hQ
    have hag : ∀ x ∈ Wf d t h, fin x = m x := fun x hx =>
      hagr x (by simpa [Rq, Wq, h1, h2] using Or.inr hx)
    refine ⟨fun hlt => ?_, fun hle => ?_⟩
    · have h := hQ'
      simp only [Qm] at h
      rw [ite_eq_left hlt] at h
      exact h.congr hag
    · have h := hQ'
      simp only [Qm] at h
      rw [ite_eq_right (not_lt.mpr hle)] at h
      exact h.congr hag
  -- the values `fin` holds in the outputs
  let out : Nat → Nat → Nat → BF16 := fun i0 i1 i2 =>
    (fin.read .bf16 (d.output.ptr (outputIdx d i0 i1 i2)).addr).getD default
  let outl : Nat → Nat → F32 := fun i0 i1 =>
    (fin.read .f32 (d.output_lse.ptr (output_lseIdx d i0 i1)).addr).getD default
  -- the output elements read back, merged or copied
  have hrdO : ∀ t h j, t < d.T → h < d.H → j < d.head_size → ∃ w : BF16,
      fin.read .bf16 (d.output.ptr (outputIdx d t h j)).addr = some w := by
    intro t h j ht hh hj
    obtain ⟨hM, hC⟩ := hmem t h ht hh
    by_cases hlt : t < d.ptwc
    · obtain ⟨_, _, _, _, _, hout⟩ := hM hlt
      obtain ⟨w, hw, _⟩ := hout j hj
      exact ⟨w, hw⟩
    · obtain ⟨_, hout⟩ := hC (not_lt.mp hlt)
      obtain ⟨v, _, hv⟩ := hout j hj
      exact ⟨v, hv⟩
  have hrdL : d.outLse = true → ∀ t h, t < d.T → h < d.H → ∃ w : F32,
      fin.read .f32 (d.output_lse.ptr (output_lseIdx d h t)).addr = some w := by
    intro ho t h ht hh
    obtain ⟨hM, hC⟩ := hmem t h ht hh
    by_cases hlt : t < d.ptwc
    · obtain ⟨_, _, _, _, hlse, _⟩ := hM hlt
      obtain ⟨cl, hcl, _⟩ := hlse ho
      exact ⟨cl, hcl⟩
    · obtain ⟨hlse, _⟩ := hC (not_lt.mp hlt)
      obtain ⟨s, _, hs⟩ := hlse ho
      exact ⟨s, hs⟩
  refine ⟨out, outl, po, pl, so, sl, ?_, ?_, hpo, hpl, hso, hsl, ?_, ?_⟩
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨w, hw⟩ := hrdO i0 i1 i2 h0 h1 h2
    simp only [out, hw, Option.getD_some]
  · intro ho i0 i1 h0 h1
    obtain ⟨w, hw⟩ := hrdL ho i1 i0 h1 h0
    simp only [outl, hw, Option.getD_some]
  · refine ⟨?_, ?_⟩
    · intro t ht h hh
      have htT : t < d.T := lt_of_lt_of_le ht hd.ptwc_le
      obtain ⟨hnan, hfin⟩ := hass.lse_ok t ht h hh
      have hnanP : (pl h t).isNaN = false := by simpa using hnan.1
      have hnanS : (sl h t).isNaN = false := by simpa using hnan.2
      obtain ⟨p, s, hp, hs, hlse, hout⟩ := (hmem t h htT hh).1 ht
      have hpe : p = pl h t := Option.some.inj ((hp.symm.trans (hpl h t hh ht)))
      have hse : s = sl h t := Option.some.inj ((hs.symm.trans (hsl h t hh htT)))
      subst hpe hse
      refine ⟨?_, ?_⟩
      · intro ho
        obtain ⟨cl, hcl, hbe, hval⟩ := hlse ho
        have hv : outl h t = cl := by
          have h' : fin.read .f32 (d.output_lse.ptr (output_lseIdx d h t)).addr = some cl := hcl
          simp only [outl, h', Option.getD_some]
        refine ⟨fun hb => ?_, fun hnb => ?_⟩
        · rw [hv, hbe (bothEmpty_iff.mp hb), ← negInfC_eq_negInf]
        · have hnb' := bothEmpty_iff.not.mp hnb
          obtain ⟨hf, hbd⟩ := hval hnb'
          refine ⟨by rwa [hv], by rwa [hv], refLse_ok_of hnanP hnanS hnb, ?_⟩
          rw [hv, refLse_eq hnb]
          simpa [lseTol, lseTolQ] using hbd
      · intro j hj
        obtain ⟨w, hw, hbe, hval⟩ := hout j hj
        have hv : out t h j = w := by
          have h' : fin.read .bf16 (d.output.ptr (outputIdx d t h j)).addr = some w := hw
          simp only [out, h', Option.getD_some]
        refine ⟨fun hb => ?_, fun hnb => ?_⟩
        · exact Or.inl (by rw [hv, hbe (bothEmpty_iff.mp hb), FloatV.ofRat_zero]; rfl)
        · have hnb' := bothEmpty_iff.not.mp hnb
          obtain ⟨pv, sv, hpv, hsv, hf, hbd⟩ := hval hnb'
          have hpv' : pv = po t h j := Option.some.inj (hpv.symm.trans (hpo t h j ht hh hj))
          have hsv' : sv = so t h j := Option.some.inj (hsv.symm.trans (hso t h j htT hh hj))
          subst hpv' hsv'
          obtain ⟨hf1, hf2⟩ := hfin hnb j hj
          refine ⟨by rwa [hv], by rwa [hv], ⟨hf1, pSide_ok_of hnanP hnanS hnb, hf2, sSide_ok_of hnanP hnanS hnb,
            refSum_ok_of hnanP hnanS hnb⟩, hf1, hf2, ?_⟩
          rw [hv, refOut_eq hnb]
          simpa [bf16Round, bf16RoundQ, outTol, outTolQ, absTol, absTolQ] using hbd
    · intro t hpt ht h hh
      obtain ⟨hlse, hout⟩ := (hmem t h ht hh).2 hpt
      refine ⟨fun ho => ?_, fun j hj => ?_⟩
      · obtain ⟨s, hs1, hs2⟩ := hlse ho
        have hse : s = sl h t := Option.some.inj (hs1.symm.trans (hsl h t hh ht))
        have h' : fin.read .f32 (d.output_lse.ptr (output_lseIdx d h t)).addr = some s := hs2
        simp only [outl, h', Option.getD_some, hse]
      · obtain ⟨v, hv1, hv2⟩ := hout j hj
        have hve : v = so t h j := Option.some.inj (hv1.symm.trans (hso t h j ht hh hj))
        have h' : fin.read .bf16 (d.output.ptr (outputIdx d t h j)).addr = some v := hv2
        simp only [out, h', Option.getD_some, hve]
  · -- the frame
    intro z hz
    apply hfr z
    intro i hzi
    have hti := pidT_lt d i
    have hhi := pidH_lt d i
    rcases hzi with h | h
    · exact hz (Or.inl (row_o_sub d hti hhi h))
    · have ho : d.outLse = true := by
        by_contra hno
        simp [RlseOut, hno] at h
      refine hz (Or.inr ?_)
      rw [ite_eq_left ho]
      have hRe : RlseOut d (pidT d i) (pidH d i) =
          Mem.span .f32 (d.output_lse.ptr (olIdx d (pidT d i) (pidH d i) : Int)).addr := by
        simp [RlseOut, ho]
      rw [hRe] at h
      exact span_ol_sub d hti hhi h

end Claims.MergeAttnStates
