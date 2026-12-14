import Claim
import TVA.Proof
import Proof.Grid

/-!
# The specification from the programs' results

When every program ends with all its slots done, and the final memory agrees with each program's
memory on its footprint and with the initial memory elsewhere, `Post` holds.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- The program owning state element `(h, m)`. -/
theorem owner {d : Inst} (hd : d.ok) {h m : Nat} (hh : h < d.nheads) (hm : m < d.dim) :
    ∃ i : Fin (launch d).size, (i : Nat) % gx d = m / BL ∧ (i : Nat) / gx d = h := by
  have hg := gx_pos hd
  have hpm : m / BL < gx d := by
    unfold gx
    rw [BL_eq]
    omega
  have hlt : m / BL + gx d * h < (launch d).size := by
    rw [launch_size_eq]
    have : (h + 1) * gx d ≤ d.nheads * gx d := Nat.mul_le_mul_right _ hh
    rw [Nat.succ_mul] at this
    rw [Nat.mul_comm (gx d) h]
    nlinarith
  refine ⟨⟨m / BL + gx d * h, hlt⟩, ?_, ?_⟩
  · show (m / BL + gx d * h) % gx d = _
    rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hpm]
  · show (m / BL + gx d * h) / gx d = _
    rw [Nat.add_mul_div_left _ _ hg, Nat.div_eq_of_lt hpm]
    simp

/-- A lane belongs to its program's block. -/
theorem mem_lanes {d : Inst} {m : Nat} (hm : m < d.dim) : m ∈ lanes d (m / BL) := by
  refine ⟨?_, ?_, hm⟩ <;> rw [BL_eq] <;> omega

/-- The elements of a valid buffer that a view's `_fits` names are present. -/
theorem read_exists {b : Buf .f32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    ∃ v, m.read .f32 (b.ptr (i : Int)).addr = some v := b.read_some hv hi

/-- **The specification**: the slots done by every program give `Post`. -/
theorem post_of_done {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size, ∃ mem, Done d init ((i : Nat) % gx d) ((i : Nat) / gx d) d.nchunks mem ∧
      ∀ x ∈ Rin d ∪ Wp d ((i : Nat) / gx d) ((i : Nat) % gx d), fin x = mem x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wp d ((i : Nat) / gx d) ((i : Nat) % gx d)) →
      fin x = init x) : Post d init fin := by
  have hn0 := nchunks_pos hd
  obtain ⟨hvs, hvd, hvi, hvq, hvc, hvo0, hvf0, seqf, cof, hseqr, hcor, hass⟩ := hpre
  -- the slots of lane `m` of head `h`, read in the final memory
  have key : ∀ {h m : Nat}, h < d.nheads → m < d.dim → ∃ mem, Done d init (m / BL) h d.nchunks mem ∧
      ∀ c, c ≤ d.nchunks → slotRead d h c m fin = slotRead d h c m mem := by
    intro h m hh hm
    obtain ⟨i, hi1, hi2⟩ := owner hd hh hm
    obtain ⟨mem, hDone, hagree⟩ := hloc i
    rw [hi1, hi2] at hDone hagree
    refine ⟨mem, hDone, fun c hc => ?_⟩
    have hs := slot_span_sub (h := h) (c := c) (mem_lanes hm)
    unfold slotRead
    by_cases h1 : c < d.nchunks
    · simp only [h1, ite_true] at hs ⊢
      exact Mem.read_congr fun x hx => hagree x (Or.inr ⟨c, by omega, hs hx⟩)
    · simp only [h1, ite_false] at hs ⊢
      exact Mem.read_congr fun x hx => hagree x (Or.inr ⟨c, by omega, hs hx⟩)
  -- slot `0` and the slots `1 ..`: the value read in the final memory
  have slot0 : ∀ {h m : Nat}, h < d.nheads → m < d.dim → ∃ v,
      fin.read .f32 (d.out.ptr (stIdx d 0 h m : Int)).addr = some v ∧
        (if d.hasInit then ∃ a, init.read .f32 (d.initst.ptr (inIdx d 0 h m : Int)).addr = some a ∧
            FloatV.NaNEq a v
          else v = FloatV.ofPat 0) := by
    intro h m hh hm
    obtain ⟨mem, hDone, hr⟩ := key hh hm
    obtain ⟨v, hv, hz⟩ := hDone.1 m (mem_lanes hm)
    refine ⟨v, ?_, hz⟩
    have := hr 0 (by omega)
    rw [hv] at this
    simpa [slotRead, hn0] using this
  have slotC : ∀ {h m c : Nat}, h < d.nheads → m < d.dim → 1 ≤ c → c < d.nchunks → ∃ v,
      fin.read .f32 (d.out.ptr (stIdx d c h m : Int)).addr = some v ∧ SlotOk init d h m c v := by
    intro h m c hh hm hc1 hc2
    obtain ⟨mem, hDone, hr⟩ := key hh hm
    obtain ⟨v, hv, hq⟩ := hDone.2 c hc1 (by omega) m (mem_lanes hm)
    refine ⟨v, ?_, hq⟩
    have := hr c (by omega)
    rw [hv] at this
    simpa [slotRead, hc2] using this
  have slotF : ∀ {h m : Nat}, h < d.nheads → m < d.dim → ∃ v,
      fin.read .f32 (d.finalst.ptr (finIdx d h m : Int)).addr = some v ∧
        SlotOk init d h m d.nchunks v := by
    intro h m hh hm
    obtain ⟨mem, hDone, hr⟩ := key hh hm
    obtain ⟨v, hv, hq⟩ := hDone.2 d.nchunks (by omega) le_rfl m (mem_lanes hm)
    refine ⟨v, ?_, hq⟩
    have := hr d.nchunks le_rfl
    rw [hv] at this
    simpa [slotRead] using this
  -- the values read from `fin` at the outputs
  have outRead : ∀ c h m, c < d.nchunks → h < d.nheads → m < d.dim →
      fin.read .f32 (d.out.ptr (stIdx d c h m : Int)).addr = some (rdF fin d.out (stIdx d c h m)) := by
    intro c h m hc hh hm
    rcases Nat.eq_zero_or_pos c with rfl | hc1
    · obtain ⟨v, hv, -⟩ := slot0 hh hm
      rw [hv, rdF_of_read hv]
    · obtain ⟨v, hv, -⟩ := slotC hh hm hc1 hc
      rw [hv, rdF_of_read hv]
  have finRead : ∀ h m, h < d.nheads → m < d.dim →
      fin.read .f32 (d.finalst.ptr (finIdx d h m : Int)).addr = some (rdF fin d.finalst (finIdx d h m)) := by
    intro h m hh hm
    obtain ⟨v, hv, -⟩ := slotF hh hm
    rw [hv, rdF_of_read hv]
  have inRead : ∀ {b : Buf .f32} (hv : b.Valid init) (i : Nat), i < b.len →
      init.read .f32 (b.ptr (i : Int)).addr = some (rdF init b i) := by
    intro b hv i hi
    obtain ⟨v, hvv⟩ := read_exists hv hi
    rw [hvv, rdF_of_read hvv]
  refine ⟨vS init d, vD init d, vI init d, fun c h m => rdF fin d.out (stIdx d c h m),
    fun h m => rdF fin d.finalst (finIdx d h m), ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i0 i1 i2 h0 h1 h2
    exact inRead hvs _ (hd.states_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 h0 h1 h2
    exact inRead hvd _ (hd.dA_fits i0 i1 i2 h0 h1 h2)
  · intro hi i0 i1 i2 h0 h1 h2
    exact inRead (hvi hi) _ (hd.initst_fits hi i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 h0 h1 h2
    exact outRead i0 i1 i2 h0 h1 h2
  · intro i0 i1 h0 h1
    exact finRead i0 i1 h0 h1
  · refine ⟨?_, ?_, ?_⟩
    · intro h hh m hm
      obtain ⟨v, hv, hz⟩ := slot0 hh hm
      have e : rdF fin d.out (stIdx d 0 h m) = v := rdF_of_read hv
      show (if d.hasInit = true then FloatV.NaNEq (rdF fin d.out (stIdx d 0 h m)) (vI init d 0 h m)
        else FloatV.NaNEq (rdF fin d.out (stIdx d 0 h m)) (FloatV.ofRat (0 : ℚ) : F32))
      rw [e]
      by_cases hi : d.hasInit = true
      · rw [if_pos hi]
        rw [if_pos hi] at hz
        obtain ⟨a, ha, hn⟩ := hz
        have e2 : vI init d 0 h m = a := rdF_of_read ha
        rw [e2]
        exact hn.symm
      · rw [if_neg hi]
        rw [if_neg hi] at hz
        rw [hz, FloatV.ofRat_zero]
        exact FloatV.NaNEq.refl _
    · intro h hh m hm c hc1 hc2 hV
      obtain ⟨v, hv, hq⟩ := slotC hh hm hc1 hc2
      have e : rdF fin d.out (stIdx d c h m) = v := rdF_of_read hv
      obtain ⟨hf, hs, ht, hb⟩ := hq hV
      show ((rdF fin d.out (stIdx d c h m)).isFinite = true) ∧ _
      rw [e]
      exact ⟨hf, hf, hs, ht, hb⟩
    · intro h hh m hm hV
      obtain ⟨v, hv, hq⟩ := slotF hh hm
      have e : rdF fin d.finalst (finIdx d h m) = v := rdF_of_read hv
      obtain ⟨hf, hs, ht, hb⟩ := hq hV
      show ((rdF fin d.finalst (finIdx d h m)).isFinite = true) ∧ _
      rw [e]
      exact ⟨hf, hf, hs, ht, hb⟩
  · intro z hz
    refine hfr z fun i hzi => hz ?_
    exact Wp_sub (grid_h_lt i) hzi

end Claims.SsdStatePassing
