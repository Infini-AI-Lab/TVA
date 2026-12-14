import Proof.Bounds

/-!
# What the walk uses of `Pre`

The generated `Pre` gives the twelve validities and the values of `seq_idx`, `chunk_indices`,
`chunk_offsets` and `cb` as functions, with the `Assumes`. The walk reads these buffers, so it
needs them as facts about the memory: the metadata read as the host's constants (`MetaOk`), and
`cb` read as a finite zero across requests (`CbZero`).
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- With initial states, the metadata the kernel reads. -/
theorem meta_of_pre {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) : MetaOk d init := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, seq_idx, ci, co, cb, hrs, hrc, hro, hrcb, hA⟩ := hpre
  refine ⟨fun t ht => ?_, fun hI k hk => ?_, fun hI k hk => ?_⟩
  · have := hrs t ht
    have e : seq_idx t = IntV.ofNat (reqOf d t) := by
      apply IntV.ext_toInt
      rw [hA.seq_ok t ht, IntV.I32.toInt_ofNat (reqOf_lt hd t)]
    rw [e] at this; exact this
  · have := hrc hI k hk
    have e1 := hA.idx_ok hI k hk
    obtain ⟨r, hr, h1, h2⟩ : ∃ r, r < d.nreq ∧ sBeg d r ≤ k ∧ k < sBeg d (r + 1) := by
      refine geom_exists_meta_req hd ?_
      have hnm : d.nmeta = hostN d := by rw [hd.nmeta_eq]; simp [hI]
      rw [← geom_hostN hd, ← hnm]; exact hk
    have e2 := hostIdx_int hd hr h1 h2
    have hle : pcount d r ≤ k := le_trans (pcount_le d r) h1
    have hlc31 := (meta_lt hd hk).1
    have hnn : hostIdx d k = (k : ℤ) - pcount d r := by
      unfold hostIdx; rw [e2]; omega
    have e : ci k = IntV.ofNat (hostIdx d k) := by
      apply IntV.ext_toInt
      have hlt : hostIdx d k < 2 ^ 31 := by simpa [lc, hI] using hlc31
      rw [e1, IntV.I32.toInt_ofNat hlt, e2]; omega
    rw [e] at this; exact this
  · have := hro hI k hk
    have e1 := hA.offs_ok hI k hk
    have hlo31 := (meta_lt hd hk).2
    have e : co k = IntV.ofNat (hostOff d k) := by
      apply IntV.ext_toInt
      have hlt : hostOff d k < 2 ^ 31 := by simpa [lo, hI] using hlo31
      rw [e1, IntV.I32.toInt_ofNat hlt]; rfl
    rw [e] at this; exact this

/-- Without initial states, `cb` is a finite zero across requests. -/
theorem cbzero_of_pre {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) : CbZero d init := by
  obtain ⟨-, -, -, -, -, -, -, -, -, -, -, -, seq_idx, ci, co, cb, hrs, hrc, hro, hrcb, hA⟩ := hpre
  intro hI t s g ht hs1 hs2 hne hg
  have hcs := geom_cs_pos hd
  have hI' : ¬ (d.hasInit = true) := by simp [hI]
  have hz := hA.cb_zero hI' t ht s (by omega) g hg hs1 hs2 hne
  have hlt1 : t / d.chunk < d.nc := (geom_lt_nc hd hcs).2 (by
    have := Nat.div_mul_le_self t d.chunk; omega)
  have hlt2 : t % d.chunk < d.chunk := Nat.mod_lt _ hcs
  have hlt3 : s - t / d.chunk * d.chunk < d.chunk := by
    have := Nat.div_add_mod t d.chunk
    rw [Nat.mul_comm] at this; omega
  have hr := hrcb (t / d.chunk) g (t % d.chunk) (s - t / d.chunk * d.chunk) hlt1 hg hlt2 hlt3
  refine ⟨cb (t / d.chunk) g (t % d.chunk) (Int.toNat ((s : ℤ) - ((t / d.chunk * d.chunk : ℕ) : ℤ))), ?_, hz.1, ?_⟩
  · have e : Int.toNat ((s : ℤ) - ((t / d.chunk * d.chunk : ℕ) : ℤ)) = s - t / d.chunk * d.chunk := by omega
    rw [e, cbIdx_gen]; exact hr
  · have := hz.2
    rw [FloatV.toReal_eq] at this
    exact_mod_cast this

end Claims.SsdChunkScan.Pf
