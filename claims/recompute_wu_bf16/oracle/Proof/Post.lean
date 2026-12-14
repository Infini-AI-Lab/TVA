import Proof.Cfg
import TVA.Proof
import Proof.Foot
import Proof.Ok

/-!
# The programs' results give `Post`

`post_of_Q`: a final memory that agrees with each program's memory on its footprint, and with
`init` where no program writes, satisfies `Post`: every token of every sequence is a row of some
program's chunk, and the cells it wrote are read back in the final memory.
-/

namespace Claims.RecomputeWU

open TVA

/-- A `u` cell read in the final memory is the one program's memory holds, as the final memory agrees with it on the footprint. -/
theorem cellU_transfer {d : Inst} {init m fin : Mem} {S : Set Int}
    (hagr : ∀ x ∈ S, fin x = m x) {n s0 len it h r c : Nat} (hc : c < d.V)
    (hr : r < 64) (hrow : it * 64 + r < len)
    (hS : d.u.elems (UE d s0 len it h) ⊆ S)
    (hcell : UCell d init m n (s0 + (it * 64 + r)) h c) :
    UCell d init fin n (s0 + (it * 64 + r)) h c := by
  obtain ⟨o, ho, hf, hb⟩ := hcell
  refine ⟨o, ?_, hf, hb⟩
  unfold bfAt at ho ⊢
  rw [Mem.read_congr (m₂ := m) fun x hx => hagr x (hS ?_)]
  · exact ho
  · exact d.u.span_sub_elems (S := UE d s0 len it h) (j := uIdx d (s0 + (it * 64 + r)) h c)
      ⟨r, c, hr, hrow, hc, by rw [Nat.add_assoc]⟩ hx

/-- A `w` cell read in the final memory is the one program's memory holds. -/
theorem cellW_transfer {d : Inst} {init m fin : Mem} {S : Set Int}
    (hagr : ∀ x ∈ S, fin x = m x) {n s0 len it h r c : Nat} (hc : c < d.K)
    (hr : r < 64) (hrow : it * 64 + r < len)
    (hS : d.w.elems (WE d s0 len it h) ⊆ S)
    (hcell : WCell d init m n (s0 + (it * 64 + r)) h c) :
    WCell d init fin n (s0 + (it * 64 + r)) h c := by
  obtain ⟨o, ho, hf, hb⟩ := hcell
  refine ⟨o, ?_, hf, hb⟩
  unfold bfAt at ho ⊢
  rw [Mem.read_congr (m₂ := m) fun x hx => hagr x (hS ?_)]
  · exact ho
  · exact d.w.span_sub_elems (S := WE d s0 len it h) (j := wIdx d (s0 + (it * 64 + r)) h c)
      ⟨r, c, hr, hrow, hc, by rw [Nat.add_assoc]⟩ hx

/-- Program `i`'s results, in a memory that agrees with its own on its footprint. -/
theorem cells_of {d : Inst} {init m fin : Mem} {i : Fin (launch d).size}
    (hQ : Qf d init i m) (hagr : ∀ x ∈ Wf d init i, fin x = m x) {r : Nat} (hr : r < 64)
    (hrow : itOf d init i * 64 + r < lenOf d init i) :
    (∀ c, c < d.V → UCell d init fin (nOf d init i)
      (s0Of d init i + (itOf d init i * 64 + r)) (hOf d i) c) ∧
    (∀ c, c < d.K → WCell d init fin (nOf d init i)
      (s0Of d init i + (itOf d init i * 64 + r)) (hOf d i) c) := by
  obtain ⟨-, -, hQ⟩ := hQ
  obtain ⟨hu, hw⟩ := hQ r hr hrow
  exact ⟨fun c hc => cellU_transfer hagr hc hr hrow
      (fun x hx => Or.inl hx) (hu c hc),
    fun c hc => cellW_transfer hagr hc hr hrow (fun x hx => Or.inr hx) (hw c hc)⟩


/-- A program's footprint lies in the elements of `u` and `w` that make up the tensors. -/
theorem Wf_sub {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (i : Fin (launch d).size) :
    Wf d init i ⊆ d.w.elems (wElems d) ∪ d.u.elems (uElems d) := by
  have hs := (geo' hd hpre i).2
  have hh := hOf_lt hd i
  intro x hx
  rcases hx with hx | hx
  · exact Or.inr (d.u.elems_mono (UE_sub hs hh) hx)
  · exact Or.inl (d.w.elems_mono (WE_sub hs hh) hx)

/-- **The final memory holds both outputs**: every byte of `u` and `w` is present. -/
theorem valid_fin {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Qf d init i m ∧ ∀ x ∈ Rall d ∪ Wf d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wf d init i) → fin x = init x) :
    d.u.Valid fin ∧ d.w.Valid fin := by
  refine ⟨⟨hpre.uv.1, hpre.uv.2.1, hpre.uv.2.2.1, fun x hx => ?_⟩,
    ⟨hpre.wv.1, hpre.wv.2.1, hpre.wv.2.2.1, fun x hx => ?_⟩⟩
  · by_cases hw : ∃ i : Fin (launch d).size, x ∈ Wf d init i
    · obtain ⟨i, hi⟩ := hw
      obtain ⟨m, hQ, hagr⟩ := hloc i
      rw [hagr x (Or.inr hi)]
      exact hQ.1.2.2.2 x hx
    · push_neg at hw
      rw [hfr x hw]
      exact hpre.uv.2.2.2 x hx
  · by_cases hw : ∃ i : Fin (launch d).size, x ∈ Wf d init i
    · obtain ⟨i, hi⟩ := hw
      obtain ⟨m, hQ, hagr⟩ := hloc i
      rw [hagr x (Or.inr hi)]
      exact hQ.2.1.2.2.2 x hx
    · push_neg at hw
      rw [hfr x hw]
      exact hpre.wv.2.2.2 x hx

/-- **Every cell of every token of every sequence**, in the final memory. -/
theorem cells_fin {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Qf d init i m ∧ ∀ x ∈ Rall d ∪ Wf d init i, fin x = m x)
    {n : Nat} (hn : n < nseq d) {p : Nat} (hlo : lo d (cuF d init) n ≤ p)
    (hhi : p < hi d (cuF d init) n) {h : Nat} (hh : h < d.HV) :
    (∀ c, c < d.V → UCell d init fin n p h c) ∧ (∀ c, c < d.K → WCell d init fin n p h c) := by
  by_cases hv : d.isVarlen = true
  · -- packed
    have hn' : n < d.N := by simpa [nseq, hv] using hn
    have hlo' : cuN d init n ≤ p := by simpa [lo, hv, cuN] using hlo
    have hhi' : p < cuN d init (n + 1) := by simpa [hi, hv, cuN] using hhi
    have hlen : seqLen d init n = cuN d init (n + 1) - cuN d init n := rfl
    obtain ⟨q, hqN, hqs, hqc⟩ := hpre.ci_all hv n ((p - cuN d init n) / 64) hn'
      (by omega)
    have hg : g0 d = d.NT := g0_varlen hv
    have hB := hd.varlen_b hv
    have hq : q < g0 d := by rw [hg]; exact hqN
    have hbh : h < d.B * d.HV := by rw [hB]; simpa using hh
    have hg0 : 0 < g0 d := by omega
    let i : Fin (launch d).size := ⟨q + g0 d * h, by
      rw [launch_size_eq]
      have : q + g0 d * h < g0 d * (d.B * d.HV) := by nlinarith
      omega⟩
    have e0 : p0Of d i = q := by
      unfold p0Of
      show (q + g0 d * h) % g0 d = _
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hq]
    have e1 : bhOf d i = h := by
      unfold bhOf
      show (q + g0 d * h) / g0 d % (d.B * d.HV) = _
      rw [Nat.add_mul_div_left _ _ hg0, Nat.div_eq_of_lt hq, zero_add, Nat.mod_eq_of_lt hbh]
    have eh : hOf d i = h := by unfold hOf; rw [e1, Nat.mod_eq_of_lt hh]
    have eit : itOf d init i = (p - cuN d init n) / 64 := by simp [itOf, hv, e0, hqc]
    have es0 : s0Of d init i = cuN d init n := by simp [s0Of, hv, e0, hqs]
    have elen : lenOf d init i = seqLen d init n := by simp [lenOf, hv, e0, hqs]
    have eno : nOf d init i = n := by simp [nOf, hv, e0, hqs]
    obtain ⟨m, hQ, hagr⟩ := hloc i
    have := cells_of hQ (fun x hx => hagr x (Or.inr hx)) (r := (p - cuN d init n) % 64)
      (Nat.mod_lt _ (by norm_num)) (by rw [eit, elen]; omega)
    rw [eit, es0, eh, eno] at this
    have et : cuN d init n + ((p - cuN d init n) / 64 * 64 + (p - cuN d init n) % 64) = p := by
      omega
    rw [et] at this
    exact this
  · -- padded
    have hv' : d.isVarlen = false := by simpa using hv
    have hn' : n < d.B := by simpa [nseq, hv'] using hn
    have hlo' : n * d.T ≤ p := by simpa [lo, hv'] using hlo
    have hhi' : p < n * d.T + d.T := by simpa [hi, hv'] using hhi
    have hT : 0 < d.T := by omega
    have hg : 0 < g0 d := by
      rw [g0_padded hv']; omega
    have hq : (p - n * d.T) / 64 < g0 d := by rw [g0_padded hv']; omega
    have hbh : n * d.HV + h < d.B * d.HV := by nlinarith
    let i : Fin (launch d).size := ⟨(p - n * d.T) / 64 + g0 d * (n * d.HV + h), by
      rw [launch_size_eq]
      have : (p - n * d.T) / 64 + g0 d * (n * d.HV + h) < g0 d * (d.B * d.HV) := by nlinarith
      omega⟩
    have e0 : p0Of d i = (p - n * d.T) / 64 := by
      unfold p0Of
      show ((p - n * d.T) / 64 + g0 d * (n * d.HV + h)) % g0 d = _
      rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hq]
    have e1 : bhOf d i = n * d.HV + h := by
      unfold bhOf
      show ((p - n * d.T) / 64 + g0 d * (n * d.HV + h)) / g0 d % (d.B * d.HV) = _
      rw [Nat.add_mul_div_left _ _ hg, Nat.div_eq_of_lt hq, zero_add, Nat.mod_eq_of_lt hbh]
    have eh : hOf d i = h := by
      unfold hOf; rw [e1]
      rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh]
    have eb : bOf d i = n := by
      unfold bOf; rw [e1, Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hh,
        zero_add]
    have eit : itOf d init i = (p - n * d.T) / 64 := by simp [itOf, hv', e0]
    have es0 : s0Of d init i = n * d.T := by simp [s0Of, hv', eb]
    have elen : lenOf d init i = d.T := by simp [lenOf, hv']
    have eno : nOf d init i = n := by simp [nOf, hv', eb]
    obtain ⟨m, hQ, hagr⟩ := hloc i
    have := cells_of hQ (fun x hx => hagr x (Or.inr hx)) (r := (p - n * d.T) % 64)
      (Nat.mod_lt _ (by norm_num)) (by rw [eit, elen]; omega)
    rw [eit, es0, eh, eno] at this
    have et : n * d.T + ((p - n * d.T) / 64 * 64 + (p - n * d.T) % 64) = p := by omega
    rw [et] at this
    exact this

/-- **The programs' results give `Post`.** -/
theorem post_of_Q {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Qf d init i m ∧ ∀ x ∈ Rall d ∪ Wf d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wf d init i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨hVu, hVw⟩ := valid_fin hd hpre hloc hfr
  have hu_read : ∀ f h c, f < d.B * d.T → h < d.HV → c < d.V →
      fin.read .bf16 (d.u.ptr (uIdx d f h c)).addr = some (bfV d.u fin (uIdx d f h c)) := by
    intro f h c hf hh hc
    have hlt : uIdx d f h c < d.u.len := by
      rw [uIdx_eq]
      exact lt_of_lt_of_le (idx_lt (n := nTok d) hf hh hc) hd.u_len
    obtain ⟨x, hx⟩ := d.u.read_some hVu hlt
    have : bfV d.u fin (uIdx d f h c) = x := bfV_of hx
    rw [this]; exact hx
  have hw_read : ∀ f h c, f < d.B * d.T → h < d.HV → c < d.K →
      fin.read .bf16 (d.w.ptr (wIdx d f h c)).addr = some (bfV d.w fin (wIdx d f h c)) := by
    intro f h c hf hh hc
    have hlt : wIdx d f h c < d.w.len := by
      rw [wIdx_eq]
      exact lt_of_lt_of_le (idx_lt (n := nTok d) hf hh hc) hd.w_len
    obtain ⟨x, hx⟩ := d.w.read_some hVw hlt
    have : bfV d.w fin (wIdx d f h c) = x := bfV_of hx
    rw [this]; exact hx
  refine ⟨kF d init, vF d init, betaF d init, AF d init, gF d init,
    fun f h c => bfV d.w fin (wIdx d f h c), fun f h c => bfV d.u fin (uIdx d f h c), cuF d init,
    fun f h c hf hh hc => hpre.k_read hf hh hc, fun f h c hf hh hc => hpre.v_read hf hh hc,
    fun f h hf hh => hpre.beta_read hf hh, fun f h j hf hh hj => hpre.A_read hf hh hj,
    fun f h hf hh => hpre.g_read hf hh,
    fun f h c hf hh hc => hw_read f h c hf hh hc, fun f h c hf hh hc => hu_read f h c hf hh hc,
    fun hv i hi => hpre.cu_read hv hi, ⟨?_, ?_⟩, fun z hz => hfr z fun i hzi => hz (Wf_sub hd hpre i hzi)⟩
  · intro n hn p hlo hhi h hh c hc
    obtain ⟨o, ho, hf, hb⟩ := (cells_fin hd hpre hloc hn hlo hhi hh).1 c hc
    have hv : bfV d.u fin (uIdx d p h c) = o := bfV_of ho
    show (bfV d.u fin (uIdx d p h c)).isFinite = true ∧ _
    rw [hv]
    exact ⟨hf, hf, uRef_ok_of hd hpre hn hhi hh hc, ⟨uRef_ok_of hd hpre hn hhi hh hc,
      uMag_ok_of hd hpre hn hhi hh hc⟩, hb⟩
  · intro n hn p hlo hhi h hh c hc
    obtain ⟨o, ho, hf, hb⟩ := (cells_fin hd hpre hloc hn hlo hhi hh).2 c hc
    have hv : bfV d.w fin (wIdx d p h c) = o := bfV_of ho
    show (bfV d.w fin (wIdx d p h c)).isFinite = true ∧ _
    rw [hv]
    exact ⟨hf, hf, wRef_ok_of hd hpre hn hhi hh hc, ⟨wMag_ok_of hd hpre hn hhi hh hc,
      wFloor_ok_of hd hpre hn hhi hh hc⟩, hb⟩

end Claims.RecomputeWU
