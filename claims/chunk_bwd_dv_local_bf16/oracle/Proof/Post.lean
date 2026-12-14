import Proof.Consts
import TVA.Proof
import Proof.Basic
import Proof.GeoCover
import Proof.GeoDisj

/-!
# The programs' results give the post-condition

Every token of every sequence and every value head is an enabled lane of some program
(`cover_exists`), and outside the written elements nothing changes.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- Program `r + nChunks · bh` is program `(r, bh)`. -/
theorem prog_index {d : Inst} {r bh : Nat} (hr : r < nChunks d) (hbh : bh < nRows d) :
    (r + nChunks d * bh) % nChunks d = r ∧ (r + nChunks d * bh) / nChunks d % nRows d = bh := by
  have hn : 0 < nChunks d := by omega
  refine ⟨?_, ?_⟩
  · rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]
  · rw [Nat.add_mul_div_left _ _ hn, Nat.div_eq_of_lt hr, Nat.zero_add, Nat.mod_eq_of_lt hbh]

/-- A sequence has at most `T` tokens. -/
theorem len_le_T {d : Inst} (V : Vv d) {n : Nat} (hn : n < nseq d) :
    hi d V.cu n - lo d V.cu n ≤ d.T := by
  cases hvv : d.varlen
  · rw [hi_false hvv, lo_false hvv]; omega
  · rw [nSeq_true hvv] at hn
    rw [hi_true hvv, lo_true hvv]
    have hT := V.tab hvv
    have h1 := cuAt_nonneg hT (n := n) (by omega)
    have h2 := cuAt_mono_le hT (a := n + 1) (b := d.N) (by omega) le_rfl
    have h3 := hT.2.2.1
    omega

/-- A program's written elements are elements the claim lists as written (`dvWrites`). -/
theorem wSet_subset_written {d : Inst} (hd : d.ok) (V : Vv d) {r bh : Nat}
    (hr : r < nChunks d) (hbh : bh < nRows d) : wSet d V r bh ⊆ dvWrites d V.cu := by
  rintro x ⟨l, e, hl, he, hev, rfl⟩
  have hn := nOf_lt hd V hr hbh
  have hp1 := lo_le_pos d V r bh l
  have hp2 := pos_lt_hi V hn he
  have hT := len_le_T V hn
  refine ⟨nOf d V r bh, pos d V r bh l - lo d V.cu (nOf d V r bh), hvOf d bh, e, hn, by omega,
    hvOf_lt hd bh, hev, by omega, ?_⟩
  rw [show lo d V.cu (nOf d V r bh) + (pos d V r bh l - lo d V.cu (nOf d V r bh)) = pos d V r bh l
    by omega, dvIdx_eq]
  rfl

/-- **A covered token's lane left its value.** Every token `p` of a sequence `n` and value head `hv`
is an enabled lane of some program; that program's result (`Q`) is what `fin` holds there. -/
theorem lane_result {d : Inst} (hd : d.ok) (V : Vv d) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m : Mem,
      Q d V (i % nChunks d) (i / nChunks d % nRows d) m ∧
        ∀ x ∈ R d (i % nChunks d) (i / nChunks d % nRows d) ∪
          W d V (i % nChunks d) (i / nChunks d % nRows d), fin x = m x)
    {n p hv e : Nat} (hn : n < nseq d) (hp1 : lo d V.cu n ≤ p) (hp2 : p < hi d V.cu n)
    (hhv : hv < d.HV) (he : e < d.V) :
    ∃ c : BF16, fin.read .bf16 (d.dv.ptr (dvIdx d p hv e : Int)).addr = some c ∧
      c.isFinite = true ∧
      |c.toReal - ref d V.q V.k V.g V.dO V.cu n p hv e| ≤ tol d V.q V.k V.g V.dO V.cu n p hv e := by
  obtain ⟨r, bh, l, hr, hbh, hl, hen, hn', hp', hh'⟩ := cover_exists hd V hn hp1 hp2 hhv
  have hlt : r + nChunks d * bh < (launch d).size := by
    rw [launch_size]
    have : r + nChunks d * bh < nChunks d * nRows d := by
      calc r + nChunks d * bh < nChunks d + nChunks d * bh := by omega
        _ = nChunks d * (bh + 1) := by ring
        _ ≤ nChunks d * nRows d := Nat.mul_le_mul_left _ hbh
    exact this
  obtain ⟨hi1, hi2⟩ := prog_index hr hbh
  obtain ⟨m, hQ, hagree⟩ := hloc ⟨r + nChunks d * bh, hlt⟩
  simp only [hi1, hi2] at hQ hagree
  obtain ⟨c, hread, hfin, herr⟩ := hQ l hl hen e he
  have hel : wEl d V r bh l e = oIdx d p hv e := by
    unfold wEl; rw [hp', hh']
  rw [hel] at hread
  rw [hn', hp', hh'] at herr
  refine ⟨c, ?_, hfin, herr⟩
  have hmem : oIdx d p hv e ∈ wSet d V r bh := ⟨l, e, hl, hen, he, hel.symm⟩
  rw [dvIdx_eq]
  unfold rdB at hread
  refine (Mem.read_congr (m₁ := fin) (m₂ := m) ?_).trans hread
  intro x hx
  exact hagree x (Or.inr (Buf.span_sub_elems d.dv hmem hx))

/-- The elements of `dv` are read `some` after the launch: an element a program writes holds
that program's value, and every other element is unchanged from `init`, where `dv` is valid. -/
theorem fin_read_some {d : Inst} (hd : d.ok) (V : Vv d) {init fin : Mem} (hdv : d.dv.Valid init)
    (hloc : ∀ i : Fin (launch d).size, ∃ m : Mem,
      Q d V (i % nChunks d) (i / nChunks d % nRows d) m ∧
        ∀ x ∈ R d (i % nChunks d) (i / nChunks d % nRows d) ∪
          W d V (i % nChunks d) (i / nChunks d % nRows d), fin x = m x)
    (hframe : ∀ z, z ∉ d.dv.elems (dvWrites d V.cu) → fin z = init z)
    {i0 i1 i2 : Nat} (h0 : i0 < d.B * d.T) (h1 : i1 < d.HV) (h2 : i2 < d.V) :
    ∃ c, fin.read .bf16 (d.dv.ptr (dvIdx d i0 i1 i2 : Int)).addr = some c := by
  by_cases hc : dvIdx d i0 i1 i2 ∈ dvWrites d V.cu
  · obtain ⟨n, q2, hv, c2, hn, -, hhv, hc2, hq2, hx⟩ := hc
    have hx' : oIdx d i0 i1 i2 = oIdx d (lo d V.cu n + q2) hv c2 := by
      rw [← dvIdx_eq, ← dvIdx_eq]; exact hx
    obtain ⟨ht, hh, he⟩ := oIdx_inj h1 hhv h2 hc2 hx'
    subst ht hh he
    obtain ⟨c, hcr, -⟩ := lane_result hd V hloc (p := lo d V.cu n + q2) hn (Nat.le_add_right _ _) (by omega) hhv h2
    exact ⟨c, hcr⟩
  · have hspan : ∀ x ∈ Mem.span .bf16 (d.dv.ptr (dvIdx d i0 i1 i2 : Int)).addr,
        x ∉ d.dv.elems (dvWrites d V.cu) := by
      rintro x hx ⟨j', hj', hx'⟩
      have : ((dvIdx d i0 i1 i2 : Nat) : Int) = (j' : Int) := by
        by_contra hne
        exact Set.disjoint_left.mp (d.dv.span_disjoint hne) hx hx'
      exact hc (by have := Int.ofNat.inj this; rw [this]; exact hj')
    have hag : ∀ x ∈ Mem.span .bf16 (d.dv.ptr (dvIdx d i0 i1 i2 : Int)).addr, fin x = init x :=
      fun x hx => hframe x (hspan x hx)
    obtain ⟨c, hcr⟩ := d.dv.read_some hdv (hd.dv_fits i0 i1 i2 h0 h1 h2)
    exact ⟨c, by rw [Mem.read_congr hag]; exact hcr⟩

/-- The finiteness the claim's `ref` and `tol` need holds on a covered token: the inputs it reads are
finite (`Assumes.vals_tok`). -/
theorem ok_facts {d : Inst} (hd : d.ok) (V : Vv d) {n p hv e : Nat} (hn : n < nseq d)
    (hp1 : lo d V.cu n ≤ p) (hp2 : p < hi d V.cu n) (hhv : hv < d.HV) (he : e < d.V) :
    ref_ok d V.q V.k V.g V.dO V.cu n p hv e ∧ tol_ok d V.q V.k V.g V.dO V.cu n p hv e := by
  have hsig : sig_ok d := hd.scale_ok.1.1
  have key : ∀ j, p ≤ j → j < cend d V.cu n p →
      kq_ok d V.q V.k p j hv ∧ wt_ok d V.g p j hv ∧ dov_ok d V.dO j hv e := by
    intro j hj1 hj2
    have hjhi : j < hi d V.cu n := lt_of_lt_of_le hj2 (min_le_right _ _)
    obtain ⟨⟨hA, hB⟩, hC⟩ := V.A.vals_tok n hn p hp1 hp2
    obtain ⟨⟨hA', hB'⟩, hC'⟩ := V.A.vals_tok n hn j (le_trans hp1 hj1) hjhi
    exact ⟨fun c hc => ⟨(hA _ (hk_lt_of hd hhv) c hc).2, (hA' _ (hk_lt_of hd hhv) c hc).1⟩,
      fun hG => ⟨hC' hG hv hhv, hC hG hv hhv⟩, (hB' hv hhv e he).1⟩
  refine ⟨fun j hj1 hj2 => ?_, fun j hj1 hj2 => ?_, fun j hj1 hj2 => ?_⟩
  · obtain ⟨h1, h2, h3⟩ := key j hj1 hj2
    exact ⟨⟨hsig, h1, h2⟩, h3⟩
  · obtain ⟨h1, h2, h3⟩ := key j hj1 hj2
    exact ⟨⟨hsig, h1, h2⟩, h3⟩
  · obtain ⟨h1, h2, h3⟩ := key j hj1 hj2
    exact ⟨⟨hsig, h1, h2⟩, h3⟩

/-- **The programs' results give `Post`**: each lane's program left its value, every other byte
is unchanged, and the coverage lemma says every token is some program's lane. The values `Post`
quantifies over are the initial ones (`V`, read by `hrd`) and, for `dv`, what `fin` holds. -/
theorem main_post {d : Inst} (hd : d.ok) (V : Vv d) {init fin : Mem} (hrd : Rd d init V)
    (hdv : d.dv.Valid init)
    (hloc : ∀ i : Fin (launch d).size, ∃ m : Mem,
      Q d V (i % nChunks d) (i / nChunks d % nRows d) m ∧
        ∀ x ∈ R d (i % nChunks d) (i / nChunks d % nRows d) ∪
          W d V (i % nChunks d) (i / nChunks d % nRows d), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size,
        x ∉ W d V (i % nChunks d) (i / nChunks d % nRows d)) → fin x = init x) :
    Post d init fin := by
  have hframe : ∀ z, z ∉ d.dv.elems (dvWrites d V.cu) → fin z = init z := by
    intro z hz
    refine hfr z fun i hzi => hz ?_
    have hs : (i : Nat) < nChunks d * nRows d := lt_of_lt_of_eq i.isLt (launch_size d)
    have hi : (i : Nat) % nChunks d < nChunks d :=
      Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by simp [h] at hs)
    have hj : (i : Nat) / nChunks d % nRows d < nRows d :=
      Nat.mod_lt _ (Nat.pos_of_ne_zero fun h => by simp [h] at hs)
    exact Buf.elems_mono d.dv (wSet_subset_written hd V hi hj) hzi
  have hrdv : ∀ i0 i1 i2, i0 < d.B * d.T → i1 < d.HV → i2 < d.V →
      fin.read .bf16 (d.dv.ptr (dvIdx d i0 i1 i2 : Int)).addr =
        some ((fin.read .bf16 (d.dv.ptr (dvIdx d i0 i1 i2 : Int)).addr).getD default) := by
    intro i0 i1 i2 h0 h1 h2
    obtain ⟨c, hc⟩ := fin_read_some hd V hdv hloc hframe h0 h1 h2
    rw [hc]; rfl
  refine ⟨V.q, V.k, V.g, V.dO,
    fun i0 i1 i2 => (fin.read .bf16 (d.dv.ptr (dvIdx d i0 i1 i2 : Int)).addr).getD default,
    V.cu, hrd.q, hrd.k, hrd.g, hrd.dO, hrdv, hrd.cu, ⟨?_⟩, hframe⟩
  intro n hn p hp1 hp2 hv hhv e he
  obtain ⟨c, hc, hfin, herr⟩ := lane_result hd V hloc hn hp1 hp2 hhv he
  obtain ⟨hrok, htok⟩ := ok_facts hd V hn hp1 hp2 hhv he
  simp only [hc, Option.getD_some]
  exact ⟨hfin, hfin, hrok, htok, herr⟩

end Claims.ChunkBwdDvLocal
