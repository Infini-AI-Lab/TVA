import Proof.Post

/-!
# The proof of `paged_attention_f16`

Program `(s, h)` of the grid reads the query row `q[s, h, :]`, `seq_lens[s]`, the block-table
entries it visits and the cache elements of the sequence's tokens, and writes `out[s, h, :]`.

1. `Proof.Num`, `Proof.Final`: the accuracy of the online softmax in real numbers. The state `l` and
   each component of `acc` follow the exact sums at the running maximum up to a relative error
   `Fc` that grows by `(1 + e1 + γ·Δμ)` per page (`col_step`); the end of the loop gives the
   claim's tolerance (`final_core`).
2. `Proof.Flt1`, `Proof.Flt2`: each float operation of a page, from the device facts and the float
   kit (`scores_row`, `max_new`, `alpha_ok`, `lane_ok`, `lsum_block`, `acc_block`, ...).
3. `Proof.Stage`, `Proof.Stages`: one page's values, in numbers (`scores_stage`,
   `weights_stage`, `lcol_stage`, `acol_stage`).
4. `Proof.Trip`: one page of the loop is safe and keeps the invariant `Inv`.
5. `Proof.Out`, `Proof.Prog`: the division, the rounding, the store; one program `(s, h)` is `Safe`
   with footprints `R` and `W` and leaves `Q`.
6. Here: the footprints of different programs are disjoint, and the programs' results give `Post`.
-/
namespace Claims.PagedAttention

open TVA

/-- The sequence of program `i`: the grid's axis 0. -/
def sOf (d : Inst) (i : Nat) : Nat := i % d.num_seqs

/-- The head of program `i`: the grid's axis 1. -/
def hOf (d : Inst) (i : Nat) : Nat := i / d.num_seqs % d.num_heads

/-- The launch has `num_seqs · num_heads` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.num_seqs * d.num_heads := by
  simp [Launch.size, launch]

/-- Program `i` has `program_id(0) = sOf d i`. -/
theorem ctx_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = sOf d i := by
  simp [Launch.ctx, launch, sOf]

/-- Program `i` has `program_id(1) = hOf d i`. -/
theorem ctx_pid1 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 1 = hOf d i := by
  simp [Launch.ctx, launch, hOf]

/-- A program's sequence is below `num_seqs`. -/
theorem sOf_lt (d : Inst) {i : Nat} (hi : i < d.num_seqs * d.num_heads) : sOf d i < d.num_seqs := by
  have : 0 < d.num_seqs := by
    rcases Nat.eq_zero_or_pos d.num_seqs with h | h
    · rw [h] at hi; simp at hi
    · exact h
  exact Nat.mod_lt _ this

/-- A program's head is below `num_heads`. -/
theorem hOf_lt (d : Inst) {i : Nat} (hi : i < d.num_seqs * d.num_heads) : hOf d i < d.num_heads := by
  have : 0 < d.num_heads := by
    rcases Nat.eq_zero_or_pos d.num_heads with h | h
    · rw [h] at hi; simp at hi
    · exact h
  exact Nat.mod_lt _ this

/-- A program is determined by its sequence and head. -/
theorem idx_inj (d : Inst) {i j : Nat} (hi : i < d.num_seqs * d.num_heads)
    (hj : j < d.num_seqs * d.num_heads) (hs : sOf d i = sOf d j) (hh : hOf d i = hOf d j) : i = j := by
  have hS : 0 < d.num_seqs := by
    rcases Nat.eq_zero_or_pos d.num_seqs with h | h
    · rw [h] at hi; simp at hi
    · exact h
  have h1 : i / d.num_seqs < d.num_heads := (Nat.div_lt_iff_lt_mul hS).mpr (by rwa [mul_comm] at hi)
  have h2 : j / d.num_seqs < d.num_heads := (Nat.div_lt_iff_lt_mul hS).mpr (by rwa [mul_comm] at hj)
  unfold hOf at hh
  rw [Nat.mod_eq_of_lt h1, Nat.mod_eq_of_lt h2] at hh
  unfold sOf at hs
  have e1 := Nat.div_add_mod i d.num_seqs
  have e2 := Nat.div_add_mod j d.num_seqs
  rw [hh, hs] at e1
  omega

/-- Program `(s, h)`'s reads are among the elements of the tensors. -/
theorem R_sub {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {s h : Nat} (hs : s < d.num_seqs)
    (hh : h < d.num_heads) :
    (qSet d s h ⊆ qElems d) ∧ ({s} ⊆ seq_lensElems d) ∧ (btSet d init s ⊆ block_tablesElems d) ∧
      (tokSet d init s h ⊆ k_cacheElems d) ∧ (tokSet d init s h ⊆ v_cacheElems d) := by
  obtain ⟨n, hn_read, hn0, hn_le, hn22, hbt⟩ := seqFacts_of_pre hpre hs
  have hnl : seqLenM d init s = n.toInt.toNat := by unfold seqLenM val32; rw [hn_read]
  have hP0 : 0 < d.PAGE_SIZE := by obtain ⟨b, hb, he⟩ := hd.page_size'; rw [he]; positivity
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rintro _ ⟨e, he, rfl⟩
    exact ⟨s, h, e, hs, hh, he, rfl⟩
  · rintro j (rfl : j = s)
    exact ⟨j, hs, rfl⟩
  · rintro _ ⟨j, hj, rfl⟩
    have : j < d.max_pages := by
      have h1 : j * d.PAGE_SIZE < d.max_pages * d.PAGE_SIZE := by
        rw [hnl] at hj; exact lt_of_lt_of_le hj (Int.toNat_le.mpr hn_le)
      exact Nat.lt_of_mul_lt_mul_right h1
    exact ⟨s, j, hs, this, rfl⟩
  all_goals
    rintro _ ⟨t, e, ht, he, rfl⟩
    have hgk := hgk hd hpre hh
    have htP : t / d.PAGE_SIZE * d.PAGE_SIZE < seqLenM d init s :=
      lt_of_le_of_lt (Nat.div_mul_le_self _ _) ht
    obtain ⟨b, hb_read, hb0, hbN⟩ := hbt (t / d.PAGE_SIZE) (by rw [hnl] at htP; omega)
    have hpg : pageOfM d init s t < d.num_pages := by
      have h1 : b.toInt.toNat < d.num_pages := by omega
      unfold pageOfM val32; rw [hb_read]; exact h1
    have hr : t % d.PAGE_SIZE < d.PAGE_SIZE := Nat.mod_lt _ hP0
    exact ⟨_, _, _, _, hpg, hr, hgk, he, rfl⟩

/-- The elements of `out` a program writes are among those of the tensor. -/
theorem W_sub {d : Inst} {s h : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) : oSet d s h ⊆ outElems d := by
  rintro _ ⟨e, he, rfl⟩
  exact ⟨s, h, e, hs, hh, he, rfl⟩

/-- The written row is disjoint from every program's reads. -/
theorem W_disj_R {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {s h s' h' : Nat}
    (hs : s < d.num_seqs) (hh : h < d.num_heads) (hs' : s' < d.num_seqs) (hh' : h' < d.num_heads) :
    Disjoint (W d s h) (R d init s' h') := by
  obtain ⟨hq, hsl, hbt, hk, hv⟩ := R_sub hd hpre hs' hh'
  have hW : W d s h ⊆ d.out.elems (outElems d) := d.out.elems_mono (W_sub hs hh)
  unfold R
  refine Disjoint.union_right (Disjoint.union_right (Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_) ?_) ?_
  · exact (hd.out_q_disj).mono hW (d.q.elems_mono hq)
  · exact (hd.out_seq_lens_disj).mono hW (d.seq_lens.elems_mono hsl)
  · exact (hd.out_block_tables_disj).mono hW (d.block_tables.elems_mono hbt)
  · exact (hd.out_k_cache_disj).mono hW (d.k_cache.elems_mono hk)
  · exact (hd.out_v_cache_disj).mono hW (d.v_cache.elems_mono hv)

/-- Different programs write different rows. -/
theorem W_disj_W {d : Inst} (hd : d.ok) {s h s' h' : Nat} (hs : s < d.num_seqs)
    (hh : h < d.num_heads) (hs' : s' < d.num_seqs) (hh' : h' < d.num_heads)
    (hne : ¬ (s = s' ∧ h = h')) : Disjoint (W d s h) (W d s' h') := by
  refine d.out.elems_disjoint ?_
  rw [Set.disjoint_left]
  rintro _ ⟨e, he, rfl⟩ ⟨e', he', hee⟩
  have := hd.out_inj s' h' e' s h e hs' hh' he' hs hh he hee.symm
  exact hne ⟨this.1.symm, this.2.1.symm⟩

/-- **The claim.** Each program `(s, h)` is safe (`safe_program`); different programs write
different rows and no program writes what any reads; and the stored rows give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsize := launch_size d
  have hvalid : (launch d).Valid := by
    refine ⟨?_, ?_, ?_, ?_, rfl, rfl, rfl, hd.blocks⟩
    · simpa [launch] using hd.grid_x
    · simpa [launch] using hd.grid_y
    · simp [launch]
    · rw [hsize]; exact hd.grid_lt
  refine correct_of_safe (fun i => R d init (sOf d i) (hOf d i)) (fun i => W d (sOf d i) (hOf d i))
    (fun i m => Q d init (sOf d i) (hOf d i) m) hvalid (fun i => ?_) ?_ ?_ ?_
  · -- program `i`
    have hi : (i : Nat) < d.num_seqs * d.num_heads := by rw [← hsize]; exact i.isLt
    exact safe_program hd hP hpre (sOf_lt d hi) (hOf_lt d hi) _ (ctx_pid0 d i) (ctx_pid1 d i)
  · -- no program writes what another reads or writes
    intro i j hij
    have hi : (i : Nat) < d.num_seqs * d.num_heads := by rw [← hsize]; exact i.isLt
    have hj : (j : Nat) < d.num_seqs * d.num_heads := by rw [← hsize]; exact j.isLt
    refine Disjoint.union_right (W_disj_R hd hpre (sOf_lt d hi) (hOf_lt d hi) (sOf_lt d hj) (hOf_lt d hj))
      (W_disj_W hd (sOf_lt d hi) (hOf_lt d hi) (sOf_lt d hj) (hOf_lt d hj) fun h' => ?_)
    exact hij (Fin.ext (idx_inj d hi hj h'.1 h'.2))
  · -- no program reads what it writes
    intro i
    have hi : (i : Nat) < d.num_seqs * d.num_heads := by rw [← hsize]; exact i.isLt
    exact (W_disj_R hd hpre (sOf_lt d hi) (hOf_lt d hi) (sOf_lt d hi) (hOf_lt d hi)).symm
  · -- the programs' results give `Post`
    intro fin hloc hfr
    -- program `(s, h)`'s row, as the memory `fin` holds it
    have hrow : ∀ s h, s < d.num_seqs → h < d.num_heads → Q d init s h fin := by
      intro s h hs hh
      have hi : s + d.num_seqs * h < d.num_seqs * d.num_heads := by
        have : s + d.num_seqs * h < d.num_seqs * (h + 1) := by rw [Nat.mul_succ]; omega
        exact lt_of_lt_of_le this (Nat.mul_le_mul_left _ hh)
      have hs' : sOf d (s + d.num_seqs * h) = s := by
        unfold sOf; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]
      have hh' : hOf d (s + d.num_seqs * h) = h := by
        unfold hOf
        rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hs, zero_add, Nat.mod_eq_of_lt hh]
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨s + d.num_seqs * h, by rw [hsize]; exact hi⟩
      rw [hs', hh'] at hQ hagree
      intro e he
      obtain ⟨c, hc, hbd⟩ := hQ e he
      refine ⟨c, ?_, hbd⟩
      rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.out.span_sub_elems (S := oSet d s h)
        (j := outIdx d s h e) ⟨e, he, rfl⟩ hx))]
      exact hc
    obtain ⟨hvq, hvk, hvv, hvb, hvl, hvo, -⟩ := id hpre
    refine ⟨qv d init, kcv d init, vcv d init, btv d init, slv d init, fun s h e => pf16 fin d.out (outIdx d s h e),
      fun i0 i1 i2 h0 h1 h2 => q_read hd hpre h0 h1 h2, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro p r g e hp hr hg he
      obtain ⟨x, hx⟩ := Buf.read_some d.k_cache hvk (hd.k_cache_fits p r g e hp hr hg he)
      exact read16 ⟨x, hx⟩
    · intro p r g e hp hr hg he
      obtain ⟨x, hx⟩ := Buf.read_some d.v_cache hvv (hd.v_cache_fits p r g e hp hr hg he)
      exact read16 ⟨x, hx⟩
    · intro i0 i1 h0 h1
      obtain ⟨x, hx⟩ := Buf.read_some d.block_tables hvb (hd.block_tables_fits i0 i1 h0 h1)
      exact read32 ⟨x, hx⟩
    · intro i0 h0
      obtain ⟨x, hx⟩ := Buf.read_some d.seq_lens hvl (hd.seq_lens_fits i0 h0)
      exact read32 ⟨x, hx⟩
    · intro s h e hs hh he
      obtain ⟨c, hc, -⟩ := hrow s h hs hh e he
      exact read16 ⟨c, hc⟩
    · refine ⟨fun s hs h hh e he hSV => ?_⟩
      have hSM := seqVals_mem hd hpre hs hh hSV
      obtain ⟨c, hc, hq⟩ := hrow s h hs hh e he
      have hov : pf16 fin d.out (outIdx d s h e) = c := by
        simp only [pf16]; rw [show ((outIdx d s h e : Nat) : Int) = (outIdx d s h e : Int) from rfl, hc]; rfl
      rw [hov]
      obtain ⟨hcf, hb⟩ := hq hSM
      have hnl := seqLen_eq hd hpre hs
      refine ⟨hcf, fun X hX hXk => ?_⟩
      have hXk' : ∀ t, t < seqLenM d init s → (sigma d : ℝ) * (scoreAbsM d init s h t : ℝ) ≤ X := by
        intro t ht
        have := (hXk t (by rw [hnl]; exact ht)).2.2
        rw [scoreAbs_eq hd hpre hs hh ht, scale_real hd hpre] at this
        exact this
      have hX' : X ≤ 2 ^ 10 := by norm_num at hX ⊢; exact hX
      have hbound := hb X hX' hXk'
      -- the finiteness the generated statement carries
      have hSV' := hSV
      obtain ⟨⟨⟨h1, hqf⟩, hkv⟩, hsc⟩ := hSV'
      have hscf : d.scale.isFinite = true := (hsc 0 (by omega)).1
      have hw : ∀ t, t < seqLen d (slv d init) s → weight_ok d (qv d init) (kcv d init) (btv d init) s h t :=
        fun t ht => ⟨hscf, fun e he => ⟨hqf e he, (hkv t ht e he).1.1⟩⟩
      refine ⟨hcf, ⟨fun t ht => ⟨hw t ht, (hkv t ht e he).1.2⟩, hw⟩, ⟨fun t ht => ⟨hw t ht, (hkv t ht e he).1.2⟩, hw⟩, ?_⟩
      rw [attnRef_eq hd hpre hs hh he, attnAbs_eq hd hpre hs hh he, tolA_eq hd hpre hs X]
      have e11 : ((2 : ℝ) ^ (-11 : ℤ)) = 1 / 2 ^ 11 := by norm_num
      have e24 : ((2 : ℝ) ^ (-24 : ℤ)) = 1 / 2 ^ 24 := by norm_num
      rw [e11, e24]
      exact hbound
    · intro z hz
      refine hfr z fun i hzi => hz ?_
      have hi : (i : Nat) < d.num_seqs * d.num_heads := by rw [← hsize]; exact i.isLt
      refine d.out.elems_mono (fun x hx => ?_) hzi
      obtain ⟨e, he, rfl⟩ := hx
      exact ⟨sOf d i, hOf d i, e, sOf_lt d hi, hOf_lt d hi, he, rfl⟩

end Claims.PagedAttention
