import Proof.Program
import Proof.Pre

section
/-!
# The proof of `prefill_attn_varlen_bf16`

Program `i` of the grid owns the tile `tile d init (bOf i) (hOf i) (mOf i)` of `o`: the rows of
query block `mOf` of sequence `bOf`, head `hOf`. Distinct programs own distinct triples, and
distinct triples own disjoint tiles (the sequences are packed, `o`'s elements are distinct), so
the footprints are disjoint and `correct_of_safe` composes `safe_program` over the grid.
-/

namespace Claims.PrefillAttnVarlen

open TVA

/-! ## The sequences -/

/-- A sequence of a packed batch lies inside the tokens and within `max_input_len`. -/
theorem seq_bounds {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat}
    (hb : b < d.batch) :
    startOf d init b + lenOf d init b ≤ d.total ∧ lenOf d init b ≤ d.maxLen :=
  ⟨seq_le hd hpre hb, lenOf_le hd hpre hb⟩

/-- Different query rows of different sequences, or of one sequence, are different tokens. -/
theorem token_inj {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b b' p p' : Nat}
    (hb : b < d.batch) (hb' : b' < d.batch) (hp : p < lenOf d init b) (hp' : p' < lenOf d init b')
    (heq : startOf d init b + p = startOf d init b' + p') : b = b' ∧ p = p' := by
  by_cases hbb : b = b'
  · subst hbb; exact ⟨rfl, by omega⟩
  · have hl : 0 < lenOf d init b := by omega
    have hl' : 0 < lenOf d init b' := by omega
    have := (assumes_of_pre hd hpre).seq_disj b hb b' hb' ⟨⟨hbb, hl⟩, hl'⟩
    unfold startOf lenOf at *
    omega

/-! ## The grid -/

/-- A program of the grid is determined by its triple `(bOf, hOf, mOf)`. -/
theorem grid_inj {d : Inst} {i j : Nat} (hb : bOf d i = bOf d j) (hh : hOf d i = hOf d j)
    (hm : mOf d i = mOf d j) : i = j := by
  simp only [bOf, hOf, mOf] at hb hh hm
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at hm
  have hq : i / d.batch = j / d.batch :=
    calc i / d.batch = i / d.batch % d.H + d.H * (i / d.batch / d.H) := (Nat.mod_add_div _ _).symm
      _ = j / d.batch % d.H + d.H * (j / d.batch / d.H) := by rw [hh, hm]
      _ = j / d.batch := Nat.mod_add_div _ _
  calc i = i % d.batch + d.batch * (i / d.batch) := (Nat.mod_add_div _ _).symm
    _ = j % d.batch + d.batch * (j / d.batch) := by rw [hb, hq]
    _ = j := Nat.mod_add_div _ _

/-- A program of the grid has a sequence and a head. -/
theorem grid_lt {d : Inst} {i : Nat} (hi : i < (launch d).size) : bOf d i < d.batch ∧ hOf d i < d.H := by
  rw [launch_size] at hi
  have hb : 0 < d.batch := by
    rcases Nat.eq_zero_or_pos d.batch with h | h
    · rw [h] at hi; simp at hi
    · exact h
  have hH : 0 < d.H := by
    rcases Nat.eq_zero_or_pos d.H with h | h
    · rw [h] at hi; simp at hi
    · exact h
  exact ⟨Nat.mod_lt _ hb, Nat.mod_lt _ hH⟩

/-- The program that owns query `p` of sequence `b`, head `h`. -/
theorem grid_of {d : Inst} {b h p : Nat} (hb : b < d.batch) (hh : h < d.H)
    (hp : p < d.maxLen) :
    ∃ i : Nat, i < (launch d).size ∧ bOf d i = b ∧ hOf d i = h ∧ mOf d i = p / BLOCK := by
  set m := p / BLOCK with hm
  have hmn : m < nBlocks d := by
    simp only [hm, nBlocks, BLOCK]; omega
  refine ⟨b + d.batch * (h + d.H * m), ?_, ?_, ?_, ?_⟩
  · rw [launch_size]
    have h1 : h + d.H * m < d.H * nBlocks d := by
      have : d.H * (m + 1) ≤ d.H * nBlocks d := Nat.mul_le_mul_left _ hmn
      rw [Nat.mul_add] at this
      omega
    have h2 : d.batch * (h + d.H * m + 1) ≤ d.batch * (d.H * nBlocks d) :=
      Nat.mul_le_mul_left _ h1
    rw [Nat.mul_add, Nat.mul_one] at h2
    rw [Nat.mul_assoc]
    omega
  · simp only [bOf]; rw [Nat.add_mul_mod_self_left]; exact Nat.mod_eq_of_lt hb
  · have : (b + d.batch * (h + d.H * m)) / d.batch = h + d.H * m := by
      rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
    simp only [hOf, this]
    rw [Nat.add_mul_mod_self_left]; exact Nat.mod_eq_of_lt hh
  · have : (b + d.batch * (h + d.H * m)) / d.batch = h + d.H * m := by
      rw [Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hb, Nat.zero_add]
    simp only [mOf]
    rw [← Nat.div_div_eq_div_mul, this, Nat.add_mul_div_left _ _ (by omega),
      Nat.div_eq_of_lt hh, Nat.zero_add]

/-! ## Footprints -/

/-- A tile holds elements of the tensor `o`. -/
theorem tile_sub_oElems {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b h sm : Nat}
    (hb : b < d.batch) (hh : h < d.H) : tile d init b h sm ⊆ oElems d := by
  rintro x ⟨r, e, hr, he, hl, rfl⟩
  have := seq_bounds hd hpre hb
  exact ⟨startOf d init b + (sm * BLOCK + r), h, e, by omega, hh, he, rfl⟩

/-- A tile only holds elements the launch writes (the generated `oWrites`). -/
theorem tile_sub_writes {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b h sm : Nat}
    (hb : b < d.batch) (hh : h < d.H) :
    tile d init b h sm ⊆ oWrites d (bslF d init) (bsqF d init) := by
  rintro x ⟨r, e, hr, he, hl, rfl⟩
  have := seq_bounds hd hpre hb
  exact ⟨b, sm * BLOCK + r, h, e, hb, by omega, hh, he, hl, rfl⟩

/-- The tiles of different triples are disjoint. -/
theorem tile_disjoint {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    {b b' h h' sm sm' : Nat}
    (hb : b < d.batch) (hb' : b' < d.batch) (hh : h < d.H) (hh' : h' < d.H)
    (hne : ¬ (b = b' ∧ h = h' ∧ sm = sm')) :
    Disjoint (tile d init b h sm) (tile d init b' h' sm') := by
  rw [Set.disjoint_left]
  rintro x ⟨r, e, hr, he, hl, rfl⟩ ⟨r', e', hr', he', hl', hx⟩
  have s1 := seq_bounds hd hpre hb
  have s2 := seq_bounds hd hpre hb'
  obtain ⟨ht, rfl, rfl⟩ := hd.o_inj _ _ _ _ _ _ (by omega) hh he (by omega) hh' he' hx
  obtain ⟨rfl, hp⟩ := token_inj hd hpre hb hb' hl hl' ht
  simp only [BLOCK] at hr hr' hp
  exact hne ⟨rfl, rfl, by omega⟩

/-- Programs `i ≠ j` of the grid have different triples. -/
theorem triple_ne {d : Inst} {i j : Nat} (hij : i ≠ j) :
    ¬ (bOf d i = bOf d j ∧ hOf d i = hOf d j ∧ mOf d i = mOf d j) :=
  fun ⟨h1, h2, h3⟩ => hij (grid_inj h1 h2 h3)

/-- The writes of a program lie in the tensor `o`, so are disjoint from every input's elements. -/
theorem Wf_disjoint_Rf {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (i : Fin (launch d).size) : Disjoint (Wf d init i) (Rf d) := by
  obtain ⟨hb, hh⟩ := grid_lt i.isLt
  have hsub : Wf d init i ⊆ d.o.elems (oElems d) :=
    d.o.elems_mono (tile_sub_oElems hd hpre hb hh)
  simp only [Rf, Set.disjoint_union_right]
  exact ⟨⟨⟨⟨(hd.o_q_disj.mono_left hsub), (hd.o_k_disj.mono_left hsub)⟩,
    (hd.o_v_disj.mono_left hsub)⟩, (hd.o_b_start_loc_disj.mono_left hsub)⟩,
    (hd.o_b_seq_len_disj.mono_left hsub)⟩

/-- The writes of different programs are disjoint. -/
theorem Wf_disjoint {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    {i j : Fin (launch d).size} (hij : i ≠ j) : Disjoint (Wf d init i) (Wf d init j) := by
  obtain ⟨hb, hh⟩ := grid_lt i.isLt
  obtain ⟨hb', hh'⟩ := grid_lt j.isLt
  refine d.o.elems_disjoint (tile_disjoint hd hpre hb hb' hh hh' fun ⟨h1, h2, h3⟩ => ?_)
  exact triple_ne (fun h => hij (Fin.ext h)) ⟨h1, h2, h3⟩

/-! ## The programs' results give `Post` -/

/-- **The generated `Post`**, from what each program leaves (`Q`) and the frame. -/
theorem post_of {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init i m ∧ ∀ x ∈ Rf d ∪ Wf d init i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wf d init i) → fin x = init x) :
    Post d init fin := by
  have hvq := hpre.1
  have hvk := hpre.2.1
  have hvv := hpre.2.2.1
  have hvo := hpre.2.2.2.1
  have hvbq := hpre.2.2.2.2.1
  have hvbs := hpre.2.2.2.2.2.1
  -- the output elements the launch writes
  have hwr : ∀ b p h e, b < d.batch → p < lenOf d init b → h < d.H → e < d.Lk →
      ∃ c : BF16, rdB fin d.o (oIdx d (startOf d init b + p) h e) = some c ∧
        c.isFinite = true ∧
        |c.toReal - attnRef d init b h p e| ≤
          (tolRelM d init b h p * attnAbs d init b h p e) +
          (((1 : ℝ) / ((2 ^ 80 : ℕ) : ℝ)) * ((1 : ℝ) + vSum d init b h p e)) := by
    intro b p h e hb hp hh he
    have hbd := seq_bounds hd hpre hb
    obtain ⟨i, hi, hbi, hhi, hmi⟩ := grid_of hb hh (p := p) (by omega)
    obtain ⟨m, hQ, hag⟩ := hloc ⟨i, hi⟩
    have hpos : p / BLOCK * BLOCK + p % BLOCK = p := by simp only [BLOCK]; omega
    obtain ⟨c, hc, hfin, hbound⟩ := hQ (p % BLOCK) e (by simp only [BLOCK]; omega) he (by
      show mOf d i * BLOCK + _ < lenOf d init (bOf d i)
      rw [hmi, hbi, hpos]; exact hp)
    refine ⟨c, ?_, hfin, ?_⟩
    · rw [← hc]
      simp only [rdB, hbi, hhi, hmi, hpos] at hc ⊢
      refine Mem.read_congr fun x hx => hag x (Or.inr ?_)
      refine d.o.span_sub_elems ?_ hx
      refine ⟨p % BLOCK, e, by simp only [BLOCK]; omega, he, ?_, ?_⟩
      · show mOf d i * BLOCK + _ < lenOf d init (bOf d i)
        rw [hmi, hbi, hpos]; exact hp
      · show _ = oIdx d (startOf d init (bOf d i) + (mOf d i * BLOCK + p % BLOCK)) (hOf d i) e
        rw [hmi, hbi, hhi, hpos]
    · simpa only [hbi, hhi, hmi, hpos] using hbound
  -- every element of `o` reads back
  have hoE : ∀ i0 i1 i2, i0 < d.total → i1 < d.H → i2 < d.Lk →
      ∃ v, fin.read .bf16 (d.o.ptr (oIdx d i0 i1 i2)).addr = some v := by
    intro i0 i1 i2 h0 h1 h2
    by_cases hw : ∃ b p, b < d.batch ∧ p < lenOf d init b ∧ i0 = startOf d init b + p
    · obtain ⟨b, p, hb, hp, rfl⟩ := hw
      obtain ⟨c, hc, -⟩ := hwr b p i1 i2 hb hp h1 h2
      exact ⟨c, hc⟩
    · obtain ⟨v, hv⟩ := Buf.read_some d.o hvo (hd.o_fits i0 i1 i2 h0 h1 h2)
      refine ⟨v, ?_⟩
      rw [← hv]
      refine Mem.read_congr fun x hx => hfr x fun i hxi => ?_
      obtain ⟨j, hj, hxj⟩ := hxi
      have hjn : j = oIdx d i0 i1 i2 := by
        by_contra hne
        have hne' : (j : Int) ≠ (oIdx d i0 i1 i2 : Int) := by exact_mod_cast hne
        exact Set.disjoint_left.mp (d.o.span_disjoint hne') hxj hx
      subst hjn
      obtain ⟨hb, hh⟩ := grid_lt i.isLt
      obtain ⟨r, e, hr, he, hl, hjx⟩ := hj
      have hbd := seq_bounds hd hpre hb
      obtain ⟨e1, -, -⟩ := hd.o_inj _ _ _ _ _ _ h0 h1 h2 (by omega) hh he hjx
      exact hw ⟨bOf d i, mOf d i * BLOCK + r, hb, hl, e1⟩
  let oF : Nat → Nat → Nat → BF16 :=
    fun i0 i1 i2 => (fin.read .bf16 (d.o.ptr (oIdx d i0 i1 i2)).addr).getD default
  refine ⟨qF d init, kF d init, vF d init, oF, bsqF d init, bslF d init, ?_, ?_, ?_, ?_, ?_, ?_,
    ⟨?_⟩, ?_⟩
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.q hvq (hd.q_fits i0 i1 i2 h0 h1 h2)
    have : qF d init i0 i1 i2 = v := by unfold qF; rw [hv]; rfl
    rw [this]; exact hv
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.k hvk (hd.k_fits i0 i1 i2 h0 h1 h2)
    have : kF d init i0 i1 i2 = v := by unfold kF; rw [hv]; rfl
    rw [this]; exact hv
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.v hvv (hd.v_fits i0 i1 i2 h0 h1 h2)
    have : vF d init i0 i1 i2 = v := by unfold vF; rw [hv]; rfl
    rw [this]; exact hv
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := hoE i0 i1 i2 h0 h1 h2
    show fin.read .bf16 (d.o.ptr (oIdx d i0 i1 i2)).addr = some ((fin.read .bf16 _).getD default)
    rw [hv]; rfl
  · intro i0 h0
    obtain ⟨v, hv⟩ := Buf.read_some d.b_seq_len hvbq (hd.b_seq_len_fits i0 h0)
    have : bsqF d init i0 = v := by unfold bsqF; rw [hv]; rfl
    rw [this]; exact hv
  · intro i0 h0
    obtain ⟨v, hv⟩ := Buf.read_some d.b_start_loc hvbs (hd.b_start_loc_fits i0 h0)
    have : bslF d init i0 = v := by unfold bslF; rw [hv]; rfl
    rw [this]; exact hv
  · intro b hb p hp' h hh e he
    have hp : p < lenOf d init b := hp'
    obtain ⟨c, hc, hfin, hbound⟩ := hwr b p h e hb hp hh he
    have hoc : oF (st d (bslF d init) b + p) h e = c := by
      show (fin.read .bf16 (d.o.ptr (oIdx d (startOf d init b + p) h e)).addr).getD default = c
      have hc' : fin.read .bf16 (d.o.ptr (oIdx d (startOf d init b + p) h e)).addr = some c := hc
      rw [hc']; rfl
    have hL : lastKey d init b p < lenOf d init b := lastKey_lt hp
    have hsc : ∀ j, j < lastKey d init b p + 1 →
        score_ok d (qF d init) (kF d init) (bslF d init) b h p j :=
      fun j hj => score_ok_of hd hpre hb hh hp (by omega)
    have hvf : ∀ j, j < lastKey d init b p + 1 →
        (vF d init (st d (bslF d init) b + j) (h / d.kv_group_num) e).isFinite = true :=
      fun j hj => v_fin hd hpre hb (by omega) (kvh_lt hd hh) he
    have hfin' : (oF (st d (bslF d init) b + p) h e).isFinite = true := by rw [hoc]; exact hfin
    refine ⟨hfin', hfin', ⟨fun j hj => ⟨hsc j hj, hvf j hj⟩, hsc⟩,
      fun j hj => scoremag_ok_of hd hpre hb hh hp (by have : j < lastKey d init b p + 1 := hj; omega), ⟨fun j hj => ⟨hsc j hj, hvf j hj⟩, hsc⟩,
      hvf, ?_⟩
    rw [hoc]; exact hbound
  · intro z hz
    refine hfr z fun i hzi => hz ?_
    obtain ⟨hb, hh⟩ := grid_lt i.isLt
    exact d.o.elems_mono (tile_sub_writes hd hpre hb hh) hzi

/-! ## The claim -/

/-- **The claim.** Each program is safe on its own tile (`safe_program`); the tiles' footprints
are disjoint, and the programs' results give the generated `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun _ => Rf d) (fun i => Wf d init i) (fun i => Q d init i) (launch_valid hd)
    (fun i => safe_program hP hd hpre i) ?_ ?_ ?_
  · intro i j hij
    exact Disjoint.union_right (Wf_disjoint_Rf hd hpre i) (Wf_disjoint hd hpre hij)
  · intro i
    exact (Wf_disjoint_Rf hd hpre i).symm
  · intro fin hloc hfr
    exact post_of hd hpre hloc hfr

end Claims.PrefillAttnVarlen

end
