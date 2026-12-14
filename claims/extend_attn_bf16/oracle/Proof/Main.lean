import Proof.Safe

/-!
# The proof of `extend_attn_bf16`

Program `i` of the grid owns the tile `tile pu (bOf i) (hOf i) (mOf i)` of `o_extend`: the rows
of query block `mOf` of request `bOf`, head `hOf`. Distinct programs own distinct triples, and
distinct triples own disjoint tiles (the requests' tokens are disjoint, `o_extend`'s elements are
distinct), so the footprints are disjoint and `correct_of_safe` composes `safe_program` over the
grid.
-/

namespace Claims.ExtendAttn

open TVA

/-! ## The requests' tokens -/

/-- Request `b` has `0 ≤ qo_indptr[b] ≤ qo_indptr[b + 1]`. -/
theorem valQo_step {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) :
    0 ≤ pu.valQo b ∧ pu.valQo b ≤ pu.valQo (b + 1) := by
  obtain ⟨⟨h0, h01, -⟩, -⟩ := req_facts pu hb
  exact ⟨h0, h01⟩

/-- `qo_indptr` is monotone along the requests. -/
theorem valQo_mono {d : Inst} {init : Mem} (pu : PreU d init) {b b' : Nat} (hbb : b ≤ b')
    (hb' : b' ≤ d.batch) : pu.valQo b ≤ pu.valQo b' := by
  induction b', hbb using Nat.le_induction with
  | base => exact le_rfl
  | succ n hn ih =>
    exact (ih (by omega)).trans (valQo_step pu (by omega)).2

/-- Request `b`'s tokens end where its `qo_indptr[b + 1]` says. -/
theorem qs_ext {d : Inst} {init : Mem} (pu : PreU d init) {b : Nat} (hb : b < d.batch) :
    (pu.qs b : Int) + pu.ext b = pu.valQo (b + 1) := by
  have := valQo_step pu hb
  have := pu.qs_cast (valQo_step pu hb).1
  have := pu.ext_cast (valQo_step pu hb).2
  omega

/-- Different tokens of different requests (or of one request) are different. -/
theorem token_inj {d : Inst} {init : Mem} (pu : PreU d init) {b b' p p' : Nat}
    (hb : b < d.batch) (hb' : b' < d.batch) (hp : p < pu.ext b)
    (hp' : p' < pu.ext b') (heq : pu.qs b + p = pu.qs b' + p') :
    b = b' ∧ p = p' := by
  by_cases hbb : b = b'
  · subst hbb; exact ⟨rfl, by omega⟩
  · exfalso
    rcases Nat.lt_or_gt_of_ne hbb with h | h
    · have h1 := qs_ext pu hb
      have h2 := valQo_mono pu (show b + 1 ≤ b' by omega) hb'.le
      have h3 := (valQo_step pu hb').1
      have : pu.qs b' = (pu.valQo b').toNat := rfl
      omega
    · have h1 := qs_ext pu hb'
      have h2 := valQo_mono pu (show b' + 1 ≤ b by omega) hb.le
      have h3 := (valQo_step pu hb).1
      have : pu.qs b = (pu.valQo b).toNat := rfl
      omega

/-! ## The grid -/

/-- A program of the grid is determined by its triple `(bOf, hOf, mOf)`. -/
theorem grid_inj {d : Inst} {i j : Nat} (hb : bOf d i = bOf d j) (hh : hOf d i = hOf d j)
    (hm : mOf d i = mOf d j) : i = j := by
  simp only [bOf, hOf, mOf] at hb hh hm
  rw [← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul] at hm
  have hq : i / d.batch = j / d.batch :=
    calc i / d.batch = i / d.batch % d.H + d.H * (i / d.batch / d.H) :=
          (Nat.mod_add_div _ _).symm
      _ = j / d.batch % d.H + d.H * (j / d.batch / d.H) := by rw [hh, hm]
      _ = j / d.batch := Nat.mod_add_div _ _
  calc i = i % d.batch + d.batch * (i / d.batch) := (Nat.mod_add_div _ _).symm
    _ = j % d.batch + d.batch * (j / d.batch) := by rw [hb, hq]
    _ = j := Nat.mod_add_div _ _

/-- The program that owns block `m` of request `b`, head `h`. -/
theorem grid_of {d : Inst} {b h m : Nat} (hb : b < d.batch) (hh : h < d.H) (hmn : m < nBlocks d) :
    ∃ i : Nat, i < (launch d).size ∧ bOf d i = b ∧ hOf d i = h ∧ mOf d i = m := by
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

/-- An element of `o_extend` that is a token of a request lies inside its storage. -/
theorem oIdx_lt {d : Inst} (hd : d.ok) {t h e : Nat} (ht : t < d.T) (hh : h < d.H)
    (he : e < d.D) : oIdx d t h e < d.o.len := hd.o_fits t h e ht hh he

/-- Every element of a tile lies inside `o_extend`. -/
theorem tile_lt {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {b h m : Nat}
    (hb : b < d.batch) (hh : h < d.H) {x : Nat} (hx : x ∈ tile pu b h m) :
    x < d.o.len := by
  obtain ⟨r, e, hr, he, hl, rfl⟩ := hx
  have := (req_sizes pu hb).1
  exact oIdx_lt hd (by omega) hh he

/-- An element of a tile is an element of the tensor `o_extend`. -/
theorem tile_sub_oElems {d : Inst} {init : Mem} (pu : PreU d init) {b h m : Nat}
    (hb : b < d.batch) (hh : h < d.H) : tile pu b h m ⊆ oElems d := by
  rintro x ⟨r, e, hr, he, hl, rfl⟩
  have := (req_sizes pu hb).1
  exact ⟨_, h, e, by omega, hh, he, rfl⟩

/-- A tile only holds elements the launch writes. -/
theorem tile_sub {d : Inst} {init : Mem} (pu : PreU d init) {b h m : Nat} (hb : b < d.batch)
    (hh : h < d.H) : tile pu b h m ⊆ oWrites d pu.qo := by
  rintro x ⟨r, e, hr, he, hl, rfl⟩
  have := (req_sizes pu hb).2.1
  exact ⟨b, m * d.BM + r, h, e, hb, by omega, hh, he, hl, rfl⟩

/-- The tiles of different triples are disjoint. -/
theorem tile_disjoint {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init)
    {b b' h h' m m' : Nat} (hb : b < d.batch) (hb' : b' < d.batch) (hh : h < d.H)
    (hh' : h' < d.H) (hne : ¬ (b = b' ∧ h = h' ∧ m = m')) :
    Disjoint (tile pu b h m) (tile pu b' h' m') := by
  rw [Set.disjoint_left]
  rintro x ⟨r, e, hr, he, hl, rfl⟩ ⟨r', e', hr', he', hl', hx⟩
  have s1 := (req_sizes pu hb).1
  have s2 := (req_sizes pu hb').1
  obtain ⟨ht, rfl, rfl⟩ := epi_oIdx_inj hd (by omega) (by omega) hh hh' he he' hx
  obtain ⟨rfl, hp⟩ := token_inj pu hb hb' hl hl' ht
  have hbm : 0 < d.BM := by rw [hd.bm]; split_ifs <;> omega
  have : m = m' := by
    have e1 : (m * d.BM + r) / d.BM = m := by
      rw [Nat.mul_comm, Nat.mul_add_div hbm, Nat.div_eq_of_lt hr]; rfl
    have e2 : (m' * d.BM + r') / d.BM = m' := by
      rw [Nat.mul_comm, Nat.mul_add_div hbm, Nat.div_eq_of_lt hr']; rfl
    rw [← e1, ← e2, hp]
  exact hne ⟨rfl, rfl, this⟩

/-- A program of the grid has a request and a head. -/
theorem grid_lt {d : Inst} {i : Nat} (hi : i < (launch d).size) :
    bOf d i < d.batch ∧ hOf d i < d.H := by
  obtain ⟨h1, h2, -⟩ := prog_range hi
  exact ⟨h1, h2⟩

/-- The writes of a program lie inside `o_extend`'s elements, so are disjoint from every input element
it reads. -/
theorem Wf_disjoint_Rf {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init)
    (i : Fin (launch d).size) : Disjoint (Wf pu i) (Rf d) := by
  obtain ⟨hb, hh⟩ := grid_lt i.isLt
  have hsub : Wf pu i ⊆ d.o.elems (oElems d) :=
    d.o.elems_mono (tile_sub_oElems pu hb hh)
  simp only [Rf, Set.disjoint_union_right]
  refine ⟨⟨⟨⟨⟨⟨⟨⟨hd.o_q_disj.mono_left hsub, hd.o_k_disj.mono_left hsub⟩, hd.o_v_disj.mono_left hsub⟩,
    hd.o_kb_disj.mono_left hsub⟩, hd.o_vb_disj.mono_left hsub⟩, hd.o_qo_disj.mono_left hsub⟩,
    hd.o_kvp_disj.mono_left hsub⟩, hd.o_kvi_disj.mono_left hsub⟩, ?_⟩
  split_ifs with hc
  · exact Set.disjoint_union_right.2 ⟨Set.disjoint_union_right.2
      ⟨(hd.o_cmask_disj hc).mono_left hsub, (hd.o_mip_disj hc).mono_left hsub⟩,
      (hd.o_wko_disj hc).mono_left hsub⟩
  · simp

/-- The writes of different programs are disjoint. -/
theorem Wf_disjoint {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init)
    {i j : Fin (launch d).size} (hij : i ≠ j) : Disjoint (Wf pu i) (Wf pu j) := by
  obtain ⟨hb, hh⟩ := grid_lt i.isLt
  obtain ⟨hb', hh'⟩ := grid_lt j.isLt
  refine d.o.elems_disjoint (tile_disjoint hd pu hb hb' hh hh' fun ⟨h1, h2, h3⟩ => ?_)
  exact hij (Fin.ext (grid_inj h1 h2 h3))

/-! ## The outputs -/

/-- **The element of a program's tile**: the final memory holds, at `o_extend[qs + p, h, e]` of request `b`'s
row `p`, a finite `bfloat16` within the generated tolerance of the generated `attnref`. -/
theorem out_elem {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q pu i m ∧ ∀ x ∈ Rf d ∪ Wf pu i, fin x = m x)
    {b p h e : Nat} (hb : b < d.batch) (hp : p < pu.ext b) (hh : h < d.H) (he : e < d.D) :
    ∃ c : BF16, fin.read .bf16 (d.o.ptr (oIdx d (pu.qs b + p) h e)).addr = some c ∧
      c.isFinite = true ∧
      |c.toReal - pu.attnref b h p e| ≤
        tolrel d (pu.tpre b) (pu.text b p) (pu.xrow b h p) * pu.attnabs b h p e +
          tolabs d (pu.vsum b h p e) := by
  have hbd := (req_sizes pu hb).2.1
  have hbm : 0 < d.BM := by rw [hd.bm]; split_ifs <;> omega
  have hmn : p / d.BM < nBlocks d := by
    unfold nBlocks
    rw [Nat.div_lt_iff_lt_mul hbm]
    have := hd.maxExt_le
    have : p < d.maxExt := by omega
    have h2 : d.maxExt ≤ (d.maxExt + d.BM - 1) / d.BM * d.BM := by
      have h3 := Nat.div_add_mod (d.maxExt + d.BM - 1) d.BM
      have h4 := Nat.mod_lt (d.maxExt + d.BM - 1) hbm
      generalize (d.maxExt + d.BM - 1) / d.BM = c at *
      generalize (d.maxExt + d.BM - 1) % d.BM = r at *
      rw [Nat.mul_comm]
      omega
    omega
  obtain ⟨i, hi, hbi, hhi, hmi⟩ := grid_of hb hh hmn
  obtain ⟨m, hQ, hag⟩ := hloc ⟨i, hi⟩
  have hpos : p / d.BM * d.BM + p % d.BM = p := by
    rw [Nat.mul_comm]; exact Nat.div_add_mod p d.BM
  have hr : p % d.BM < d.BM := Nat.mod_lt _ hbm
  have hvr : mOf d i * d.BM + p % d.BM < pu.ext (bOf d i) := by
    rw [hmi, hbi, hpos]; exact hp
  obtain ⟨c, hc, hfin, hbound⟩ := hQ (p % d.BM) e hr he hvr
  refine ⟨c, ?_, hfin, ?_⟩
  · rw [← hc]
    simp only [hbi, hhi, hmi, hpos] at hc ⊢
    refine Mem.read_congr fun x hx => hag x (Or.inr ?_)
    refine d.o.span_sub_elems ?_ hx
    refine ⟨p % d.BM, e, hr, he, hvr, ?_⟩
    show _ = oIdx d (pu.qs (bOf d i) + (mOf d i * d.BM + p % d.BM)) (hOf d i) e
    rw [hmi, hbi, hhi, hpos]
  · simpa only [hbi, hhi, hmi, hpos] using hbound

/-- Every element of `o_extend`'s view reads as a `bfloat16` in the final memory: a written one from its
program, any other is unchanged. -/
theorem out_read_some {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q pu i m ∧ ∀ x ∈ Rf d ∪ Wf pu i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wf pu i) → fin x = init x)
    {t h e : Nat} (ht : t < d.T) (hh : h < d.H) (he : e < d.D) :
    ∃ c : BF16, fin.read .bf16 (d.o.ptr (oIdx d t h e)).addr = some c := by
  by_cases hw : ∃ b p, b < d.batch ∧ p < pu.ext b ∧ t = pu.qs b + p
  · obtain ⟨b, p, hb, hp, rfl⟩ := hw
    obtain ⟨c, hc, -⟩ := out_elem hd pu hloc hb hp hh he
    exact ⟨c, hc⟩
  · have hspan : ∀ x ∈ Mem.span .bf16 (d.o.ptr (oIdx d t h e)).addr,
        ∀ i : Fin (launch d).size, x ∉ Wf pu i := by
      intro x hx i hxi
      obtain ⟨j, hj, hxj⟩ := hxi
      obtain ⟨r, e', hr, he', hl, rfl⟩ := hj
      obtain ⟨hbi, hhi⟩ := grid_lt i.isLt
      have hne : ¬ ((oIdx d t h e : Nat) : Int) ≠
          ((oIdx d (pu.qs (bOf d i) + (mOf d i * d.BM + r)) (hOf d i) e' : Nat) : Int) :=
        fun hne => Set.disjoint_left.mp (d.o.span_disjoint hne) hx hxj
      have heq : oIdx d t h e = oIdx d (pu.qs (bOf d i) + (mOf d i * d.BM + r)) (hOf d i) e' := by
        by_contra hn
        exact hne (by exact_mod_cast hn)
      have hsz := (req_sizes pu hbi).1
      obtain ⟨ht', hh', -⟩ := epi_oIdx_inj hd ht (by omega) hh hhi he he' heq
      exact hw ⟨bOf d i, mOf d i * d.BM + r, hbi, hl, ht'⟩
    have hrd : fin.read .bf16 (d.o.ptr (oIdx d t h e)).addr = init.read .bf16 (d.o.ptr (oIdx d t h e)).addr :=
      Mem.read_congr fun x hx => hfr x (hspan x hx)
    obtain ⟨v, hv⟩ := d.o.read_some pu.vo (oIdx_lt hd ht hh he)
    exact ⟨v, by rw [hrd]; exact hv⟩

/-- The keys' finiteness the generated `*_ok` conditions need (every position of a row, `j < pre + ext`). -/
theorem keyk_fin {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {b h j e : Nat}
    (hb : b < d.batch) (hh : h < d.H) (hj : j < pu.pre b + pu.ext b) (he : e < d.D) :
    keyk_ok d pu.k pu.kb pu.qo pu.kvp pu.kvi b h j e := by
  have hg := kvh_lt' hd hh
  refine ⟨fun hjp => (vals_kb' pu hb hjp hg he).1, fun (hjp : ¬ j < pu.pre b) => ?_⟩
  have := (vals_k' pu hb (i := j - pu.pre b) (by omega) hg he).1
  simpa [PreU.toNat_sub_eq] using this

theorem keyv_fin {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {b h j e : Nat}
    (hb : b < d.batch) (hh : h < d.H) (hj : j < pu.pre b + pu.ext b) (he : e < d.D) :
    keyv_ok d pu.v pu.vb pu.qo pu.kvp pu.kvi b h j e := by
  have hg := kvh_lt' hd hh
  refine ⟨fun hjp => (vals_kb' pu hb hjp hg he).2.1, fun (hjp : ¬ j < pu.pre b) => ?_⟩
  have := (vals_k' pu hb (i := j - pu.pre b) (by omega) hg he).2.1
  simpa [PreU.toNat_sub_eq] using this

theorem score_fin {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {b h i j : Nat}
    (hb : b < d.batch) (hh : h < d.H) (hi : i < pu.ext b) (hj : j < pu.pre b + pu.ext b) :
    score_ok d pu.q pu.k pu.kb pu.qo pu.kvp pu.kvi b h i j :=
  ⟨hd.scale_fin, fun e he => ⟨vals_q' pu hb hi hh he, keyk_fin hd pu hb hh hj he⟩⟩

theorem scoremag_fin {d : Inst} (hd : d.ok) {init : Mem} (pu : PreU d init) {b h i j : Nat}
    (hb : b < d.batch) (hh : h < d.H) (hi : i < pu.ext b) (hj : j < pu.pre b + pu.ext b) :
    scoremag_ok d pu.q pu.k pu.kb pu.qo pu.kvp pu.kvi b h i j :=
  ⟨hd.scale_fin, fun e he => ⟨vals_q' pu hb hi hh he, (keyk_fin hd pu hb hh hj he).1,
    (keyk_fin hd pu hb hh hj he).2⟩⟩

/-! ## The claim -/

/-- **The claim.** Each program is safe on its own tile (`safe_program`); the tiles' footprints
are disjoint, and every output element lies in the tile of the program of its request, head and
query block. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  obtain ⟨pu⟩ := pre_unpack hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun _ => Rf d) (fun i => Wf pu i) (fun i => Q pu i)
    (launch_valid hd) (fun i => safe_program hP hd pu i) ?_ ?_ ?_
  · intro i j hij
    exact Disjoint.union_right (Wf_disjoint_Rf hd pu i) (Wf_disjoint hd pu hij)
  · intro i
    exact (Wf_disjoint_Rf hd pu i).symm
  · intro fin hloc hfr
    refine ⟨pu.q, pu.k, pu.v,
      fun t h e => (fin.read .bf16 (d.o.ptr (oIdx d t h e)).addr).getD (FloatV.ofPat 0),
      pu.kb, pu.vb, pu.qo, pu.kvp, pu.kvi, pu.wko, pu.mip, pu.cmask, pu.rq, pu.rk, pu.rv, ?_, pu.rkb,
      pu.rvb, pu.rqo, pu.rkvp, pu.rkvi, pu.rwko, pu.rmip, pu.rcmask, ⟨?_⟩, fun z hz => hfr z fun i hzi => ?_⟩
    · intro i0 i1 i2 h0 h1 h2
      obtain ⟨c, hc⟩ := out_read_some hd pu hloc hfr h0 h1 h2
      simp only [hc, Option.getD_some]
    · intro b hb i hi h hh e he
      obtain ⟨c, hc, hfin, hbound⟩ := out_elem hd pu hloc hb hi hh he
      simp only [hc, Option.getD_some]
      have hj1 : ∀ j, j < pu.pre b + pu.ext b → score_ok d pu.q pu.k pu.kb pu.qo pu.kvp pu.kvi b h i j :=
        fun j hj => score_fin hd pu hb hh hi hj
      refine ⟨hfin, hfin, ⟨fun j hj _ => ⟨hj1 j hj, keyv_fin hd pu hb hh hj he⟩, fun j hj _ => hj1 j hj⟩,
        fun j hj _ => scoremag_fin hd pu hb hh hi hj,
        ⟨fun j hj _ => ⟨hj1 j hj, keyv_fin hd pu hb hh hj he⟩, fun j hj _ => hj1 j hj⟩,
        fun j hj _ => keyv_fin hd pu hb hh hj he, hbound⟩
    · obtain ⟨hb, hh⟩ := grid_lt i.isLt
      exact hz (d.o.elems_mono (tile_sub pu hb hh) hzi)

end Claims.ExtendAttn
