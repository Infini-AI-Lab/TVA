import Proof.Program

/-!
# `combine_draft_tokens_i32`: the footprints of distinct programs, and `Post`

Distinct programs write disjoint elements: their logits indices lie in disjoint ranges of
`cu_num_logits` (`log_range`), their `input_ids` slots in disjoint query ranges (`ids_range`).
No program writes an input. `post_of` assembles `Post` from the programs' post-conditions.
-/

namespace Claims.CombineDraftTokens

open TVA

/-- The write footprint of program `b`, as the two outputs' parts. -/
theorem W_eq (d : Inst) (init : Mem) (b : Nat) :
    W d init b = d.logits_indices.elems (logE d init b) ∪
      d.input_ids.elems (lastE d init b ∪ draftE d init b) := by
  rw [W, Buf.elems_union]

/-- No program writes an input. -/
theorem R_disj_W {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.B) :
    Disjoint (R d) (W d init b) := by
  rw [W_eq]
  have hl := d.logits_indices.elems_mono (log_sub hpre hb)
  have hi := d.input_ids.elems_mono (ids_sub hd hpre hb)
  obtain ⟨-, i1, i2, i3, i4, i5, i6, i7⟩ := hd.hids
  obtain ⟨l1, l2, l3, l4, l5, l6, l7⟩ := hd.hlog
  refine Disjoint.union_right ?_ ?_
  · refine (Disjoint.mono_right hl ?_)
    simp only [R]
    exact Disjoint.union_left (Disjoint.union_left (Disjoint.union_left (Disjoint.union_left
      (Disjoint.union_left (Disjoint.union_left l1.symm l2.symm) l3.symm) l4.symm) l5.symm)
      l6.symm) l7.symm
  · refine (Disjoint.mono_right hi ?_)
    simp only [R]
    exact Disjoint.union_left (Disjoint.union_left (Disjoint.union_left (Disjoint.union_left
      (Disjoint.union_left (Disjoint.union_left i1.symm i2.symm) i3.symm) i4.symm) i5.symm)
      i6.symm) i7.symm

/-- Distinct programs write disjoint bytes. -/
theorem W_disj {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b b' : Nat}
    (hb : b < d.B) (hb' : b' < d.B) (hne : b ≠ b') : Disjoint (W d init b) (W d init b') := by
  rw [W_eq, W_eq]
  have hl := d.logits_indices.elems_mono (log_sub hpre hb)
  have hl' := d.logits_indices.elems_mono (log_sub hpre hb')
  have hi := d.input_ids.elems_mono (ids_sub hd hpre hb)
  have hi' := d.input_ids.elems_mono (ids_sub hd hpre hb')
  have hli := hd.hids.1
  -- the order of the two requests
  have hlog : Disjoint (logE d init b) (logE d init b') := by
    refine Set.disjoint_left.mpr fun t ht ht' => ?_
    have h1 := log_range ht
    have h2 := log_range ht'
    rcases Nat.lt_or_gt_of_ne hne with h | h
    · have := cu_mono hpre (show b + 1 ≤ b' by omega) (by omega); omega
    · have := cu_mono hpre (show b' + 1 ≤ b by omega) (by omega); omega
  have hids : Disjoint (lastE d init b ∪ draftE d init b) (lastE d init b' ∪ draftE d init b') := by
    refine Set.disjoint_left.mpr fun t ht ht' => ?_
    have h1 := ids_range hd hpre hb ht
    have h2 := ids_range hd hpre hb' ht'
    rcases Nat.lt_or_gt_of_ne hne with h | h
    · have := qsl_mono hpre (show b + 1 ≤ b' by omega) (by omega)
      simp only [mqend] at h1 h2; omega
    · have := qsl_mono hpre (show b' + 1 ≤ b by omega) (by omega)
      simp only [mqend] at h1 h2; omega
  refine Disjoint.union_left (Disjoint.union_right (d.logits_indices.elems_disjoint hlog) ?_)
    (Disjoint.union_right ?_ (d.input_ids.elems_disjoint hids))
  · exact hli.symm.mono hl hi'
  · exact (hli.mono hi hl')

/-- A read of an element whose bytes lie in a footprint on which `fin` and `m` agree. -/
theorem read_of_agree {dt : DType} {b : Buf dt} {fin m : Mem} {S : Set Nat} {T : Set Int}
    {t : Nat} (ht : t ∈ S) (hS : b.elems S ⊆ T) (h : ∀ x ∈ T, fin x = m x) :
    fin.read dt (b.ptr (t : Int)).addr = m.read dt (b.ptr (t : Int)).addr :=
  Mem.read_congr fun x hx => h x (hS (b.span_sub_elems ht hx))

/-- **What the programs leave of request `b`** (`QL`, `QA`, `QD`) holds in the final memory. -/
theorem fin_Q {d : Inst} {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init (i : Nat) m ∧
      ∀ x ∈ R d ∪ W d init (i : Nat), fin x = m x) (b : Nat) (hb : b < d.B) :
    QL d init b fin ∧ QA d init b fin ∧ QD d init b fin := by
  have hloc' : ∀ b, b < d.B → ∃ m, Q d init b m ∧ ∀ x ∈ W d init b, fin x = m x := by
    intro b hb
    obtain ⟨m, hQ, h⟩ := hloc ⟨b, by rw [launch_size]; exact hb⟩
    exact ⟨m, hQ, fun x hx => h x (Or.inr hx)⟩
  refine ⟨?_, ?_, ?_⟩
  · intro j hj
    obtain ⟨m, ⟨hQL, -, -⟩, h⟩ := hloc' b hb
    obtain ⟨w, hw, hv⟩ := hQL j hj
    have hc0 := (cu_bounds hpre hb).1
    have hk : ((cuAt d init b + j).toNat : Int) = cuAt d init b + j := Int.toNat_of_nonneg (by omega)
    have hmem : (cuAt d init b + j).toNat ∈ logE d init b := ⟨j, hj, hk⟩
    refine ⟨w, ?_, hv⟩
    rw [← hk] at hw ⊢
    rw [read_of_agree hmem (Set.subset_union_left) h, hw]
  · intro hlast
    obtain ⟨m, ⟨-, hQA, -⟩, h⟩ := hloc' b hb
    obtain ⟨w, hw, hv⟩ := hQA hlast
    obtain ⟨-, -, -, -, hNl, -, hq, -⟩ := (req_ok hpre) b hb
    have hq0 := (qsl_bounds hpre hb).1
    have hk : ((mqend d init b - nlog d init b).toNat : Int) = mqend d init b - nlog d init b :=
      Int.toNat_of_nonneg (by omega)
    have hmem : (mqend d init b - nlog d init b).toNat ∈ lastE d init b := ⟨hlast, hk⟩
    refine ⟨w, ?_, hv⟩
    rw [← hk] at hw ⊢
    rw [read_of_agree hmem (Set.subset_union_left.trans Set.subset_union_right) h, hw]
  · intro hdec j hj
    obtain ⟨m, ⟨-, -, hQD⟩, h⟩ := hloc' b hb
    obtain ⟨w, hw, hv⟩ := hQD hdec j hj
    obtain ⟨-, -, -, -, hNl, -, hq, -⟩ := (req_ok hpre) b hb
    have hq0 := (qsl_bounds hpre hb).1
    have hk : ((mqend d init b - ndraft d init b + j).toNat : Int) =
        mqend d init b - ndraft d init b + j :=
      Int.toNat_of_nonneg (by simp only [ndraft]; omega)
    have hmem : (mqend d init b - ndraft d init b + j).toNat ∈ draftE d init b := ⟨hdec, j, hj, hk⟩
    refine ⟨w, ?_, hv⟩
    rw [← hk] at hw ⊢
    rw [read_of_agree hmem (Set.subset_union_right.trans Set.subset_union_right) h, hw]

/-- Every byte no program writes keeps its initial value. -/
theorem fin_frame {d : Inst} {init : Mem} (fin : Mem)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    ∀ z, z ∉ d.logits_indices.elems (logOut d init) → z ∉ d.input_ids.elems (idsOut d init) →
      fin z = init z := by
  intro z hz1 hz2
  refine hfr z fun i hz => ?_
  have hi : (i : Nat) < d.B := lt_of_lt_of_eq i.isLt (launch_size d)
  rcases hz with hz | hz | hz
  · exact hz1 (d.logits_indices.elems_mono
      (show logE d init i ⊆ logOut d init from fun t ht => ⟨(i : Nat), hi, ht⟩) hz)
  · exact hz2 (d.input_ids.elems_mono
      (show lastE d init i ⊆ idsOut d init from fun t ht => ⟨(i : Nat), hi, Or.inl ht⟩) hz)
  · exact hz2 (d.input_ids.elems_mono
      (show draftE d init i ⊆ idsOut d init from fun t ht => ⟨(i : Nat), hi, Or.inr ht⟩) hz)


/-! ## The generated `Post` -/

/-- The value an `int32` element holds in `m` (`default` when the bytes are absent). -/
def pk32 (m : Mem) (b : Buf .i32) (j : Nat) : I32 := (m.read .i32 (b.ptr (j : Int)).addr).getD default

/-- The value an `int64` element holds in `m` (`default` when the bytes are absent). -/
def pk64 (m : Mem) (b : Buf .i64) (j : Nat) : I64 := (m.read .i64 (b.ptr (j : Int)).addr).getD default

theorem read_pk32 {b : Buf .i32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i32 (b.ptr (i : Int)).addr = some (pk32 m b i) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  simp only [pk32, hv', Option.getD_some]

theorem read_pk64 {b : Buf .i64} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i64 (b.ptr (i : Int)).addr = some (pk64 m b i) := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  simp only [pk64, hv', Option.getD_some]

theorem rd32_pick {b : Buf .i32} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    rd32 b m (i : Int) = (pk32 m b i).toInt := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  simp only [pk32, hv', Option.getD_some]; exact rd32_of hv'

theorem rd64_pick {b : Buf .i64} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    rd64 b m (i : Int) = (pk64 m b i).toInt := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  simp only [pk64, hv', Option.getD_some]; exact rd64_of hv'

/-- Two elements of a buffer sharing a byte are the same element. -/
theorem span_eq {dt : DType} (b : Buf dt) {i j : Nat} {z : Int}
    (hi : z ∈ Mem.span dt (b.ptr (i : Int)).addr) (hj : z ∈ Mem.span dt (b.ptr (j : Int)).addr) :
    i = j := by
  by_contra h
  exact Set.disjoint_left.mp (b.span_disjoint (by exact_mod_cast h)) hi hj

/-- An element of a buffer outside a set `S`, with a byte in `b.elems S`, does not exist. -/
theorem not_mem_elems {dt : DType} (b : Buf dt) {S : Set Nat} {t : Nat} (ht : t ∉ S) {z : Int}
    (hz : z ∈ Mem.span dt (b.ptr (t : Int)).addr) : z ∉ b.elems S := by
  rintro ⟨j, hj, hjz⟩
  exact ht (span_eq b hz hjz ▸ hj)

/-- **`Post`** from the programs' post-conditions: the values are read back from the memories. -/
theorem post_of {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init (i : Nat) m ∧
      ∀ x ∈ R d ∪ W d init (i : Nat), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    Post d init fin := by
  obtain ⟨hv_cu, hv_qsl, hv_idx, hv_seq, hv_pl, hv_last, hv_draft, hv_ids, hv_log, -⟩ := id hpre
  have po1 := fun b hb => (fin_Q hpre fin hloc b hb).1
  have po2 := fun b hb => (fin_Q hpre fin hloc b hb).2.1
  have po3 := fun b hb => (fin_Q hpre fin hloc b hb).2.2
  have po4 := fin_frame fin hfr
  -- the values
  let cuP := fun i => pk32 init d.cu_num_logits i
  let qslP := fun i => pk32 init d.query_start_loc i
  let idxP := fun i => pk64 init d.idx_mapping i
  let seqP := fun i => pk32 init d.seq_lens i
  let plP := fun i => pk32 init d.prefill_len i
  let lastP := fun i => pk64 init d.last_sampled i
  let draftP := fun i => pk64 init d.draft_tokens i
  let idsP := fun i => pk32 fin d.input_ids i
  let logP := fun i => pk64 fin d.logits_indices i
  have hBl := hd.hcu
  -- the walk's reads are the values
  have e_cu : ∀ b, b ≤ d.B → cuAt d init b = cu d cuP b := fun b hb =>
    rd32_pick hv_cu (by have := hd.hcu; omega)
  have e_qsl : ∀ b, b ≤ d.B → mqsl d init b = qsl d qslP b := fun b hb =>
    rd32_pick hv_qsl (by have := hd.hqsl; omega)
  have e_idx : ∀ b, b < d.B → mridx d init b = ridx d idxP b := fun b hb =>
    rd64_pick hv_idx (by have := hd.hidx; omega)
  have e_seq : ∀ b, b < d.B → seqAt d init b = seqv d seqP b := fun b hb =>
    rd32_pick hv_seq (by have := hd.hseq; omega)
  have e_nl : ∀ b, b < d.B → nlog d init b = nl d cuP b := fun b hb => by
    simp only [nlog, nl, e_cu b (by omega), e_cu (b + 1) (by omega)]
  have e_nd : ∀ b, b < d.B → ndraft d init b = nd d cuP b := fun b hb => by
    simp only [ndraft, nd, e_nl b hb]
  have e_qend : ∀ b, b < d.B → mqend d init b = qend d qslP b := fun b hb => by
    simp only [mqend, qend]; exact e_qsl (b + 1) (by omega)
  have e_pl : ∀ b, b < d.B → plAt d init b = plv d idxP plP b := fun b hb => by
    obtain ⟨hr0, hrpl, -⟩ := (req_ok hpre) b hb
    have hk : ((mridx d init b).toNat : Int) = mridx d init b := Int.toNat_of_nonneg hr0
    have hl : (mridx d init b).toNat < d.prefill_len.len := by have := hd.PL_len; omega
    have h1 : plAt d init b = rd32 d.prefill_len init (((mridx d init b).toNat : Nat) : Int) := by
      simp only [plAt, hk]
    rw [h1, rd32_pick hv_pl hl]
    simp only [plv, ← e_idx b hb]
    rfl
  have hdec : ∀ b, b < d.B → (Decode d init b ↔ decode d idxP seqP plP b) := fun b hb => by
    simp only [Decode, decode, e_pl b hb, e_seq b hb]
  have hlast : ∀ b, b < d.B → (LastOn d init b ↔ laston d cuP idxP seqP plP b) := fun b hb => by
    simp only [LastOn, laston, hdec b hb, e_pl b hb, e_seq b hb, e_nl b hb, and_assoc]
  -- the elements the programs write lie in the tensors
  have logOut_sub : logOut d init ⊆ logits_indicesElems d := by
    rintro t ⟨b, hb, j, hj, ht⟩
    have := (cu_bounds hpre hb).2
    simp only [nlog] at hj
    exact log_mem d (by omega)
  have idsOut_sub : idsOut d init ⊆ input_idsElems d := by
    rintro t ⟨b, hb, ⟨hl, ht⟩ | ⟨hdc, j, hj, ht⟩⟩
    · obtain ⟨-, -, -, -, hNl, -, hq, -⟩ := (req_ok hpre) b hb
      have := (qsl_bounds hpre hb).2
      have := hl.2.1
      exact ids_mem d (by simp only [mqend] at *; omega)
    · have := (qsl_bounds hpre hb).2
      exact ids_mem d (by simp only [mqend, ndraft] at *; omega)
  -- the outputs' elements all hold values in `fin`
  have hids_rd : ∀ t, t < d.T → ∃ w : I32, fin.read .i32 (d.input_ids.ptr (t : Int)).addr = some w := by
    intro t ht
    by_cases hmem : t ∈ idsOut d init
    · obtain ⟨b, hb, h | h⟩ := hmem
      · obtain ⟨hl, ht'⟩ := h
        obtain ⟨w, hw, -⟩ := po2 b hb hl
        exact ⟨w, by rw [ht']; exact hw⟩
      · obtain ⟨hdc, j, hj, ht'⟩ := h
        obtain ⟨w, hw, -⟩ := po3 b hb hdc j hj
        exact ⟨w, by rw [ht']; exact hw⟩
    · obtain ⟨v, hv⟩ := Buf.read_some d.input_ids hv_ids (lt_of_lt_of_le ht hd.T_len)
      refine ⟨v, ?_⟩
      rw [← hv]
      refine Mem.read_congr fun x hx => po4 x ?_ ?_
      · intro hxl
        exact Set.disjoint_left.mp hd.hids.1 (d.input_ids.span_sub_elems (ids_mem d ht) hx)
          (d.logits_indices.elems_mono logOut_sub hxl)
      · exact not_mem_elems d.input_ids hmem hx
  have hlog_rd : ∀ t, t < d.L → ∃ w : I64, fin.read .i64 (d.logits_indices.ptr (t : Int)).addr = some w := by
    intro t ht
    by_cases hmem : t ∈ logOut d init
    · obtain ⟨b, hb, j, hj, ht'⟩ := hmem
      obtain ⟨w, hw, -⟩ := po1 b hb j hj
      exact ⟨w, by rw [ht']; exact hw⟩
    · obtain ⟨v, hv⟩ := Buf.read_some d.logits_indices hv_log (lt_of_lt_of_le ht hd.L_len)
      refine ⟨v, ?_⟩
      rw [← hv]
      refine Mem.read_congr fun x hx => po4 x (not_mem_elems d.logits_indices hmem hx) ?_
      intro hxi
      exact Set.disjoint_left.mp hd.hids.1 (d.input_ids.elems_mono idsOut_sub hxi)
        (d.logits_indices.span_sub_elems (log_mem d ht) hx)
  refine ⟨cuP, qslP, idxP, seqP, plP, lastP, draftP, idsP, logP, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ⟨?_, ?_, ?_⟩, ?_⟩
  · intro i hi; exact read_pk32 (i := i) hv_cu (by have := hd.hcu; omega)
  · intro i hi; exact read_pk32 (i := i) hv_qsl (by have := hd.hqsl; omega)
  · intro i hi; exact read_pk64 (i := i) hv_idx (by have := hd.hidx; omega)
  · intro i hi; exact read_pk32 (i := i) hv_seq (by have := hd.hseq; omega)
  · intro i hi; exact read_pk32 (i := i) hv_pl (by have := hd.PL_len; omega)
  · intro i hi; exact read_pk64 (i := i) hv_last (by have := hd.LS_len; omega)
  · intro i hi; exact read_pk64 (i := i) hv_draft (by have := hd.D_len; omega)
  · intro i hi
    obtain ⟨w, hw⟩ := hids_rd i hi
    show fin.read .i32 (d.input_ids.ptr (i : Int)).addr = some (pk32 fin d.input_ids i)
    simp only [pk32, hw, Option.getD_some]
  · intro i hi
    obtain ⟨w, hw⟩ := hlog_rd i hi
    show fin.read .i64 (d.logits_indices.ptr (i : Int)).addr = some (pk64 fin d.logits_indices i)
    simp only [pk64, hw, Option.getD_some]
  · -- logits
    intro b hb j hj
    have hj' : (j : Int) < nlog d init b := by rw [e_nl b hb]; exact Int.lt_toNat.mp hj
    obtain ⟨w, hw, hv⟩ := po1 b hb j hj'
    have hk : ((cu d cuP b + j).toNat : Int) = cuAt d init b + j := by
      rw [e_cu b (by omega)]
      exact Int.toNat_of_nonneg (by have := (cu_bounds hpre hb).1; rw [e_cu b (by omega)] at this; omega)
    have hr : fin.read .i64 (d.logits_indices.ptr (((cu d cuP b + j).toNat : Nat) : Int)).addr = some w := by
      rw [hk]; exact hw
    show (pk64 fin d.logits_indices (cu d cuP b + j).toNat).toInt = _
    simp only [pk64, hr, Option.getD_some]
    rw [hv, e_qend b hb, e_nl b hb]
  · -- last sampled token
    intro b hb hl
    have hl' := (hlast b hb).mpr hl
    obtain ⟨w, hw, hv⟩ := po2 b hb hl'
    obtain ⟨hr0, hrpl, hrls, -, hNl, -, hq, -⟩ := (req_ok hpre) b hb
    have hq0 := (qsl_bounds hpre hb).1
    have hN := hl'.2.1
    have e1 := e_qend b hb
    have e2 := e_nl b hb
    have hk : ((qend d qslP b - nl d cuP b).toNat : Int) = mqend d init b - nlog d init b := by
      have h0 : 0 ≤ qend d qslP b - nl d cuP b := by omega
      rw [Int.toNat_of_nonneg h0]; omega
    have hr : fin.read .i32 (d.input_ids.ptr (((qend d qslP b - nl d cuP b).toNat : Nat) : Int)).addr = some w := by
      rw [hk]; exact hw
    have hkr : (((ridx d idxP b).toNat : Nat) : Int) = mridx d init b := by
      rw [Int.toNat_of_nonneg (by rw [← e_idx b hb]; exact hr0), e_idx b hb]
    have hls : (ridx d idxP b).toNat < d.last_sampled.len := by
      have := hd.LS_len; have := e_idx b hb; omega
    show (pk32 fin d.input_ids (qend d qslP b - nl d cuP b).toNat).toInt = _
    simp only [pk32, hr, Option.getD_some]
    rw [hv]
    simp only [rdt64]
    rw [← hkr, rd64_pick hv_last hls]
  · -- draft tokens
    intro b hb hdc j hj
    have hdc' := (hdec b hb).mpr hdc
    have hj' : (j : Int) < ndraft d init b := by rw [e_nd b hb]; exact Int.lt_toNat.mp hj
    obtain ⟨w, hw, hv⟩ := po3 b hb hdc' j hj'
    obtain ⟨hr0, hrpl, hrls, -, hNl, hlB, hq, hdr⟩ := (req_ok hpre) b hb
    have hq0 := (qsl_bounds hpre hb).1
    have e1 := e_qend b hb
    have e2 := e_nd b hb
    have hnd_def : ndraft d init b = nlog d init b - d.N := rfl
    have hk : ((qend d qslP b - nd d cuP b + j).toNat : Int) = mqend d init b - ndraft d init b + j := by
      have h0 : 0 ≤ qend d qslP b - nd d cuP b + j := by omega
      rw [Int.toNat_of_nonneg h0]; omega
    have hr : fin.read .i32 (d.input_ids.ptr (((qend d qslP b - nd d cuP b + j).toNat : Nat) : Int)).addr = some w := by
      rw [hk]; exact hw
    have hpres : 0 < ndraft d init b := by omega
    have hrow := hdr hpres
    have hrr : 0 ≤ ridx d idxP b := by rw [← e_idx b hb]; exact hr0
    have hprod : 0 ≤ ridx d idxP b * (d.dstride : Int) := mul_nonneg hrr (by positivity)
    have hkr : ((ridx d idxP b * d.dstride + j).toNat : Int) = mridx d init b * d.dstride + j := by
      rw [Int.toNat_of_nonneg (by omega), e_idx b hb]
    have hdl : (ridx d idxP b * d.dstride + j).toNat < d.draft_tokens.len := by
      have := hd.D_len; have := e_idx b hb; rw [e_idx b hb] at hrow; omega
    show (pk32 fin d.input_ids (qend d qslP b - nd d cuP b + j).toNat).toInt = _
    simp only [pk32, hr, Option.getD_some]
    rw [hv]
    simp only [rdt64]
    rw [← hkr, rd64_pick hv_draft hdl]
  · -- the frame
    intro z hz
    refine po4 z ?_ ?_
    · intro hxl
      refine hz (Or.inr (d.logits_indices.elems_mono ?_ hxl))
      rintro t ⟨b, hb, j, hj, ht⟩
      obtain ⟨-, -, -, -, hNl, hlB, hq, -⟩ := (req_ok hpre) b hb
      have hc := e_cu b (by omega)
      refine ⟨b, j, hb, ?_, ?_, ?_⟩
      · simp only [nlog] at hj hlB; omega
      · rw [← e_nl b hb]; exact hj
      · simp only [logits_indicesIdx]; omega
    · intro hxi
      refine hz (Or.inl (d.input_ids.elems_mono ?_ hxi))
      rintro t ⟨b, hb, ⟨hl, ht⟩ | ⟨hdc, j, hj, ht⟩⟩
      · left
        refine ⟨b, hb, (hlast b hb).mp hl, ?_⟩
        have hq := e_qend b hb
        have := e_nl b hb
        simp only [input_idsIdx]; omega
      · right
        obtain ⟨-, -, -, -, hNl, hlB, hq, -⟩ := (req_ok hpre) b hb
        refine ⟨b, j, hb, ?_, ⟨(hdec b hb).mp hdc, ?_⟩, ?_⟩
        · simp only [ndraft, nlog] at hj hlB; omega
        · rw [← e_nd b hb]; exact hj
        · have hq := e_qend b hb
          have := e_nd b hb
          simp only [input_idsIdx]; omega

end Claims.CombineDraftTokens
