import Proof.Program

/-!
# `compute_position_i64`: `compute_position_kernel`

Program `b` serves request `b`: it reads its `extend_prefix_lens[b]` and the lengths `0 … b`, and
writes its positions `mstart(b) … mstart(b) + mlen(b) - 1` of `positions` and element `b` of
`extend_start_loc`.
The proof has three steps:

1. `Proof/Trip.lean`: one trip of the 512-wide store loop is safe (`safe_trip`);
2. `Proof/Program.lean`: the summing loop (`safe_sum`), the store loop and the mstart
   (`safe_tail`), and the whole body (`safe_program`);
3. `main`: by `correct_of_safe`; the positions of distinct requests do not meet because the
   running sums grow (`posElems_disjoint`), the outputs share no byte with the inputs, and the
   programs' results give `Post`.
-/

namespace Claims.ComputePosition

open TVA

/-! ## Footprints of distinct programs -/

/-- Distinct requests write distinct elements of `positions`. -/
theorem posElems_disjoint {d : Inst} {init : Mem} (hpre : Pre d init) {i j : Nat} (hij : i ≠ j)
    (hi : i < d.bs) (hj : j < d.bs) : Disjoint (posElems d init i) (posElems d init j) := by
  have key : ∀ {a c : Nat}, a < c → c < d.bs →
      Disjoint (posElems d init a) (posElems d init c) := by
    intro a c hac hc
    rw [Set.disjoint_left]
    rintro x ⟨p, hp, hx⟩ ⟨q, -, hx'⟩
    have h := start_succ_le hpre hac (le_of_lt hc)
    have hq : (0 : Int) ≤ (q : Int) := by exact_mod_cast Nat.zero_le q
    linarith
  rcases lt_or_gt_of_ne hij with h | h
  · exact key h hj
  · exact (key h hi).symm

/-- The bytes a program reads lie in the elements of the lengths, or of the prefixes when there are prefixes. -/
theorem R_sub {d : Inst} {j : Nat} (hj : j < d.bs) {x : Int} (hx : x ∈ R d j) :
    x ∈ d.extend_seq_lens.elems (extend_seq_lensElems d) ∨
      (d.hasPrefix = true ∧ x ∈ d.extend_prefix_lens.elems (extend_prefix_lensElems d)) := by
  rcases hx with hx | hx
  · refine Or.inl (d.extend_seq_lens.elems_mono ?_ hx)
    intro k hk
    exact seq_mem d (lt_of_le_of_lt hk hj)
  · by_cases hP : d.hasPrefix = true
    · rw [ite_eq_left hP] at hx
      refine Or.inr ⟨hP, d.extend_prefix_lens.elems_mono ?_ hx⟩
      intro k hk
      rw [Set.mem_singleton_iff] at hk
      subst hk
      exact prefix_mem d hj
    · rw [ite_eq_right hP] at hx
      exact absurd hx (Set.notMem_empty x)

/-- The bytes a program writes lie in the elements of the two outputs. -/
theorem W_sub {d : Inst} {init : Mem} (hpre : Pre d init) {i : Nat} (hi : i < d.bs)
    {x : Int} (hx : x ∈ W d init i) :
    x ∈ d.positions.elems (positionsElems d) ∨ x ∈ d.extend_start_loc.elems (extend_start_locElems d) := by
  rcases hx with hx | hx
  · exact Or.inl (d.positions.elems_mono (posElems_sub hpre hi) hx)
  · refine Or.inr (d.extend_start_loc.elems_mono ?_ hx)
    intro k hk
    rw [Set.mem_singleton_iff] at hk
    subst hk
    exact start_mem d hi

/-- No program writes what any program reads. -/
theorem W_disj_R {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i j : Nat}
    (hi : i < d.bs) (hj : j < d.bs) : Disjoint (W d init i) (R d j) := by
  rw [Set.disjoint_left]
  intro x hW hR
  rcases W_sub hpre hi hW with hx | hx <;> rcases R_sub hj hR with hy | ⟨hP, hy⟩
  · exact Set.disjoint_left.mp hd.positions_extend_seq_lens_disj hx hy
  · exact Set.disjoint_left.mp (hd.positions_extend_prefix_lens_disj hP) hx hy
  · exact Set.disjoint_left.mp hd.extend_start_loc_extend_seq_lens_disj hx hy
  · exact Set.disjoint_left.mp (hd.extend_start_loc_extend_prefix_lens_disj hP) hx hy

/-- Distinct programs write distinct bytes. -/
theorem W_disj_W {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i j : Nat}
    (hij : i ≠ j) (hi : i < d.bs) (hj : j < d.bs) : Disjoint (W d init i) (W d init j) := by
  have hsl : ∀ {k : Nat}, k < d.bs → ({k} : Set Nat) ⊆ extend_start_locElems d := by
    intro k hk k' hk'
    rw [Set.mem_singleton_iff] at hk'
    subst hk'
    exact start_mem d hk
  refine Disjoint.union_left (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_)
  · exact d.positions.elems_disjoint (posElems_disjoint hpre hij hi hj)
  · exact hd.positions_extend_start_loc_disj.mono (d.positions.elems_mono (posElems_sub hpre hi))
      (d.extend_start_loc.elems_mono (hsl hj))
  · exact (hd.positions_extend_start_loc_disj.mono (d.positions.elems_mono (posElems_sub hpre hj))
      (d.extend_start_loc.elems_mono (hsl hi))).symm
  · exact d.extend_start_loc.elems_disjoint (by simpa using hij)

/-! ## The claim -/

/-- A program index of the launch is a request of the batch. -/
theorem idx_lt {d : Inst} (i : Fin (launch d).size) : (i : Nat) < d.bs :=
  lt_of_lt_of_eq i.isLt (launch_size d)

/-- Request `b`'s positions hold the values the program wrote, in the final memory. -/
theorem fin_pos {d : Inst} {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init (i : Nat) m ∧
      ∀ x ∈ R d (i : Nat) ∪ W d init (i : Nat), fin x = m x) :
    ∀ b, b < d.bs → ∀ j : Nat, (j : Int) < mlen d init b → ∃ v : I64,
      fin.read .i64 (d.positions.ptr (mstart d init b + (j : Int))).addr = some v ∧
      v.toInt = mpre d init b + (j : Int) := by
  intro b hb j hj
  obtain ⟨m, ⟨hQ, -⟩, hframe⟩ := hloc ⟨b, (launch_size d).symm ▸ hb⟩
  obtain ⟨v, hv, hvv⟩ := hQ j hj hj
  refine ⟨v, ?_, hvv⟩
  have hs0 := start_nonneg hpre (le_of_lt hb)
  have hjn : mstart d init b + (j : Int) = (((mstart d init b + (j : Int)).toNat : Nat) : Int) :=
    (Int.toNat_of_nonneg (by have := Nat.zero_le j; omega)).symm
  have hjin : (mstart d init b + (j : Int)).toNat ∈ posElems d init b :=
    ⟨j, hj, by rw [← hjn]⟩
  rw [Mem.read_congr (m₂ := m) fun x hx => hframe x (Or.inr (Or.inl ?_))]
  · exact hv
  · rw [hjn] at hx
    exact Buf.span_sub_elems d.positions hjin hx

/-- Request `b`'s start holds in the final memory. -/
theorem fin_start {d : Inst} {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init (i : Nat) m ∧
      ∀ x ∈ R d (i : Nat) ∪ W d init (i : Nat), fin x = m x) :
    ∀ b, b < d.bs → ∃ v : I32, fin.read .i32 (d.extend_start_loc.ptr (b : Int)).addr = some v ∧
      v.toInt = mstart d init b := by
  intro b hb
  obtain ⟨m, ⟨-, v, hv, hvv⟩, hframe⟩ := hloc ⟨b, (launch_size d).symm ▸ hb⟩
  refine ⟨v, ?_, hvv⟩
  rw [Mem.read_congr (m₂ := m) fun x hx =>
    hframe x (Or.inr (Or.inr (Buf.span_sub_elems d.extend_start_loc (by simp) hx)))]
  exact hv

/-- Every byte no program writes keeps its initial value. -/
theorem fin_frame {d : Inst} {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    ∀ z, z ∉ d.positions.elems (posOut d init) →
      z ∉ d.extend_start_loc.elems {b | b < d.bs} → fin z = init z := by
  intro z hz1 hz2
  refine hfr z fun i hzi => ?_
  rcases hzi with ⟨j, hj, hx⟩ | ⟨j, hj, hx⟩
  · exact hz1 ⟨j, posElems_lt hpre (idx_lt i) hj, hx⟩
  · rw [Set.mem_singleton_iff] at hj
    subst hj
    exact hz2 ⟨(i : Nat), idx_lt i, hx⟩

/-! ## The generated `Post` -/

/-- Request `b`'s positions: every position below `mstart n` is some request's. -/
theorem exists_req (d : Inst) (init : Mem) (n : Nat) :
    ∀ j : Nat, (j : Int) < mstart d init n →
      ∃ b, b < n ∧ mstart d init b ≤ j ∧ (j : Int) < mstart d init b + mlen d init b := by
  induction n with
  | zero => intro j hj; simp [mstart] at hj; omega
  | succ n ih =>
    intro j hj
    rw [start_succ] at hj
    by_cases h : (j : Int) < mstart d init n
    · obtain ⟨b, hb, h1, h2⟩ := ih j h
      exact ⟨b, by omega, h1, h2⟩
    · exact ⟨n, by omega, by omega, hj⟩

/-- Two elements of a buffer sharing a byte are the same element. -/
theorem span_eq {dt : DType} (b : Buf dt) {i j : Nat} {z : Int}
    (hi : z ∈ Mem.span dt (b.ptr (i : Int)).addr) (hj : z ∈ Mem.span dt (b.ptr (j : Int)).addr) :
    i = j := by
  by_contra h
  exact Set.disjoint_left.mp (b.span_disjoint (by exact_mod_cast h)) hi hj

/-- An element outside a set `S` has no byte in `b.elems S`. -/
theorem not_mem_elems {dt : DType} (b : Buf dt) {S : Set Nat} {t : Nat} (ht : t ∉ S) {z : Int}
    (hz : z ∈ Mem.span dt (b.ptr (t : Int)).addr) : z ∉ b.elems S := by
  rintro ⟨j, hj, hjz⟩
  exact ht (span_eq b hz hjz ▸ hj)

/-- **`Post`** from the programs' post-conditions: the values are read back from the memories. -/
theorem post_of {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init (i : Nat) m ∧
      ∀ x ∈ R d (i : Nat) ∪ W d init (i : Nat), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    Post d init fin := by
  have po1 := fin_pos hpre fin hloc
  have po2 := fin_start hpre fin hloc
  have po3 := fin_frame hpre fin hfr
  obtain ⟨hv_pos, hv_st, hv_pf, hv_seq, -⟩ := id hpre
  let posP := fun i => pk64 fin d.positions i
  let stP := fun i => pk32 fin d.extend_start_loc i
  let prefP := fun i => pk32 init d.extend_prefix_lens i
  let seqP := fun i => pk32 init d.extend_seq_lens i
  have e_len : ∀ b, b < d.bs → mlen d init b = len d seqP b := fun b hb =>
    valOf_pick hv_seq (lt_of_lt_of_le hb hd.lens_len)
  have e_start : ∀ b, b ≤ d.bs → mstart d init b = start d seqP b := fun b hb => by
    simp only [mstart, start]
    exact Finset.sum_congr rfl fun i hi => e_len i (by have := Finset.mem_range.mp hi; omega)
  have e_pre : ∀ b, b < d.bs → mpre d init b = pre d prefP b := fun b hb => by
    simp only [mpre, pre]
    split_ifs with hP
    · exact valOf_pick (hv_pf hP) (lt_of_lt_of_le hb (hd.prefix_len hP))
    · rfl
  have hs_nonneg : ∀ b, b ≤ d.bs → 0 ≤ mstart d init b := fun b hb => start_nonneg hpre hb
  -- every element of `positions` holds a value in `fin`
  have hpres_rd : ∀ j, j < d.total → ∃ v : I64, fin.read .i64 (d.positions.ptr (j : Int)).addr = some v := by
    intro j hj
    by_cases hw : (j : Int) < mstart d init d.bs
    · obtain ⟨b, hb, h1, h2⟩ := exists_req d init d.bs j hw
      obtain ⟨v, hv, -⟩ := po1 b hb (j - (mstart d init b).toNat) (by
        have := hs_nonneg b (le_of_lt hb)
        have := Int.toNat_of_nonneg this
        push_cast [Nat.cast_sub (show (mstart d init b).toNat ≤ j by omega)]
        omega)
      refine ⟨v, ?_⟩
      have hk : mstart d init b + ((j - (mstart d init b).toNat : Nat) : Int) = (j : Int) := by
        have := hs_nonneg b (le_of_lt hb)
        have := Int.toNat_of_nonneg this
        push_cast [Nat.cast_sub (show (mstart d init b).toNat ≤ j by omega)]
        omega
      rw [hk] at hv; exact hv
    · obtain ⟨v, hv⟩ := Buf.read_some d.positions hv_pos (lt_of_lt_of_le hj hd.total_len)
      refine ⟨v, ?_⟩
      rw [← hv]
      refine Mem.read_congr fun x hx => po3 x (not_mem_elems d.positions hw hx) ?_
      intro hxs
      refine Set.disjoint_left.mp hd.positions_extend_start_loc_disj
        (d.positions.span_sub_elems (pos_mem d hj) hx) (d.extend_start_loc.elems_mono ?_ hxs)
      intro k hk; exact start_mem d hk
  refine ⟨posP, stP, prefP, seqP, ?_, ?_, ?_, ?_, ⟨?_, ?_⟩, ?_⟩
  · intro i hi
    obtain ⟨v, hv⟩ := hpres_rd i hi
    show fin.read .i64 (d.positions.ptr (i : Int)).addr = some (pk64 fin d.positions i)
    simp only [pk64, hv, Option.getD_some]
  · intro i hi
    obtain ⟨v, hv, -⟩ := po2 i hi
    show fin.read .i32 (d.extend_start_loc.ptr (i : Int)).addr = some (pk32 fin d.extend_start_loc i)
    simp only [pk32, hv, Option.getD_some]
  · intro hP i hi
    exact read_pk32 (i := i) (hv_pf hP) (lt_of_lt_of_le hi (hd.prefix_len hP))
  · intro i hi
    exact read_pk32 (i := i) hv_seq (lt_of_lt_of_le hi hd.lens_len)
  · -- the positions
    intro b hb j hj
    have hj' : (j : Int) < mlen d init b := by rw [e_len b hb]; exact Int.lt_toNat.mp hj
    obtain ⟨v, hv, hvv⟩ := po1 b hb j hj'
    have hs0 := hs_nonneg b (le_of_lt hb)
    have hk : ((start d seqP b + j).toNat : Int) = mstart d init b + j := by
      rw [← e_start b (le_of_lt hb)]
      exact Int.toNat_of_nonneg (by omega)
    have hr : fin.read .i64 (d.positions.ptr (((start d seqP b + j).toNat : Nat) : Int)).addr = some v := by
      rw [hk]; exact hv
    show (pk64 fin d.positions (start d seqP b + j).toNat).toInt = _
    simp only [pk64, hr, Option.getD_some]
    rw [hvv, e_pre b hb]
  · -- the starts
    intro b hb
    obtain ⟨v, hv, hvv⟩ := po2 b hb
    show (pk32 fin d.extend_start_loc b).toInt = _
    simp only [pk32, hv, Option.getD_some]
    rw [hvv, e_start b (le_of_lt hb)]
  · -- the frame
    intro z hz
    refine po3 z ?_ ?_
    · intro hxp
      refine hz (Or.inl (d.positions.elems_mono ?_ hxp))
      rintro j hj
      have h1 : (j : Int) < d.total := lt_of_lt_of_le hj (start_total hpre)
      refine ⟨j, by exact_mod_cast h1, ?_, rfl⟩
      rw [← e_start d.bs le_rfl]; exact hj
    · intro hxs
      refine hz (Or.inr (d.extend_start_loc.elems_mono ?_ hxs))
      intro b hb
      exact start_mem d hb

/-- **The claim.** Each program is safe on its own footprints (`safe_program`), the footprints
are disjoint, and the programs' results give `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => R d (i : Nat)) (fun i => W d init (i : Nat))
    (fun i m => Q d init (i : Nat) m) (launch_valid hd) (fun i => safe_program hd hpre _ i)
    ?_ ?_ ?_
  · intro i j hij
    have hne : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
    exact Disjoint.union_right (W_disj_R hd hpre (idx_lt i) (idx_lt j))
      (W_disj_W hd hpre hne (idx_lt i) (idx_lt j))
  · intro i
    exact (W_disj_R hd hpre (idx_lt i) (idx_lt i)).symm
  · intro fin hloc hfr
    exact post_of hd hpre fin hloc hfr

end Claims.ComputePosition
