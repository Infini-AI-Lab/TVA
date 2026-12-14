import Proof.Basic
import Proof.Pad
import Proof.Pos
import Proof.Req

/-!
# `prepare_pos_seq_lens_i32`: `_prepare_pos_seq_lens_kernel`

Program `r < N` serves request `r`: it reads its entries of `idx_mapping`, `query_start_loc` and
`num_computed_tokens`, and writes `seq_lens[r]` and its tokens of `pos`. Program `N` writes
`seq_lens[N .. M)`. The proof:

1. `Proof.Pad`: the last program (`safe_pad`);
2. `Proof.Pos`: the positions loop of a request (`safe_posProg`);
3. `Proof.Req`: a request's program (`safe_req`);
4. `main`: by `correct_of_safe`; the requests' windows of `pos` are disjoint because
   `query_start_loc` is nondecreasing, and their entries of `seq_lens` are below `N`, the last
   program's at or above.
-/

namespace Claims.PreparePosSeqLens

open TVA

/-! ## One program -/

/-- **One program** of the grid is safe from `init`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : PreF d init) (E : Env)
    (i : Fin (launch d).size) :
    Safe E (R d init (i : Nat)) (W d init (i : Nat)) (fun _ m => Q d init (i : Nat) m) init
      ((model d).body ((launch d).ctx i)) := by
  have hiN : (i : Nat) < d.N + 1 := lt_of_lt_of_eq i.isLt (launch_size d)
  have hN := hd.grid_x
  have hnr := toInt_numReqs hN
  rw [body_eq]
  simp only [tl.program_id, tl.num_programs, launch_pid, launch_grid]
  by_cases hi : (i : Nat) < d.N
  · have hne : (IntV.ofNat (i : Nat) : I32).eq (IntV.ofNat (d.N + 1) - (1 : I32)) = false := by
      rw [IntV.eq_eq, IntV.I32.toInt_ofNat (by omega), hnr]
      simp only [Nat.cast_inj, decide_eq_false_iff_not]
      omega
    rw [hne]
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact safe_req hd hpre E i hi
  · have hiN' : (i : Nat) = d.N := by omega
    have heq : (IntV.ofNat (i : Nat) : I32).eq (IntV.ofNat (d.N + 1) - (1 : I32)) = true := by
      rw [IntV.eq_eq, IntV.I32.toInt_ofNat (by omega), hnr, hiN']
      simp
    rw [heq]
    simp only [↓reduceIte, R, W, Q, hi]
    exact safe_pad hd E init hpre.Vs _ hnr

/-! ## The footprints -/

/-- The elements of `seq_lens` program `i` writes. -/
def SL (d : Inst) (i : Nat) : Set Nat := if i < d.N then {i} else padElems d

/-- The elements of `pos` program `i` writes. -/
def PL (d : Inst) (init : Mem) (i : Nat) : Set Nat := if i < d.N then tokElems d init i else ∅

theorem W_eq (d : Inst) (init : Mem) (i : Nat) :
    W d init i = d.seq_lens.elems (SL d i) ∪ d.pos.elems (PL d init i) := by
  unfold W SL PL
  split_ifs
  · rfl
  · ext x
    simp [Buf.elems]

theorem SL_sub {d : Inst} {i : Nat} (hi : i < d.N + 1) : SL d i ⊆ seq_lensElems d := by
  intro j hj
  unfold SL at hj
  split_ifs at hj with h
  · rw [Set.mem_singleton_iff] at hj
    exact ⟨j, by omega, rfl⟩
  · exact ⟨j, by have := hj.2; omega, rfl⟩

theorem SL_lt {d : Inst} (hd : d.ok) {i : Nat} :
    ∀ j ∈ SL d i, j < d.seq_lens.len := by
  intro j hj
  unfold SL at hj
  split_ifs at hj with h
  · rw [Set.mem_singleton_iff] at hj; have := sl_N hd; omega
  · have := sl_M hd; exact lt_of_lt_of_le hj.2 this

theorem tok_lt {d : Inst} {init : Mem} (hpre : PreF d init) {i : Nat} (h : i < d.N) :
    ∀ j ∈ tokElems d init i, j < d.T := by
  intro j hj
  have h1 := qsl_le hpre (i + 1) d.N (by omega) (le_refl _)
  have h2 := hpre.qT
  have h3 := hj.2
  have : (j : Int) < d.T := by omega
  exact_mod_cast this

theorem PL_sub {d : Inst} {init : Mem} (hpre : PreF d init) {i : Nat} : PL d init i ⊆ posElems d := by
  intro j hj
  unfold PL at hj
  split_ifs at hj with h
  · exact ⟨j, tok_lt hpre h j hj, rfl⟩
  · exact absurd hj (Set.notMem_empty j)

theorem PL_lt {d : Inst} {init : Mem} (hpre : PreF d init) {i : Nat} :
    ∀ j ∈ PL d init i, j < d.pos.len := by
  intro j hj
  unfold PL at hj
  split_ifs at hj with h
  · have h1 := qsl_le hpre (i + 1) d.N (by omega) (le_refl _)
    have h2 := hpre.qN
    have h3 := hj.2
    have : (j : Int) < d.pos.len := by omega
    exact_mod_cast this
  · exact absurd hj (Set.notMem_empty j)

/-- What a program writes lies in the outputs' views. -/
theorem W_sub {d : Inst} {init : Mem} (hpre : PreF d init) {i : Nat}
    (hi : i < d.N + 1) :
    W d init i ⊆ d.seq_lens.elems (seq_lensElems d) ∪ d.pos.elems (posElems d) := by
  rw [W_eq]
  exact Set.union_subset_union (Buf.elems_mono _ (SL_sub hi)) (Buf.elems_mono _ (PL_sub hpre))

/-- What a program reads lies in the inputs' views. -/
theorem R_sub {d : Inst} {init : Mem} (hpre : PreF d init) (i : Nat) :
    R d init i ⊆ d.idx_mapping.elems (idx_mappingElems d) ∪
      d.query_start_loc.elems (query_start_locElems d) ∪
      d.num_computed_tokens.elems (num_computed_tokensElems d) := by
  unfold R
  split_ifs with h
  · refine Set.union_subset_union (Set.union_subset_union ?_ ?_) ?_
    · refine Buf.elems_mono _ fun j hj => ?_
      rw [Set.mem_singleton_iff] at hj
      exact ⟨j, by omega, rfl⟩
    · refine Buf.elems_mono _ fun j hj => ?_
      rcases hj with rfl | hj
      · exact ⟨j, by omega, rfl⟩
      · rw [Set.mem_singleton_iff] at hj; exact ⟨j, by omega, rfl⟩
    · refine Buf.elems_mono _ fun j hj => ?_
      have := hpre.slotC i h
      have hj' : (j : Int) = slotM d init i := hj
      exact ⟨j, by omega, rfl⟩
  · exact Set.empty_subset _

/-- The outputs' views share no byte with the inputs' views. -/
theorem out_in {d : Inst} (hd : d.ok) :
    Disjoint (d.seq_lens.elems (seq_lensElems d) ∪ d.pos.elems (posElems d))
      (d.idx_mapping.elems (idx_mappingElems d) ∪ d.query_start_loc.elems (query_start_locElems d) ∪
        d.num_computed_tokens.elems (num_computed_tokensElems d)) := by
  refine Disjoint.union_left ?_ ?_
  · exact Disjoint.union_right (Disjoint.union_right hd.seq_lens_idx_mapping_disj
      hd.seq_lens_query_start_loc_disj) hd.seq_lens_num_computed_tokens_disj
  · exact Disjoint.union_right (Disjoint.union_right hd.pos_idx_mapping_disj
      hd.pos_query_start_loc_disj) hd.pos_num_computed_tokens_disj

theorem SL_disjoint {d : Inst} {i j : Nat} (hi : i < d.N + 1) (hj : j < d.N + 1) (hij : i ≠ j) :
    Disjoint (SL d i) (SL d j) := by
  unfold SL
  rw [Set.disjoint_left]
  intro k hk hk'
  split_ifs at hk hk' with h1 h2 h2
  · rw [Set.mem_singleton_iff] at hk hk'; omega
  · rw [Set.mem_singleton_iff] at hk; exact absurd hk'.1 (by omega)
  · rw [Set.mem_singleton_iff] at hk'; exact absurd hk.1 (by omega)
  · omega

theorem PL_disjoint {d : Inst} {init : Mem} (hpre : PreF d init) {i j : Nat} (hij : i ≠ j) :
    Disjoint (PL d init i) (PL d init j) := by
  unfold PL
  rw [Set.disjoint_left]
  intro k hk hk'
  split_ifs at hk hk' with h1 h2
  · obtain ⟨a1, a2⟩ := hk
    obtain ⟨b1, b2⟩ := hk'
    rcases Nat.lt_or_gt_of_ne hij with h | h
    · have := qsl_le hpre (i + 1) j (by omega) (by omega)
      omega
    · have := qsl_le hpre (j + 1) i (by omega) (by omega)
      omega
  · exact hk'
  · exact hk
  · exact hk

/-- Programs `i ≠ j` write disjoint bytes, and `i` writes nothing `j` reads. -/
theorem W_disj {d : Inst} (hd : d.ok) {init : Mem} (hpre : PreF d init) {i j : Nat}
    (hi : i < d.N + 1) (hj : j < d.N + 1) (hij : i ≠ j) :
    Disjoint (W d init i) (R d init j ∪ W d init j) := by
  refine Disjoint.union_right ?_ ?_
  · exact Disjoint.mono (W_sub hpre hi) (R_sub hpre j) (out_in hd)
  · rw [W_eq, W_eq]
    have hc := hd.pos_seq_lens_disj
    refine Disjoint.union_left (Disjoint.union_right ?_ ?_) (Disjoint.union_right ?_ ?_)
    · exact Buf.elems_disjoint _ (SL_disjoint hi hj hij)
    · exact Disjoint.mono (Buf.elems_mono _ (SL_sub hi)) (Buf.elems_mono _ (PL_sub hpre)) hc.symm
    · exact Disjoint.mono (Buf.elems_mono _ (PL_sub hpre)) (Buf.elems_mono _ (SL_sub hj)) hc
    · exact Buf.elems_disjoint _ (PL_disjoint hpre hij)

/-! ## The postcondition -/

/-- The elements of `pos` some request's window holds. -/
def tokU (d : Inst) (init : Mem) : Set Nat :=
  {k : Nat | ∃ r : Nat, r < d.N ∧ qslM d init r ≤ (k : Int) ∧ (k : Int) < qslM d init (r + 1)}

/-- Request `r`'s entry of `seq_lens` in the final memory (program `r`'s `Q`). -/
theorem seq_fin {d : Inst} {init fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init (i : Nat) m ∧ ∀ x ∈ R d init (i : Nat) ∪ W d init (i : Nat), fin x = m x) {r : Nat} (hr : r < d.N) : ∃ v : I32,
      fin.read .i32 (d.seq_lens.ptr (r : Int)).addr = some v ∧
      v.toInt = computedM d init r + qlenM d init r := by
  have hsz := launch_size d
  obtain ⟨m, hQ, hag⟩ := hloc ⟨r, by omega⟩
  simp only [Q, hr, ↓reduceIte] at hQ
  obtain ⟨v, hv, hvv⟩ := hQ.1
  refine ⟨v, ?_, hvv⟩
  rw [← hv]
  refine Mem.read_congr fun x hx => hag x (Or.inr ?_)
  simp only [W, hr, ↓reduceIte]
  exact Or.inl (Buf.span_sub_elems _ (Set.mem_singleton r) hx)

/-- Request `r`'s positions in the final memory (program `r`'s `Q`). -/
theorem pos_fin {d : Inst} {init fin : Mem} (hpre : PreF d init)
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init (i : Nat) m ∧ ∀ x ∈ R d init (i : Nat) ∪ W d init (i : Nat), fin x = m x) {r : Nat} (hr : r < d.N) {j : Nat} (hj : (j : Int) < qlenM d init r) : ∃ v : I64,
      fin.read .i64 (d.pos.ptr (qslM d init r + (j : Int))).addr = some v ∧
      v.toInt = computedM d init r + (j : Int) := by
  have hsz := launch_size d
  obtain ⟨m, hQ, hag⟩ := hloc ⟨r, by omega⟩
  simp only [Q, hr, ↓reduceIte] at hQ
  obtain ⟨v, hv, hvv⟩ := hQ.2 j hj
  refine ⟨v, ?_, hvv⟩
  rw [← hv]
  have h0 : 0 ≤ qslM d init r :=
    le_trans hpre.q0 (qsl_le hpre 0 r (by omega) (by omega))
  obtain ⟨k, hk⟩ : ∃ k : Nat, (k : Int) = qslM d init r + (j : Int) :=
    ⟨_, Int.toNat_of_nonneg (by omega)⟩
  rw [← hk]
  refine Mem.read_congr fun x hx => hag x (Or.inr ?_)
  simp only [W, hr, ↓reduceIte]
  refine Or.inr (Buf.span_sub_elems _ ?_ hx)
  show qslM d init r ≤ (k : Int) ∧ (k : Int) < qslM d init (r + 1)
  simp only [qlenM] at hj
  omega

/-- The padding entries in the final memory (program `N`'s `Q`). -/
theorem pad_fin {d : Inst} {init fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init (i : Nat) m ∧ ∀ x ∈ R d init (i : Nat) ∪ W d init (i : Nat), fin x = m x) {r : Nat} (hr1 : d.N ≤ r) (hr2 : r < d.M) : ∃ v : I32,
      fin.read .i32 (d.seq_lens.ptr (r : Int)).addr = some v ∧ v.toInt = 0 := by
  have hsz := launch_size d
  obtain ⟨m, hQ, hag⟩ := hloc ⟨d.N, by omega⟩
  simp only [Q, lt_irrefl, ↓reduceIte] at hQ
  obtain ⟨v, hv, hvv⟩ := hQ r hr1 hr2
  refine ⟨v, ?_, hvv⟩
  rw [← hv]
  refine Mem.read_congr fun x hx => hag x (Or.inr ?_)
  simp only [W, lt_irrefl, ↓reduceIte]
  exact Buf.span_sub_elems _ (show d.N ≤ r ∧ r < d.M from ⟨hr1, hr2⟩) hx

/-- Bytes outside every program's footprint are unchanged; the footprints lie in the windows
and the padding. -/
theorem frame_fin {d : Inst} {init fin : Mem}
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) {z : Int}
    (hz : z ∉ d.seq_lens.elems {r | r < d.N ∨ r < d.M} ∪ d.pos.elems (tokU d init)) :
      fin z = init z := by
  have hsz := launch_size d
  refine hfr z fun i hzi => hz ?_
  have hi : (i : Nat) < d.N + 1 := lt_of_lt_of_eq i.isLt hsz
  rw [W_eq] at hzi
  rcases hzi with h | h
  · refine Or.inl (Buf.elems_mono _ ?_ h)
    intro k hk
    unfold SL at hk
    split_ifs at hk with h1
    · rw [Set.mem_singleton_iff] at hk; exact Or.inl (by omega)
    · exact Or.inr hk.2
  · refine Or.inr (Buf.elems_mono _ ?_ h)
    intro k hk
    unfold PL at hk
    split_ifs at hk with h1
    · exact ⟨i, h1, hk.1, hk.2⟩
    · exact absurd hk (Set.notMem_empty k)

/-- An element of `pos` outside every window is unchanged. -/
theorem pos_unchanged {d : Inst} (hd : d.ok) {init : Mem} {fin : Mem}
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x)
    {i0 : Nat} (hi0 : i0 < d.T) (hw : i0 ∉ tokU d init) :
    ∀ x ∈ Mem.span .i64 (d.pos.ptr (i0 : Int)).addr, fin x = init x := by
  intro x hx
  refine hfr x fun i hxi => ?_
  have hsz := launch_size d
  have hi : (i : Nat) < d.N + 1 := lt_of_lt_of_eq i.isLt hsz
  rw [W_eq] at hxi
  rcases hxi with h | ⟨k, hk, hxk⟩
  · have h1 := Buf.elems_mono d.seq_lens (SL_sub hi) h
    have h2 : x ∈ d.pos.elems (posElems d) := ⟨i0, ⟨i0, hi0, rfl⟩, hx⟩
    exact Set.disjoint_left.mp hd.pos_seq_lens_disj h2 h1
  · by_cases hk0 : k = i0
    · subst hk0
      refine hw ?_
      unfold PL at hk
      split_ifs at hk with h1
      · exact ⟨i, h1, hk.1, hk.2⟩
      · exact absurd hk (Set.notMem_empty k)
    · have hne : (k : Int) ≠ (i0 : Int) := by exact_mod_cast hk0
      exact Set.disjoint_left.mp (d.pos.span_disjoint hne) hxk hx

theorem post_of {d : Inst} (hd : d.ok) {init : Mem} (hpre : PreF d init) {fin : Mem}
    (hloc : ∀ i : Fin (launch d).size,
      ∃ m, Q d init (i : Nat) m ∧ ∀ x ∈ R d init (i : Nat) ∪ W d init (i : Nat), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    Post d init fin := by
  have hnN := hd.grid_x
  let pk64 := fun (m : Mem) (b : Buf .i64) (j : Nat) => (m.read .i64 (b.ptr j).addr).getD 0
  let pk32 := fun (m : Mem) (b : Buf .i32) (j : Nat) => (m.read .i32 (b.ptr j).addr).getD 0
  -- the values read from `init`
  have hqF : ∀ r, r < d.N + 1 → (pk32 init d.query_start_loc r).toInt = qslM d init r := by
    intro r hr
    obtain ⟨v, hv⟩ := Buf.read_some d.query_start_loc hpre.Vq (i := r) (by have := qsl_len hd; omega)
    simp only [pk32, hv, Option.getD_some]
    exact (rd32_of_read hv).symm
  have hsF : ∀ r, r < d.N → (pk64 init d.idx_mapping r).toInt = slotM d init r := by
    intro r hr
    obtain ⟨v, hv⟩ := Buf.read_some d.idx_mapping hpre.Vi (i := r) (by have := idx_len hd; omega)
    simp only [pk64, hv, Option.getD_some]
    exact (rd64_of_read hv).symm
  have hcF : ∀ r, r < d.N →
      (pk32 init d.num_computed_tokens (Int.toNat (slotM d init r))).toInt = computedM d init r := by
    intro r hr
    obtain ⟨hs0, hs1⟩ := hpre.slot r hr
    obtain ⟨v, hv⟩ := Buf.read_some d.num_computed_tokens hpre.Vc
      (i := Int.toNat (slotM d init r)) (by omega)
    simp only [pk32, hv, Option.getD_some]
    have e : ((Int.toNat (slotM d init r) : Nat) : Int) = slotM d init r := Int.toNat_of_nonneg hs0
    have := rd32_of_read hv
    rw [e] at this
    simp only [computedM]
    exact this.symm
  have hcomp : ∀ r, r < d.N → computed d (pk64 init d.idx_mapping) (pk32 init d.num_computed_tokens) r
      = computedM d init r := by
    intro r hr
    simp only [computed, slot]
    rw [hsF r hr]; exact hcF r hr
  have hqlen : ∀ r, r < d.N → qlen d (pk32 init d.query_start_loc) r = qlenM d init r := by
    intro r hr
    simp only [qlen, qsl, qlenM]
    rw [hqF r (by omega), hqF (r + 1) (by omega)]
  have hqsl : ∀ r, r < d.N + 1 → qsl d (pk32 init d.query_start_loc) r = qslM d init r :=
    fun r hr => hqF r hr
  have hq0 : ∀ r, r < d.N + 1 → 0 ≤ qslM d init r :=
    fun r hr => le_trans hpre.q0 (qsl_le hpre 0 r (by omega) (by omega))
  -- final reads of `pos`
  have hposread : ∀ i0, i0 < d.T → ∃ v, fin.read .i64 (d.pos.ptr (i0 : Int)).addr = some v := by
    intro i0 hi0
    by_cases hw : i0 ∈ tokU d init
    · obtain ⟨r, hr, h1, h2⟩ := hw
      have hq := hq0 r (by omega)
      obtain ⟨j, hj⟩ : ∃ j : Nat, (j : Int) = (i0 : Int) - qslM d init r :=
        ⟨_, Int.toNat_of_nonneg (by omega)⟩
      obtain ⟨v, hv, -⟩ := pos_fin hpre hloc hr (j := j) (by simp only [qlenM]; omega)
      refine ⟨v, ?_⟩
      have e : qslM d init r + (j : Int) = (i0 : Int) := by omega
      rwa [e] at hv
    · have hposl : i0 < d.pos.len := lt_of_lt_of_le hi0 (pos_len hd)
      obtain ⟨v, hv⟩ := Buf.read_some d.pos hpre.Vp hposl
      refine ⟨v, ?_⟩
      rw [← hv]
      exact Mem.read_congr fun x hx => pos_unchanged hd hfr hi0 hw x hx
  refine ⟨pk64 fin d.pos, pk32 fin d.seq_lens, pk64 init d.idx_mapping,
    pk32 init d.query_start_loc, pk32 init d.num_computed_tokens, ?_, ?_, ?_, ?_, ?_,
    ⟨?_, ?_, ?_⟩, ?_⟩
  · intro i0 hi0
    obtain ⟨v, hv⟩ := hposread i0 hi0
    simp only [pk64, posIdx, hv, Option.getD_some]
  · intro i0 hi0
    have : ∃ v, fin.read .i32 (d.seq_lens.ptr (i0 : Int)).addr = some v := by
      by_cases h : i0 < d.N
      · obtain ⟨v, hv, -⟩ := seq_fin hloc h; exact ⟨v, hv⟩
      · obtain ⟨v, hv, -⟩ := pad_fin hloc (r := i0) (by omega) (by omega); exact ⟨v, hv⟩
    obtain ⟨v, hv⟩ := this
    simp only [pk32, seq_lensIdx, hv, Option.getD_some]
  · intro i0 hi0
    obtain ⟨v, hv⟩ := Buf.read_some d.idx_mapping hpre.Vi (i := i0) (by have := idx_len hd; omega)
    simp only [pk64, idx_mappingIdx, hv, Option.getD_some]
  · intro i0 hi0
    obtain ⟨v, hv⟩ := Buf.read_some d.query_start_loc hpre.Vq (i := i0)
      (by have := qsl_len hd; omega)
    simp only [pk32, query_start_locIdx, hv, Option.getD_some]
  · intro i0 hi0
    obtain ⟨v, hv⟩ := Buf.read_some d.num_computed_tokens hpre.Vc (i := i0)
      (by have := nct_len hd; omega)
    simp only [pk32, num_computed_tokensIdx, hv, Option.getD_some]
  · -- seq
    intro r hr
    obtain ⟨v, hv, hvv⟩ := seq_fin hloc hr
    have : pk32 fin d.seq_lens r = v := by simp only [pk32, hv, Option.getD_some]
    rw [this, hvv, hcomp r hr, hqlen r hr]
  · -- positions
    intro r hr j hj
    have hq := hq0 r (by omega)
    rw [hqlen r hr] at hj
    have hjj : (j : Int) < qlenM d init r := by omega
    obtain ⟨v, hv, hvv⟩ := pos_fin hpre hloc hr hjj
    rw [hqsl r (by omega)]
    have e : ((Int.toNat (qslM d init r + (j : Int)) : Nat) : Int) = qslM d init r + (j : Int) :=
      Int.toNat_of_nonneg (by omega)
    have : pk64 fin d.pos (Int.toNat (qslM d init r + (j : Int))) = v := by
      simp only [pk64]; rw [e, hv]; rfl
    rw [this, hvv, hcomp r hr]
  · -- zeros
    intro r hr hNr
    obtain ⟨v, hv, hvv⟩ := pad_fin hloc hNr (by omega)
    have : pk32 fin d.seq_lens r = v := by simp only [pk32, hv, Option.getD_some]
    rw [this, hvv]
  · -- the frame
    intro z hz
    refine frame_fin hfr fun hz' => hz ?_
    rcases hz' with h | h
    · exact Or.inr (Buf.elems_mono d.seq_lens (S := {r | r < d.N ∨ r < d.M}) (T := seq_lensElems d)
        (fun k hk => ⟨k, by have hk' : k < d.N ∨ k < d.M := hk; omega, rfl⟩) h)
    · refine Or.inl (Buf.elems_mono _ ?_ h)
      rintro k ⟨r, hr, h1, h2⟩
      have hq := hq0 r (by omega)
      have hle := qsl_le hpre (r + 1) d.N (by omega) (le_refl _)
      have hT := hpre.qT
      obtain ⟨j, hj⟩ : ∃ j : Nat, (j : Int) = (k : Int) - qslM d init r :=
        ⟨_, Int.toNat_of_nonneg (by omega)⟩
      refine ⟨r, j, hr, by omega, ?_, ?_⟩
      · rw [hqlen r hr]; simp only [qlenM]; omega
      · simp only [posIdx]
        rw [hqsl r (by omega)]
        omega

/-! ## The claim -/

/-- **The claim.** Each program is safe on its own footprints (`safe_program`), the footprints
are disjoint, and the programs' results give `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre0
  have hpre := preF_of hd hpre0
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsz := launch_size d
  refine correct_of_safe (fun i => R d init (i : Nat)) (fun i => W d init (i : Nat))
    (fun i m => Q d init (i : Nat) m) (launch_valid hd) (fun i => safe_program hd hpre _ i)
    (fun i j hij => W_disj hd hpre (by omega) (by omega) (fun h => hij (Fin.ext h)))
    (fun i => ?_) (fun fin hloc hfr => post_of hd hpre hloc hfr)
  have hi : (i : Nat) < d.N + 1 := lt_of_lt_of_eq i.isLt hsz
  exact Disjoint.symm (Disjoint.mono (W_sub hpre hi) (R_sub hpre _) (out_in hd))

end Claims.PreparePosSeqLens
