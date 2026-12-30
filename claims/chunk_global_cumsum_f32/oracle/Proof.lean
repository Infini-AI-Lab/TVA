import Claim
import TVA.Proof
import Proof.Basic
import Proof.Geo
import Proof.Num
import Proof.Trees
import Proof.Lane
import Proof.LaneGood
import Proof.TripLanes
import Proof.Trip
import Proof.TripWalk
import Proof.Loop
import Proof.Program

/-!
# The proof of `chunk_global_cumsum_f32`

Program `i` of the grid is the (sequence, head) pair `(i / H, i % H)`. It reads within
`R d` (the elements of `s`, and of `cu_seqlens` on a variable-length launch) and writes the elements of its
sequence at its head, `W d V i`; `Q d V i` says each of them holds a good value. `correct_of_safe`
composes the programs:

1. `Basic`, `Geo`, `TripLanes`: the body unfolded, the launch, the layout and the `int64`
   arithmetic of the lanes;
2. `Program.safe_program`: the prologue, then `Loop.safe_loop`, whose trips
   (`TripWalk.safe_trip`) keep the invariant `Inv`: the running sum is a tree of IEEE additions
   over the blocks done (`Lane.ZTree`), and each stored lane joins its scan tree with it into a
   tree bounded against `tol` (`LaneGood.lane_good`, `Num.good_of_tree`, with
   `Device.SumDepth` for the `tl.sum`);
3. below: distinct programs write disjoint bytes of `o` (distinct heads, or sequences that do not
   overlap), nobody writes what anybody reads, and the programs' results give the generated `Post`
   directly (values of `s` and `o` read back from the memories, `Ensures.scan` from each program's `Q`).
-/

namespace Claims.ChunkGlobalCumsum

open TVA

variable {d : Inst} {V : Vals d}

/-- A sequence ends before a later one starts. -/
theorem hi_le_lo (hAm : Assumes d V.cu) {n n' : Nat} (hnn : n < n')
    (hn' : n' < nseq d) : hi d V.cu n ≤ lo d V.cu n' := by
  cases hvv : d.varlen
  · rw [hi_false _ hvv, lo_false _ hvv]
    have : (n + 1) * d.T ≤ n' * d.T := Nat.mul_le_mul_right _ hnn
    have e : (n + 1) * d.T = n * d.T + d.T := by ring
    omega
  · rw [hi_true _ hvv, lo_true _ hvv]
    rw [nSeq_true hvv] at hn'
    exact Int.toNat_le_toNat (cuAt_mono_le hAm hvv hnn (by omega))

/-- Program `n·H + h` handles sequence `n` and head `h`. -/
theorem seqOf_mk (hd : d.ok) {n h : Nat} (hh : h < d.H) : seqOf d (n * d.H + h) = n := by
  unfold seqOf
  rw [Nat.add_comm, Nat.add_mul_div_right _ _ hd.H_pos, Nat.div_eq_of_lt hh, Nat.zero_add]

theorem headOf_mk {n h : Nat} (hh : h < d.H) : headOf d (n * d.H + h) = h := by
  unfold headOf
  rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hh]

/-- Elements `a·H + c` and `b·H + e` with `c, e < H` are equal only if `a = b` and `c = e`. -/
theorem idx_inj {H a b c e : Nat} (hH : 0 < H) (hc : c < H) (he : e < H)
    (h : a * H + c = b * H + e) : a = b ∧ c = e := by
  have h1 : (a * H + c) / H = a := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hH, Nat.div_eq_of_lt hc, Nat.zero_add]
  have h2 : (a * H + c) % H = c := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]
  have h3 : (b * H + e) / H = b := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hH, Nat.div_eq_of_lt he, Nat.zero_add]
  have h4 : (b * H + e) % H = e := by
    rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt he]
  rw [h] at h1 h2
  exact ⟨h1.symm.trans h3, h2.symm.trans h4⟩

/-- A program's elements are elements of `o` the launch writes. -/
theorem seqElems_sub (hd : d.ok) (hAm : Assumes d V.cu) {i : Nat} (hi : i < gridSize d) :
    seqElems d V i ⊆ oWrites d V.cu := by
  rintro e ⟨p, h1, h2, rfl⟩
  have hl := lenOf_le hAm hi
  have hla := lo_add_len hAm hi
  refine ⟨seqOf d i, p - loOf d V i, headOf d i, seqOf_lt hi, by omega, headOf_lt hd i, by
    change ((p - loOf d V i : ℕ) : ℤ) < (hiOf d V i : ℤ) - (loOf d V i : ℤ); omega, ?_⟩
  change p * d.H + headOf d i = (loOf d V i + (p - loOf d V i)) * d.H + headOf d i
  rw [show loOf d V i + (p - loOf d V i) = p by omega]

/-- A program writes elements of `o`. -/
theorem W_sub_o (hd : d.ok) (hAm : Assumes d V.cu) {i : Nat} (hi : i < gridSize d) :
    W d V i ⊆ d.o.elems (oElems d) := by
  refine d.o.elems_mono ?_
  rintro e ⟨p, h1, h2, rfl⟩
  exact ⟨p, headOf d i, lt_of_lt_of_le h2 (hiOf_le hd hAm hi), headOf_lt hd i, rfl⟩

/-- No program writes what a program reads. -/
theorem W_disj_R (hd : d.ok) (hAm : Assumes d V.cu) {i : Nat} (hi : i < gridSize d) :
    Disjoint (W d V i) (R d) := by
  rw [Set.disjoint_left]
  intro x hx hr
  have ho := W_sub_o hd hAm hi hx
  unfold R at hr
  rcases hr with hr | hr
  · exact Set.disjoint_left.mp hd.o_s_disj ho hr
  · split at hr
    · rename_i hv; exact Set.disjoint_left.mp (hd.o_cu_seqlens_disj hv) ho hr
    · exact hr

/-- Distinct programs write distinct elements. -/
theorem W_disj_W (hd : d.ok) (hAm : Assumes d V.cu) {i j : Nat}
    (hi : i < gridSize d) (hj : j < gridSize d) (hij : i ≠ j) : Disjoint (W d V i) (W d V j) := by
  refine Buf.elems_disjoint d.o ?_
  rw [Set.disjoint_left]
  rintro e ⟨p, hp1, hp2, rfl⟩ ⟨p', hq1, hq2, he⟩
  have hH := hd.H_pos
  have hhi := headOf_lt hd i
  have hhj := headOf_lt hd j
  obtain ⟨hpp, hh⟩ := idx_inj hH hhi hhj he
  subst hpp
  have hsi := seq_head (d := d) i
  have hsj := seq_head (d := d) j
  rcases Nat.lt_trichotomy (seqOf d i) (seqOf d j) with hlt | heq | hgt
  · have := hi_le_lo hAm hlt (seqOf_lt hj)
    unfold loOf hiOf at *
    omega
  · apply hij
    rw [← hsi, ← hsj, heq, hh]
  · have := hi_le_lo hAm hgt (seqOf_lt hi)
    unfold loOf hiOf at *
    omega

/-- **The programs' results give `Post`.** -/
theorem main_post (hd : d.ok) {init fin : Mem} (hvo : d.o.Valid init) (hAm : Assumes d V.cu)
    (hsr : SRead d V init)
    (hcr : d.varlen = true → ∀ i0, i0 < d.N + 1 →
      init.read d.idx_t (d.cu_seqlens.ptr (cu_seqlensIdx d i0)).addr = some (V.cu i0))
    (hloc : ∀ i : Fin (launch d).size, ∃ m : Mem,
      Q d V (i : Nat) m ∧ ∀ x ∈ R d ∪ W d V (i : Nat), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d V (i : Nat)) → fin x = init x) :
    Post d init fin := by
  have hframe : ∀ z, z ∉ d.o.elems (oWrites d V.cu) → fin z = init z := by
    intro z hz
    refine hfr z (fun i hzi => hz ?_)
    have hi : (i : Nat) < gridSize d := lt_of_lt_of_eq i.isLt (launch_size d)
    exact d.o.elems_mono (seqElems_sub hd hAm hi) hzi
  -- every element of a sequence holds a good value
  have hkey : ∀ n p h, n < nseq d → lo d V.cu n ≤ p → p < hi d V.cu n → h < d.H →
      ∃ v : F32, fin.read .f32 (d.o.ptr (p * d.H + h : Nat)).addr = some v ∧ Good d V n p h v := by
    intro n p h hn hp1 hp2 hh
    have hig : n * d.H + h < gridSize d := by
      unfold gridSize
      have : (n + 1) * d.H ≤ nseq d * d.H := Nat.mul_le_mul_right _ hn
      have e : (n + 1) * d.H = n * d.H + d.H := by ring
      omega
    have hfin : n * d.H + h < (launch d).size := by rw [launch_size]; exact hig
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨n * d.H + h, hfin⟩
    simp only [] at hQ hagree
    have hs := seqOf_mk hd (n := n) hh
    have hh' := headOf_mk (d := d) (n := n) hh
    have hlo : loOf d V (n * d.H + h) = lo d V.cu n := by unfold loOf; rw [hs]
    have hhi : hiOf d V (n * d.H + h) = hi d V.cu n := by unfold hiOf; rw [hs]
    obtain ⟨v, hread, hgood⟩ := hQ p (by rw [hlo]; exact hp1) (by rw [hhi]; exact hp2)
    rw [hh'] at hread
    rw [hs, hh'] at hgood
    refine ⟨v, ?_, hgood⟩
    rw [← hread]
    refine Mem.read_congr (fun x hx => hagree x (Or.inr ?_))
    refine Buf.span_sub_elems d.o (j := p * d.H + h) ?_ (by exact_mod_cast hx)
    exact ⟨p, by rw [hlo]; exact hp1, by rw [hhi]; exact hp2, by rw [hh']⟩
  -- every element of `o` can be read at the end
  have horead : ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
      ∃ v : F32, fin.read .f32 (d.o.ptr (oIdx d i0 i1)).addr = some v := by
    intro i0 i1 h0 h1
    by_cases hw : oIdx d i0 i1 ∈ oWrites d V.cu
    · obtain ⟨n, q, h, hn, hq, hh, hql, he⟩ := hw
      obtain ⟨h2, h3⟩ := idx_inj hd.H_pos h1 hh he
      have hql' : lo d V.cu n + q < hi d V.cu n := by
        change ((q : ℕ) : ℤ) < (hi d V.cu n : ℤ) - (lo d V.cu n : ℤ) at hql
        omega
      obtain ⟨v, hv, -⟩ := hkey n (lo d V.cu n + q) h hn (by omega) hql' hh
      rw [h2, h3]
      exact ⟨v, hv⟩
    · have hspan : ∀ x ∈ Mem.span .f32 (d.o.ptr (oIdx d i0 i1 : Int)).addr,
          x ∉ d.o.elems (oWrites d V.cu) := by
        rintro x hx ⟨j, hj, hxj⟩
        by_cases hje : j = oIdx d i0 i1
        · exact hw (hje ▸ hj)
        · exact Set.disjoint_left.mp (d.o.span_disjoint (i := (j : Int))
            (j := (oIdx d i0 i1 : Int)) (by exact_mod_cast hje)) hxj hx
      obtain ⟨v, hv⟩ := Buf.read_some d.o hvo (hd.o_fits i0 i1 h0 h1)
      refine ⟨v, ?_⟩
      rw [← hv]
      exact Mem.read_congr (fun x hx => hframe x (hspan x hx))
  refine ⟨V.s, fun i0 i1 => (fin.read .f32 (d.o.ptr (oIdx d i0 i1)).addr).getD default, V.cu,
    hsr, ?_, hcr, ⟨?_⟩, hframe⟩
  · intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := horead i0 i1 h0 h1
    simp only [hv, Option.getD_some]
  · intro n hn p hp1 hp2 h hh hIR
    obtain ⟨v, hv, hg⟩ := hkey n p h hn hp1 hp2 hh
    have hv' : fin.read .f32 (d.o.ptr (oIdx d p h)).addr = some v := hv
    simp only [hv', Option.getD_some]
    exact hg hIR

/-- **The claim**: each program is safe (`safe_program`), footprints are disjoint, and
`main_post` turns the programs' results into `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  obtain ⟨hvs, hvo, -, cu, hcr, hAm⟩ := hpre
  let V : Vals d := ⟨fun i0 i1 => (init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr).getD default, cu⟩
  have hsr : SRead d V init := by
    intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := Buf.read_some d.s hvs (hd.s_fits i0 i1 h0 h1)
    show init.read .f32 (d.s.ptr (sIdx d i0 i1 : Int)).addr =
      some ((init.read .f32 (d.s.ptr (sIdx d i0 i1 : Int)).addr).getD default)
    rw [hv]; rfl
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun _ => R d) (fun i => W d V i) (fun i m => Q d V i m)
    (launch_valid hd) ?_ ?_ ?_ ?_
  · intro i
    exact safe_program hd hvs hvo hsr hP hAm hcr (lt_of_lt_of_eq i.isLt (launch_size d)) (Launch.ctx_grid1_pid0_fin i)
  · intro i j hij
    have hi : (i : Nat) < gridSize d := lt_of_lt_of_eq i.isLt (launch_size d)
    have hj : (j : Nat) < gridSize d := lt_of_lt_of_eq j.isLt (launch_size d)
    have hij' : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
    exact Disjoint.union_right (W_disj_R hd hAm hi) (W_disj_W hd hAm hi hj hij')
  · intro i
    exact (W_disj_R hd hAm (lt_of_lt_of_eq i.isLt (launch_size d))).symm
  · intro fin hloc hfr
    exact main_post hd hvo hAm hsr hcr hloc hfr

end Claims.ChunkGlobalCumsum
