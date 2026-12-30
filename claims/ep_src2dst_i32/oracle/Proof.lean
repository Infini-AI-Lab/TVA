import Proof.Basic
import Proof.Search
import Proof.Block

/-!
# `ep_src2dst_i32`: `compute_src2dst_triton_kernel`

Program `p` reads all `n` sorted ids (its binary search) and its block of `reorder_ids`, and
writes the elements `reorder_ids[j]` of its block of sorted positions `j`. The proof:

1. `Proof.Search`: lines 42–51 read only sorted ids and find the number of leading negative ids
   (`safe_searchIte`, the loop by `safe_while` with the variant `right - left`);
2. `Proof.Block`: lines 53–59 (`safe_rest`) and the whole program (`safe_program`);
3. `main`: by `correct_of_safe`. The written elements of two programs differ because the entries of
   `reorder_ids` are distinct (`Pre`), and the output shares no byte with an input (`Inst.ok`).
-/

namespace Claims.EpSrc2Dst

open TVA Block

/-- The written elements of distinct programs are distinct. -/
theorem outE_disjoint {d : Inst} {init : Mem} (hpre : Pre d init) {p q : Nat} (hpq : p ≠ q) :
    Disjoint (outE d init p) (outE d init q) := by
  rw [Set.disjoint_left]
  rintro k ⟨j, hj, hjk⟩ ⟨j', hj', hjk'⟩
  have e := (pf hpre).2.2.2.2.2 j j' hj.2.2 hj'.2.2 (by rw [hjk, hjk'])
  subst e
  exact hpq (tile_unique hj hj')

/-- The written elements lie in `src2dst`. -/
theorem outE_lt {d : Inst} {init : Mem} (hpre : Pre d init) (p : Nat) :
    ∀ k ∈ outE d init p, k < d.m := by
  rintro k ⟨j, hj, hjk⟩
  have := (pf hpre).2.2.2.2.1 j hj.2.2
  omega

/-- No program writes what a program reads. -/
theorem W_disj_R {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (p q : Nat) :
    Disjoint (W d init p) (R d q) := by
  have hW : W d init p ⊆ d.src2dst.elems (src2dstElems d) :=
    d.src2dst.elems_mono fun k hk => ⟨k, outE_lt hpre p k hk, rfl⟩
  refine Disjoint.union_right ?_ ?_
  · exact hd.src2dst_sorted_disj.mono hW sorted_sub
  · exact hd.src2dst_reorder_disj.mono hW
      (d.reorder.elems_mono (show {j | Tile q 512 d.n j} ⊆ reorderElems d from
        fun j hj => ⟨j, hj.2.2, rfl⟩))

/-- The count in the claim (from the values read) is the count in memory. -/
theorem nneg_eq_M {d : Inst} {init : Mem} (sorted : Nat → I32)
    (hs : ∀ i0, i0 < d.n → init.read .i32 (d.sorted.ptr (sortedIdx d i0)).addr = some (sorted i0)) :
    nneg d sorted = nnegM d init := by
  unfold nneg nnegM
  rw [Finset.card_filter]
  refine Finset.sum_congr rfl fun j hj => ?_
  have hj' := Finset.mem_range.mp hj
  rw [sid_of_read (j := j) (hs j hj')]

/-- **The claim.** Each program is safe (`safe_program`), the footprints are disjoint, and the
programs' results give `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hpf := pf hpre
  obtain ⟨sorted, reorder, hs, hr, -⟩ := hpre.2.2.2
  refine correct_of_safe (fun i => R d (i : Nat)) (fun i => W d init (i : Nat))
    (fun i m => Q d init (i : Nat) m) (launch_valid hd) (fun i => ?_) ?_ ?_ ?_
  · exact safe_program hd hpre (lt_of_lt_of_eq i.isLt (launch_size d)) _ (Launch.ctx_grid1_pid0_fin i)
  · intro i j hij
    refine Disjoint.union_right (W_disj_R hd hpre _ _) (d.src2dst.elems_disjoint (outE_disjoint hpre ?_))
    exact fun h => hij (Fin.ext h)
  · intro i
    exact (W_disj_R hd hpre _ _).symm
  · intro fin hloc hfr
    -- the value at sorted position `i` is read at `reorder_ids[i]`
    have hQ : ∀ i, i < d.n → fin.read .i32 (d.src2dst.ptr (rid d init i)).addr =
        some (IntV.ofInt (pval d init i)) := by
      intro i hi
      have hti : Tile (i / 512) 512 d.n i := tile_div (by norm_num) hi
      have hq : i / 512 < (launch d).size :=
        lt_of_lt_of_eq (show i / 512 < G d by unfold G; omega) (launch_size d).symm
      obtain ⟨m, hQ, hag⟩ := hloc ⟨i / 512, hq⟩
      have h0 := hpf.2.2.2.2.1 i hi
      have hcast : (((rid d init i).toNat : Nat) : Int) = rid d init i := Int.toNat_of_nonneg h0.1
      have hmem : (rid d init i).toNat ∈ outE d init (i / 512) := ⟨i, hti, hcast.symm⟩
      have hspan := d.src2dst.span_sub_elems hmem
      rw [hcast] at hspan
      rw [Mem.read_congr fun x hx => hag x (Or.inr (hspan hx))]
      exact hQ i hti
    -- the elements outside the written ones are unchanged
    have hR : ∀ j, j < d.n → rid d init j = (reorder j).toInt := fun j hj => rid_of_read (hr j hj)
    have hcastR : ∀ j, j < d.n → (((reorder j).toInt.toNat : Nat) : Int) = (reorder j).toInt := fun j hj => by
      have := (hpf.2.2.2.2.1 j hj).1
      rw [hR j hj] at this
      exact Int.toNat_of_nonneg this
    have hframe : ∀ z, z ∉ d.src2dst.elems (src2dstWrites d reorder) → fin z = init z := fun z hz =>
      hfr z fun q hzq => hz (by
        obtain ⟨k, ⟨j, hj, hjk⟩, hx⟩ := hzq
        refine ⟨k, ⟨j, hj.2.2, ?_⟩, hx⟩
        have := hR j hj.2.2
        show k = (reorder j).toInt.toNat
        omega)
    let pick := fun (i0 : Nat) => (fin.read .i32 (d.src2dst.ptr (src2dstIdx d i0)).addr).getD default
    have hsome : ∀ i0, i0 < d.m → fin.read .i32 (d.src2dst.ptr (src2dstIdx d i0)).addr =
        some (pick i0) := by
      intro i0 hi0
      by_cases hw : ∃ j, j < d.n ∧ rid d init j = (i0 : Int)
      · obtain ⟨j, hj, hjr⟩ := hw
        have := hQ j hj
        rw [hjr] at this
        simp only [pick, src2dstIdx, this, Option.getD_some]
      · have hz : ∀ x ∈ Mem.span .i32 (d.src2dst.ptr (src2dstIdx d i0 : Int)).addr, fin x = init x := by
          intro x hx
          refine hframe x fun ⟨k, ⟨j, hj, hjk⟩, hxk⟩ => hw ⟨j, hj, ?_⟩
          have hne : (k : Int) = (i0 : Int) := by
            by_contra hne
            exact Set.disjoint_left.mp (d.src2dst.span_disjoint hne) hxk hx
          have h1 := hR j hj
          have h2 := hcastR j hj
          have h3 : k = (reorder j).toInt.toNat := hjk
          omega
        obtain ⟨v, hv⟩ := Buf.read_some d.src2dst (pf hpre).2.2.1 (i := src2dstIdx d i0)
          (by have := hd.src2dst_fits i0 hi0; exact this)
        rw [Mem.read_congr hz, hv]
        simp only [pick, Mem.read_congr hz, hv, Option.getD_some]
    refine ⟨sorted, reorder, pick, hs, hr, fun i0 hi0 => hsome i0 hi0, ⟨?_⟩, ?_⟩
    · intro i hi
      have h0 := hpf.2.2.2.2.1 i hi
      have hR : rid d init i = (reorder i).toInt := rid_of_read (hr i hi)
      have hS : sid d init i = (sorted i).toInt := sid_of_read (hs i hi)
      have hcast : (((reorder i).toInt.toNat : Nat) : Int) = (reorder i).toInt := by
        rw [hR] at h0; exact Int.toNat_of_nonneg h0.1
      have hm : (reorder i).toInt.toNat < d.m := by rw [hR] at h0; omega
      have h1 := hsome _ hm
      have h2 := hQ i hi
      rw [hR] at h2
      have e : d.src2dst.ptr (src2dstIdx d (reorder i).toInt.toNat) = d.src2dst.ptr (reorder i).toInt := by
        simp only [src2dstIdx, hcast]
      rw [e, h2] at h1
      have h3 : pick (reorder i).toInt.toNat = IntV.ofInt (pval d init i) := (Option.some.inj h1).symm
      rw [h3]
      have hn := hd.n_int32
      have hnneg : nneg d sorted = nnegM d init := nneg_eq_M sorted hs
      have hle : nnegM d init ≤ d.n := by
        unfold nnegM
        exact (Finset.card_filter_le _ _).trans (by simp)
      rw [IntV.I32.toInt_ofInt]
      · simp only [pval, hS, hnneg]
      · simp only [pval]
        split_ifs <;> constructor <;> omega
    · exact hframe

end Claims.EpSrc2Dst
