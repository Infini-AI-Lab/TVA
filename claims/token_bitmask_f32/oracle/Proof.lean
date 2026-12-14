import Proof.Basic
import Proof.Run

/-!
# `token_bitmask_f32`: `apply_token_bitmask_inplace_kernel`

Program `p` serves the work items `p, p + NUM_SMS, …` below `num_rows * cdiv(vocab_size, 4096)`;
item `w` is row `w / nb`, block `w % nb`, and sets to `-∞` the logits of its block whose bit is
`0`. The proof has four steps:

1. `Proof.Tail`: the block of one item (the load of its words, the shifts, the masked store);
2. `Proof.Trip`: one trip of the loop (the row, the block offset, the index);
3. `Proof.Run`: the loop (`safe_program`), whose trips serve exactly the program's items;
4. `main`: by `correct_of_safe`. Programs write the cells of distinct items (`progElems_disjoint`:
   a cell determines its row and token, `cell_inj`), only in the logits, and read only the bitmask
   and the indices; every cell of `Post` is written by the program `item % NUM_SMS`. The values
   `Post` names are read back from the memories (`getD`), and the generated `cleared` (a bit of an
   `int32` as an integer quotient) is the bit `bitOf` the walk reads (`cleared_iff`).
-/

namespace Claims.TokenBitmask

open TVA

/-- A program's writes are logits elements. -/
theorem W_sub {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (p : Nat) :
    W d init p ⊆ d.logits.elems (logitsElems d) :=
  Buf.elems_mono d.logits (progElems_sub hd hpre)

/-- A program writes nothing any program reads. -/
theorem W_disj_R {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (p : Nat) :
    Disjoint (W d init p) (R d) := by
  refine Disjoint.mono_left (W_sub hd hpre p) ?_
  refine Disjoint.union_right hd.logits_bitmask_disj ?_
  cases h : d.hasIdx
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact Set.disjoint_empty _
  · simp only [↓reduceIte]
    exact hd.logits_indices_disj h

/-- Bit `j < 32` of an `int32`, as the quotient `x / 2^j % 2` of the generated `cleared`. -/
theorem cleared_bit (x : I32) {j : Nat} (hj : j < 32) :
    (((x.toInt / ((2 ^ j : Nat) : Int)) % 2 = 0) ↔ x.bits.getLsbD j = false) := by
  have hn : x.bits.toNat < 2 ^ 32 := x.bits.isLt
  have htb : x.bits.getLsbD j = decide (x.bits.toNat / 2 ^ j % 2 = 1) := by
    rw [← BitVec.testBit_toNat, Nat.testBit_eq_decide_div_mod_eq]
  have hti : x.toInt = (x.bits.toNat : Int) - 2 ^ 32 * (if x.bits.msb then 1 else 0) := by
    simp only [IntV.toInt, ite_true, BitVec.toInt_eq_msb_cond]
    split <;> simp
  obtain ⟨e', he⟩ : ∃ e', (2 : Int) ^ (32 - j) = 2 * e' := ⟨2 ^ (31 - j), by
    rw [← pow_succ']; congr 1; omega⟩
  have h32 : (2 : Int) ^ 32 = ((2 ^ j : Nat) : Int) * 2 ^ (32 - j) := by
    have h2 : (2 : Int) ^ 32 = 2 ^ j * 2 ^ (32 - j) := by
      rw [← pow_add, Nat.add_sub_cancel' hj.le]
    rw [h2]; push_cast; ring
  have hpos : (0 : Int) < ((2 ^ j : Nat) : Int) := by positivity
  have hq : x.toInt / ((2 ^ j : Nat) : Int) =
      ((x.bits.toNat / 2 ^ j : Nat) : Int) - 2 ^ (32 - j) * (if x.bits.msb then 1 else 0) := by
    rw [hti, h32]
    have : (((x.bits.toNat : Int) - ((2 ^ j : Nat) : Int) * 2 ^ (32 - j) * (if x.bits.msb then 1 else 0))) =
        (x.bits.toNat : Int) + ((2 ^ j : Nat) : Int) * (-(2 ^ (32 - j) * (if x.bits.msb then 1 else 0))) := by ring
    rw [this, Int.add_mul_ediv_left _ _ (ne_of_gt hpos)]
    push_cast [Int.natCast_ediv]
    ring
  rw [hq, htb]
  rw [he]
  generalize x.bits.toNat / 2 ^ j = q
  split <;> simp <;> omega

/-- The generated `cleared` (over the values read from the initial memory) is `bitOf = false`. -/
theorem cleared_iff {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {ix : Nat → I32}
    (hix : d.hasIdx = true → ∀ i0, i0 < d.num_rows →
      init.read .i32 (d.indices.ptr (indicesIdx d i0)).addr = some (ix i0))
    {k c : Nat} (hk : k < d.num_rows) (hc : c < d.vocab_size) :
    cleared d (fun i0 i1 => (init.read .i32 (d.bitmask.ptr (bitmaskIdx d i0 i1)).addr).getD default)
        ix k c ↔ bitOf d init (rowOf d init k) c = false := by
  have hrow : rowOf d init k = row d ix k := by rw [rowOf_eq hix hk]; rfl
  obtain ⟨h0, -, hB⟩ := rowOf_bounds hd hpre hk
  have hrB : (rowOf d init k).toNat < d.bitmask_rows := by omega
  have hw : c / 32 < d.bitmask_strides := by have := hd.vocab_bs; omega
  have hlen := hd.bitmask_fits _ _ hrB hw
  obtain ⟨v, hv⟩ := Buf.read_some d.bitmask hpre.2.1 hlen
  have hptr : ((bitmaskIdx d (rowOf d init k).toNat (c / 32) : Nat) : Int) =
      rowOf d init k * (d.bitmask_strides : Int) + ((c / 32 : Nat) : Int) := by
    simp only [bitmaskIdx]; push_cast; rw [Int.toNat_of_nonneg h0]
  have hbit : bitOf d init (rowOf d init k) c = v.bits.getLsbD (c % 32) := by
    unfold bitOf
    rw [← hptr, hv]
  unfold cleared
  rw [← hrow, hbit]
  simp only [hv, Option.getD_some]
  exact cleared_bit v (Nat.mod_lt _ (by norm_num))

/-- **The claim.** Each program is safe (`safe_program`), the footprints are disjoint, and the
programs' cells give `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvl, hvb, hvi, ix, hix, -⟩ := id hpre
  refine correct_of_safe (fun _ => R d) (fun i => W d init (i : Nat))
    (fun i m => Q d init (i : Nat) m) (launch_valid hd) (fun i => safe_program hd hpre _ i)
    (fun i j hij => Disjoint.union_right (W_disj_R hd hpre i)
      (Buf.elems_disjoint d.logits (progElems_disjoint hd hpre (fun h => hij (Fin.ext h)))))
    (fun i => (W_disj_R hd hpre i).symm) ?_
  intro fin hloc hfr
  -- every cell set to `-∞` holds it in the final memory
  have hcell : ∀ k c, Mk d init k c →
      fin.read .f32 (d.logits.ptr (cell d init k c)).addr = some (FloatV.negInf : F32) := by
    intro k c hM
    have hS : 0 < d.NUM_SMS := hd.sms_pos.resolve_right (by
      have := itemOf_lt hM.1 hM.2.1; omega)
    have hpS : itemOf d k c % d.NUM_SMS < d.NUM_SMS := Nat.mod_lt _ hS
    have hpT : itemOf d k c % d.NUM_SMS < items d :=
      lt_of_le_of_lt (Nat.mod_le _ _) (itemOf_lt hM.1 hM.2.1)
    have hpg : itemOf d k c % d.NUM_SMS < d.grid :=
      lt_of_lt_of_le (lt_min hpS hpT) hd.grid_cover
    obtain ⟨m, hQ, hag⟩ := hloc ⟨itemOf d k c % d.NUM_SMS, lt_of_lt_of_eq hpg (launch_size d).symm⟩
    obtain ⟨h0, -⟩ := cell_bounds hd hpre hM
    have hmem : (cell d init k c).toNat ∈ progElems d init (itemOf d k c % d.NUM_SMS) :=
      ⟨k, c, hM, rfl, Int.toNat_of_nonneg h0⟩
    have hsub := Buf.span_sub_elems d.logits hmem
    rw [Int.toNat_of_nonneg h0] at hsub
    have hread : fin.read .f32 (d.logits.ptr (cell d init k c)).addr =
        m.read .f32 (d.logits.ptr (cell d init k c)).addr :=
      Mem.read_congr fun x hx => hag x (Or.inr (hsub hx))
    rw [hread]
    exact hQ k c hM rfl
  -- every element of the logits tensor is present in the final memory
  have hfin : ∀ i0 i1, i0 < d.logits_rows → i1 < d.logits_strides →
      ∃ v, fin.read .f32 (d.logits.ptr (logitsIdx d i0 i1)).addr = some v := by
    intro i0 i1 h0 h1
    by_cases hM : ∃ k c, Mk d init k c ∧ cell d init k c = ((logitsIdx d i0 i1 : Nat) : Int)
    · obtain ⟨k, c, hM, he⟩ := hM
      have := hcell k c hM
      rw [he] at this
      exact ⟨_, this⟩
    · have hag : fin.read .f32 (d.logits.ptr (logitsIdx d i0 i1)).addr =
          init.read .f32 (d.logits.ptr (logitsIdx d i0 i1)).addr := by
        refine Mem.read_congr fun x hx => hfr x fun i hxi => ?_
        obtain ⟨e, ⟨k, c, hMk, -, he⟩, hxe⟩ := hxi
        by_cases heq : (e : Int) = ((logitsIdx d i0 i1 : Nat) : Int)
        · exact hM ⟨k, c, hMk, by rw [← he, heq]⟩
        · exact Set.disjoint_left.mp (d.logits.span_disjoint heq) hxe hx
      rw [hag]
      exact Buf.read_some d.logits hvl (hd.logits_fits i0 i1 h0 h1)
  refine ⟨fun i0 i1 => (fin.read .f32 (d.logits.ptr (logitsIdx d i0 i1)).addr).getD default,
    fun i0 i1 => (init.read .i32 (d.bitmask.ptr (bitmaskIdx d i0 i1)).addr).getD default,
    ix, ?_, ?_, hix, ⟨?_⟩, ?_⟩
  · intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := hfin i0 i1 h0 h1
    simp only [hv, Option.getD_some]
  · intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := Buf.read_some d.bitmask hvb (hd.bitmask_fits i0 i1 h0 h1)
    simp only [hv, Option.getD_some]
  · intro k hk c hc hcl
    have hbit := (cleared_iff hd hpre hix hk hc).mp hcl
    have hrow : rowOf d init k = row d ix k := by rw [rowOf_eq hix hk]; rfl
    have h := hcell k c ⟨hk, hc, hbit⟩
    rw [cell_eq hd hpre hk] at h
    simp only [hrow] at h
    simp only [h, Option.getD_some]
  · intro z hz
    refine hfr z fun i hzi => hz (Buf.elems_mono d.logits ?_ hzi)
    rintro e ⟨k, c, hM, -, he⟩
    refine ⟨k, c, hM.1, hM.2.1, (cleared_iff hd hpre hix hM.1 hM.2.1).mpr hM.2.2, ?_⟩
    have hrow : rowOf d init k = row d ix k := by rw [rowOf_eq hix hM.1]; rfl
    rw [cell_eq hd hpre hM.1, hrow] at he
    exact_mod_cast he

end Claims.TokenBitmask
