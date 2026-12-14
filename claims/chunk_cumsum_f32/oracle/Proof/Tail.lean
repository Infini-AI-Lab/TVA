import Claim
import TVA.Proof
import Proof.Basic
import Proof.Geo
import Proof.GeoBound
import Proof.GeoSum
import Proof.LaneArith
import Proof.NumScan
import Proof.NumArith
import Proof.Util

/-!
# After the scalars: offsets, mask, load, scan, scale, store

`tail_safe` walks the body from line 108 on: the lane offsets and mask, the masked load, the
`tl.cumsum` (each lane's value is a tree over its chunk's leaves, bounded by `tol_of_scan`), the
scale, and the store; the program ends with `Q`.
-/

namespace Claims.ChunkCumsum

open TVA

section Tail

variable {d : Inst} {cuf : Nat → d.idx_t.Val} {cif : Nat → Nat → d.idx_t.Val} {s : Nat → Nat → F32}

/-! ## The converted arange -/

/-- `tl.arange` converted to `int64` keeps its values. -/
theorem cvt_arange_toInt {BT : Nat} (hBT : BT ≤ 2 ^ 20) {P : Platform}
    {c : Tensor [BT] I64}
    (hc : ∀ i, ConvRel P .i32 .i64 ((tl.arange 0 BT).get i) (c.get i)) :
    ∀ i, (c.get i).toInt = (i.1.val : Int) := by
  intro i
  have h1 : c.get i = IntV.ofInt ((tl.arange 0 BT).get i).toInt := hc i
  rw [h1]
  have h2 : ((tl.arange 0 BT).get i).toInt = (i.1.val : Int) := by
    show (IntV.ofInt (0 + (i.1.val : Int)) : I32).toInt = (i.1.val : Int)
    rw [IntV.toInt_ofInt (by norm_num) (by unfold IntV.SFits; constructor <;> omega)]
    omega
  rw [h2]
  rw [IntV.toInt_ofInt (by norm_num) (by unfold IntV.SFits; constructor <;> omega)]

/-! ## Trees and their leaves -/

/-- A tree evaluates to the same result when the leaves it uses are unchanged. -/
theorem eval_congr {α : Type} {op : α → α → α → Prop} {x y : Nat → α} {t : Tree} {r : α}
    (h : t.Eval op x r) : (∀ j ∈ t.leaves, x j = y j) → t.Eval op y r := by
  induction h with
  | leaf i =>
      intro hy
      rw [hy i (by simp [Tree.leaves])]
      exact .leaf i
  | node hl hr hop ihl ihr =>
      intro hy
      exact .node
        (ihl (fun j hj => hy j (by
          simp only [Tree.leaves, List.mem_append]; exact Or.inl hj)))
        (ihr (fun j hj => hy j (by
          simp only [Tree.leaves, List.mem_append]; exact Or.inr hj)))
        hop

/-- A scan's leaves are lanes below `BT`. -/
theorem leavesOf_lt {rev : Bool} {BT l j : Nat} (hl : l < BT) (hj : j ∈ leavesOf rev BT l) :
    j < BT := by
  unfold leavesOf at hj
  by_cases hr : rev
  · rw [ite_eq_left hr] at hj
    rw [List.mem_range'_1] at hj
    omega
  · rw [ite_eq_right hr] at hj
    rw [List.mem_range] at hj
    omega

/-! ## The lane values -/

/-- The `int64` constant `H` has value `H`. -/
theorem ofNatH_toInt (hd : d.ok) :
    (IntV.ofNat d.H : I64).toInt = (d.H : Int) :=
  IntV.I64.toInt_ofNat (by have := H_lt_two_31 hd; omega)

/-- The lane offsets `i_t·BT + arange` have value `chunk·BT + l`. -/
theorem o_t_get_toInt (hd : d.ok) (hA : Assumes d cuf cif)
    {i : Nat} (hi : i < gridSize d) {it : I64} (hit : it.toInt = (chkOf d cif i : Int))
    {c : Tensor [d.BT] I64} (hc : ∀ j, (c.get j).toInt = (j.1.val : Int)) (j : Idx [d.BT]) :
    ((bc (it * (IntV.ofNat d.BT : I64)) + c).get j).toInt
      = ((chkOf d cif i * d.BT + j.1.val : Nat) : Int) := by
  have hb : chkOf d cif i * d.BT + j.1.val < 2 ^ 63 := by
    have := chkBT_lt hd hA hi j.1.isLt
    omega
  have hmul : (it * (IntV.ofNat d.BT : I64)).toInt = ((chkOf d cif i * d.BT : Nat) : Int) :=
    IntV.I64.mul_nat hit (IntV.I64.toInt_ofNat (bt_lt_two_63 hd)) (by omega)
  rw [Tensor.get_add, Tensor.get_full]
  exact IntV.I64.add_nat hmul (hc j) hb

/-- The mask `o_t < T` is the enabled-lane predicate. -/
theorem ltS_get_eq {i : Nat} {TT : I64} (hAT : TT.toInt = (lenOf d cuf cif i : Int))
    {o : Tensor [d.BT] I64}
    (ho : ∀ j, (o.get j).toInt = ((chkOf d cif i * d.BT + j.1.val : Nat) : Int)) (j : Idx [d.BT]) :
    (o.ltS TT).get j = enF d cuf cif i j := by
  rw [Tensor.get_ltS, IntV.lt_eq, hAT, ho j]
  show decide (((chkOf d cif i * d.BT + j.1.val : Nat) : Int) < ((lenOf d cuf cif i : Nat) : Int)) = _
  unfold enF en
  rw [decide_eq_decide]
  constructor <;> omega

/-- The pointer tensor addresses element `elem` of lane `l`. -/
theorem p_get_eq (hd : d.ok) (hA : Assumes d cuf cif) {init : Mem}
    (hvs : d.s.Valid init) {i : Nat} (hi : i < gridSize d) {bos ih : I64}
    (hbos : bos.toInt = (baseOf d cuf cif i : Int)) (hih : ih.toInt = (headOf d i : Int))
    {o : Tensor [d.BT] I64}
    (ho : ∀ j, (o.get j).toInt = ((chkOf d cif i * d.BT + j.1.val : Nat) : Int))
    (b : Buf .f32) (j : Idx [d.BT]) :
    (b.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih + o * (IntV.ofNat d.H : I64)).get j
      = b.ptr (elem d cuf cif i j.1.val : Int) := by
  have hH : (IntV.ofNat d.H : I64).toInt = (d.H : Int) := ofNatH_toInt hd
  have hbosH : (bos * (IntV.ofNat d.H : I64)).toInt = ((baseOf d cuf cif i * d.H : Nat) : Int) :=
    IntV.I64.mul_nat hbos hH (baseOf_mul_H_lt hd hA hi hvs)
  have hoH : ((o * (IntV.ofNat d.H : I64)).get j).toInt
      = (((chkOf d cif i * d.BT + j.1.val) * d.H : Nat) : Int) := by
    rw [Tensor.get_muls]
    exact IntV.I64.mul_nat (ho j) hH (chkBT_mul_H_lt hd hA hi j.1.isLt)
  have key : (((b.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih
      + o * (IntV.ofNat d.H : I64)).get j).addr)
      = (b.ptr (elem d cuf cif i j.1.val : Int)).addr := by
    simp only [Tensor.get_ptrAdd, Ptr.add_int, Ptr.offset_addr, Buf.ptr_addr]
    rw [hbosH, hih, hoH]
    unfold elem pos
    push_cast
    ring
  calc (b.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih + o * (IntV.ofNat d.H : I64)).get j
      = ⟨((b.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih
          + o * (IntV.ofNat d.H : I64)).get j).addr⟩ := rfl
    _ = ⟨(b.ptr (elem d cuf cif i j.1.val : Int)).addr⟩ := by rw [key]
    _ = b.ptr (elem d cuf cif i j.1.val : Int) := rfl

/-! ## The loaded lane values are the scan leaves -/

/-- The masked load gives the scan's leaves: the gate values at enabled lanes, `+0` elsewhere. -/
theorem leaf_val (hd : d.ok) (hA : Assumes d cuf cif) {init : Mem}
    (hsH : ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
      init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (s i0 i1))
    {i : Nat} (hi : i < gridSize d)
    {v : Tensor [d.BT] F32}
    (hread : ∀ j, enF d cuf cif i j = true →
      init.read .f32 (d.s.ptr (elemF d cuf cif i j : Int)).addr = some (v.get j))
    (hdis : ∀ j, enF d cuf cif i j = false → ∀ o : Tensor [d.BT] F32,
      some (bc (FloatV.litF32 (FloatV.ofPat 0))) = some o → v.get j = o.get j)
    {j : Nat} (hj : j < d.BT) :
    v.get (⟨j, hj⟩, ()) = sLeaf d cuf cif s i (headOf d i) j := by
  unfold sLeaf
  by_cases he : en d cuf cif i j = true
  · rw [ite_eq_left he]
    have h1 : init.read .f32 (d.s.ptr (elem d cuf cif i j)).addr
        = some (v.get (⟨j, hj⟩, ())) := hread (⟨j, hj⟩, ()) he
    have hn := nOf_lt hd hA hi
    have hp := pos_lt_hi hA hn he
    have hBT := hi_le_BT hd hA hn
    have h4 : init.read .f32 (d.s.ptr (sIdx d (pos d cuf cif i j) (headOf d i))).addr
        = some (s (pos d cuf cif i j) (headOf d i)) :=
      hsH _ _ (by omega) (headOf_lt d hd i)
    have h6 : some (v.get (⟨j, hj⟩, ())) = some (s (pos d cuf cif i j) (headOf d i)) := by
      rw [← h1]
      exact h4
    exact Option.some.inj h6
  · rw [ite_eq_right he]
    have hef : en d cuf cif i j = false := by cases h : en d cuf cif i j <;> simp_all
    have h1 := hdis (⟨j, hj⟩, ()) hef (bc (FloatV.litF32 (FloatV.ofPat 0))) rfl
    rw [h1]
    simp only [bc, litF32_zero]
    rfl

/-! ## The tail -/

/-- The body from line 109 on, given the converted `arange` `c` and the `int64` bound `TT` (the
rest of the model's body after the scalars). -/
def tailRest (d : Inst) (it bos ih : I64) (c : Tensor [d.BT] I64) (TT : I64) : Prog Unit := do
  let o_t := bc (it * (IntV.ofNat d.BT : I64)) + c
  let m_t := o_t.ltS TT
  let p_s := d.s.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih + o_t * (IntV.ofNat d.H : I64)
  let p_o := d.o.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih + o_t * (IntV.ofNat d.H : I64)
  let b_s ← tl.load p_s (some m_t) (some (bc (FloatV.litF32 (FloatV.ofPat 0))))
  let b_s ← tl.convert .f32 .f32 b_s
  let b_o ← if d.reverse then tl.cumsum b_s 0 true else tl.cumsum b_s 0 false
  let b_o ← if d.hasScale then tl.mul b_o (bc (FloatV.hostF32 d.scale)) else pure b_o
  let b_o ← tl.convert .f32 .f32 b_o
  tl.store p_o b_o (some m_t)

/-- `x.to(tl.float32)` of a `float32` is the identity. -/
theorem conv_f32_iff (P : Platform) (x r : F32) : ConvRel P .f32 .f32 x r ↔ r = x :=
  by unfold ConvRel ofFloatRel; exact FloatRel.self_iff

/-- `tailRest` with the `if REVERSE` and the join points written as binds. -/
theorem tailRest_eq (d : Inst) (it bos ih : I64) (c : Tensor [d.BT] I64) (TT : I64) :
    tailRest d it bos ih c TT =
      (tl.load (d.s.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih
          + (bc (it * (IntV.ofNat d.BT : I64)) + c) * (IntV.ofNat d.H : I64))
          (some ((bc (it * (IntV.ofNat d.BT : I64)) + c).ltS TT))
          (some (bc (FloatV.litF32 (FloatV.ofPat 0)))) >>= fun b_s =>
        tl.convert .f32 .f32 b_s >>= fun b_s =>
        tl.cumsum b_s 0 d.reverse >>= fun b_o =>
        (if d.hasScale = true then tl.mul b_o (bc (FloatV.hostF32 d.scale)) else pure b_o) >>= fun b_o =>
        tl.convert .f32 .f32 b_o >>= fun b_o =>
        tl.store (d.o.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih
          + (bc (it * (IntV.ofNat d.BT : I64)) + c) * (IntV.ofNat d.H : I64)) b_o
          (some ((bc (it * (IntV.ofNat d.BT : I64)) + c).ltS TT))) := by
  unfold tailRest
  cases d.reverse <;> cases d.hasScale <;> rfl

/-- **The rest of the body** after the scalars are computed (offsets, mask, load, scan, scale, store) is safe and ends with `Q`. -/
theorem tail_core (hd : d.ok) {init : Mem} (hvs : d.s.Valid init) (hvo : d.o.Valid init)
    (hsH : ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
      init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (s i0 i1)) (E : Env)
    (hA : Assumes d cuf cif) {i : Nat} (hi : i < gridSize d) {it bos TT ih : I64}
    (hit : it.toInt = (chkOf d cif i : Int)) (hbos : bos.toInt = (baseOf d cuf cif i : Int))
    (hAT : TT.toInt = (lenOf d cuf cif i : Int)) (hih : ih.toInt = (headOf d i : Int))
    {c : Tensor [d.BT] I64} (hc : ∀ j, (c.get j).toInt = (j.1.val : Int)) :
    Safe E (R d cuf cif i) (W d cuf cif i) (fun _ m => Q d s cuf cif i m) init (tailRest d it bos ih c TT) := by
  have hsv : d.s.Valid init := hvs
  have hov : d.o.Valid init := hvo
  · rw [tailRest_eq]
    set o_t : Tensor [d.BT] I64 := bc (it * (IntV.ofNat d.BT : I64)) + c with ho_t
    set m_t : Tensor [d.BT] Bool := o_t.ltS TT with hm_t
    set p_s : Tensor [d.BT] (Ptr .f32) :=
      d.s.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih + o_t * (IntV.ofNat d.H : I64) with hp_s
    set p_o : Tensor [d.BT] (Ptr .f32) :=
      d.o.ptr 0 + bos * (IntV.ofNat d.H : I64) + ih + o_t * (IntV.ofNat d.H : I64) with hp_o
    have hc' := hc
    have ho : ∀ j, (o_t.get j).toInt = ((chkOf d cif i * d.BT + j.1.val : Nat) : Int) := by
      intro j
      rw [ho_t]
      exact o_t_get_toInt hd hA hi hit hc' j
    have hmask : ∀ j, m_t.get j = enF d cuf cif i j := by
      intro j
      rw [hm_t]
      exact ltS_get_eq hAT ho j
    have hp_s' : ∀ j, enF d cuf cif i j = true → p_s.get j = d.s.ptr (elemF d cuf cif i j : Int) := by
      intro j _
      rw [hp_s]
      exact p_get_eq hd hA hvs hi hbos hih ho d.s j
    have hp_o' : ∀ j, enF d cuf cif i j = true → p_o.get j = d.o.ptr (elemF d cuf cif i j : Int) := by
      intro j _
      rw [hp_o]
      exact p_get_eq hd hA hvs hi hbos hih ho d.o j
    have hin_s : ∀ j, enF d cuf cif i j = true → elemF d cuf cif i j < d.s.len := by
      intro j hj
      exact elem_lt_s_len hd hA (nOf_lt hd hA hi) (by simpa [enF] using hj)
    have hin_o : ∀ j, enF d cuf cif i j = true → elemF d cuf cif i j < d.o.len := by
      intro j hj
      exact elem_lt_o_len hd hA (nOf_lt hd hA hi) (by simpa [enF] using hj)
    have hstore : ∀ (vals : Tensor [d.BT] F32),
        (∀ (l : Nat) (hl : l < d.BT), en d cuf cif i l = true →
          inrange d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i) →
          (vals.get (⟨l, hl⟩, ())).isFinite = true ∧
          |(vals.get (⟨l, hl⟩, ())).toReal
              - sig d * refsum d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i)|
            ≤ tol d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i)) →
        Safe E (R d cuf cif i) (W d cuf cif i) (fun _ m => Q d s cuf cif i m) init
          (tl.convert .f32 .f32 vals >>= fun b_o => tl.store p_o b_o (some m_t)) := by
      intro vals hval
      rw [safe_convert_iff (d := .f32) (d' := .f32) (y := vals) (fun _ _ => conv_f32_iff _ _ _)]
      refine safe_last (safe_store_buf (b := d.o) (ptrs := p_o) (mask := some m_t)
        (vals := vals) (g := elemF d cuf cif i) (en := enF d cuf cif i) ?_ hin_o ?_ hov ?_ ?_)
      · exact Buf.addrs_of_get d.o hmask hp_o'
      · intro x y _ _ hg
        have h1 : x.1 = y.1 := Fin.ext (elem_inj hd hg)
        exact Prod.ext h1 (by cases x.2; cases y.2; rfl)
      · intro x hx
        exact hx
      · intro m' hwrite _ _
        refine safe_ret ?_
        intro l hl hen
        refine ⟨vals.get (⟨l, hl⟩, ()), hwrite (⟨l, hl⟩, ()) hen, fun hinr => ?_⟩
        obtain ⟨hf, hb⟩ := hval l hl hen hinr
        exact ⟨hf, hf, inrange_sig_ok hinr, hinr.1.1, inrange_tol_ok hinr, hb⟩
    refine safe_load_buf (m := init) (b := d.s) (ptrs := p_s) (mask := some m_t)
      (other := some (bc (FloatV.litF32 (FloatV.ofPat 0)))) (g := elemF d cuf cif i) (en := enF d cuf cif i)
      (Buf.addrs_of_get d.s hmask hp_s') hin_s hsv ?_ ?_
    · intro x hx
      exact Or.inl hx
    · intro v hread hdis
      rw [safe_convert_iff (d := .f32) (d' := .f32) (y := v) (fun _ _ => conv_f32_iff _ _ _)]
      refine safe_cumsum (x := v) (axis := 0) (reverse := d.reverse) (f := .binary32)
        (s := [d.BT]) (by simp) ?_
      intro r hscan
      have hleaf : ∀ (l : Nat) (hl : l < d.BT) (j : Nat) (hj : j ∈ leavesOf d.reverse d.BT l),
          v.get (Idx.set (⟨l, hl⟩, ()) 0 j) = sLeaf d cuf cif s i (headOf d i) j := by
        intro l hl j hj
        have hlt : j < d.BT := leavesOf_lt hl hj
        rw [get_set0 v hl hlt]
        exact leaf_val hd hA hsH hi hread hdis hlt
      -- the generated sums are the casts of the rational sums over the leaves
      have hSr : ∀ l (hl : l < d.BT), refsum d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i)
          = ((∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), (s q (headOf d i)).toRat : ℚ) : ℝ) := by
        intro l hl
        simp only [refsum, FloatV.toReal, rng, Rat.cast_sum]
      have hAr : ∀ l (hl : l < d.BT), abssum d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i)
          = ((∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), |(s q (headOf d i)).toRat| : ℚ) : ℝ) := by
        intro l hl
        simp only [abssum, FloatV.toReal, rng, Rat.cast_sum, Rat.cast_abs]
      have hLen : ∀ l (hl : l < d.BT), (((depth d cuf (nOf d cif i) (pos d cuf cif i l) + 1 : ℤ)) : ℝ)
          = (((leavesOf d.reverse d.BT l).length : ℕ) : ℝ) := by
        intro l hl
        have h := leaves_length (cuf := cuf) (cif := cif) (i := i) hd hl
        rw [← h]
        push_cast
        rfl
      by_cases hs : d.hasScale = true
      · rw [ite_eq_left hs]
        refine safe_mul (x := r) (y := bc (FloatV.hostF32 d.scale)) ?_
        intro vm hmul
        refine hstore vm ?_
        intro l hl hen hinr
        obtain ⟨t, hSC, hEval⟩ := hscan (⟨l, hl⟩, ())
        have hPerm : t.leaves.Perm (leavesOf d.reverse d.BT l) := ScanLeaves.perm hSC
        have hEval' : t.Eval (AddRel false) (fun j => sLeaf d cuf cif s i (headOf d i) j)
            (r.get (⟨l, hl⟩, ())) :=
          eval_congr hEval (fun j hj => hleaf l hl j (hPerm.subset hj))
        have hn : nOf d cif i < nseq d := nOf_lt hd hA hi
        have hfinS : ∀ j ∈ leavesOf d.reverse d.BT l,
            (sLeaf d cuf cif s i (headOf d i) j).isFinite = true :=
          fun j hj => leaves_finite hA hd hn hl hj hinr
        obtain ⟨SQ, hSQ⟩ : ∃ SQ : ℚ,
            SQ = ∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), (s q (headOf d i)).toRat := ⟨_, rfl⟩
        obtain ⟨AQ, hAQ⟩ : ∃ AQ : ℚ,
            AQ = ∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), |(s q (headOf d i)).toRat| := ⟨_, rfl⟩
        have hS' := hSr l hl
        have hA' := hAr l hl
        rw [← hSQ] at hS'
        rw [← hAQ] at hA'
        have hA0 : 0 ≤ AQ := by
          rw [hAQ]; exact Finset.sum_nonneg (fun q _ => abs_nonneg _)
        have hAQ1 : AQ ≤ 2 ^ 126 := by
          have h := hinr.1.2.2
          rw [hA'] at h
          exact_mod_cast h
        have hσf : (FloatV.hostF32 d.scale).isFinite = true := inrange_sig32_ok hinr hs
        have hσA := (hinr.2 hs).2.2.2
        have hσAQ : |(FloatV.hostF32 d.scale).toRat| * AQ ≤ 2 ^ 126 := by
          have h := hσA
          simp only [sig32, hs, if_true, FloatV.toReal] at h
          rw [hA'] at h
          exact_mod_cast h
        have hσget : ((bc (FloatV.hostF32 d.scale) : Tensor [d.BT] F32).get (⟨l, hl⟩, ()))
            = FloatV.hostF32 d.scale := rfl
        have hvm : FloatV.NaNEq (FloatV.mul (r.get (⟨l, hl⟩, ())) (FloatV.hostF32 d.scale))
            (vm.get (⟨l, hl⟩, ())) := by
          rw [← hσget]
          exact hmul (⟨l, hl⟩, ())
        have hb := scan_scale_bound (t := t) (L := leavesOf d.reverse d.BT l)
          (x := fun j => sLeaf d cuf cif s i (headOf d i) j) (r := r.get (⟨l, hl⟩, ()))
          (v := vm.get (⟨l, hl⟩, ())) (σ := FloatV.hostF32 d.scale)
          (S := SQ) (A := AQ) (sig := d.scale.toRat)
          hPerm hEval' hfinS (by rw [hSQ]; exact leaves_sum hA hd hn hl hen)
          (by rw [hAQ]; exact leaves_absSum hA hd hn hl hen)
          hA0 hAQ1 (leaves_length_le hd d.reverse hl) hσf hσAQ hvm
        refine ⟨hb.1, ?_⟩
        have hb2 := (Rat.cast_le (K := ℝ)).mpr hb.2
        simp only [tol, sig, sig32, hs, if_true, hS', hA', hLen l hl, FloatV.toReal]
        push_cast at hb2 ⊢
        linarith
      · rw [ite_eq_right hs]
        show Safe E (R d cuf cif i) (W d cuf cif i) (fun _ m => Q d s cuf cif i m) init
          (tl.convert .f32 .f32 r >>= fun b_o => tl.store p_o b_o (some m_t))
        refine hstore r ?_
        intro l hl hen hinr
        obtain ⟨t, hSC, hEval⟩ := hscan (⟨l, hl⟩, ())
        have hPerm : t.leaves.Perm (leavesOf d.reverse d.BT l) := ScanLeaves.perm hSC
        have hEval' : t.Eval (AddRel false) (fun j => sLeaf d cuf cif s i (headOf d i) j)
            (r.get (⟨l, hl⟩, ())) :=
          eval_congr hEval (fun j hj => hleaf l hl j (hPerm.subset hj))
        have hn : nOf d cif i < nseq d := nOf_lt hd hA hi
        have hfinS : ∀ j ∈ leavesOf d.reverse d.BT l,
            (sLeaf d cuf cif s i (headOf d i) j).isFinite = true :=
          fun j hj => leaves_finite hA hd hn hl hj hinr
        obtain ⟨SQ, hSQ⟩ : ∃ SQ : ℚ,
            SQ = ∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), (s q (headOf d i)).toRat := ⟨_, rfl⟩
        obtain ⟨AQ, hAQ⟩ : ∃ AQ : ℚ,
            AQ = ∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), |(s q (headOf d i)).toRat| := ⟨_, rfl⟩
        have hS' := hSr l hl
        have hA' := hAr l hl
        rw [← hSQ] at hS'
        rw [← hAQ] at hA'
        have hA0 : 0 ≤ AQ := by
          rw [hAQ]; exact Finset.sum_nonneg (fun q _ => abs_nonneg _)
        have hAQ1 : AQ ≤ 2 ^ 126 := by
          have h := hinr.1.2.2
          rw [hA'] at h
          exact_mod_cast h
        have hb := scan_bound (t := t) (L := leavesOf d.reverse d.BT l)
          (x := fun j => sLeaf d cuf cif s i (headOf d i) j) (r := r.get (⟨l, hl⟩, ()))
          (S := SQ) (A := AQ)
          hPerm hEval' hfinS (by rw [hSQ]; exact leaves_sum hA hd hn hl hen)
          (by rw [hAQ]; exact leaves_absSum hA hd hn hl hen)
          hA0 hAQ1 (leaves_length_le hd d.reverse hl)
        refine ⟨hb.1, ?_⟩
        have hb2 := (Rat.cast_le (K := ℝ)).mpr hb.2
        have h2 : (0 : ℝ) < 2 ^ (-128 : ℤ) := by positivity
        have e1 : sig d = 1 := by rw [sig, ite_eq_right hs]
        have e2 : sig32 d = 1 := by rw [sig32, ite_eq_right hs]
        rw [tol, e1, e2, hS', hA', hLen l hl]
        simp only [FloatV.toReal, abs_one, sub_self, abs_zero, zero_mul, add_zero, one_mul, mul_one]
        push_cast at hb2 ⊢
        linarith

/-- The tail on a variable-length launch: `T = eos - bos` is already an `int64`. -/
theorem tail_safe (hd : d.ok) {init : Mem} (hvs : d.s.Valid init) (hvo : d.o.Valid init)
    (hsH : ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
      init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (s i0 i1)) (E : Env)
    (hA : Assumes d cuf cif) {i : Nat} (hi : i < gridSize d) {it bos TT ih : I64}
    (hit : it.toInt = (chkOf d cif i : Int)) (hbos : bos.toInt = (baseOf d cuf cif i : Int))
    (hAT : TT.toInt = (lenOf d cuf cif i : Int)) (hih : ih.toInt = (headOf d i : Int)) :
    Safe E (R d cuf cif i) (W d cuf cif i) (fun _ m => Q d s cuf cif i m) init
      (tl.convert .i32 .i64 (tl.arange 0 d.BT) >>= fun c => tailRest d it bos ih c TT) := by
  refine safe_convert (d := .i32) (d' := .i64) ?_ ?_
  · intro j
    exact ⟨IntV.ofInt ((tl.arange 0 d.BT).get j).toInt, rfl⟩
  · intro c hc
    exact tail_core hd hvs hvo hsH E hA hi hit hbos hAT hih
      (cvt_arange_toInt (BT := d.BT) (by have := hd.bt_le; omega) hc)

/-- The tail on a fixed-length launch: line 109 promotes the `int32` `T` after the `arange`. -/
theorem tail_safe_fixed (hd : d.ok) {init : Mem} (hvs : d.s.Valid init) (hvo : d.o.Valid init)
    (hsH : ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
      init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (s i0 i1)) (E : Env)
    (hA : Assumes d cuf cif) {i : Nat} (hi : i < gridSize d) {it bos ih : I64}
    (hit : it.toInt = (chkOf d cif i : Int)) (hbos : bos.toInt = (baseOf d cuf cif i : Int))
    (hvf : d.varlen = false) (hih : ih.toInt = (headOf d i : Int)) :
    Safe E (R d cuf cif i) (W d cuf cif i) (fun _ m => Q d s cuf cif i m) init
      (tl.convert .i32 .i64 (tl.arange 0 d.BT) >>= fun c =>
        tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32)) >>= fun t64 =>
          tailRest d it bos ih c t64.item) := by
  refine safe_convert (d := .i32) (d' := .i64) ?_ ?_
  · intro j
    exact ⟨IntV.ofInt ((tl.arange 0 d.BT).get j).toInt, rfl⟩
  · intro c hc
    refine safe_convert (d := .i32) (d' := .i64) ?_ ?_
    · intro j
      exact ⟨IntV.ofInt ((IntV.ofNat d.T : I32).toInt), rfl⟩
    · intro t64 ht64
      have ht1 : t64.item = IntV.ofInt ((IntV.ofNat d.T : I32).toInt) := ht64 ()
      have hA64 : t64.item.toInt = (d.T : Int) := by
        rw [ht1]
        refine (IntV.toInt_ofInt (by norm_num) ?_).trans ?_
        · have hs := IntV.sfits_toInt (IntV.ofNat d.T : I32)
          simp only [IntV.SFits] at hs ⊢
          omega
        · exact IntV.I32.toInt_ofNat hd.T_lt
      have hlen : t64.item.toInt = (lenOf d cuf cif i : Int) := by
        rw [hA64]
        simp only [lenOf, hi_false cuf hvf, lo_false cuf hvf, nOf_false cif hvf]
        congr 1
        omega
      exact tail_core hd hvs hvo hsH E hA hi hit hbos hlen hih
        (cvt_arange_toInt (BT := d.BT) (by have := hd.bt_le; omega) hc)

end Tail

end Claims.ChunkCumsum
