import Proof.Defs
import Proof.Lanes
import Proof.LeafQ

/-!
# `layer_norm_gated_fwd_bf16`: the `Safe` walk of one program

`walk`: one `tl.*` operation at a time, from the load of the tile of `x` to the store of `y`: the
row statistics and the `rstd` store, the loads of `weight` and `g` (from the memory after the
`rstd` store, which has not touched them), the products, `tl.sigmoid`'s four steps and the store
of `y`. `safe_program` peels the index arithmetic (`program_id`, `arange`, the `T64` conversion)
and hands the rest to `walk`.
-/

set_option maxHeartbeats 4000000

namespace Claims.LayerNormGatedFwd

open TVA
open TVA TVA.Format

/-- The row block of program `p` ends within the offset range the `int64` addresses can hold. -/
theorem p_bound {d : Inst} (hd : d.ok) {p : Nat} (hp : p < grid d) :
    p * d.BT + d.BT ≤ 2 ^ 51 := by
  have hg : grid d < 2 ^ 31 := hd.grid_x
  have h31 : p + 1 ≤ 2 ^ 31 := by omega
  have hBT := bt_le hd
  have h1 : p * d.BT + d.BT = (p + 1) * d.BT := by ring
  rw [h1]
  calc (p + 1) * d.BT ≤ 2 ^ 31 * 2 ^ 20 := Nat.mul_le_mul h31 hBT
    _ = 2 ^ 51 := by norm_num

/-- A read of a buffer element the `rstd` store did not touch gives the value it had before. -/
theorem read_keep {dt : DType} {b : Buf dt} {S : Set Int} {m m' : Mem} {k : Nat} {v : dt.Val}
    (hfr : ∀ x, x ∉ S → m' x = m x) (hk : Disjoint (b.elems {k}) S)
    (h : m'.read dt (b.ptr (k : Int)).addr = some v) : m.read dt (b.ptr (k : Int)).addr = some v := by
  rw [Mem.read_congr (m₁ := m) (m₂ := m') (d := dt) (a := (b.ptr (k : Int)).addr)
    (fun x hx => (hfr x (fun hS => Set.disjoint_left.mp hk
      (Buf.span_sub_elems b (Set.mem_singleton k) hx) hS)).symm)]
  exact h

/-- **Each program is `Safe`**: the walk of its model, one `tl.*` operation at a time. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (P : Platform)
    (hsqrt_total : Device.MathTotal P .sqrt .binary32)
    (hexp_total : Device.MathTotal P .exp .binary32) (hsqrt_acc : Device.SqrtF32 P)
    (hdiv_total : Device.DivTotal P .binary32) (hdiv_full : Device.DivFull P)
    (hexp : Device.ExpF32 P) (hovf : Device.ExpF32Overflow P) (hinf : Device.DivF32InfDivisor P)
    (i : Fin (launch d).size) :
    Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  have hlt : i.val < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  have hp : i.val * d.BT + d.BT ≤ 2 ^ 51 := p_bound hd hlt
  have hi_lt : i.val < 2 ^ 31 := by
    have hg : grid d < 2 ^ 31 := hd.grid_x
    omega
  have hBT31 : d.BT < 2 ^ 31 := by have := bt_le hd; omega
  have hD31 : d.D < 2 ^ 31 := by have := hd.d_le; omega
  have hBD31 : d.BD < 2 ^ 31 := by have := hd.bd_le; omega
  have hdisjY : Disjoint (d.y.elems (tileIdx d i.val)) (d.rstd.elems (tileRow d i.val)) :=
    hd.y_rstd_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems)
      (Buf.elems_mono _ tileRow_subset_rstdElems)
  have hRx : d.x.elems (tileIdx d i.val) ⊆ R d init i := fun x hx => Or.inl (Or.inl hx)
  have hRg : d.g.elems (tileIdx d i.val) ⊆ R d init i := fun x hx => Or.inl (Or.inr hx)
  have hRw : d.w.elems (wElems d) ⊆ R d init i := fun x hx => Or.inr hx
  have hW1 : d.rstd.elems (tileRow d i.val) ⊆ W d init i := fun x hx => Or.inr hx
  have hW2 : d.y.elems (tileIdx d i.val) ⊆ W d init i \ d.rstd.elems (tileRow d i.val) :=
    fun x hx => ⟨Or.inl hx, fun hr => Set.disjoint_left.mp hdisjY hx hr⟩
  have hi32 : IntV.toInt (tl.program_id ((launch d).ctx i) 0) = (i.val : Int) := by
    simp only [tl.program_id, launch_pid]
    exact IntV.I32.toInt_ofNat hi_lt
  -- `rstd`'s rows are disjoint from what the program reads afterwards
  have hdisjW : ∀ k, k < d.D →
      Disjoint (d.w.elems {k}) (d.rstd.elems (Buf.img (gT d i.val) (enT d i.val))) := by
    intro k hk
    rw [img_T]
    exact (hd.rstd_w_disj.mono (Buf.elems_mono _ tileRow_subset_rstdElems)
      (Buf.elems_mono _ (Set.singleton_subset_iff.mpr (show k ∈ wElems d from ⟨k, hk, rfl⟩)))).symm
  have hdisjG : ∀ k ∈ gElems d,
      Disjoint (d.g.elems {k}) (d.rstd.elems (Buf.img (gT d i.val) (enT d i.val))) := by
    intro k hk
    rw [img_T]
    exact (hd.rstd_g_disj.mono (Buf.elems_mono _ tileRow_subset_rstdElems)
      (Buf.elems_mono _ (Set.singleton_subset_iff.mpr hk))).symm
  -- `T` as an integer
  have hnn : -(2 ^ 31 : ℤ) ≤ d.T := by have := hd.t_nonneg; omega
  have hTT : (d.Tn : Int) = d.T := Int.toNat_of_nonneg hd.t_nonneg
  have hTlt := t_lt hd
  -- the four signatures of the model
  by_cases hT : d.T < 2 ^ 31 <;> cases hsw : d.swish <;>
    simp only [model, hnn, hT, hsw, true_and, and_true, and_false, ↓reduceIte,
      Translated.Claims.LayerNormGatedFwd.layer_norm_gated_fwd_kernel,
      Translated.Claims.LayerNormGatedFwd.gen_layer_norm_gated_fwd_kernel_i32_swish,
      Translated.Claims.LayerNormGatedFwd.gen_layer_norm_gated_fwd_kernel_i32_sigmoid,
      Translated.Claims.LayerNormGatedFwd.gen_layer_norm_gated_fwd_kernel_i64_swish,
      Translated.Claims.LayerNormGatedFwd.gen_layer_norm_gated_fwd_kernel_i64_sigmoid]
  -- the index arithmetic: `i_t`, `o_t` (all four)
  all_goals
    refine safe_convert (d := .i32) (d' := .i64)
      (x := Tensor.scalar (tl.program_id ((launch d).ctx i) 0)) (hex := fun _ => ⟨_, rfl⟩) ?_
    intro r hr
    refine safe_convert (d := .i32) (d' := .i64) (x := tl.arange 0 d.BT)
      (hex := fun _ => ⟨_, rfl⟩) ?_
    intro o_a hoa
    have hi_t : IntV.toInt r.item = (i.val : Int) := by
      have h1 : r.item = IntV.ofInt (IntV.toInt (tl.program_id ((launch d).ctx i) 0)) := hr ()
      rw [h1, hi32]
      exact IntV.toInt_ofInt (by norm_num) ⟨by omega, by omega⟩
    have hoa' : ∀ j : Idx [d.BT], IntV.toInt (o_a.get j) = (j.1.val : Int) := by
      intro j
      have h1 : o_a.get j = IntV.ofInt (IntV.toInt ((tl.arange 0 d.BT).get j)) := hoa j
      have h2 : IntV.toInt ((tl.arange 0 d.BT).get j) = (j.1.val : Int) :=
        arange_toInt d.BT hBT31 j.1
      rw [h1, h2]
      exact IntV.toInt_ofInt (by norm_num) ⟨by omega, by omega⟩
    have hot := get_o_t (p := i.val) hi_t hoa' hp
  -- `T` as an `int64`: the `int32` signatures convert it, the `int64` ones have it
  on_goal 1 =>
    refine safe_convert (d := .i32) (d' := .i64) (x := Tensor.scalar (IntV.ofInt d.T : I32))
      (hex := fun _ => ⟨_, rfl⟩) ?_
    intro r1 hr1
    have hT32 : IntV.toInt (IntV.ofInt d.T : I32) = d.T := IntV.I32.toInt_ofInt ⟨by omega, by omega⟩
    have hT64 : IntV.toInt r1.item = (d.Tn : Int) := by
      have h1 : r1.item = IntV.ofInt (IntV.toInt ((Tensor.scalar (IntV.ofInt d.T : I32)).get ())) :=
        hr1 ()
      have h2 : IntV.toInt ((Tensor.scalar (IntV.ofInt d.T : I32)).get ()) = d.T := hT32
      rw [h1, h2, hTT]
      exact IntV.toInt_ofInt (by norm_num) ⟨by omega, by omega⟩
  on_goal 2 =>
    refine safe_convert (d := .i32) (d' := .i64) (x := Tensor.scalar (IntV.ofInt d.T : I32))
      (hex := fun _ => ⟨_, rfl⟩) ?_
    intro r1 hr1
    have hT32 : IntV.toInt (IntV.ofInt d.T : I32) = d.T := IntV.I32.toInt_ofInt ⟨by omega, by omega⟩
    have hT64 : IntV.toInt r1.item = (d.Tn : Int) := by
      have h1 : r1.item = IntV.ofInt (IntV.toInt ((Tensor.scalar (IntV.ofInt d.T : I32)).get ())) :=
        hr1 ()
      have h2 : IntV.toInt ((Tensor.scalar (IntV.ofInt d.T : I32)).get ()) = d.T := hT32
      rw [h1, h2, hTT]
      exact IntV.toInt_ofInt (by norm_num) ⟨by omega, by omega⟩
  on_goal 3 =>
    have hT64 : IntV.toInt (IntV.ofInt d.T : I64) = (d.Tn : Int) := by
      rw [hTT]
      exact IntV.toInt_ofInt (by norm_num) ⟨by omega, by omega⟩
  on_goal 4 =>
    have hT64 : IntV.toInt (IntV.ofInt d.T : I64) = (d.Tn : Int) := by
      rw [hTT]
      exact IntV.toInt_ofInt (by norm_num) ⟨by omega, by omega⟩
  -- the row statistics, the `rstd` store and the loads (all four)
  all_goals
    have hrow := hrow_of_hot hp hot
    -- the load of `x`
    refine safe_load_buf (b := d.x) (g := gx d i.val) (en := enx d i.val)
      (addrs_t hD31 hd.d_le hBD31 hrow hot hT64)
      (fun l hl => gx_lt_of_fits hd.x_fits hl) hpre.1 (by rw [img_x hd]; exact hRx) ?_
    intro b_x16 hx16 hz'
    have hz : ∀ j : Idx [d.BT, d.BD], enx d i.val j = false →
        b_x16.get j = FloatV.litBF16 (FloatV.ofPat 0) := by
      intro j hj
      have h := hz' j hj (bc (FloatV.litBF16 (FloatV.ofPat 0))) rfl
      simpa only [bc, Tensor.get_full] using h
    refine safe_cvt (g := .binary32) (rnd := .rn)
      ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
    intro b_x hcvt
    refine safe_mul ?_
    intro b_xx hmul
    refine safe_sum1c (N := d.BD) (bd_pos hd) ?_
    intro s1 htree
    refine safe_div (f := .binary32) (hex := fun i => hdiv_total _ _) ?_
    intro b_var hdv
    refine safe_addc ?_
    intro s2 haddc
    refine safe_math (fn := .sqrt) (f := .binary32) (hex := fun _ => hsqrt_total _) ?_
    intro sq hsqrt
    refine safe_div (f := .binary32) (hex := fun i => hdiv_total _ _) ?_
    intro b_rstd hdiv
    -- the store of `rstd`
    refine safe_store_buf (b := d.rstd) (g := gT d i.val) (en := enT d i.val) (addrs_rstd hot hT64)
      (fun i hi => gT_lt_rLen hd hi) (fun i j hi hj h => gT_inj hi hj h) hpre.2.2.2.2.1
      (by rw [img_T]; exact hW1) ?_
    intro m1 hrread1 hfr1 hpres1
    -- the load of `weight`
    refine safe_load_buf (b := d.w) (g := gW) (en := enW d) (addrs_w hD31 hBD31)
      (fun l hl => by
        have : l.1.val < d.D := by simpa only [enW, decide_eq_true_eq] using hl
        exact hd.w_fits _ this)
      (Buf.valid_of_agree hpre.2.2.1 (fun x hx => hpres1 x (hpre.2.2.1.2.2.2 x hx)))
      (by rw [img_w hd]; exact hRw) ?_
    intro b_w16 hw16' _
    have hw16 : ∀ j : Idx [d.BD], enW d j = true →
        init.read .bf16 (d.w.ptr (gW j)).addr = some (b_w16.get j) := by
      intro j hj
      refine read_keep hfr1 (hdisjW _ ?_) (hw16' j hj)
      show j.1.val < d.D
      simpa only [enW, decide_eq_true_eq] using hj
    refine safe_cvt (g := .binary32) (rnd := .rn)
      ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
    intro b_w hcvtw
    refine safe_mul ?_
    intro b_x_hat hmA
    refine safe_mul ?_
    intro b_y0 hmB
    -- the load of `g`
    refine safe_load_buf (b := d.g) (g := gx d i.val) (en := enx d i.val)
      (addrs_t hD31 hd.d_le hBD31 hrow hot hT64)
      (fun l hl => gx_lt_of_fits hd.g_fits hl)
      (Buf.valid_of_agree hpre.2.1 (fun x hx => hpres1 x (hpre.2.1.2.2.2 x hx)))
      (by rw [img_x hd]; exact hRg) ?_
    intro b_g16 hg16' _
    have hg16 : ∀ j : Idx [d.BT, d.BD], enx d i.val j = true →
        init.read .bf16 (d.g.ptr (gx d i.val j)).addr = some (b_g16.get j) :=
      fun j hj => read_keep hfr1 (hdisjG _ (gx_mem_gElems hj)) (hg16' j hj)
    refine safe_cvt (g := .binary32) (rnd := .rn)
      ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
    intro b_g hcvtg
  -- the gate (sigmoid: goals 1 and 3, swish: goals 2 and 4)
  on_goal 1 =>
    simp only [tl.sigmoid, bind_assoc]
    refine safe_neg ?_
    intro nx hnx
    refine safe_math (fn := .exp) (f := .binary32) (hex := fun _ => hexp_total _) ?_
    intro ex hex
    refine safe_add ?_
    intro den hden
    refine safe_div (f := .binary32) (hex := fun i => hdiv_total _ _) ?_
    intro sg hsg
    refine safe_mul ?_
    intro b_y hy
    have hgate : ∀ j, GateOut d.swish P (b_y0.get j) (b_g.get j) (b_y.get j) := fun j => by
      rw [hsw]
      exact ⟨nx.get j, ex.get j, den.get j, sg.get j, hnx j, hex j, hden j, hsg j,
        by rw [ite_eq_right (by decide)]; exact hy j⟩
  on_goal 2 =>
    simp only [tl.sigmoid, bind_assoc]
    refine safe_mul ?_
    intro b_yg hyg
    refine safe_neg ?_
    intro nx hnx
    refine safe_math (fn := .exp) (f := .binary32) (hex := fun _ => hexp_total _) ?_
    intro ex hex
    refine safe_add ?_
    intro den hden
    refine safe_div (f := .binary32) (hex := fun i => hdiv_total _ _) ?_
    intro sg hsg
    refine safe_mul ?_
    intro b_y hy
    have hgate : ∀ j, GateOut d.swish P (b_y0.get j) (b_g.get j) (b_y.get j) := fun j => by
      rw [hsw]
      exact ⟨nx.get j, ex.get j, den.get j, sg.get j, hnx j, hex j, hden j, hsg j,
        by rw [ite_eq_left rfl]; exact ⟨b_yg.get j, hyg j, hy j⟩⟩
  on_goal 3 =>
    simp only [tl.sigmoid, bind_assoc]
    refine safe_neg ?_
    intro nx hnx
    refine safe_math (fn := .exp) (f := .binary32) (hex := fun _ => hexp_total _) ?_
    intro ex hex
    refine safe_add ?_
    intro den hden
    refine safe_div (f := .binary32) (hex := fun i => hdiv_total _ _) ?_
    intro sg hsg
    refine safe_mul ?_
    intro b_y hy
    have hgate : ∀ j, GateOut d.swish P (b_y0.get j) (b_g.get j) (b_y.get j) := fun j => by
      rw [hsw]
      exact ⟨nx.get j, ex.get j, den.get j, sg.get j, hnx j, hex j, hden j, hsg j,
        by rw [ite_eq_right (by decide)]; exact hy j⟩
  on_goal 4 =>
    simp only [tl.sigmoid, bind_assoc]
    refine safe_mul ?_
    intro b_yg hyg
    refine safe_neg ?_
    intro nx hnx
    refine safe_math (fn := .exp) (f := .binary32) (hex := fun _ => hexp_total _) ?_
    intro ex hex
    refine safe_add ?_
    intro den hden
    refine safe_div (f := .binary32) (hex := fun i => hdiv_total _ _) ?_
    intro sg hsg
    refine safe_mul ?_
    intro b_y hy
    have hgate : ∀ j, GateOut d.swish P (b_y0.get j) (b_g.get j) (b_y.get j) := fun j => by
      rw [hsw]
      exact ⟨nx.get j, ex.get j, den.get j, sg.get j, hnx j, hex j, hden j, hsg j,
        by rw [ite_eq_left rfl]; exact ⟨b_yg.get j, hyg j, hy j⟩⟩
  -- the rounding, the store of `y`, and `Qn` (all four)
  all_goals
    refine safe_cvt (f := .binary32) (g := .bfloat16) (rnd := .rn) (x := b_y)
      ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩ ?_
    intro b_y16 hcvt16
    refine safe_last ?_
    refine safe_store_buf (b := d.y) (g := gx d i.val) (en := enx d i.val)
      (addrs_t hD31 hd.d_le hBD31 hrow hot hT64)
      (fun l hl => gx_lt_of_fits hd.y_fits hl)
      (fun i j hi hj h => gx_inj hd hi hj h)
      (Buf.valid_of_agree hpre.2.2.2.1 (fun x hx => hpres1 x (hpre.2.2.2.1.2.2.2 x hx)))
      (by rw [img_x hd, img_T]; exact hW2) ?_
    intro m2 hyread hfr2 _
    have hrread : ∀ j : Idx [d.BT], enT d i.val j = true →
        m2.read .f32 (d.rstd.ptr (gT d i.val j)).addr = some (b_rstd.get j) := by
      intro j hj
      have hdj : Disjoint (d.rstd.elems {gT d i.val j}) (d.y.elems (Buf.img (gx d i.val) (enx d i.val))) := by
        rw [img_x hd]
        refine (hd.y_rstd_disj.mono (Buf.elems_mono _ tileIdx_subset_yElems)
          (Buf.elems_mono _ ?_)).symm
        exact Set.singleton_subset_iff.mpr (gT_mem_rstdElems hj)
      have h := hrread1 j hj
      rw [Mem.read_congr (m₁ := m2) (m₂ := m1) (d := .f32)
        (a := (d.rstd.ptr (gT d i.val j : Int)).addr)
        (fun x hx => hfr2 x (fun hS => Set.disjoint_left.mp hdj
          (Buf.span_sub_elems d.rstd (Set.mem_singleton _) hx) hS))]
      exact h
    exact safe_ret ((qn hd hpre i.val m2 P hsqrt_acc hdiv_full hexp hovf hinf b_x16 b_x b_xx s1
      b_var s2 sq b_rstd b_w16 b_w b_x_hat b_y0 b_g16 b_g b_y b_y16 hx16 hz hcvt hmul
      (fun r => (htree r).imp fun t h => ⟨h.1, h.2.2⟩) hdv haddc hsqrt hdiv hw16 hcvtw hmA hmB
      hg16 hcvtg hgate hcvt16 hyread hrread))

end Claims.LayerNormGatedFwd
