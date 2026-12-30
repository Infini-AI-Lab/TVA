import Proof.Defs
import Proof.Leaf

/-!
# `rms_norm_fwd_bf16`: the `Safe` walk of one program

`safe_program`: one `tl.*` operation at a time, from the load of `weight` to the store of the row
of `y`. The lanes of the `[BN]` block address element `j` of `weight` and elements
`p·sx + j`, `p·sy + j` of `x` and `y` (`addrs_w`, `addrs_row`), enabled for `j < N`; the scalar
`rstd[p]` is stored through `rstd + pid`. The values the walk collects go to `qn`.
-/

set_option maxHeartbeats 4000000

namespace Claims.RmsNormFwd

open TVA

/-- Lane `i` of `tl.arange(0, n)` has value `i`. -/
theorem arange_toInt (n : Nat) (hn : n < 2 ^ 31) (i : Fin n) :
    IntV.toInt ((tl.arange 0 n).get1 i) = (i.val : Int) := by
  have h16 : (i.val : Int) < 2 ^ 31 := by
    have h : i.val < 2 ^ 31 := lt_of_lt_of_le i.isLt hn.le
    exact_mod_cast h
  have hge : -(2 ^ 31 : Int) ≤ (i.val : Int) := by
    have h0 : (0 : Int) ≤ (i.val : Int) := by exact_mod_cast Nat.zero_le i.val
    linarith
  simp only [tl.arange, Nat.sub_zero, Tensor.get1_arange, Nat.cast_zero, Int.zero_add,
    IntV.I32.toInt_ofInt ⟨hge, h16⟩]

/-- The mask `offs_n < n_cols`, lane by lane. -/
theorem get_mask {d : Inst} (hN : d.N < 2 ^ 31) (hBN : d.BN < 2 ^ 31) (l : Idx [d.BN]) :
    (Tensor.lt (tl.arange 0 d.BN) (bc (IntV.ofNat d.N : I32) : Tensor [d.BN] I32)).get l =
      decide (l.1.val < d.N) := by
  have h1 : (Tensor.lt (tl.arange 0 d.BN) (bc (IntV.ofNat d.N : I32) : Tensor [d.BN] I32)).get l
      = IntV.lt ((tl.arange 0 d.BN).get1 l.1) (IntV.ofNat d.N : I32) := rfl
  have hari := arange_toInt d.BN hBN l.1
  have hDval : IntV.toInt (IntV.ofNat d.N : I32) = (d.N : Int) := IntV.I32.toInt_ofNat hN
  rw [h1, IntV.lt_eq, decide_eq_decide, hari, hDval]
  norm_cast

/-- Whether lane `l` of the `[BN]` block is enabled: `l < N`. -/
def enN (d : Inst) (l : Idx [d.BN]) : Bool := decide (l.1.val < d.N)

/-- The `weight` pointers `weight + offs_n` and the mask address the first `N` elements. -/
theorem addrs_w {d : Inst} (hN : d.N < 2 ^ 31) (hBN : d.BN < 2 ^ 31) :
    d.w.Addrs (tl.addrs (d.w.ptr 0 + tl.arange 0 d.BN)
      (some (Tensor.lt (tl.arange 0 d.BN) (bc (IntV.ofNat d.N : I32) : Tensor [d.BN] I32))))
      (fun l => l.1.val) (enN d) := by
  refine Buf.addrs_of_get d.w (fun l => get_mask hN hBN l) ?_
  intro l _
  have hari : IntV.toInt ((tl.arange 0 d.BN).get l) = (l.1.val : Int) := arange_toInt d.BN hBN l.1
  rw [Tensor.get_ptrAdd, hari, Buf.ptr_offset, zero_add]

/-- The pointers `b + k + offs_n` (`k` an `int64` of value `c`) and the mask address the elements
`c + j`, `j < N`, of `b`. -/
theorem addrs_row {dt : DType} {d : Inst} (b : Buf dt) {k : I64} {c : Nat}
    (hk : k.toInt = (c : Int)) (hN : d.N < 2 ^ 31) (hBN : d.BN < 2 ^ 31) :
    b.Addrs (tl.addrs ((b.ptr 0 + k) + tl.arange 0 d.BN)
      (some (Tensor.lt (tl.arange 0 d.BN) (bc (IntV.ofNat d.N : I32) : Tensor [d.BN] I32))))
      (fun l => c + l.1.val) (enN d) := by
  refine Buf.addrs_of_get b (fun l => get_mask hN hBN l) ?_
  intro l _
  have hari : IntV.toInt ((tl.arange 0 d.BN).get l) = (l.1.val : Int) := arange_toInt d.BN hBN l.1
  have e1 : (b.ptr 0 + k : Ptr dt) = (b.ptr 0).offset k.toInt := rfl
  rw [Tensor.get_ptrAdd, hari, e1, hk, Buf.ptr_offset, Buf.ptr_offset]
  congr 1
  push_cast; ring

/-- The image of the `[BN]` block's enabled lanes under `c + ·`: the elements `c + j`, `j < N`. -/
theorem img_row {d : Inst} (hNB : d.N ≤ d.BN) (c : Nat) :
    Buf.img (fun l : Idx [d.BN] => c + l.1.val) (enN d) = {k | ∃ j, j < d.N ∧ k = c + j} := by
  ext k
  constructor
  · rintro ⟨l, hl, hk⟩
    simp only [enN, decide_eq_true_eq] at hl
    exact ⟨l.1.val, hl, hk.symm⟩
  · rintro ⟨j, hj, hk⟩
    refine ⟨(⟨j, lt_of_lt_of_le hj hNB⟩, ()), ?_, hk.symm⟩
    simpa only [enN, decide_eq_true_eq] using hj

/-- The image of the `weight` lanes: `wElems`. -/
theorem img_w {d : Inst} (hNB : d.N ≤ d.BN) :
    Buf.img (fun l : Idx [d.BN] => l.1.val) (enN d) = wElems d := by
  ext k
  constructor
  · rintro ⟨l, hl, hk⟩
    simp only [enN, decide_eq_true_eq] at hl
    exact ⟨l.1.val, hl, hk.symm⟩
  · rintro ⟨j, hj, hk⟩
    refine ⟨(⟨j, lt_of_lt_of_le hj hNB⟩, ()), ?_, hk.symm⟩
    simpa only [enN, decide_eq_true_eq] using hj

/-- A successful read means the element's bytes are present. -/
theorem present_of_read {m : Mem} {dt : DType} {a : Int} {v : dt.Val}
    (h : m.read dt a = some v) : ∀ x ∈ Mem.span dt a, m x ≠ none := by
  intro x hx
  obtain ⟨-, hp⟩ := Mem.writable_of_read h
  simp only [Mem.span, Set.mem_ofPred_eq] at hx
  have h1 := hp (x - a).toNat (by omega)
  rwa [show a + ((x - a).toNat : Int) = x by omega] at h1

/-- **Each program is `Safe`**: the walk of its model, one `tl.*` operation at a time. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (P : Platform)
    (hP : Device P) (i : Fin (launch d).size) :
    Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  have hp : i.val < d.M := idx_lt i
  have hp31 : i.val < 2 ^ 31 := lt_trans hp hd.grid_x
  have hN31 : d.N < 2 ^ 31 := hd.N_int32
  have hBN := bn_le hd
  have hBN31 : d.BN < 2 ^ 31 := by omega
  have hNB : d.N ≤ d.BN := hd.bn_range.1
  have hBNpos : 0 < d.BN := by have := hd.n_range.1; omega
  have hvx := hpre.1
  have hvw := hpre.2.1
  have hvy := hpre.2.2.1
  have hvr := hpre.2.2.2.1
  -- the program's index arithmetic
  have hpid : ((IntV.cast (tl.program_id ((launch d).ctx i) 0) : I64)).toInt = (i.val : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]
    simp only [tl.program_id, launch_pid]
    exact IntV.I32.toInt_ofNat hp31
  have hsx : ((IntV.cast (IntV.ofNat d.sx : I32) : I64)).toInt = (d.sx : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact IntV.I32.toInt_ofNat hd.sx_int32
  have hsy : ((IntV.cast (IntV.ofNat d.sy : I32) : I64)).toInt = (d.sy : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact IntV.I32.toInt_ofNat hd.sy_int32
  have hkx : ((IntV.cast (tl.program_id ((launch d).ctx i) 0) : I64) *
      (IntV.cast (IntV.ofNat d.sx : I32) : I64)).toInt = ((i.val * d.sx : Nat) : Int) := by
    refine IntV.I64.mul_nat hpid hsx ?_
    have : i.val * d.sx < 2 ^ 31 * 2 ^ 31 := Nat.mul_lt_mul'' hp31 hd.sx_int32
    omega
  have hky : ((IntV.cast (tl.program_id ((launch d).ctx i) 0) : I64) *
      (IntV.cast (IntV.ofNat d.sy : I32) : I64)).toInt = ((i.val * d.sy : Nat) : Int) := by
    refine IntV.I64.mul_nat hpid hsy ?_
    have : i.val * d.sy < 2 ^ 31 * 2 ^ 31 := Nat.mul_lt_mul'' hp31 hd.sy_int32
    omega
  -- footprints
  have himgx : Buf.img (fun l : Idx [d.BN] => i.val * d.sx + l.1.val) (enN d) = rowX d i.val := by
    rw [img_row hNB]; rfl
  have himgy : Buf.img (fun l : Idx [d.BN] => i.val * d.sy + l.1.val) (enN d) = rowY d i.val := by
    rw [img_row hNB]; rfl
  have hRx : d.x.elems (rowX d i.val) ⊆ R d init i := fun x hx => Or.inl hx
  have hRw : d.w.elems (wElems d) ⊆ R d init i := fun x hx => Or.inr hx
  have hdisjY : Disjoint (d.y.elems (rowY d i.val)) (d.rstd.elems {i.val}) :=
    hd.y_rstd_disj.mono (Buf.elems_mono _ (rowY_subset hp)) (Buf.elems_mono _ (row_rstd_subset hp))
  have hrlen : i.val < d.rstd.len := by have := hd.rstd_fits i.val hp; simpa [rstdIdx] using this
  have hspanR : Mem.span .f32 (d.rstd.ptr (i.val : Int)).addr ⊆ d.rstd.elems {i.val} :=
    fun x hx => Buf.span_sub_elems d.rstd (Set.mem_singleton _) hx
  have hW1 : Mem.span .f32 (d.rstd.ptr (i.val : Int)).addr ⊆ W d init i :=
    fun x hx => Or.inr (hspanR hx)
  have hW2 : d.y.elems (rowY d i.val) ⊆ W d init i \ Mem.span .f32 (d.rstd.ptr (i.val : Int)).addr :=
    fun x hx => ⟨Or.inl hx, fun hr => Set.disjoint_left.mp hdisjY hx (hspanR hr)⟩
  -- the walk
  simp only [model, Translated.Claims.RmsNormFwd._rmsnorm_fwd_kernel,
    Translated.Claims.RmsNormFwd.gen__rmsnorm_fwd_kernel]
  -- the load of `weight`
  refine safe_load_buf d.w (addrs_w hN31 hBN31)
    (fun l hl => hd.w_fits _ (by simpa only [enN, decide_eq_true_eq] using hl)) hvw
    (by rw [← img_w hNB] at hRw; exact hRw) ?_
  intro w16 hw16 _
  refine safe_cvt (g := .binary32) (rnd := .rn)
    ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
  intro wf hwf
  -- the load of `x`
  have hax := addrs_row (d := d) d.x hkx hN31 hBN31
  refine safe_load_buf d.x hax
    (fun l hl => by
      have h := hd.x_fits i.val l.1.val hp (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [xIdx] using h) hvx (by rw [← himgx] at hRx; exact hRx) ?_
  intro x16 hx16 hz'
  have hz : ∀ l : Idx [d.BN], ¬ l.1.val < d.N → x16.get l = FloatV.litBF16 (FloatV.ofPat 0) := by
    intro l hl
    have h := hz' l (by simpa only [enN, decide_eq_false_iff_not] using hl)
      (bc (FloatV.litBF16 (FloatV.ofPat 0))) rfl
    simpa only [bc, Tensor.get_full] using h
  refine safe_cvt (g := .binary32) (rnd := .rn)
    ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
  intro xf hxf
  refine safe_mul ?_
  intro xx hxx
  refine safe_sumc hBNpos ?_
  intro s htree
  refine safe_itof (f := .binary32) (Or.inr (Or.inr (Or.inl rfl))) ?_
  intro nf hnf
  refine safe_div (hex := fun _ => hP.divTotal _ _ _) ?_
  intro q hq
  refine safe_addc ?_
  intro v hv
  refine safe_math (fn := .rsqrt) (hex := fun _ => hP.mathTotal _ _ _) ?_
  intro r hr
  -- the store of `rstd`
  have hrp : (d.rstd.ptr 0 + (IntV.cast (tl.program_id ((launch d).ctx i) 0) : I64) : Ptr .f32) =
      d.rstd.ptr (i.val : Int) := by
    show (d.rstd.ptr 0).offset _ = _
    rw [hpid, Buf.ptr_offset, zero_add]
  rw [hrp]
  refine safe_store1 (d.rstd.writable hvr hrlen) hW1 ?_
  intro m1 hm1 hfr1
  -- the products, the rounding and the store of `y`
  refine safe_mul ?_
  intro z1 hz1
  refine safe_mul ?_
  intro z2 hz2
  refine safe_cvt (f := .binary32) (g := .bfloat16) (rnd := .rn)
    ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩ ?_
  intro y16 hy16
  refine safe_last ?_
  have hay := addrs_row (d := d) d.y hky hN31 hBN31
  have hvy1 : d.y.Valid m1 := Buf.valid_of_agree hvy (fun x hx => by
    by_cases hs : x ∈ Mem.span .f32 (d.rstd.ptr (i.val : Int)).addr
    · exact present_of_read hm1 x hs
    · rw [hfr1 x hs]; exact hvy.2.2.2 x hx)
  refine safe_store_buf d.y hay
    (fun l hl => by
      have h := hd.y_fits i.val l.1.val hp (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [yIdx] using h)
    (fun l l' hl hl' h => by
      have h1 : l.1.val = l'.1.val := by simpa using h
      exact Prod.ext (Fin.ext h1) rfl)
    hvy1 (by rw [← himgy] at hW2; exact hW2) ?_
  intro m2 hyread hfr2 _
  refine safe_ret ?_
  -- the leaf
  have hrread : m2.read .f32 (d.rstd.ptr (rstdIdx d i.val)).addr = some r.item := by
    simp only [rstdIdx]
    have hdj : ∀ x ∈ Mem.span .f32 (d.rstd.ptr (i.val : Int)).addr,
        x ∉ d.y.elems (Buf.img (fun l : Idx [d.BN] => i.val * d.sy + l.1.val) (enN d)) := by
      intro x hx hy
      rw [himgy] at hy
      exact Set.disjoint_left.mp hdisjY hy (hspanR hx)
    rw [Mem.read_congr (m₁ := m2) (m₂ := m1) (d := .f32) (a := (d.rstd.ptr (i.val : Int)).addr)
      (fun x hx => hfr2 x (hdj x hx))]
    exact hm1
  refine qn hd hpre hp m2 P hP.divFull hP.rsqrtF32 hP.sumDepth
    w16 wf x16 xf xx s nf q v r z1 z2 y16
    (fun l hl => hw16 l (by simpa only [enN, decide_eq_true_eq] using hl)) hwf
    (fun l hl => by
      have h := hx16 l (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [xIdx] using h)
    hz hxf hxx htree ?_ (hq ()) (hv ()) (hr ()) hz1 hz2 hy16
    (fun l hl => by
      have h := hyread l (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [yIdx] using h)
    hrread
  have h := hnf ()
  have e : ((Tensor.scalar (IntV.ofNat d.N : I32)).get ()).toInt = (d.N : ℤ) :=
    IntV.I32.toInt_ofNat hN31
  rwa [e] at h

end Claims.RmsNormFwd
