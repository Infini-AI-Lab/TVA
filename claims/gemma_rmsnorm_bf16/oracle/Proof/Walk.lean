import Proof.Defs
import Proof.Leaf

/-!
# `gemma_rmsnorm_bf16`: the `Safe` walk of one program

`safe_program`: one `tl.*` operation at a time, from the load of the row of `x` to the store of
the row of `out`. The lanes of the `[BN]` block address elements `p·sx + j·sc` of `x`, element `j`
of `weight` and element `p·N + j` of `out` (`addrs_x`, `addrs_w`, `addrs_row`), enabled for
`j < N`; every `int32` offset stays below `2^31` (`row_off`, `col_off`, `out_off`). The values the
walk collects go to `qn`.
-/

set_option maxHeartbeats 4000000

namespace Claims.GemmaRmsNorm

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

/-- The mask `cols < n_cols`, lane by lane. -/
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

/-- The `weight` pointers `w_ptr + cols` and the mask address the first `N` elements. -/
theorem addrs_w {d : Inst} (hN : d.N < 2 ^ 31) (hBN : d.BN < 2 ^ 31) :
    d.w.Addrs (tl.addrs (d.w.ptr 0 + tl.arange 0 d.BN)
      (some (Tensor.lt (tl.arange 0 d.BN) (bc (IntV.ofNat d.N : I32) : Tensor [d.BN] I32))))
      (fun l => l.1.val) (enN d) := by
  refine Buf.addrs_of_get d.w (fun l => get_mask hN hBN l) ?_
  intro l _
  have hari : IntV.toInt ((tl.arange 0 d.BN).get l) = (l.1.val : Int) := arange_toInt d.BN hBN l.1
  rw [Tensor.get_ptrAdd, hari, Buf.ptr_offset, zero_add]

/-- The pointers `b + k + cols` (`k` an `int32` of value `c`) and the mask address the elements
`c + j`, `j < N`, of `b`. -/
theorem addrs_row {dt : DType} {d : Inst} (b : Buf dt) {k : I32} {c : Nat}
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

/-- The pointers `b + k + cols * stride_col` (`k` an `int32` of value `c`) and the mask address
the elements `c + j·sc`, `j < N`, of `b`, when `j·sc < 2^31` for `j < N`. -/
theorem addrs_x {dt : DType} {d : Inst} (b : Buf dt) {k : I32} {c : Nat}
    (hk : k.toInt = (c : Int)) (hN : d.N < 2 ^ 31) (hBN : d.BN < 2 ^ 31) (hsc : d.sc < 2 ^ 31)
    (hcol : ∀ j, j < d.N → j * d.sc < 2 ^ 31) :
    b.Addrs (tl.addrs ((b.ptr 0 + k) +
        tl.arange 0 d.BN * (bc (IntV.ofNat d.sc : I32) : Tensor [d.BN] I32))
      (some (Tensor.lt (tl.arange 0 d.BN) (bc (IntV.ofNat d.N : I32) : Tensor [d.BN] I32))))
      (fun l => c + l.1.val * d.sc) (enN d) := by
  refine Buf.addrs_of_get b (fun l => get_mask hN hBN l) ?_
  intro l hl
  have hlN : l.1.val < d.N := by simpa only [enN, decide_eq_true_eq] using hl
  have hari : IntV.toInt ((tl.arange 0 d.BN).get l) = (l.1.val : Int) := arange_toInt d.BN hBN l.1
  have hsc' : IntV.toInt (IntV.ofNat d.sc : I32) = (d.sc : Int) := IntV.I32.toInt_ofNat hsc
  have hoff : IntV.toInt ((tl.arange 0 d.BN * (bc (IntV.ofNat d.sc : I32) : Tensor [d.BN] I32)).get l) =
      ((l.1.val * d.sc : Nat) : Int) := by
    rw [Tensor.get_mul]
    exact IntV.I32.mul_nat hari hsc' (hcol _ hlN)
  have e1 : (b.ptr 0 + k : Ptr dt) = (b.ptr 0).offset k.toInt := rfl
  rw [Tensor.get_ptrAdd, hoff, e1, hk, Buf.ptr_offset, Buf.ptr_offset]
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

/-- The image of the `[BN]` block's enabled lanes under `c + · * sc`: the elements `c + j·sc`. -/
theorem img_x {d : Inst} (hNB : d.N ≤ d.BN) (c : Nat) :
    Buf.img (fun l : Idx [d.BN] => c + l.1.val * d.sc) (enN d) =
      {k | ∃ j, j < d.N ∧ k = c + j * d.sc} := by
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

/-! ## The `int32` offsets -/

/-- `p·sx < 2^31` for a row `p < M` (`row_off`). -/
theorem row_lt {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.M) : p * d.sx < 2 ^ 31 := by
  have h := hd.row_off
  have h1 : (p : ℤ) * d.sx ≤ ((d.M : ℤ) - 1) * d.sx :=
    mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have h2 : ((p * d.sx : Nat) : ℤ) < 2 ^ 31 := by push_cast at h ⊢; linarith
  exact_mod_cast h2

/-- `j·sc < 2^31` for a column `j < N` (`col_off`). -/
theorem col_lt {d : Inst} (hd : d.ok) {j : Nat} (hj : j < d.N) : j * d.sc < 2 ^ 31 := by
  have h := hd.col_off
  have h1 : (j : ℤ) * d.sc ≤ ((d.N : ℤ) - 1) * d.sc :=
    mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have h2 : ((j * d.sc : Nat) : ℤ) < 2 ^ 31 := by push_cast at h ⊢; linarith
  exact_mod_cast h2

/-- `p·N + j < 2^31` for `p < M`, `j < N` (`out_off`). -/
theorem out_lt {d : Inst} (hd : d.ok) {p j : Nat} (hp : p < d.M) (hj : j < d.N) :
    p * d.N + j < 2 ^ 31 := by
  have h := hd.out_off
  have h1 : (p + 1) * d.N ≤ d.M * d.N := Nat.mul_le_mul_right _ hp
  rw [Nat.succ_mul] at h1
  omega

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
  have hvo := hpre.2.2.1
  -- the program's index arithmetic
  have hpid : (tl.program_id ((launch d).ctx i) 0).toInt = (i.val : Int) := by
    simp only [tl.program_id, launch_pid]
    exact IntV.I32.toInt_ofNat hp31
  have hsx : (IntV.ofNat d.sx : I32).toInt = (d.sx : Int) := IntV.I32.toInt_ofNat hd.sx_int32
  have hNv : (IntV.ofNat d.N : I32).toInt = (d.N : Int) := IntV.I32.toInt_ofNat hN31
  have hkx : (tl.program_id ((launch d).ctx i) 0 * (IntV.ofNat d.sx : I32)).toInt =
      ((i.val * d.sx : Nat) : Int) := IntV.I32.mul_nat hpid hsx (row_lt hd hp)
  have hko : (tl.program_id ((launch d).ctx i) 0 * (IntV.ofNat d.N : I32)).toInt =
      ((i.val * d.N : Nat) : Int) := by
    refine IntV.I32.mul_nat hpid hNv ?_
    have := out_lt hd hp hd.n_range.1
    omega
  -- footprints
  have himgx : Buf.img (fun l : Idx [d.BN] => i.val * d.sx + l.1.val * d.sc) (enN d) =
      rowX d i.val := by
    rw [img_x hNB]; rfl
  have himgo : Buf.img (fun l : Idx [d.BN] => i.val * d.N + l.1.val) (enN d) = rowY d i.val := by
    rw [img_row hNB]; rfl
  have hRx : d.x.elems (rowX d i.val) ⊆ R d init i := fun x hx => Or.inl hx
  have hRw : d.w.elems (wElems d) ⊆ R d init i := fun x hx => Or.inr hx
  have hWo : d.out.elems (rowY d i.val) ⊆ W d init i := fun x hx => hx
  -- the walk
  simp only [model, Translated.Claims.GemmaRmsNorm._gemma_rmsnorm_kernel,
    Translated.Claims.GemmaRmsNorm.gen__gemma_rmsnorm_kernel]
  -- the load of `x`
  have hax := addrs_x (d := d) d.x hkx hN31 hBN31 hd.sc_int32 (fun j hj => col_lt hd hj)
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
  refine safe_math (fn := .sqrt) (hex := fun _ => hP.mathTotal _ _ _) ?_
  intro s1 hs1
  refine safe_div (hex := fun _ => hP.divTotal _ _ _) ?_
  intro r hr
  -- the load of `weight`
  refine safe_load_buf d.w (addrs_w hN31 hBN31)
    (fun l hl => hd.w_fits _ (by simpa only [enN, decide_eq_true_eq] using hl)) hvw
    (by rw [← img_w hNB] at hRw; exact hRw) ?_
  intro w16 hw16 _
  refine safe_cvt (g := .binary32) (rnd := .rn)
    ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
  intro wf hwf
  -- the products, the rounding and the store of `out`
  refine safe_mul ?_
  intro z1 hz1
  refine safe_add ?_
  intro cw hcw
  refine safe_mul ?_
  intro z2 hz2
  refine safe_cvt (f := .binary32) (g := .bfloat16) (rnd := .rn)
    ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩ ?_
  intro y16 hy16
  refine safe_last ?_
  have hao := addrs_row (d := d) d.out hko hN31 hBN31
  refine safe_store_buf d.out hao
    (fun l hl => by
      have h := hd.out_fits i.val l.1.val hp (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [outIdx] using h)
    (fun l l' hl hl' h => by
      have h1 : l.1.val = l'.1.val := by simpa using h
      exact Prod.ext (Fin.ext h1) rfl)
    hvo (by rw [← himgo] at hWo; exact hWo) ?_
  intro m2 hyread _ _
  refine safe_ret ?_
  -- the leaf
  refine qn hd hpre hp m2 P hP.divFull hP.sqrtF32 hP.sumDepth _ rfl
    x16 xf xx s nf q v s1 r w16 wf z1 cw z2 y16
    (fun l hl => by
      have h := hx16 l (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [xIdx] using h)
    hz hxf hxx htree ?_ (hq ()) (hv ()) (hs1 ()) (hr ())
    (fun l hl => hw16 l (by simpa only [enN, decide_eq_true_eq] using hl)) hwf
    hz1 (fun l => by simpa only [bc, Tensor.get_full] using hcw l) hz2 hy16
    (fun l hl => by
      have h := hyread l (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [outIdx] using h)
  have h := hnf ()
  have e : ((Tensor.scalar (IntV.ofNat d.N : I32)).get ()).toInt = (d.N : ℤ) :=
    IntV.I32.toInt_ofNat hN31
  rwa [e] at h

end Claims.GemmaRmsNorm
