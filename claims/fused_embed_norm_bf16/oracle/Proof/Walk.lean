import Proof.Defs
import Proof.Leaf

/-!
# `fused_embed_norm_bf16`: the `Safe` walk of one program

`safe_program`: one `tl.*` operation at a time, from the load of `ids[p]` to the store of the row
of `normed`. The lanes of the `[BLOCK]` block address element `j` of `w` and elements
`r·st + j`, `p·H + j` of `table`, `out` and `normed` (`addrs_w`, `addrs_row`), enabled for `j < H`,
where `r = ids[p]`; the scalar `ids[p]` is loaded through `ids + pid`. The values the walk collects
go to `qn`.
-/

set_option maxHeartbeats 4000000

namespace Claims.FusedEmbedNorm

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

/-- The mask `off < H`, lane by lane. -/
theorem get_mask {d : Inst} (hN : d.H < 2 ^ 31) (hBN : d.BLOCK < 2 ^ 31) (l : Idx [d.BLOCK]) :
    (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.H : I32) : Tensor [d.BLOCK] I32)).get l =
      decide (l.1.val < d.H) := by
  have h1 : (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.H : I32) : Tensor [d.BLOCK] I32)).get l
      = IntV.lt ((tl.arange 0 d.BLOCK).get1 l.1) (IntV.ofNat d.H : I32) := rfl
  have hari := arange_toInt d.BLOCK hBN l.1
  have hDval : IntV.toInt (IntV.ofNat d.H : I32) = (d.H : Int) := IntV.I32.toInt_ofNat hN
  rw [h1, IntV.lt_eq, decide_eq_decide, hari, hDval]
  norm_cast

/-- Whether lane `l` of the `[BLOCK]` block is enabled: `l < H`. -/
def enN (d : Inst) (l : Idx [d.BLOCK]) : Bool := decide (l.1.val < d.H)

/-- The `w` pointers `w + off` and the mask address the first `H` elements. -/
theorem addrs_w {d : Inst} (hN : d.H < 2 ^ 31) (hBN : d.BLOCK < 2 ^ 31) :
    d.w.Addrs (tl.addrs (d.w.ptr 0 + tl.arange 0 d.BLOCK)
      (some (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.H : I32) : Tensor [d.BLOCK] I32))))
      (fun l => l.1.val) (enN d) := by
  refine Buf.addrs_of_get d.w (fun l => get_mask hN hBN l) ?_
  intro l _
  have hari : IntV.toInt ((tl.arange 0 d.BLOCK).get l) = (l.1.val : Int) :=
    arange_toInt d.BLOCK hBN l.1
  rw [Tensor.get_ptrAdd, hari, Buf.ptr_offset, zero_add]

/-- The pointers `b + k + off` (`k` an `int64` of value `c`) and the mask address the elements
`c + j`, `j < H`, of `b`. -/
theorem addrs_row {dt : DType} {d : Inst} (b : Buf dt) {k : I64} {c : Nat}
    (hk : k.toInt = (c : Int)) (hN : d.H < 2 ^ 31) (hBN : d.BLOCK < 2 ^ 31) :
    b.Addrs (tl.addrs ((b.ptr 0 + k) + tl.arange 0 d.BLOCK)
      (some (Tensor.lt (tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.H : I32) : Tensor [d.BLOCK] I32))))
      (fun l => c + l.1.val) (enN d) := by
  refine Buf.addrs_of_get b (fun l => get_mask hN hBN l) ?_
  intro l _
  have hari : IntV.toInt ((tl.arange 0 d.BLOCK).get l) = (l.1.val : Int) :=
    arange_toInt d.BLOCK hBN l.1
  have e1 : (b.ptr 0 + k : Ptr dt) = (b.ptr 0).offset k.toInt := rfl
  rw [Tensor.get_ptrAdd, hari, e1, hk, Buf.ptr_offset, Buf.ptr_offset]
  congr 1
  push_cast; ring

/-- The image of the `[BLOCK]` block's enabled lanes under `c + ·`: the elements `c + j`, `j < H`. -/
theorem img_row {d : Inst} (hNB : d.H ≤ d.BLOCK) (c : Nat) :
    Buf.img (fun l : Idx [d.BLOCK] => c + l.1.val) (enN d) = {k | ∃ j, j < d.H ∧ k = c + j} := by
  ext k
  constructor
  · rintro ⟨l, hl, hk⟩
    simp only [enN, decide_eq_true_eq] at hl
    exact ⟨l.1.val, hl, hk.symm⟩
  · rintro ⟨j, hj, hk⟩
    refine ⟨(⟨j, lt_of_lt_of_le hj hNB⟩, ()), ?_, hk.symm⟩
    simpa only [enN, decide_eq_true_eq] using hj

/-- The image of the `w` lanes: `wElems`. -/
theorem img_w {d : Inst} (hNB : d.H ≤ d.BLOCK) :
    Buf.img (fun l : Idx [d.BLOCK] => l.1.val) (enN d) = wElems d := by
  ext k
  constructor
  · rintro ⟨l, hl, hk⟩
    simp only [enN, decide_eq_true_eq] at hl
    exact ⟨l.1.val, hl, hk.symm⟩
  · rintro ⟨j, hj, hk⟩
    refine ⟨(⟨j, lt_of_lt_of_le hj hNB⟩, ()), ?_, hk.symm⟩
    simpa only [enN, decide_eq_true_eq] using hj

/-- The pointer `ids + k` with `k` of value `p` is element `p` of `ids`. -/
theorem ids_ptr {d : Inst} {k : I64} {p : Nat} (hk : k.toInt = (p : Int)) :
    (d.ids.ptr 0 + k) = d.ids.ptr p := by
  have e1 : (d.ids.ptr 0 + k : Ptr .i32) = (d.ids.ptr 0).offset k.toInt := rfl
  rw [e1, hk, Buf.ptr_offset, zero_add]

/-- **Each program is `Safe`**: the walk of its model, one `tl.*` operation at a time. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (P : Platform)
    (hP : Device P) (i : Fin (launch d).size) :
    Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  have hp : i.val < d.T := idx_lt i
  have hp31 : i.val < 2 ^ 31 := lt_trans hp hd.grid_x
  have hH17 : d.H ≤ 131072 := by have := hd.h_range.2; norm_num at this; omega
  have hN31 : d.H < 2 ^ 31 := by omega
  have hBN := block_le hd
  have hBN31 : d.BLOCK < 2 ^ 31 := by omega
  have hNB : d.H ≤ d.BLOCK := hd.block_range.1
  have hvids := hpre.1
  have hvt := hpre.2.1
  have hvo := hpre.2.2.1
  have hvn := hpre.2.2.2.1
  have hvw := hpre.2.2.2.2.1
  obtain ⟨hidr, hidv⟩ := pre_ids hpre
  -- the program's index arithmetic
  have hpid : ((IntV.cast (tl.program_id ((launch d).ctx i) 0) : I64)).toInt = (i.val : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]
    simp only [tl.program_id, launch_pid]
    exact IntV.I32.toInt_ofNat hp31
  have hH64 : (IntV.ofNat d.H : I64).toInt = (d.H : Int) := IntV.toInt_ofNat (by norm_num; omega)
  have hko : ((IntV.cast (tl.program_id ((launch d).ctx i) 0) : I64) *
      (IntV.ofNat d.H : I64)).toInt = ((i.val * d.H : Nat) : Int) := by
    refine IntV.I64.mul_nat hpid hH64 ?_
    have : i.val * d.H < 2 ^ 31 * 2 ^ 31 := Nat.mul_lt_mul'' hp31 hN31
    omega
  have hst : ((IntV.cast (IntV.ofNat d.st : I32) : I64)).toInt = (d.st : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact IntV.I32.toInt_ofNat hd.st_int32
  -- footprints of the stores
  have himgo : Buf.img (fun l : Idx [d.BLOCK] => i.val * d.H + l.1.val) (enN d) = rowO d i.val := by
    rw [img_row hNB]; rfl
  have himgn : Buf.img (fun l : Idx [d.BLOCK] => i.val * d.H + l.1.val) (enN d) = rowN d i.val := by
    rw [img_row hNB]; rfl
  have hRw : d.w.elems (wElems d) ⊆ R d init i := fun x hx => Or.inr hx
  have hRt : d.table.elems (tableElems d) ⊆ R d init i := fun x hx => Or.inl (Or.inr hx)
  have hdisjON : Disjoint (d.out.elems (rowO d i.val)) (d.normed.elems (rowN d i.val)) :=
    hd.out_normed_disj.mono (Buf.elems_mono _ (rowO_subset hp)) (Buf.elems_mono _ (rowN_subset hp))
  have hdisjOW : Disjoint (d.out.elems (rowO d i.val)) (d.w.elems (wElems d)) :=
    hd.out_w_disj.mono (Buf.elems_mono _ (rowO_subset hp)) le_rfl
  have hWo : d.out.elems (rowO d i.val) ⊆ W d init i := fun x hx => Or.inl hx
  have hWn : d.normed.elems (rowN d i.val) ⊆ W d init i \ d.out.elems (rowO d i.val) :=
    fun x hx => ⟨Or.inr hx, fun ho => Set.disjoint_left.mp hdisjON ho hx⟩
  -- the walk
  simp only [model, Translated.Claims.FusedEmbedNorm._fused_embed_norm_kernel,
    Translated.Claims.FusedEmbedNorm.gen__fused_embed_norm_kernel]
  -- the load of `ids[pid]`
  rw [ids_ptr hpid]
  have hlen : i.val < d.ids.len := by have := hd.ids_fits i.val hp; simpa [idsIdx] using this
  refine safe_load1_buf d.ids hlen hvids
    (fun x hx => Or.inl (Or.inl (Buf.span_sub_elems d.ids (Set.mem_singleton _) hx))) ?_
  intro t0 ht0
  have ht0v : idv d init i.val = t0 := by
    have h := hidr i.val hp
    simp only [idsIdx] at h
    rw [ht0] at h
    exact (Option.some.inj h).symm
  obtain ⟨hr0, hrV⟩ := hidv i.val hp
  rw [ht0v] at hr0 hrV
  set rn : Nat := Int.toNat t0.toInt with hrn
  have hrn' : t0.toInt = (rn : Int) := (Int.toNat_of_nonneg hr0).symm
  have hrnV : rn < d.V := by omega
  have hrn31 : rn < 2 ^ 31 := by
    have h2 : t0.toInt < 2 ^ 31 := (IntV.sfits_toInt t0).2
    omega
  have hrow : ((IntV.cast t0 : I64)).toInt = (rn : Int) := by
    rw [IntV.toInt_cast _ (by norm_num)]; exact hrn'
  have hkt : ((IntV.cast t0 : I64) * (IntV.cast (IntV.ofNat d.st : I32) : I64)).toInt =
      ((rn * d.st : Nat) : Int) := by
    refine IntV.I64.mul_nat hrow hst ?_
    have : rn * d.st < 2 ^ 31 * 2 ^ 31 := Nat.mul_lt_mul'' hrn31 hd.st_int32
    omega
  -- the load of the table row
  have hat := addrs_row (d := d) d.table hkt hN31 hBN31
  have himgt : Buf.img (fun l : Idx [d.BLOCK] => rn * d.st + l.1.val) (enN d) ⊆ tableElems d := by
    rw [img_row hNB]
    rintro k ⟨j, hj, rfl⟩
    exact ⟨rn, j, hrnV, hj, rfl⟩
  refine safe_load_buf d.table hat
    (fun l hl => by
      have h := hd.table_fits rn l.1.val hrnV (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [tableIdx] using h) hvt ((Buf.elems_mono _ himgt).trans hRt) ?_
  intro x16 hx16 hz'
  have hz : ∀ l : Idx [d.BLOCK], ¬ l.1.val < d.H → x16.get l = FloatV.litBF16 (FloatV.ofPat 0) := by
    intro l hl
    have h := hz' l (by simpa only [enN, decide_eq_false_iff_not] using hl)
      (bc (FloatV.litBF16 (FloatV.ofPat 0))) rfl
    simpa only [bc, Tensor.get_full] using h
  -- the store of the gathered row
  have hao := addrs_row (d := d) d.out hko hN31 hBN31
  refine safe_store_buf d.out hao
    (fun l hl => by
      have h := hd.out_fits i.val l.1.val hp (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [outIdx] using h)
    (fun l l' hl hl' h => by
      have h1 : l.1.val = l'.1.val := by simpa using h
      exact Prod.ext (Fin.ext h1) rfl)
    hvo (by rw [← himgo] at hWo; exact hWo) ?_
  intro m1 horead1 hfr1o hpres1
  have hfr1 : ∀ x, x ∉ d.out.elems (rowO d i.val) → m1 x = init x :=
    fun x hx => hfr1o x (by rw [← himgo] at hx; exact hx)
  -- the load of `w`
  have hvw1 : d.w.Valid m1 := Buf.valid_of_agree hvw (fun x hx => hpres1 x (hvw.2.2.2 x hx))
  refine safe_load_buf d.w (addrs_w hN31 hBN31)
    (fun l hl => hd.w_fits _ (by simpa only [enN, decide_eq_true_eq] using hl)) hvw1
    (by rw [← img_w hNB] at hRw; exact hRw) ?_
  intro w16 hw16' _
  have hw16 : ∀ l : Idx [d.BLOCK], l.1.val < d.H →
      init.read .bf16 (d.w.ptr (l.1.val : Int)).addr = some (w16.get l) := by
    intro l hl
    have h := hw16' l (by simpa only [enN, decide_eq_true_eq] using hl)
    have hk : l.1.val ∈ wElems d := ⟨l.1.val, hl, rfl⟩
    rw [Mem.read_congr (m₁ := m1) (m₂ := init) (d := .bf16) (a := (d.w.ptr (l.1.val : Int)).addr)
      (fun x hx => hfr1 x (fun ho => Set.disjoint_left.mp hdisjOW ho
        (Buf.span_sub_elems d.w hk hx)))] at h
    exact h
  -- `_rms_norm`
  refine safe_cvt (g := .binary32) (rnd := .rn)
    ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
  intro xf hxf
  refine safe_mul ?_
  intro xx hxx
  refine safe_sumc (by have := hd.h_range.1; omega) ?_
  intro s htree
  refine safe_div (hex := fun _ => hP.divTotal _ _ _) ?_
  intro q hq
  refine safe_addc ?_
  intro v hv
  refine safe_math (fn := .rsqrt) (hex := fun _ => hP.mathTotal _ _ _) ?_
  intro r hr
  refine safe_cvt (g := .binary32) (rnd := .rn)
    ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ ?_
  intro wf hwf
  refine safe_mul ?_
  intro z1 hz1
  refine safe_mul ?_
  intro z2 hz2
  refine safe_cvt (f := .binary32) (g := .bfloat16) (rnd := .rn)
    ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩ ?_
  intro y16 hy16
  -- the store of the normalised row
  refine safe_last ?_
  have han := addrs_row (d := d) d.normed hko hN31 hBN31
  have hvn1 : d.normed.Valid m1 := Buf.valid_of_agree hvn (fun x hx => hpres1 x (hvn.2.2.2 x hx))
  refine safe_store_buf d.normed han
    (fun l hl => by
      have h := hd.normed_fits i.val l.1.val hp (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [normedIdx] using h)
    (fun l l' hl hl' h => by
      have h1 : l.1.val = l'.1.val := by simpa using h
      exact Prod.ext (Fin.ext h1) rfl)
    hvn1 (by rw [← himgn, ← himgo] at hWn; exact hWn) ?_
  intro m2 hnread hfr2o _
  have hfr2 : ∀ x, x ∉ d.normed.elems (rowN d i.val) → m2 x = m1 x :=
    fun x hx => hfr2o x (by rw [← himgn] at hx; exact hx)
  refine safe_ret ?_
  -- the leaf
  refine qn hd m2 P hP.divFull hP.rsqrtF32 hP.sumDepth t0 ht0v x16 w16 xf xx s q v r wf z1 z2 y16
    (fun l hl => by
      have h := hx16 l (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [tableIdx] using h)
    hz
    (fun l hl => by
      have h := horead1 l (by simpa only [enN, decide_eq_true_eq] using hl)
      have hk : outIdx d i.val l.1.val ∈ rowO d i.val := ⟨l.1.val, hl, rfl⟩
      rw [Mem.read_congr (m₁ := m2) (m₂ := m1) (d := .bf16)
        (a := (d.out.ptr (outIdx d i.val l.1.val : Int)).addr)
        (fun x hx => hfr2 x (fun hn => Set.disjoint_left.mp hdisjON
          (Buf.span_sub_elems d.out hk hx) hn))]
      simpa only [outIdx] using h)
    hw16 hxf hxx htree (hq ()) (hv ()) (hr ()) hwf hz1 hz2 hy16
    (fun l hl => by
      have h := hnread l (by simpa only [enN, decide_eq_true_eq] using hl)
      simpa only [normedIdx] using h)

end Claims.FusedEmbedNorm
