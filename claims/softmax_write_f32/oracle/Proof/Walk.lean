import Proof.Defs

/-!
# One program is safe

Program `p` (row `r = pn p`, block `b = pi p`) computes the lanes `offs[l] = b·BLOCK + l` (`int32`),
the mask `offs < V`, converts its row and `V` to `int64` for the row offset `r·V`, loads its block
of `logits` (`−∞` on masked lanes), with temperatures loads `temps[r]` and divides, loads
`row_max[r]` and `row_sum[r]`, subtracts the maximum, takes `tl.exp`, divides by the sum, and stores
the block at row `r` of `out` (the `int64` offset `r·OS`, masked). `store_out` gives `Qf` from each
lane's `ElemPost`.
-/

set_option maxHeartbeats 4000000

namespace Claims.SoftmaxWrite

open TVA

/-- The `int64` value of a converted `int32` scalar of value `k`. -/
theorem conv_item {P : Platform} {x : I32} {r : Tensor [] I64} {k : Int} (hx : x.toInt = k)
    (hk : 0 ≤ k ∧ k < 2 ^ 31)
    (hr : ∀ i, ConvRel P .i32 .i64 ((Tensor.scalar x).get i) (r.get i)) :
    r.item.toInt = k := by
  have h1 : r.item = IntV.ofInt (IntV.toInt x) := hr ()
  rw [h1, hx]
  exact IntV.I64.toInt_ofInt ⟨by omega, by omega⟩

/-- **The masked store** of the block's values at row `r` of `out`, and the program's
post-condition from each lane's clause. -/
theorem store_out {E : Env} {d : Inst} (hd : d.ok) {init : Mem} {r b : Nat} (hr : r < d.R)
    (hvo : d.out.Valid init) {R : Set Int} {ptrs : Tensor [d.BLOCK] (Ptr .f32)}
    {mask : Tensor [d.BLOCK] Bool} {q : Tensor [d.BLOCK] F32}
    (hmask : ∀ l : Idx [d.BLOCK], mask.get l = decide (b * d.BLOCK + l.1.val < d.V))
    (hptr : ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
      ptrs.get l = d.out.ptr ((outIdx d r (b * d.BLOCK + l.1.val) : Nat) : Int))
    (hpost : ∀ l : Idx [d.BLOCK], b * d.BLOCK + l.1.val < d.V →
      ElemPost d (xsOf d init) (tOf d init) (mOf d init) (sOf d init) r (b * d.BLOCK + l.1.val)
        (q.get l)) :
    Safe E R (Wf d r b) (fun _ m => Qf d init r b m) init (tl.store ptrs q (some mask)) := by
  refine safe_last ?_
  have hin : ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
      outIdx d r (b * d.BLOCK + l.1.val) < d.out.len := fun l hl =>
    hd.out_fits r _ hr (of_decide_eq_true hl)
  have hinj : ∀ i j : Idx [d.BLOCK], decide (b * d.BLOCK + i.1.val < d.V) = true →
      decide (b * d.BLOCK + j.1.val < d.V) = true →
      outIdx d r (b * d.BLOCK + i.1.val) = outIdx d r (b * d.BLOCK + j.1.val) → i = j := by
    rintro ⟨i, ⟨⟩⟩ ⟨j, ⟨⟩⟩ hi hj h
    have := (hd.out_inj r _ r _ hr (of_decide_eq_true hi) hr (of_decide_eq_true hj) h).2
    have h2 : b * d.BLOCK + i.val = b * d.BLOCK + j.val := this
    exact Prod.ext (Fin.ext (by omega)) rfl
  have himg : d.out.elems (Buf.img (fun l : Idx [d.BLOCK] => outIdx d r (b * d.BLOCK + l.1.val))
      (fun l : Idx [d.BLOCK] => decide (b * d.BLOCK + l.1.val < d.V))) ⊆ Wf d r b := by
    refine Buf.elems_mono _ ?_
    rintro k ⟨l, hl, rfl⟩
    have hl' := of_decide_eq_true hl
    have := l.1.isLt
    exact ⟨b * d.BLOCK + l.1.val, ⟨by omega, hl', by omega⟩, rfl⟩
  refine safe_store_buf d.out (Buf.addrs_of_get d.out hmask hptr) hin hinj hvo himg
    fun m' hm' _ _ => safe_ret ?_
  rintro j ⟨hj1, hj2, hj3⟩
  let l : Idx [d.BLOCK] := (⟨j - b * d.BLOCK, by omega⟩, ())
  have hgl : b * d.BLOCK + l.1.val = j := by simp only [l]; omega
  refine ⟨q.get l, ?_, ?_⟩
  · have := hm' l (decide_eq_true (by rw [hgl]; exact hj2))
    rw [hgl] at this
    exact this
  · have := hpost l (by rw [hgl]; exact hj2)
    rw [hgl] at this
    exact this

/-- **One program.** -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) (p : Fin (launch d).size) :
    Safe ((launch d).env P) (Rf d (pn d p) (pi d p)) (Wf d (pn d p) (pi d p))
      (fun _ m => Qf d init (pn d p) (pi d p) m) init ((model d).body ((launch d).ctx p)) := by
  have hp : (p : Nat) < d.R * NB d := lt_of_lt_of_eq p.isLt (launch_size d)
  have hr := pn_lt hp
  have hb := pi_lt hp
  obtain ⟨r, hrdef⟩ : ∃ r : Nat, r = pn d p := ⟨_, rfl⟩
  obtain ⟨b, hbdef⟩ : ∃ b : Nat, b = pi d p := ⟨_, rfl⟩
  rw [← hrdef] at hr ⊢
  rw [← hbdef] at hb ⊢
  have hB0 := blk_pos hd
  have hBle := blk_le hd
  obtain ⟨hbV, hbB⟩ := blk_room hd hb
  have hV31 := hd.V_int32
  have hOS31 := hd.OS_int32
  have hR31 : d.R < 2 ^ 31 := hd.grid_x
  have hNB16 : NB d < 2 ^ 16 := hd.grid_y
  -- the program ids
  have hpid0 : (tl.program_id ((launch d).ctx p) 0).toInt = (r : Int) := by
    rw [tl.program_id, launch_pid0, ← hrdef]
    exact IntV.I32.toInt_ofNat (by omega)
  have hpid1 : (tl.program_id ((launch d).ctx p) 1).toInt = (b : Int) := by
    rw [tl.program_id, launch_pid1, ← hbdef]
    exact IntV.I32.toInt_ofNat (by omega)
  have hBv : (IntV.ofNat d.BLOCK : I32).toInt = (d.BLOCK : Int) := IntV.I32.toInt_ofNat (by omega)
  have hVv : (IntV.ofNat d.V : I32).toInt = (d.V : Int) := IntV.I32.toInt_ofNat hV31
  have hOSv : (IntV.ofNat d.OS : I32).toInt = (d.OS : Int) := IntV.I32.toInt_ofNat hOS31
  have hstart : (tl.program_id ((launch d).ctx p) 1 * (IntV.ofNat d.BLOCK : I32)).toInt =
      ((b * d.BLOCK : Nat) : Int) := IntV.I32.mul_nat hpid1 hBv (by omega)
  -- the lanes
  have hofs : ∀ l : Idx [d.BLOCK],
      (((bc (tl.program_id ((launch d).ctx p) 1 * (IntV.ofNat d.BLOCK : I32)) : Tensor [d.BLOCK] I32) +
        tl.arange 0 d.BLOCK).get l).toInt = ((b * d.BLOCK + l.1.val : Nat) : Int) := by
    rintro ⟨l, ⟨⟩⟩
    have h1 : ((tl.arange 0 d.BLOCK).get1 l).toInt = (l : Nat) :=
      IntV.I32.toInt_tl_arange (n := d.BLOCK) (by omega) l
    exact IntV.add_nat hstart h1 (by have := l.isLt; omega)
  have hmask : ∀ l : Idx [d.BLOCK],
      (Tensor.lt ((bc (tl.program_id ((launch d).ctx p) 1 * (IntV.ofNat d.BLOCK : I32)) : Tensor [d.BLOCK] I32) +
        tl.arange 0 d.BLOCK) (bc (IntV.ofNat d.V : I32) : Tensor [d.BLOCK] I32)).get l =
        decide (b * d.BLOCK + l.1.val < d.V) := by
    intro l
    have hbc : ((bc (IntV.ofNat d.V : I32) : Tensor [d.BLOCK] I32).get l) = (IntV.ofNat d.V : I32) := rfl
    rw [Tensor.get_lt, hbc, IntV.lt_eq, hofs l, hVv]
    exact decide_eq_decide.mpr Nat.cast_lt
  have hin : ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
      logitsIdx d r (b * d.BLOCK + l.1.val) < d.logits.len := fun l hl =>
    hd.logits_fits r _ hr (of_decide_eq_true hl)
  have himg : d.logits.elems (Buf.img (fun l : Idx [d.BLOCK] => logitsIdx d r (b * d.BLOCK + l.1.val))
      (fun l : Idx [d.BLOCK] => decide (b * d.BLOCK + l.1.val < d.V))) ⊆ Rf d r b := by
    intro z hz
    refine Or.inl (Or.inl (Buf.elems_mono _ ?_ hz))
    rintro k ⟨l, hl, rfl⟩
    have hl' := of_decide_eq_true hl
    have := l.1.isLt
    exact ⟨b * d.BLOCK + l.1.val, ⟨by omega, hl', by omega⟩, rfl⟩
  have hmp : d.row_max.ptr 0 + tl.program_id ((launch d).ctx p) 0 =
      d.row_max.ptr ((row_maxIdx d r : Nat) : Int) := by
    rw [Ptr.add_int, hpid0, Buf.ptr_offset, zero_add]; rfl
  have hsp : d.row_sum.ptr 0 + tl.program_id ((launch d).ctx p) 0 =
      d.row_sum.ptr ((row_sumIdx d r : Nat) : Int) := by
    rw [Ptr.add_int, hpid0, Buf.ptr_offset, zero_add]; rfl
  have hmR : Mem.span .f32 (d.row_max.ptr ((row_maxIdx d r : Nat) : Int)).addr ⊆ Rf d r b :=
    fun x hx => Or.inr (Or.inl (d.row_max.span_sub_elems (Set.mem_singleton _) hx))
  have hsR : Mem.span .f32 (d.row_sum.ptr ((row_sumIdx d r : Nat) : Int)).addr ⊆ Rf d r b :=
    fun x hx => Or.inr (Or.inr (d.row_sum.span_sub_elems (Set.mem_singleton _) hx))
  -- the values read
  have hxs : ∀ z0 : Tensor [d.BLOCK] F32,
      (∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
        init.read .f32 (d.logits.ptr ((logitsIdx d r (b * d.BLOCK + l.1.val) : Nat) : Int)).addr =
          some (z0.get l)) →
      ∀ l : Idx [d.BLOCK], b * d.BLOCK + l.1.val < d.V → xsOf d init r (b * d.BLOCK + l.1.val) = z0.get l := by
    intro z0 hz l hl
    simp only [xsOf]
    rw [hz l (decide_eq_true hl)]; rfl
  -- the store's lanes
  have hoptr : ∀ (t11 t12 : Tensor [] I64), t11.item.toInt = (r : Int) → t12.item.toInt = (d.OS : Int) →
      ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
        ((d.out.ptr 0 + t11.item * t12.item) + ((bc (tl.program_id ((launch d).ctx p) 1 *
          (IntV.ofNat d.BLOCK : I32)) : Tensor [d.BLOCK] I32) + tl.arange 0 d.BLOCK)).get l =
          d.out.ptr ((outIdx d r (b * d.BLOCK + l.1.val) : Nat) : Int) := by
    intro t11 t12 h11 h12 l _
    have hrOS : (t11.item * t12.item).toInt = ((r * d.OS : Nat) : Int) := IntV.I64.mul_nat h11 h12 (by
      have : r * d.OS ≤ 2 ^ 31 * 2 ^ 31 := Nat.mul_le_mul (by omega) hOS31.le
      omega)
    rw [Tensor.get_ptrAdd, Ptr.add_int, hrOS, hofs l, Buf.ptr_offset, Buf.ptr_offset]
    congr 1; simp only [outIdx]; push_cast; ring
  have hlptr : ∀ (t1 t2 : Tensor [] I64), t1.item.toInt = (r : Int) → t2.item.toInt = (d.V : Int) →
      ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
        ((d.logits.ptr 0 + t1.item * t2.item) + ((bc (tl.program_id ((launch d).ctx p) 1 *
          (IntV.ofNat d.BLOCK : I32)) : Tensor [d.BLOCK] I32) + tl.arange 0 d.BLOCK)).get l =
          d.logits.ptr ((logitsIdx d r (b * d.BLOCK + l.1.val) : Nat) : Int) := by
    intro t1 t2 h1 h2 l _
    have hrV : (t1.item * t2.item).toInt = ((r * d.V : Nat) : Int) := IntV.I64.mul_nat h1 h2 (by
      have : r * d.V ≤ 2 ^ 31 * 2 ^ 31 := Nat.mul_le_mul (by omega) hV31.le
      omega)
    rw [Tensor.get_ptrAdd, Ptr.add_int, hrV, hofs l, Buf.ptr_offset, Buf.ptr_offset]
    congr 1; simp only [logitsIdx]; push_cast; ring
  cases hs : d.hasTemps
  · -- without temperatures
    simp only [model, hs, Translated.Claims.SoftmaxWrite._wide_row_softmax_write_kernel,
      Translated.Claims.SoftmaxWrite.gen__wide_row_softmax_write_kernel_none,
      Bool.false_eq_true, ite_false]
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t1 ht1 => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t2 ht2 => ?_
    have h1 : t1.item.toInt = (r : Int) := conv_item hpid0 ⟨by omega, by omega⟩ ht1
    have h2 : t2.item.toInt = (d.V : Int) := conv_item hVv ⟨by omega, by omega⟩ ht2
    refine safe_load_buf d.logits (Buf.addrs_of_get d.logits hmask (hlptr t1 t2 h1 h2)) hin hpre.1 himg
      fun z0 hz _ => ?_
    rw [hmp]
    refine safe_load1_buf d.row_max (hd.row_max_fits r hr) hpre.2.2.1 hmR fun gm hgm => ?_
    rw [hsp]
    refine safe_load1_buf d.row_sum (hd.row_sum_fits r hr) hpre.2.2.2.1 hsR fun gs hgs => ?_
    have hgmv : mOf d init r = gm := by simp only [mOf, hgm]; rfl
    have hgsv : sOf d init r = gs := by simp only [sOf, hgs]; rfl
    refine safe_sub fun tt htt => ?_
    refine safe_math (fun _ => hP.mathTotal _ _ _) fun ee hee => ?_
    refine safe_div (fun _ => hP.divTotal _ _ _) fun q hq => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t11 ht11 => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t12 ht12 => ?_
    have h11 : t11.item.toInt = (r : Int) := conv_item hpid0 ⟨by omega, by omega⟩ ht11
    have h12 : t12.item.toInt = (d.OS : Int) := conv_item hOSv ⟨by omega, by omega⟩ ht12
    refine store_out hd hr hpre.2.2.2.2 hmask (hoptr t11 t12 h11 h12) fun l hl => ?_
    have hx := hxs z0 hz l hl
    refine elem_notemp hP hs (t := tt.get l) (e := ee.get l) ?_ (hee l) ?_
    · rw [hx, hgmv]; exact htt l
    · rw [hgsv]; exact hq l
  · -- with temperatures
    simp only [model, hs, Translated.Claims.SoftmaxWrite._wide_row_softmax_write_kernel,
      Translated.Claims.SoftmaxWrite.gen__wide_row_softmax_write_kernel_some, ite_true]
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t1 ht1 => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t2 ht2 => ?_
    have h1 : t1.item.toInt = (r : Int) := conv_item hpid0 ⟨by omega, by omega⟩ ht1
    have h2 : t2.item.toInt = (d.V : Int) := conv_item hVv ⟨by omega, by omega⟩ ht2
    refine safe_load_buf d.logits (Buf.addrs_of_get d.logits hmask (hlptr t1 t2 h1 h2)) hin hpre.1 himg
      fun z0 hz _ => ?_
    have htp : d.temps.ptr 0 + tl.program_id ((launch d).ctx p) 0 =
        d.temps.ptr ((tempsIdx d r : Nat) : Int) := by
      rw [Ptr.add_int, hpid0, Buf.ptr_offset, zero_add]; rfl
    rw [htp]
    refine safe_load1_buf d.temps (hd.temps_fits hs r hr) (hpre.2.1 hs)
      (fun x hx => Or.inl (Or.inr (by
        rw [ite_eq_left hs]
        exact d.temps.span_sub_elems (Set.mem_singleton _) hx))) fun T hT => ?_
    have hTv : tOf d init r = T := by simp only [tOf, hT]; rfl
    refine safe_div (fun _ => hP.divTotal _ _ _) fun v hdv => ?_
    rw [hmp]
    refine safe_load1_buf d.row_max (hd.row_max_fits r hr) hpre.2.2.1 hmR fun gm hgm => ?_
    rw [hsp]
    refine safe_load1_buf d.row_sum (hd.row_sum_fits r hr) hpre.2.2.2.1 hsR fun gs hgs => ?_
    have hgmv : mOf d init r = gm := by simp only [mOf, hgm]; rfl
    have hgsv : sOf d init r = gs := by simp only [sOf, hgs]; rfl
    refine safe_subc fun tt htt => ?_
    refine safe_math (fun _ => hP.mathTotal _ _ _) fun ee hee => ?_
    refine safe_div (fun _ => hP.divTotal _ _ _) fun q hq => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t11 ht11 => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t12 ht12 => ?_
    have h11 : t11.item.toInt = (r : Int) := conv_item hpid0 ⟨by omega, by omega⟩ ht11
    have h12 : t12.item.toInt = (d.OS : Int) := conv_item hOSv ⟨by omega, by omega⟩ ht12
    refine store_out hd hr hpre.2.2.2.2 hmask (hoptr t11 t12 h11 h12) fun l hl => ?_
    have hx := hxs z0 hz l hl
    refine elem_temps hP hs (fusion := ((launch d).env P).fusion) (v := v.get l) (t := tt.get l)
      (e := ee.get l) ?_ ?_ (hee l) ?_
    · rw [hx, hTv]; exact hdv l
    · rw [hgmv]; exact htt l
    · rw [hgsv]; exact hq l

end Claims.SoftmaxWrite
