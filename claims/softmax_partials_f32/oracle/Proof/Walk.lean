import Proof.Bridge

/-!
# One program is safe

Program `p` (row `r = pn p`, block `b = pi p`) computes the lanes `offs[l] = b·BLOCK + l` (`int32`),
the mask `offs < V`, converts its row and `V` to `int64` for the row offset `r·V`, loads its block
of `logits` (`−∞` on masked lanes), with temperatures loads `temps[r]` and divides, then takes the
max, the subtraction, `tl.exp`, the sum, and stores the max at `partial_max[r, b]` and the sum at
`partial_sum[r, b]` (the `int32` offset `r·NB + b`). `post_notemp` / `post_temps` give `Qf`.
-/

set_option maxHeartbeats 4000000

namespace Claims.SoftmaxPartials

open TVA

/-- `-float('inf')` in `float32`. -/
lemma negInfC_eq' : (FloatV.litF32 (FloatV.ofPat 0xFFF0000000000000) : F32) = FloatV.negInf := by
  decide

/-- The `int64` value of a converted `int32` scalar of value `k`. -/
theorem conv_item {P : Platform} {x : I32} {r : Tensor [] I64} {k : Int} (hx : x.toInt = k)
    (hk : 0 ≤ k ∧ k < 2 ^ 31)
    (hr : ∀ i, ConvRel P .i32 .i64 ((Tensor.scalar x).get i) (r.get i)) :
    r.item.toInt = k := by
  have h1 : r.item = IntV.ofInt (IntV.toInt x) := hr ()
  rw [h1, hx]
  exact IntV.I64.toInt_ofInt ⟨by omega, by omega⟩

/-- The program's two stores, and its post-condition from the block's facts. -/
theorem stores {E : Env} {d : Inst} (hd : d.ok) {init m0 : Mem} {r b : Nat} (hr : r < d.R)
    (hb : b < d.NB) (hpm : d.partial_max.Valid m0) (hps : d.partial_sum.Valid m0) {R : Set Int}
    {xs : Nat → Nat → F32} {ts : Nat → F32} (hxs : xs = xsOf d init) (hts : ts = tOf d init)
    {mx S : F32} (hpost : BlockPost d xs ts (fun _ _ => mx) (fun _ _ => S) r b) :
    Safe E R (Wf d r b) (fun _ m => Qf d init r b m) m0
      (tl.store1 (d.partial_max.ptr ((partial_maxIdx d r b : Nat) : Int)) mx >>= fun _ =>
        tl.store1 (d.partial_sum.ptr ((partial_sumIdx d r b : Nat) : Int)) S) := by
  have hmaxlen := hd.partial_max_fits r b hr hb
  have hsumlen := hd.partial_sum_fits r b hr hb
  have hs1 : ({partial_maxIdx d r b} : Set Nat) ⊆ partial_maxElems d := by
    rintro k rfl; exact ⟨r, b, hr, hb, rfl⟩
  have hs2 : ({partial_sumIdx d r b} : Set Nat) ⊆ partial_sumElems d := by
    rintro k rfl; exact ⟨r, b, hr, hb, rfl⟩
  have hdisj : Disjoint (Mem.span .f32 (d.partial_max.ptr ((partial_maxIdx d r b : Nat) : Int)).addr)
      (Mem.span .f32 (d.partial_sum.ptr ((partial_sumIdx d r b : Nat) : Int)).addr) := by
    have h := hd.partial_max_partial_sum_disj.mono (d.partial_max.elems_mono hs1)
      (d.partial_sum.elems_mono hs2)
    exact h.mono (d.partial_max.span_sub_elems (Set.mem_singleton _))
      (d.partial_sum.span_sub_elems (Set.mem_singleton _))
  refine safe_store1 (Buf.writable d.partial_max hpm hmaxlen)
    (fun x hx => Or.inl (d.partial_max.span_sub_elems (Set.mem_singleton _) hx)) fun m1 hm1 hfr1 => ?_
  refine safe_last ?_
  have hw2 : m1.Writable .f32 (d.partial_sum.ptr ((partial_sumIdx d r b : Nat) : Int)).addr := by
    rw [Mem.writable_congr (fun x hx => hfr1 x (Set.disjoint_right.mp hdisj hx))]
    exact Buf.writable d.partial_sum hps hsumlen
  refine safe_store1 hw2 (fun x hx => ⟨Or.inr (d.partial_sum.span_sub_elems (Set.mem_singleton _) hx),
    Set.disjoint_right.mp hdisj hx⟩) fun m2 hm2 hfr2 => safe_ret ?_
  have hm2max : m2.read .f32 (d.partial_max.ptr ((partial_maxIdx d r b : Nat) : Int)).addr = some mx := by
    rw [Mem.read_congr (fun x hx => hfr2 x (Set.disjoint_left.mp hdisj hx))]
    exact hm1
  subst hxs hts
  exact ⟨mx, S, hm2max, hm2, hpost⟩

/-- **One program.** -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) (p : Fin (launch d).size) :
    Safe ((launch d).env P) (Rf d (pn d p) (pi d p)) (Wf d (pn d p) (pi d p))
      (fun _ m => Qf d init (pn d p) (pi d p) m) init ((model d).body ((launch d).ctx p)) := by
  have hp : (p : Nat) < d.R * d.NB := lt_of_lt_of_eq p.isLt (launch_size d)
  have hr := pn_lt hp
  have hb := pi_lt hp
  obtain ⟨r, hrdef⟩ : ∃ r : Nat, r = pn d p := ⟨_, rfl⟩
  obtain ⟨b, hbdef⟩ : ∃ b : Nat, b = pi d p := ⟨_, rfl⟩
  rw [← hrdef] at hr ⊢
  rw [← hbdef] at hb ⊢
  have hB0 := blk_pos hd
  have hB := hd.blk_le
  have hV31 := hd.V_int32
  have hR31 : d.R < 2 ^ 31 := hd.grid_x
  have hNB16 : d.NB < 2 ^ 16 := hd.grid_y
  have hoffs := hd.offs_i32
  have hout := hd.out_i32
  have hbB : b * d.BLOCK + d.BLOCK ≤ 2 ^ 31 := by
    have : (b + 1) * d.BLOCK ≤ d.NB * d.BLOCK := Nat.mul_le_mul_right _ hb
    rw [Nat.succ_mul] at this; omega
  have hrNB : r * d.NB + d.NB ≤ 2 ^ 31 := by
    have : (r + 1) * d.NB ≤ d.R * d.NB := Nat.mul_le_mul_right _ hr
    rw [Nat.succ_mul] at this; omega
  -- the program ids
  have hpid0 : (tl.program_id ((launch d).ctx p) 0).toInt = (r : Int) := by
    rw [tl.program_id, launch_pid0, ← hrdef]
    exact IntV.I32.toInt_ofNat (by omega)
  have hpid1 : (tl.program_id ((launch d).ctx p) 1).toInt = (b : Int) := by
    rw [tl.program_id, launch_pid1, ← hbdef]
    exact IntV.I32.toInt_ofNat (by omega)
  have hBv : (IntV.ofNat d.BLOCK : I32).toInt = (d.BLOCK : Int) := IntV.I32.toInt_ofNat (by omega)
  have hVv : (IntV.ofNat d.V : I32).toInt = (d.V : Int) := IntV.I32.toInt_ofNat hV31
  have hNBv : (IntV.ofNat d.NB : I32).toInt = (d.NB : Int) := IntV.I32.toInt_ofNat (by omega)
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
  have hstore : ∀ (bf : Buf .f32), bf.ptr 0 + tl.program_id ((launch d).ctx p) 0 * (IntV.ofNat d.NB : I32) +
      tl.program_id ((launch d).ctx p) 1 = bf.ptr ((r * d.NB + b : Nat) : Int) := by
    intro bf
    have hm := IntV.I32.mul_nat hpid0 hNBv (by omega)
    rw [Ptr.add_int, Ptr.add_int, hm, hpid1, Buf.ptr_offset, Buf.ptr_offset]
    congr 1; push_cast; ring
  have hin : ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
      logitsIdx d r (b * d.BLOCK + l.1.val) < d.logits.len := fun l hl =>
    hd.logits_fits r _ hr (of_decide_eq_true hl)
  have himg : d.logits.elems (Buf.img (fun l : Idx [d.BLOCK] => logitsIdx d r (b * d.BLOCK + l.1.val))
      (fun l : Idx [d.BLOCK] => decide (b * d.BLOCK + l.1.val < d.V))) ⊆ Rf d r b := by
    intro z hz
    refine Or.inl (Buf.elems_mono _ ?_ hz)
    rintro k ⟨l, hl, rfl⟩
    have hl' := of_decide_eq_true hl
    have := l.1.isLt
    refine ⟨b * d.BLOCK + l.1.val, by simp only [lo]; omega, ?_, rfl⟩
    simp only [hi]
    have h2 : (b + 1) * d.BLOCK = b * d.BLOCK + d.BLOCK := Nat.succ_mul _ _
    omega
  -- the block's lanes as the claim's values
  have hlanes : ∀ z0 : Tensor [d.BLOCK] F32,
      (∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
        init.read .f32 (d.logits.ptr ((logitsIdx d r (b * d.BLOCK + l.1.val) : Nat) : Int)).addr = some (z0.get l)) →
      (∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = false → z0.get l = FloatV.negInf) →
      (∀ l, l < nb d b → (fun j => if h : j < d.BLOCK then z0.get1 ⟨j, h⟩ else default) l =
        xsOf d init r (b * d.BLOCK + l)) ∧
      (∀ l, nb d b ≤ l → l < d.BLOCK → (fun j => if h : j < d.BLOCK then z0.get1 ⟨j, h⟩ else default) l =
        FloatV.negInf) := by
    intro z0 hz hzo
    constructor
    · intro l hl
      have hlB := lt_of_lt_of_le hl (nb_pos hd hb).2
      simp only [dite_eq_left hlB]
      have := hz (⟨l, hlB⟩, ()) (decide_eq_true ((lt_nb_iff hlB).mp hl))
      simp only [xsOf]
      rw [this]; rfl
    · intro l h1 h2
      simp only [dite_eq_left h2]
      exact hzo (⟨l, h2⟩, ()) (decide_eq_false (fun h => by
        have := (lt_nb_iff (d := d) (b := b) h2).mpr h; omega))
  cases hs : d.hasTemps
  · -- without temperatures
    simp only [model, hs, Translated.Claims.SoftmaxPartials._wide_row_softmax_partials_kernel,
      Translated.Claims.SoftmaxPartials.gen__wide_row_softmax_partials_kernel_none,
      Bool.false_eq_true, if_false]
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t1 ht1 => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t2 ht2 => ?_
    have h1 : t1.item.toInt = (r : Int) := conv_item hpid0 ⟨by omega, by omega⟩ ht1
    have h2 : t2.item.toInt = (d.V : Int) := conv_item hVv ⟨by omega, by omega⟩ ht2
    have hrV : (t1.item * t2.item).toInt = ((r * d.V : Nat) : Int) := IntV.I64.mul_nat h1 h2 (by
      have : r * d.V ≤ 2 ^ 31 * 2 ^ 31 := Nat.mul_le_mul (by omega) hV31.le
      omega)
    have hptr : ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
        ((d.logits.ptr 0 + t1.item * t2.item) + ((bc (tl.program_id ((launch d).ctx p) 1 *
          (IntV.ofNat d.BLOCK : I32)) : Tensor [d.BLOCK] I32) + tl.arange 0 d.BLOCK)).get l =
          d.logits.ptr ((logitsIdx d r (b * d.BLOCK + l.1.val) : Nat) : Int) := by
      intro l _
      rw [Tensor.get_ptrAdd, Ptr.add_int, hrV, hofs l, Buf.ptr_offset, Buf.ptr_offset]
      congr 1; simp only [logitsIdx]; push_cast; ring
    refine safe_load_buf d.logits (Buf.addrs_of_get d.logits hmask hptr) hin hpre.1 himg
      fun z0 hz hzo => ?_
    obtain ⟨hv, hvm⟩ := hlanes z0 hz (fun l hl => by rw [← negInfC_eq']; exact hzo l hl _ rfl)
    refine safe_maxAll hB0 true fun mx hmx => ?_
    refine safe_sub fun tt htt => ?_
    refine safe_math (fun _ => hP.mathTotal _ _ _) fun ee hee => ?_
    refine safe_sum hB0 fun S hS => ?_
    rw [hstore d.partial_max, hstore d.partial_sum]
    refine stores hd hr hb hpre.2.2.1 hpre.2.2.2 rfl rfl ?_
    refine post_notemp hP hd hs hb (tt := fun j => if h : j < d.BLOCK then tt.get1 ⟨j, h⟩ else default)
      (ee := fun j => if h : j < d.BLOCK then ee.get1 ⟨j, h⟩ else default)
      hv hvm hmx (fun l hl => ?_) (fun l hl => ?_) ?_
    · simp only [dite_eq_left hl]; exact htt (⟨l, hl⟩, ())
    · simp only [dite_eq_left hl]; exact hee (⟨l, hl⟩, ())
    · exact hS
  · -- with temperatures
    simp only [model, hs, Translated.Claims.SoftmaxPartials._wide_row_softmax_partials_kernel,
      Translated.Claims.SoftmaxPartials.gen__wide_row_softmax_partials_kernel_some, ite_true]
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t1 ht1 => ?_
    refine safe_convert (fun _ => ⟨_, rfl⟩) fun t2 ht2 => ?_
    have h1 : t1.item.toInt = (r : Int) := conv_item hpid0 ⟨by omega, by omega⟩ ht1
    have h2 : t2.item.toInt = (d.V : Int) := conv_item hVv ⟨by omega, by omega⟩ ht2
    have hrV : (t1.item * t2.item).toInt = ((r * d.V : Nat) : Int) := IntV.I64.mul_nat h1 h2 (by
      have : r * d.V ≤ 2 ^ 31 * 2 ^ 31 := Nat.mul_le_mul (by omega) hV31.le
      omega)
    have hptr : ∀ l : Idx [d.BLOCK], decide (b * d.BLOCK + l.1.val < d.V) = true →
        ((d.logits.ptr 0 + t1.item * t2.item) + ((bc (tl.program_id ((launch d).ctx p) 1 *
          (IntV.ofNat d.BLOCK : I32)) : Tensor [d.BLOCK] I32) + tl.arange 0 d.BLOCK)).get l =
          d.logits.ptr ((logitsIdx d r (b * d.BLOCK + l.1.val) : Nat) : Int) := by
      intro l _
      rw [Tensor.get_ptrAdd, Ptr.add_int, hrV, hofs l, Buf.ptr_offset, Buf.ptr_offset]
      congr 1; simp only [logitsIdx]; push_cast; ring
    refine safe_load_buf d.logits (Buf.addrs_of_get d.logits hmask hptr) hin hpre.1 himg
      fun z0 hz hzo => ?_
    obtain ⟨hv, hvm⟩ := hlanes z0 hz (fun l hl => by rw [← negInfC_eq']; exact hzo l hl _ rfl)
    have htp : d.temps.ptr 0 + tl.program_id ((launch d).ctx p) 0 =
        d.temps.ptr ((tempsIdx d r : Nat) : Int) := by
      rw [Ptr.add_int, hpid0, Buf.ptr_offset, zero_add]; rfl
    rw [htp]
    refine safe_load1_buf d.temps (hd.temps_fits hs r hr) (hpre.2.1 hs)
      (fun x hx => Or.inr (by
        rw [ite_eq_left hs]
        exact d.temps.span_sub_elems (Set.mem_singleton _) hx)) fun T hT => ?_
    have hTv : T = tOf d init r := by simp only [tOf, hT]; rfl
    refine safe_div (fun _ => hP.divTotal _ _ _) fun v hdv => ?_
    refine safe_maxAll hB0 true fun mx hmx => ?_
    refine safe_subc fun tt htt => ?_
    refine safe_math (fun _ => hP.mathTotal _ _ _) fun ee hee => ?_
    refine safe_sum hB0 fun S hS => ?_
    rw [hstore d.partial_max, hstore d.partial_sum]
    refine stores hd hr hb hpre.2.2.1 hpre.2.2.2 rfl rfl ?_
    refine post_temps hP (fusion := ((launch d).env P).fusion) hd hs hb (temps := tOf d init)
      (tt := fun j => if h : j < d.BLOCK then tt.get1 ⟨j, h⟩ else default)
      (ee := fun j => if h : j < d.BLOCK then ee.get1 ⟨j, h⟩ else default)
      hv hvm (fun l hl => ?_) hmx (fun l hl => ?_) (fun l hl => ?_) ?_
    · simp only [dite_eq_left hl]; rw [← hTv]; exact hdv (⟨l, hl⟩, ())
    · simp only [dite_eq_left hl]; exact htt (⟨l, hl⟩, ())
    · simp only [dite_eq_left hl]; exact hee (⟨l, hl⟩, ())
    · exact hS

end Claims.SoftmaxPartials
