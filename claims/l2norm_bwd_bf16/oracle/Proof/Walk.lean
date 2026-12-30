import Claim
import Proof.Facts
import Proof.View
import Proof.Leaf

/-!
# `l2norm_bwd_bf16`: the `Safe` walk of one program

The loads of `y` and `dy` (`safe_loadT16`, `safe_loadT32`: the tile, widened to `float32` when it
is `bfloat16`), the load of `rstd` (`safe_loadR`) and the store of `dx` (`safe_store16`,
`safe_store32`) are stated once for a buffer of either dtype. `safe_program` peels the index
arithmetic (`program_id`, `arange`, the `T64` conversion), splits on the three dtypes, and walks
the rest one `tl.*` operation at a time, ending in `leaf`.
-/

set_option maxHeartbeats 4000000

namespace Claims.L2NormBwd

open TVA

section Access

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {d : Inst} {init : Mem}
  {p : Nat} {o_t : Tensor [d.BT] I64} {T64 : I64}

/-- The row block of program `p` ends within the offset range the `int64` addresses can hold. -/
theorem p_bound (hd : d.ok) (hp : p < grid d) : p * d.BT + d.BT ≤ 2 ^ 51 := by
  have hg : grid d < 2 ^ 31 := hd.grid_lt
  have h31 : p + 1 ≤ 2 ^ 31 := by omega
  have hBT := bt_le hd
  have h1 : p * d.BT + d.BT = (p + 1) * d.BT := by ring
  rw [h1]
  calc (p + 1) * d.BT ≤ 2 ^ 31 * 2 ^ 20 := Nat.mul_le_mul h31 hBT
    _ = 2 ^ 51 := by norm_num

/-- The lanes of the `[BT, BD]` accesses address the tile's elements of a buffer. -/
theorem addrs_of {d' : DType} (b : Buf d') (hd : d.ok) (hp : p * d.BT + d.BT ≤ 2 ^ 51)
    (hot : ∀ i : Idx [d.BT], IntV.toInt (o_t.get i) = ((p * d.BT + i.1.val : Nat) : Int))
    (hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int)) :
    b.Addrs (tl.addrs (pTile (b.ptr 0) d o_t) (some (mX d o_t T64))) (gx d p) (enx d p) :=
  addrs_tile b (by have := hd.d_le; omega) hd.d_le (by have := bd_le20 hd; omega)
    (hrow_of_hot hp hot) hot hT64

/-- **The load of a `bfloat16` tile**, widened to `float32` (source lines 63 and 65). -/
theorem safe_loadT16 (hd : d.ok) (hp : p * d.BT + d.BT ≤ 2 ^ 51)
    (hot : ∀ i : Idx [d.BT], IntV.toInt (o_t.get i) = ((p * d.BT + i.1.val : Nat) : Int))
    (hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int))
    {b : Buf .bf16}
    (hlen : Tn d * d.D ≤ b.len) (hv : b.Valid init) (hR : b.elems (tileIdx d p) ⊆ R)
    (hfin : ∀ i, enx d p i = true → ∃ v, ValAt b init (gx d p i) v)
    {k : Tensor [d.BT, d.BD] F32 → Prog α}
    (hk : ∀ v, LoadOk b init d p v → Safe E R W Q init (k v)) :
    Safe E R W Q init
      (tl.load (pTile (b.ptr 0) d o_t) (some (mX d o_t T64))
          (some (bc (FloatV.litBF16 (FloatV.ofPat 0)))) >>= fun b16 => tl.cvt b16 >>= k) := by
  refine safe_load_buf b (addrs_of b hd hp hot hT64) (fun i hi => gx_lt_len hd hlen hi) hv
    (by rw [img_x hd]; exact hR) fun v hv1 hv0 => ?_
  refine safe_cvt (g := .binary32) (rnd := .rn)
    ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩ fun w hw => hk w ⟨?_, ?_⟩
  · intro i hi
    obtain ⟨_, c, hc, hcf, -⟩ := hfin i hi
    have hvc : v.get i = c := by rw [hv1 i hi] at hc; exact Option.some.inj hc
    obtain ⟨hcvf, hcvs⟩ := FloatV.toRat_cvt_of_wider (f := Format.bfloat16) (g := Format.binary32)
      Format.bfloat16_regular Format.binary32_regular Format.wider_bfloat16_binary32 .rn (hvc ▸ hcf)
    have hweq := (hw i).eq (FloatV.isFinite_iff.mp hcvf).1
    refine ⟨⟨c, hv1 i hi ▸ hvc ▸ rfl, hcf, ?_⟩, by rw [hweq]; exact hcvf⟩
    simp only [FloatV.toReal]
    rw [hweq, hcvs, hvc]
    rfl
  · intro i hi
    have hz : v.get i = FloatV.litBF16 (FloatV.ofPat 0) := by
      have h := hv0 i hi (bc (FloatV.litBF16 (FloatV.ofPat 0))) rfl
      simpa only [bc, Tensor.get_full] using h
    have hz' : (FloatV.litBF16 (FloatV.ofPat 0) : BF16) = FloatV.ofPat 0 := FloatV.litBF16_ofPat_zero
    have hzf : (v.get i).isFinite = true := by rw [hz, hz']; exact FloatV.isFinite_zero_bf16
    obtain ⟨hcvf, hcvs⟩ := FloatV.toRat_cvt_of_wider (f := Format.bfloat16) (g := Format.binary32)
      Format.bfloat16_regular Format.binary32_regular Format.wider_bfloat16_binary32 .rn hzf
    have hweq := (hw i).eq (FloatV.isFinite_iff.mp hcvf).1
    refine ⟨by rw [hweq]; exact hcvf, ?_⟩
    have h0 := FloatV.toReal_ofPat_zero (f := Format.bfloat16)
    simp only [FloatV.toReal] at h0 ⊢
    rw [hweq, hcvs, hz, hz', h0]

/-- **The load of a `float32` tile** (source lines 63 and 65; `.to(tl.float32)` is the tile
itself). -/
theorem safe_loadT32 (hd : d.ok) (hp : p * d.BT + d.BT ≤ 2 ^ 51)
    (hot : ∀ i : Idx [d.BT], IntV.toInt (o_t.get i) = ((p * d.BT + i.1.val : Nat) : Int))
    (hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int))
    {b : Buf .f32}
    (hlen : Tn d * d.D ≤ b.len) (hv : b.Valid init) (hR : b.elems (tileIdx d p) ⊆ R)
    (hfin : ∀ i, enx d p i = true → ∃ v, ValAt b init (gx d p i) v)
    {k : Tensor [d.BT, d.BD] F32 → Prog α}
    (hk : ∀ v, LoadOk b init d p v → Safe E R W Q init (k v)) :
    Safe E R W Q init
      (tl.load (pTile (b.ptr 0) d o_t) (some (mX d o_t T64))
          (some (bc (FloatV.litF32 (FloatV.ofPat 0)))) >>= k) := by
  refine safe_load_buf b (addrs_of b hd hp hot hT64) (fun i hi => gx_lt_len hd hlen hi) hv
    (by rw [img_x hd]; exact hR) fun v hv1 hv0 => hk v ⟨?_, ?_⟩
  · intro i hi
    obtain ⟨_, c, hc, hcf, -⟩ := hfin i hi
    have hvc : v.get i = c := by rw [hv1 i hi] at hc; exact Option.some.inj hc
    exact ⟨⟨c, hv1 i hi ▸ hvc ▸ rfl, hcf, by rw [hvc]; rfl⟩, hvc ▸ hcf⟩
  · intro i hi
    have hz : v.get i = FloatV.litF32 (FloatV.ofPat 0) := by
      have h := hv0 i hi (bc (FloatV.litF32 (FloatV.ofPat 0))) rfl
      simpa only [bc, Tensor.get_full] using h
    rw [hz, FloatV.litF32_ofPat_zero]
    exact ⟨FloatV.isFinite_zero_f32, FloatV.toReal_ofPat_zero⟩

/-- **The load of the block's `rstd`** (source line 64). -/
theorem safe_loadR (hd : d.ok)
    (hot : ∀ i : Idx [d.BT], IntV.toInt (o_t.get i) = ((p * d.BT + i.1.val : Nat) : Int))
    (hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int))
    (hv : d.rstd.Valid init) (hR : d.rstd.elems (tileRow d p) ⊆ R)
    {k : Tensor [d.BT] F32 → Prog α}
    (hk : ∀ v : Tensor [d.BT] F32, (∀ i, enT d p i = true →
      init.read .f32 (d.rstd.ptr (gT d p i)).addr = some (v.get i)) → Safe E R W Q init (k v)) :
    Safe E R W Q init
      (tl.load (d.rstd.ptr 0 + o_t) (some (o_t.ltS T64))
          (some (bc (FloatV.litF32 (FloatV.ofPat 0)))) >>= k) :=
  safe_load_buf d.rstd (addrs_rstd (T64 := T64) hot hT64) (fun i hi => gT_lt_rLen hd hi) hv
    (by rw [img_T]; exact hR) fun v hv1 _ => hk v hv1

/-- **The store of a `bfloat16` `dx`**, after the rounding (source line 67). -/
theorem safe_store16 (hd : d.ok) (hp : p * d.BT + d.BT ≤ 2 ^ 51)
    (hot : ∀ i : Idx [d.BT], IntV.toInt (o_t.get i) = ((p * d.BT + i.1.val : Nat) : Int))
    (hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int))
    {b : Buf .bf16}
    (hlen : Tn d * d.D ≤ b.len) (hv : b.Valid init) (hW : b.elems (tileIdx d p) ⊆ W)
    {Q : Unit → Mem → Prop} {x : Tensor [d.BT, d.BD] F32}
    (hQ : ∀ m', (∀ i, enx d p i = true → Stored b m' (gx d p i) (x.get i)) → Q () m') :
    Safe E R W Q init
      (tl.cvt x >>= fun c : Tensor [d.BT, d.BD] BF16 =>
        tl.store (pTile (b.ptr 0) d o_t) c (some (mX d o_t T64))) := by
  refine safe_cvt (g := .bfloat16) (rnd := .rn)
    ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩ fun c hc => ?_
  refine safe_last ?_
  refine safe_store_buf b (addrs_of b hd hp hot hT64) (fun i hi => gx_lt_len hd hlen hi)
    (fun i j hi hj h => gx_inj hd hi hj h) hv (by rw [img_x hd]; exact hW)
    fun m' hm' _ _ => safe_ret (hQ m' fun i hi => ⟨c.get i, hm' i hi, hc i⟩)

/-- **The store of a `float32` `dx`** (source line 67; the conversion is `b_dx` itself). -/
theorem safe_store32 (hd : d.ok) (hp : p * d.BT + d.BT ≤ 2 ^ 51)
    (hot : ∀ i : Idx [d.BT], IntV.toInt (o_t.get i) = ((p * d.BT + i.1.val : Nat) : Int))
    (hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int))
    {b : Buf .f32}
    (hlen : Tn d * d.D ≤ b.len) (hv : b.Valid init) (hW : b.elems (tileIdx d p) ⊆ W)
    {Q : Unit → Mem → Prop} {x : Tensor [d.BT, d.BD] F32}
    (hQ : ∀ m', (∀ i, enx d p i = true → Stored b m' (gx d p i) (x.get i)) → Q () m') :
    Safe E R W Q init (tl.store (pTile (b.ptr 0) d o_t) x (some (mX d o_t T64))) := by
  refine safe_last ?_
  exact safe_store_buf b (addrs_of b hd hp hot hT64) (fun i hi => gx_lt_len hd hlen hi)
    (fun i j hi hj h => gx_inj hd hi hj h) hv (by rw [img_x hd]; exact hW)
    fun m' hm' _ _ => safe_ret (hQ m' fun i hi => hm' i hi)

end Access

/-- A promoted `int32` argument (`tl.convert .i32 .i64` of the scalar): its value. -/
theorem safe_arg_l {α : Type} {E : Env} {R W : Set Int} {Qp : α → Mem → Prop} {m : Mem} {n : Nat}
    (hn : n < 2 ^ 31) {k : Tensor [] I64 → Prog α}
    (hk : ∀ t : Tensor [] I64, IntV.toInt t.item = n → Safe E R W Qp m (k t)) :
    Safe E R W Qp m (tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat n : I32)) >>= k) := by
  rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (IntV.ofNat n : I32) : I64))
    (fun _ _ => ConvRel.iff_cast_i32_i64)]
  refine hk _ ?_
  show IntV.toInt (IntV.cast (IntV.ofNat n : I32) : I64) = n
  rw [IntV.toInt_cast _ (by norm_num), IntV.I32.toInt_ofNat hn]

/-- The inputs `Pre` gives on the enabled lanes of a tile: a finite value. -/
theorem fin_y {d : Inst} (_hd : d.ok) {init : Mem} (hpre : Pre d init) {p : Nat} (i : Idx [d.BT, d.BD])
    (hi : enx d p i = true) :
    (∃ v, ValAt d.y init (gx d p i) v) ∧ (∃ v, ValAt d.dy init (gx d p i) v) := by
  have h := ((pre_facts hpre).1 (p * d.BT + i.1.val) (enx_row hi)).2 i.2.1.val (enx_col hi)
  simpa only [xIdx, gx] using h

/-- The model, with each buffer read at its dtype. -/
theorem model_of3 {d : Inst} {t1 t2 t3 : DType} (h1 : d.y_t = t1) (h2 : d.dy_t = t2) (h3 : d.dx_t = t3) :
    model d = Translated.Claims.L2NormBwd.l2norm_bwd_kernel (dt_y_t := t1) (dt_dy_t := t2)
      (dt_dx_t := t3) ((⟨d.y.base, d.y.len⟩ : Buf t1).ptr 0) (d.rstd.ptr 0)
      ((⟨d.dy.base, d.dy.len⟩ : Buf t2).ptr 0) ((⟨d.dx.base, d.dx.len⟩ : Buf t3).ptr 0)
      (FloatV.hostF32 d.eps)
      (if -(2 ^ 31 : ℤ) ≤ d.T ∧ d.T < 2 ^ 31 then Sum.inl (IntV.ofInt d.T) else Sum.inr (IntV.ofInt d.T))
      d.D d.BD d.NB d.BT := by
  obtain ⟨T, D, BD, NB, BT, eps, y_t, dy_t, dx_t, y, rstd, dy, dx⟩ := d
  simp only at h1 h2 h3
  subst h1 h2 h3
  rfl

/-- **One program is `Safe`**: the index arithmetic, then the walk for each dtype of `y`, `dy`,
`dx`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (P : Platform)
    (hsd : Device.SumDepth P) (i : Fin (launch d).size) :
    Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  have hlt : i.val < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  have hp : i.val * d.BT + d.BT ≤ 2 ^ 51 := p_bound hd hlt
  have hi_lt : i.val < 2 ^ 31 := by
    have hg : grid d < 2 ^ 31 := hd.grid_lt
    omega
  have hBT31 : d.BT < 2 ^ 31 := by have := bt_le hd; omega
  have hRy : d.y.elems (tileIdx d i.val) ⊆ R d init i := fun x hx => Or.inl (Or.inl hx)
  have hRg : d.dy.elems (tileIdx d i.val) ⊆ R d init i := fun x hx => Or.inl (Or.inr hx)
  have hRr : d.rstd.elems (tileRow d i.val) ⊆ R d init i := fun x hx => Or.inr hx
  have hWx : d.dx.elems (tileIdx d i.val) ⊆ W d init i := fun x hx => hx
  have hfy : ∀ j, enx d i.val j = true → ∃ v, ValAt d.y init (gx d i.val j) v :=
    fun j hj => (fin_y hd hpre j hj).1
  have hfg : ∀ j, enx d i.val j = true → ∃ v, ValAt d.dy init (gx d i.val j) v :=
    fun j hj => (fin_y hd hpre j hj).2
  have hTc := Tn_cast hd
  have hTo32 : (IntV.ofInt d.T : I32) = IntV.ofNat (Tn d) := by rw [← hTc, IntV.ofInt_natCast]
  have hTo64 : (IntV.ofInt d.T : I64) = IntV.ofNat (Tn d) := by rw [← hTc, IntV.ofInt_natCast]
  by_cases hT : Tn d < 2 ^ 31
  · have hc : (-(2 ^ 31 : ℤ) ≤ d.T ∧ d.T < 2 ^ 31) := ⟨by have := hd.rows; omega, by omega⟩
    rcases hd.y_t_dtype with h1 | h1 <;> rcases hd.dy_t_dtype with h2 | h2 <;>
      rcases hd.dx_t_dtype with h3 | h3 <;>
      rw [model_of3 h1 h2 h3, ite_eq_left hc, hTo32] <;>
      simp only [Translated.Claims.L2NormBwd.l2norm_bwd_kernel, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_f32_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_f32_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_f32_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_f32_i64]
    all_goals
      refine safe_convert (d := .i32) (d' := .i64)
        (x := Tensor.scalar (tl.program_id ((launch d).ctx i) 0)) (hex := fun _ => ⟨_, rfl⟩) ?_
      intro r hr
      refine safe_convert (d := .i32) (d' := .i64) (x := tl.arange 0 d.BT)
        (hex := fun _ => ⟨_, rfl⟩) ?_
      intro o_a hoa
      have hi32 : IntV.toInt (tl.program_id ((launch d).ctx i) 0) = (i.val : Int) := by
        simp only [tl.program_id, launch_pid]
        exact IntV.I32.toInt_ofNat hi_lt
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
      first
      | (refine safe_arg_l (n := Tn d) hT fun t hT64' => ?_
         generalize Tensor.item t = T64 at hT64' ⊢
         have hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int) := hT64')
      | (have hT64 : IntV.toInt (IntV.ofNat (Tn d) : I64) = ((Tn d : Nat) : Int) :=
           IntV.toInt_ofNat (by have := t_lt hd; omega)
         generalize (IntV.ofNat (Tn d) : I64) = T64 at hT64 ⊢)
      simp only [pTile_gen, mX_gen, lt_bc_ltS]
      first
      | refine safe_loadT16 (b := ⟨d.y.base, d.y.len⟩) hd hp hot hT64 hd.y_len ((buf_valid_of d.y h1 init).1 hpre.1)
          (elems_sub_of d.y h1 hRy) (fun j hj => (hfy j hj).imp fun v hv => valAt_view d.y h1 hv) ?_
      | refine safe_loadT32 (b := ⟨d.y.base, d.y.len⟩) hd hp hot hT64 hd.y_len ((buf_valid_of d.y h1 init).1 hpre.1)
          (elems_sub_of d.y h1 hRy) (fun j hj => (hfy j hj).imp fun v hv => valAt_view d.y h1 hv) ?_
      intro b_y hyl
      refine safe_loadR hd hot hT64 hpre.2.1 hRr ?_
      intro b_rstd hrl
      first
      | refine safe_loadT16 (b := ⟨d.dy.base, d.dy.len⟩) hd hp hot hT64 hd.dy_len ((buf_valid_of d.dy h2 init).1 hpre.2.2.1)
          (elems_sub_of d.dy h2 hRg) (fun j hj => (hfg j hj).imp fun v hv => valAt_view d.dy h2 hv) ?_
      | refine safe_loadT32 (b := ⟨d.dy.base, d.dy.len⟩) hd hp hot hT64 hd.dy_len ((buf_valid_of d.dy h2 init).1 hpre.2.2.1)
          (elems_sub_of d.dy h2 hRg) (fun j hj => (hfg j hj).imp fun v hv => valAt_view d.dy h2 hv) ?_
      intro b_dy hgl
      refine safe_mul fun t1 h1' => ?_
      refine safe_mul fun pr hpr => ?_
      refine safe_sum1c (bd_pos hd) fun s hs => ?_
      refine safe_mul fun t2 h2' => ?_
      refine safe_mul fun t3 h3' => ?_
      refine safe_subc fun b_dx hsub => ?_
      first
      | refine safe_store16 (b := ⟨d.dx.base, d.dx.len⟩) hd hp hot hT64 hd.dx_len ((buf_valid_of d.dx h3 init).1 hpre.2.2.2.1)
          (elems_sub_of d.dx h3 hWx) ?_
      | refine safe_store32 (b := ⟨d.dx.base, d.dx.len⟩) hd hp hot hT64 hd.dx_len ((buf_valid_of d.dx h3 init).1 hpre.2.2.2.1)
          (elems_sub_of d.dx h3 hWx) ?_
      intro m hst
      exact leaf hd hpre hsd b_y b_dy t1 pr t2 t3 b_dx b_rstd s (loadOk_of d.y h1 hyl)
        (loadOk_of d.dy h2 hgl) hrl h1' hpr hs h2' h3' hsub (fun i hi => stored_of d.dx h3 (hst i hi))
  · have hc : ¬(-(2 ^ 31 : ℤ) ≤ d.T ∧ d.T < 2 ^ 31) := fun h => hT (by omega)
    rcases hd.y_t_dtype with h1 | h1 <;> rcases hd.dy_t_dtype with h2 | h2 <;>
      rcases hd.dx_t_dtype with h3 | h3 <;>
      rw [model_of3 h1 h2 h3, ite_eq_right hc, hTo64] <;>
      simp only [Translated.Claims.L2NormBwd.l2norm_bwd_kernel, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_bf16_f32_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_bf16_f32_f32_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_bf16_f32_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_bf16_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_bf16_i64, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_f32_i32, Translated.Claims.L2NormBwd.gen_l2norm_bwd_kernel_f32_f32_f32_i64]
    all_goals
      refine safe_convert (d := .i32) (d' := .i64)
        (x := Tensor.scalar (tl.program_id ((launch d).ctx i) 0)) (hex := fun _ => ⟨_, rfl⟩) ?_
      intro r hr
      refine safe_convert (d := .i32) (d' := .i64) (x := tl.arange 0 d.BT)
        (hex := fun _ => ⟨_, rfl⟩) ?_
      intro o_a hoa
      have hi32 : IntV.toInt (tl.program_id ((launch d).ctx i) 0) = (i.val : Int) := by
        simp only [tl.program_id, launch_pid]
        exact IntV.I32.toInt_ofNat hi_lt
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
      first
      | (refine safe_arg_l (n := Tn d) hT fun t hT64' => ?_
         generalize Tensor.item t = T64 at hT64' ⊢
         have hT64 : IntV.toInt T64 = ((Tn d : Nat) : Int) := hT64')
      | (have hT64 : IntV.toInt (IntV.ofNat (Tn d) : I64) = ((Tn d : Nat) : Int) :=
           IntV.toInt_ofNat (by have := t_lt hd; omega)
         generalize (IntV.ofNat (Tn d) : I64) = T64 at hT64 ⊢)
      simp only [pTile_gen, mX_gen, lt_bc_ltS]
      first
      | refine safe_loadT16 (b := ⟨d.y.base, d.y.len⟩) hd hp hot hT64 hd.y_len ((buf_valid_of d.y h1 init).1 hpre.1)
          (elems_sub_of d.y h1 hRy) (fun j hj => (hfy j hj).imp fun v hv => valAt_view d.y h1 hv) ?_
      | refine safe_loadT32 (b := ⟨d.y.base, d.y.len⟩) hd hp hot hT64 hd.y_len ((buf_valid_of d.y h1 init).1 hpre.1)
          (elems_sub_of d.y h1 hRy) (fun j hj => (hfy j hj).imp fun v hv => valAt_view d.y h1 hv) ?_
      intro b_y hyl
      refine safe_loadR hd hot hT64 hpre.2.1 hRr ?_
      intro b_rstd hrl
      first
      | refine safe_loadT16 (b := ⟨d.dy.base, d.dy.len⟩) hd hp hot hT64 hd.dy_len ((buf_valid_of d.dy h2 init).1 hpre.2.2.1)
          (elems_sub_of d.dy h2 hRg) (fun j hj => (hfg j hj).imp fun v hv => valAt_view d.dy h2 hv) ?_
      | refine safe_loadT32 (b := ⟨d.dy.base, d.dy.len⟩) hd hp hot hT64 hd.dy_len ((buf_valid_of d.dy h2 init).1 hpre.2.2.1)
          (elems_sub_of d.dy h2 hRg) (fun j hj => (hfg j hj).imp fun v hv => valAt_view d.dy h2 hv) ?_
      intro b_dy hgl
      refine safe_mul fun t1 h1' => ?_
      refine safe_mul fun pr hpr => ?_
      refine safe_sum1c (bd_pos hd) fun s hs => ?_
      refine safe_mul fun t2 h2' => ?_
      refine safe_mul fun t3 h3' => ?_
      refine safe_subc fun b_dx hsub => ?_
      first
      | refine safe_store16 (b := ⟨d.dx.base, d.dx.len⟩) hd hp hot hT64 hd.dx_len ((buf_valid_of d.dx h3 init).1 hpre.2.2.2.1)
          (elems_sub_of d.dx h3 hWx) ?_
      | refine safe_store32 (b := ⟨d.dx.base, d.dx.len⟩) hd hp hot hT64 hd.dx_len ((buf_valid_of d.dx h3 init).1 hpre.2.2.2.1)
          (elems_sub_of d.dx h3 hWx) ?_
      intro m hst
      exact leaf hd hpre hsd b_y b_dy t1 pr t2 t3 b_dx b_rstd s (loadOk_of d.y h1 hyl)
        (loadOk_of d.dy h2 hgl) hrl h1' hpr hs h2' h3' hsub (fun i hi => stored_of d.dx h3 (hst i hi))

end Claims.L2NormBwd
