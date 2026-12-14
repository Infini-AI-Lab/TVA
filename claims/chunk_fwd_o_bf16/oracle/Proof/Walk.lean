import Proof.Consts
import TVA.Proof
import Proof.Defs
import Proof.Facts
import Proof.Lanes
import Proof.Peel

/-!
# Helpers of the walk of the generated body

The facts the walk of every signature uses: values of the scalars the prologue computes (`int64`
offsets of the five pointers, the token and column offsets), as lemmas about explicit `int64`
values, so that the walk's steps are one-line rule applications.
-/

open TVA
namespace Claims.ChunkFwdO

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
variable {d : Inst} {V : Vv d} {g : Geo} {r : Nat}

/-- `tl.arange(0, n).to(tl.int64)` (lines 132, 134): lane `i` has value `i`. -/
theorem safe_conv_arange64 {n : Nat} (hn : n ≤ 2 ^ 31) {k : Tensor [n - 0] I64 → Prog α}
    (hk : ∀ x : Tensor [n - 0] I64, (∀ i : Fin (n - 0), (x.get1 i).toInt = ((i : Nat) : Int)) →
      Safe E R W Q m (k x)) :
    Safe E R W Q m (tl.convert .i32 .i64 (tl.arange 0 n) >>= k) :=
  safe_convert (fun i => ⟨IntV.cast ((tl.arange 0 n).get i), ConvRel.iff_cast_i32_i64.2 rfl⟩)
    fun x hx => hk x (Tile2.arange64_toInt hx hn)

/-- A pointer to element `0` plus an `int64` offset of value `n` is the pointer to element `n`. -/
theorem ptr_add_val {dt : DType} (b : Buf dt) {sg : Bool} {w : Nat} {X : IntV sg w} {n : Nat}
    (hX : X.toInt = (n : Int)) :
    b.ptr 0 + X = b.ptr (n : Int) := by
  show (b.ptr 0).offset X.toInt = _
  rw [Buf.ptr_offset, hX]; simp

/-- The same with a second offset added after the first. -/
theorem ptr_add_val2 {dt : DType} (b : Buf dt) {sg : Bool} {w : Nat} {X : IntV sg w}
    {sg' : Bool} {w' : Nat} {Y : IntV sg' w'} {n m : Nat} (hX : X.toInt = (n : Int))
    (hY : Y.toInt = (m : Int)) : b.ptr 0 + X + Y = b.ptr ((n + m : Nat) : Int) := by
  show ((b.ptr 0).offset X.toInt).offset Y.toInt = _
  rw [Buf.ptr_offset, Buf.ptr_offset, hX, hY]; simp

/-- The value of an `int64` constant. -/
theorem ofNat64 {n : Nat} (hn : n < 2 ^ 63) : (IntV.ofNat n : I64).toInt = (n : Int) :=
  IntV.toInt_ofNat (w := 64) hn

/-- The value of an `int64` built from an integer. -/
theorem ofInt64 {n : Nat} (hn : n < 2 ^ 63) : (IntV.ofInt (n : Int) : I64).toInt = (n : Int) :=
  IntV.toInt_ofInt (w := 64) (by norm_num) (sfits_nat (by norm_num) (by exact_mod_cast hn))


/-- `tl.convert .i32 .i64` of a scalar: the rest sees an `int64` of the same value. -/
theorem safe_conv_item {x : I32} {k : Tensor [] I64 → Prog α}
    (hk : ∀ y : Tensor [] I64, y.item.toInt = x.toInt → Safe E R W Q m (k y)) :
    Safe E R W Q m (tl.convert .i32 .i64 (Tensor.scalar x) >>= k) := by
  refine safe_conv_i32_i64_scalar x (hk _ ?_)
  show (IntV.ofInt x.toInt : I64).toInt = x.toInt
  refine IntV.toInt_ofInt (w := 64) (by norm_num) ?_
  have hs := IntV.sfits_toInt x
  simp only [IntV.SFits] at hs ⊢
  omega

section Offsets

/-- The offset of `q` / `k`: `(bos·H + qh)·K`. -/
theorem q_off (hd : d.ok) (hg : Geo.Ok V g r) {bos x : I64} (hbos : bos.toInt = (g.bos : Int))
    (hx : x.toInt = (qh d g.ih : Int)) :
    ((bos * (IntV.ofNat d.H : I64) + x) * (IntV.ofNat d.K : I64)).toInt =
      (((g.bos * d.H + qh d g.ih) * d.K : Nat) : Int) := by
  have hH := H_lt16 hd
  have hHV := HV_lt16 hd
  have hBT := BT_le hd
  have hend := hg.end_le
  have hKle := hd.K_le
  have hqh := qh_lt hd hg.ih_lt
  have hbH : (bos * (IntV.ofNat d.H : I64)).toInt = ((g.bos * d.H : Nat) : Int) :=
    IntV.mul_nat hbos (ofNat64 (by omega)) (by
      have : g.bos * d.H ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) (by omega)
      omega)
  have h1 : g.bos * d.H ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) (by omega)
  have h2 : (g.bos * d.H + qh d g.ih) * d.K ≤ (2 ^ 35 * 2 ^ 16 + 2 ^ 16) * 256 :=
    Nat.mul_le_mul (by omega) (by omega)
  refine IntV.mul_nat (IntV.add_nat hbH hx (by omega)) (ofNat64 (by omega)) ?_
  omega

/-- The offset of `v` / `o`: `(bos·HV + i_h)·V`. -/
theorem v_off (hd : d.ok) (hg : Geo.Ok V g r) {bos ih : I64} (hbos : bos.toInt = (g.bos : Int))
    (hih : ih.toInt = (g.ih : Int)) :
    ((bos * (IntV.ofNat d.HV : I64) + ih) * (IntV.ofNat d.V : I64)).toInt =
      (((g.bos * d.HV + g.ih) * d.V : Nat) : Int) := by
  have hHV := HV_lt16 hd
  have hBT := BT_le hd
  have hend := hg.end_le
  have hVle := hd.V_le
  have hbHV : (bos * (IntV.ofNat d.HV : I64)).toInt = ((g.bos * d.HV : Nat) : Int) :=
    IntV.mul_nat hbos (ofNat64 (by omega)) (by
      have : g.bos * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) (by omega)
      omega)
  have h1 : g.bos * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) (by omega)
  have h2 : (g.bos * d.HV + g.ih) * d.V ≤ (2 ^ 35 * 2 ^ 16 + 2 ^ 16) * 512 :=
    Nat.mul_le_mul (by have := hg.ih_lt; omega) (by omega)
  refine IntV.mul_nat (IntV.add_nat hbHV hih (by have := hg.ih_lt; omega)) (ofNat64 (by omega)) ?_
  omega

/-- The offset of the state `h`: `((i_tg·HV + i_h)·K)·V`. -/
theorem h_off (hd : d.ok) (hpre : Pre d V.m0) (hg : Geo.Ok V g r) {itg ih : I64}
    (hitg : itg.toInt = (g.itg : Int)) (hih : ih.toInt = (g.ih : Int)) :
    (((itg * (IntV.ofNat d.HV : I64) + ih) * (IntV.ofNat d.K : I64)) *
      (IntV.ofNat d.V : I64)).toInt = (((g.itg * d.HV + g.ih) * d.K * d.V : Nat) : Int) := by
  have hHV := HV_lt16 hd
  have hKle := hd.K_le
  have hVle := hd.V_le
  have hrow := state_row_lt hg
  have hlen := hd.h_len
  have hval := hpre.h_valid.2.1
  have hb2 : (d.h.len : Int) * 2 ≤ 2 ^ 64 := by
    have := hpre.h_valid.1
    have h3 : d.h.base + (d.h.len : Int) * 2 ≤ 2 ^ 64 := hval
    omega
  have hlt : (g.itg * d.HV + g.ih) * d.K * d.V < d.h.len := by
    have h1 : (g.itg * d.HV + g.ih + 1) * d.K * d.V ≤ nrows d * d.HV * d.K * d.V :=
      Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ hrow)
    have h2 : (g.itg * d.HV + g.ih + 1) * d.K * d.V =
        (g.itg * d.HV + g.ih) * d.K * d.V + d.K * d.V := by ring
    have := Nat.mul_pos hd.K_pos hd.V_pos
    omega
  have hlt63 : (g.itg * d.HV + g.ih) * d.K * d.V < 2 ^ 63 := by
    have : (d.h.len : Int) ≤ 2 ^ 63 := by omega
    have : d.h.len ≤ 2 ^ 63 := by exact_mod_cast this
    omega
  have hm1 : (g.itg * d.HV + g.ih) * d.K ≤ (g.itg * d.HV + g.ih) * d.K * d.V := by
    exact Nat.le_mul_of_pos_right _ hd.V_pos
  have hbi : (itg * (IntV.ofNat d.HV : I64)).toInt = ((g.itg * d.HV : Nat) : Int) :=
    IntV.mul_nat hitg (ofNat64 (by omega)) (by
      have : g.itg * d.HV ≤ (g.itg * d.HV + g.ih) * d.K * d.V := by
        calc g.itg * d.HV ≤ (g.itg * d.HV + g.ih) := Nat.le_add_right _ _
          _ ≤ (g.itg * d.HV + g.ih) * d.K := Nat.le_mul_of_pos_right _ hd.K_pos
          _ ≤ _ := hm1
      omega)
  have hbs : (itg * (IntV.ofNat d.HV : I64) + ih).toInt = ((g.itg * d.HV + g.ih : Nat) : Int) :=
    IntV.add_nat hbi hih (by
      have : g.itg * d.HV + g.ih ≤ (g.itg * d.HV + g.ih) * d.K * d.V := by
        calc _ ≤ (g.itg * d.HV + g.ih) * d.K := Nat.le_mul_of_pos_right _ hd.K_pos
          _ ≤ _ := hm1
      omega)
  have hbk : ((itg * (IntV.ofNat d.HV : I64) + ih) * (IntV.ofNat d.K : I64)).toInt =
      (((g.itg * d.HV + g.ih) * d.K : Nat) : Int) :=
    IntV.mul_nat hbs (ofNat64 (by omega)) (by omega)
  exact IntV.mul_nat hbk (ofNat64 (by omega)) hlt63

/-- The token offsets `o_t = i_t·BT + arange` of a program. -/
theorem ot_lanes (hd : d.ok) (hg : Geo.Ok V g r) {i_t : I64} (hit : i_t.toInt = (g.it : Int))
    {xr : Tensor [BT] I64} (hxr : ∀ i : Fin BT, (xr.get1 i).toInt = ((i : Nat) : Int)) :
    ∀ i : Fin BT, (((bc (i_t * (IntV.ofInt 64 : I64)) : Tensor [BT] I64) + xr).get1 i).toInt =
      ((g.it * BT + i : Nat) : Int) := by
  have hBTv : (IntV.ofInt 64 : I64).toInt = (BT : Int) := by decide
  have hits : (i_t * (IntV.ofInt 64 : I64)).toInt = ((g.it * BT : Nat) : Int) := by
    refine IntV.mul_nat hit hBTv ?_
    have h1 := hg.start_lt; have h2 := hg.end_le; have h3 := BT_le hd
    simp only [BT] at *
    omega
  intro i
  show ((i_t * (IntV.ofInt 64 : I64)) + xr.get1 i).toInt = _
  have h1 := hg.start_lt; have h2 := hg.end_le; have h3 := BT_le hd
  have h4 := i.isLt
  refine IntV.add_nat hits (by simpa using hxr i) ?_
  simp only [BT] at *
  omega

/-- The value-column offsets `o_v = i_v·BV + arange` of a program. -/
theorem ov_lanes (hd : d.ok) (hg : Geo.Ok V g r) {i_v : I64} (hiv : i_v.toInt = (g.iv : Int))
    {xv : Tensor [d.bk] I64} (hxv : ∀ c : Fin d.bk, (xv.get1 c).toInt = ((c : Nat) : Int)) :
    ∀ c : Fin d.bk, (((bc (i_v * (IntV.ofNat d.bk : I64)) : Tensor [d.bk] I64) + xv).get1 c).toInt =
      ((g.iv * d.bk + c : Nat) : Int) := by
  have hbkv : (IntV.ofNat d.bk : I64).toInt = (d.bk : Int) :=
    IntV.toInt_ofNat (w := 64) (by have := bk_le hd; omega)
  have hvs : (i_v * (IntV.ofNat d.bk : I64)).toInt = ((g.iv * d.bk : Nat) : Int) := by
    refine IntV.mul_nat hiv hbkv ?_
    have h1 : g.iv * d.bk < d.V := hg.iv_lt
    have h2 := hd.V_le
    omega
  intro c
  show ((i_v * (IntV.ofNat d.bk : I64)) + xv.get1 c).toInt = _
  have h1 : g.iv * d.bk < d.V := hg.iv_lt
  have h2 := hd.V_le
  have h4 := c.isLt
  refine IntV.add_nat hvs (by simpa using hxv c) ?_
  have := bk_le hd
  omega

end Offsets

/-- `tl.convert .i32 .i64` of the scalar `n < 2^31`: the rest sees an `int64` of value `n`. -/
theorem safe_conv_nat {n : Nat} (hn : n < 2 ^ 31) {k : Tensor [] I64 → Prog α}
    (hk : ∀ y : Tensor [] I64, y.item.toInt = (n : Int) → Safe E R W Q m (k y)) :
    Safe E R W Q m (tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat n : I32)) >>= k) :=
  safe_conv_item fun y hy => hk y (by rw [hy]; exact IntV.I32.toInt_ofNat hn)

/-- The mask `o_t < T` of the token offsets. -/
theorem mt_lanes (hg : Geo.Ok V g r) {o_t : Tensor [BT] I64} {Tn : I64} (hT : Tn.toInt = (g.Tn : Int))
    (hot : ∀ i : Fin BT, (o_t.get1 i).toInt = ((g.it * BT + i : Nat) : Int)) :
    ∀ i : Fin BT, (o_t.lt (bc Tn : Tensor [BT] I64)).get1 i = decide (g.it * BT + i < g.Tn) := by
  intro i
  show IntV.lt (o_t.get1 i) Tn = _
  rw [IntV.lt_eq, hot i, hT]
  simp only [Nat.cast_lt]

/-- Axis 0 of the grid. -/
theorem launch_pid0' (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = i % grid0 d := by
  simp [Launch.ctx, launch, grid0]

/-- **The load of `b_gamma`** (line 167): `g_gamma[i_h]`. -/
theorem safe_load_gamma (hd : d.ok) (hpre : Pre d V.m0) (hg : Geo.Ok V g r)
    (hGm : d.useGamma = true) {i_h : I64} (hih : i_h.toInt = (g.ih : Int)) (hm : m = V.m0)
    {k' : F32 → Prog α} (hk : Safe E (Rs d) W Q m (k' (V.gg g.ih))) :
    Safe E (Rs d) W Q m (tl.load1 (d.gg.ptr 0 + i_h) >>= k') := by
  subst hm
  rw [ptr_add_val d.gg hih]
  have hggv := hpre.gg_valid hGm
  have hih' := hg.ih_lt
  have hHV := hd.HV_pos
  have hgglen := hd.gg_len hGm
  refine safe_load1_buf d.gg (i := g.ih) (by omega) hggv ?_ fun γ hγ => ?_
  · refine (d.gg.span_sub_elems (S := ggElems d) ⟨g.ih, hih', rfl⟩).trans ?_
    exact fun x hx => Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨hGm, hx⟩)))))
  · have hγv : γ = V.gg g.ih := by
      have := flatF32_holds V hggv g.ih (by omega)
      rw [this] at hγ
      exact (Option.some.inj hγ).symm
    rw [hγv]; exact hk

end Claims.ChunkFwdO
