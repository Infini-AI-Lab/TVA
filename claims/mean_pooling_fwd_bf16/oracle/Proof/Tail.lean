import Claim
import TVA.Proof
import Proof.Basic
import Proof.Geo
import Proof.Lanes
import Proof.Value
import Proof.Vals

/-!
# After the scalars: offsets, mask, load, sum, division, store

`tail_safe` walks the body from line 108 on, given the six `int64` scalars (`i_d`, `i_h`, `i_tg`,
`i_t`, `bos`, `T`) with their values: the offsets and the mask, the masked tile load
(`safe_load_tileAt`), and then `rest_safe`: the widening, the column sums, the divisor, the
division, the rounding and the store; each stored column is bounded by `lane_value`.
-/

namespace Claims.MeanPoolingFwd

open TVA

/-- An `int32` of natural value `n` converted to `int64` (`ConvRel`) keeps it. -/
theorem conv_i64_val {P : Platform} {a : I32} {n : Nat} (ha : a.toInt = n) {r : Tensor [] I64}
    (hr : ∀ j, ConvRel P .i32 .i64 ((Tensor.scalar a).get j) (r.get j)) : r.item.toInt = n := by
  have h1 : r.item = IntV.ofInt a.toInt := hr ()
  rw [h1]
  refine (IntV.toInt_ofInt (by norm_num) ?_).trans ha
  have hs := IntV.sfits_toInt a
  simp only [IntV.SFits] at hs ⊢
  omega

/-- `+0` of `float32` converted to `bfloat16` (the load's `other`) is `+0`. -/
theorem pad_zero {P : Platform} {r : BF16}
    (h : ConvRel P .f32 .bf16 (FloatV.litF32 (FloatV.ofPat 0)) r) : r = FloatV.ofPat 0 := by
  have hz : (FloatV.litF32 (FloatV.ofPat 0 : F64) : F32) = FloatV.ofPat 0 := by
    have h0 : (FloatV.ofPat 0 : F64).isZero = true := by decide
    simp only [FloatV.litF32, h0, ite_true]
  rw [hz] at h
  have hne : (Format.binary32 : Format) ≠ Format.bfloat16 := by decide
  simp only [ConvRel, ofFloatRel, FloatRel, hne, ite_false] at h
  rcases h with ⟨-, -, h⟩ | ⟨-, hg, -⟩ | ⟨hf, -, -⟩
  · rw [FloatV.cvt_ofPat_zero Format.binary32_regular] at h
    exact h.eq (by decide)
  · exact absurd hg (by decide)
  · exact absurd hf (by decide)

/-- **The rest of the body after the load**: the widening, the column sums, the divisor `L`
(`T` handed over by `Tprov`; of value `Lof`), the division, the rounding to `bfloat16` and the
masked store (columns `kap l`, pointers into `o` at `eO + kap l`) are safe and end with `Q`. -/
theorem rest_safe {d : Inst} (hd : d.ok) {cu : Nat → d.idxD.Val} {ci : Nat → Nat → d.idxD.Val} {init : Mem} (hpre : Pre d init) {E : Env}
    (hP : Device E.P) (hA : Assumes d cu ci) {i : Nat} (hi : i < gx d * gy d)
    {v : Tensor [d.BT, d.BD] BF16}
    (hread : ∀ (r : Fin d.BT) (l : Fin d.BD), rho d ci i r < lenS d cu ci i → kap d i l < d.D →
      v.get2 r l = px d init ((start d cu ci (outRow d i) + r) / d.T)
        ((start d cu ci (outRow d i) + r) % d.T) (hOf d i) (kap d i l))
    (hpad : ∀ (r : Fin d.BT) (l : Fin d.BD), lenS d cu ci i ≤ rho d ci i r → v.get2 r l = FloatV.ofPat 0)
    {it : I64} (hit : it.toInt = (chkP d ci i : Int))
    {Tprov : (I64 → Prog Unit) → Prog Unit}
    (hTprov : ∀ k : I64 → Prog Unit,
      (∀ t : I64, t.toInt = (lenS d cu ci i : Int) → Safe E (R d cu ci i) (W d i) (fun _ m => Q d init cu ci i m) init (k t)) →
      Safe E (R d cu ci i) (W d i) (fun _ m => Q d init cu ci i m) init (Tprov k))
    {o_d : Tensor [d.BD] I64} (ho_d : ∀ l : Fin d.BD, (o_d.get1 l).toInt = ((kap d i l : Nat) : Int))
    {p_o : Tensor [d.BD] (Ptr .bf16)}
    (hp_o : ∀ l : Fin d.BD, p_o.get1 l = d.o.ptr ((eO d i + kap d i l : Nat) : Int)) :
    Safe E (R d cu ci i) (W d i) (fun _ m => Q d init cu ci i m) init
      (do
        let b_x : Tensor [d.BT, d.BD] F32 ← tl.cvt v
        let b_s ← tl.sum0 b_x
        Tprov fun T64 => do
        let L := (tl.iminimum (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.BT : I32)))
          (Tensor.scalar (T64 - it * (IntV.ofNat d.BT : I64)))).item
        let L32 : Tensor [] F32 ← tl.itof (Tensor.scalar L)
        let b_o ← tl.div b_s (bc L32.item)
        let D64 := (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.D : I32))).item
        let out : Tensor [d.BD] BF16 ← tl.cvt b_o
        tl.store p_o out (some (Tensor.lt o_d (bc D64 : Tensor [d.BD] I64)))) := by
  obtain ⟨hL1, hLB⟩ := Lof_bounds hd hA hi
  have hov : d.o.Valid init := hpre.2.1
  refine safe_cvt (g := .binary32)
    (hok := ⟨Or.inr (Or.inl rfl), Or.inr (Or.inr (Or.inl rfl)), Or.inl rfl⟩) ?_
  intro bx hbx
  refine safe_sum0 (bt_pos hd) ?_
  intro bs hbs
  refine hTprov _ ?_
  intro TT hTT
  have hbt := bt_le hd
  have hcl := chk_lt hd hA hi
  have hlen22 := lenS_le hd hA hi
  have hBT32 : (IntV.ofNat d.BT : I32).toInt = (d.BT : Int) := IntV.I32.toInt_ofNat (by omega)
  refine safe_convert (d := .i32) (d' := .i64) ?_ ?_
  · intro j; exact ⟨IntV.ofInt ((IntV.ofNat d.BT : I32).toInt), rfl⟩
  intro bt64 hbt64
  have hbtv : bt64.item.toInt = (d.BT : Int) := conv_i64_val hBT32 hbt64
  have hL : ((tl.iminimum bt64
      (Tensor.scalar (TT - it * (IntV.ofNat d.BT : I64)))).item).toInt = (Lof d cu ci i : Int) := by
    have h1 : (it * (IntV.ofNat d.BT : I64)).toInt = ((chkP d ci i * d.BT : Nat) : Int) :=
      IntV.I64.mul_nat hit (i64_ofNat (by omega)) (by omega)
    have h2 : (TT - it * (IntV.ofNat d.BT : I64)).toInt = ((lenS d cu ci i - chkP d ci i * d.BT : Nat) : Int) :=
      IntV.I64.sub_nat hTT h1 (by omega) (by omega)
    show (IntV.min (bt64.get ()) (TT - it * (IntV.ofNat d.BT : I64))).toInt = _
    rw [IntV.toInt_min, h2]
    have hbt1 : (bt64.get ()).toInt = (d.BT : Int) := hbtv
    rw [hbt1]
    unfold Lof
    push_cast
    rfl
  generalize ((tl.iminimum bt64 (Tensor.scalar (TT - it * (IntV.ofNat d.BT : I64)))).item) = L at hL
  refine safe_itof Format.binary32_std ?_
  intro L32 hL32
  have hL32' : tl.ItofRel .binary32 L.toInt (L32.get ()) := hL32 ()
  rw [hL] at hL32'
  obtain ⟨hL32f, hL32v⟩ := itof_exact (L := Lof d cu ci i) (by have := bt_le hd; omega) hL32'
  refine safe_div (fun l => hP.divTotal _ _ _) ?_
  intro bo hbo
  have hD32 : (IntV.ofNat d.D : I32).toInt = (d.D : Int) := IntV.I32.toInt_ofNat (by have := hd.D_le; omega)
  refine safe_convert (d := .i32) (d' := .i64) ?_ ?_
  · intro j; exact ⟨IntV.ofInt ((IntV.ofNat d.D : I32).toInt), rfl⟩
  intro d64 hd64
  have hDv : d64.item.toInt = (d.D : Int) := conv_i64_val hD32 hd64
  refine safe_cvt (g := .bfloat16)
    (hok := ⟨Or.inr (Or.inr (Or.inl rfl)), Or.inr (Or.inl rfl), Or.inl rfl⟩) ?_
  intro out hout
  refine safe_last ?_
  -- the store
  have hmask : ∀ l : Idx [d.BD], (Tensor.lt o_d (bc d64.item : Tensor [d.BD] I64)).get l = decide (kap d i l.1 < d.D) := by
    intro l
    show IntV.lt (o_d.get1 l.1) d64.item = decide (kap d i l.1 < d.D)
    rw [IntV.lt_eq, hDv, ho_d l.1]
    simp only [Nat.cast_lt]
  have hAd : d.o.Addrs (tl.addrs p_o (some (Tensor.lt o_d (bc d64.item : Tensor [d.BD] I64))))
      (fun l => eO d i + kap d i l.1) (fun l => decide (kap d i l.1 < d.D)) :=
    Buf.addrs_of_get d.o hmask fun l _ => hp_o l.1
  refine safe_store_buf d.o hAd ?_ ?_ hov ?_ ?_
  · intro l hl
    have h1 := eO_last hd hi
    have h2 := hd.o_len
    simp only [decide_eq_true_eq] at hl
    omega
  · intro l l' _ _ h
    have : (l.1 : Nat) = l'.1 := by unfold kap at h; omega
    exact Prod.ext (Fin.ext this) rfl
  · intro z hz
    refine d.o.elems_mono ?_ hz
    rintro e ⟨l, hl, rfl⟩
    exact ⟨l.1, of_decide_eq_true hl, rfl⟩
  · intro m' hm' _ _
    refine safe_ret ?_
    intro l hl
    refine ⟨out.get (l, ()), ?_, ?_⟩
    · have := hm' (l, ()) (decide_eq_true hl)
      have e : oIdx d (outRow d i) (hOf d i) (iD d i * d.BD + l) = eO d i + kap d i l := by
        unfold oIdx eO kap; ring
      rw [e]
      simpa using this
    · obtain ⟨t, hcov, hdepB, ht⟩ := hbs l
      have hdep : t.depth ≤ Nat.log 2 d.BT := by
        have := hP.sumDepth d.BT
        rw [← clog_bt hd]
        exact hdepB.trans (max_le this le_rfl)
      refine lane_value hd hA hi hP (px d init) (kap d i l) ?_ ?_ hcov hdep ht hL32f (by rw [hL32v])
        (hbo (l, ())) (hout (l, ()))
      · intro r hr
        have hrB : r < d.BT := by omega
        rw [dite_eq_left hrB]
        have h1 := hbx (⟨r, hrB⟩, l, ())
        have hv := hread ⟨r, hrB⟩ l (by unfold rho; have := (rho_lt_iff i ⟨r, hrB⟩).mpr hr; exact this)
          hl
        rw [FloatV.cvtWith_rn] at h1
        show FloatV.NaNEq _ (bx.get (⟨r, hrB⟩, l, ()))
        rw [← hv]
        exact h1
      · intro r hr hrB
        rw [dite_eq_left hrB]
        have h1 := hbx (⟨r, hrB⟩, l, ())
        have hv := hpad ⟨r, hrB⟩ l
          (Nat.le_of_not_lt ((rho_lt_iff i ⟨r, hrB⟩).not.mpr (Nat.not_lt.mpr hr)))
        rw [FloatV.cvtWith_rn] at h1
        show FloatV.NaNEq _ (bx.get (⟨r, hrB⟩, l, ()))
        have h2 : v.get (⟨r, hrB⟩, l, ()) = FloatV.ofPat 0 := hv
        rw [h2, FloatV.cvt_ofPat_zero Format.bfloat16_regular] at h1
        exact h1

end Claims.MeanPoolingFwd
