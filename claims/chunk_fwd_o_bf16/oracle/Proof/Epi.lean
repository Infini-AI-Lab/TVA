import Proof.Consts
import TVA.Proof
import Proof.EpiLane
import Proof.Lanes

/-!
# The epilogue

The epilogue (lines 171–181): the causal mask, the scores' rounding, the dot with the values,
the scale, the sum and the store. `safe_load_v` is the load of `b_v`, `safe_store_o` the store and
the facts it ends with; each output lane's value comes from `epi_lane`.
-/

open TVA
namespace Claims.ChunkFwdO

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
variable {d : Inst} {V : Vv d} {g : Geo} {r : Nat}

/-- The causal mask (line 171) in terms of the local rows. -/
theorem mA_get {q k v h o : Ptr .bf16} {o_t : Tensor [BT] I64} {m_t : Tensor [BT] Bool} {o_v : Tensor [d.bk] I64}
    (hl : TailLanes d g q k v h o o_t m_t o_v) (i k : Fin BT) :
    ((Tensor.le (o_t.row BT) (o_t.col BT)).and ((m_t.col BT).and (m_t.row BT))).get2 i k
      = (decide ((k : Nat) ≤ i) && (decide (g.rowOk i) && decide (g.rowOk k))) := by
  show (IntV.le (o_t.get1 k) (o_t.get1 i) && (m_t.get1 i && m_t.get1 k)) = _
  rw [IntV.le_eq, hl.ot, hl.ot, mt_get hl, mt_get hl]
  simp only [Nat.cast_le, Geo.rowOk]
  congr 2
  simp

/-- After the mask, `b_A` still follows the gated scores, and masked lanes are `+0`. -/
theorem awhere {q k v h o : Ptr .bf16} {o_t : Tensor [BT] I64} {m_t : Tensor [BT] Bool} {o_v : Tensor [d.bk] I64}
    (hl : TailLanes d g q k v h o o_t m_t o_v) {bA : Tensor [BT, BT] F32} (hA : AGate V g r bA) :
    AGate V g r (tl.where ((Tensor.le (o_t.row BT) (o_t.col BT)).and
      ((m_t.col BT).and (m_t.row BT))) bA (bc zf32)) ∧
    ∀ i k : Fin BT, ¬ k ≤ i → (tl.where ((Tensor.le (o_t.row BT) (o_t.col BT)).and
      ((m_t.col BT).and (m_t.row BT))) bA (bc zf32)).get2 i k = FloatV.ofPat 0 := by
  constructor
  · intro i i' hrow hle hr
    have hrow' : g.rowOk i' := by
      have : (i' : Nat) ≤ i := hle
      unfold Geo.rowOk at *; omega
    have := hA i i' hrow hle hr
    have hm : ((Tensor.le (o_t.row BT) (o_t.col BT)).and
        ((m_t.col BT).and (m_t.row BT))).get2 i i' = true := by
      rw [mA_get hl]; simp [hle, hrow, hrow']
    have hw : (tl.where ((Tensor.le (o_t.row BT) (o_t.col BT)).and
        ((m_t.col BT).and (m_t.row BT))) bA (bc zf32)).get2 i i' = bA.get2 i i' := by
      have := Tensor.get_where ((Tensor.le (o_t.row BT) (o_t.col BT)).and
        ((m_t.col BT).and (m_t.row BT))) bA (bc zf32) (i, i', ())
      exact this.trans (by rw [show ((Tensor.le (o_t.row BT) (o_t.col BT)).and
        ((m_t.col BT).and (m_t.row BT))).get (i, i', ()) = true from hm]; rfl)
    rw [hw]; exact this
  · intro i k hk
    have hm : ((Tensor.le (o_t.row BT) (o_t.col BT)).and
        ((m_t.col BT).and (m_t.row BT))).get2 i k = false := by
      rw [mA_get hl]; simp [hk]
    have := Tensor.get_where ((Tensor.le (o_t.row BT) (o_t.col BT)).and
        ((m_t.col BT).and (m_t.row BT))) bA (bc zf32) (i, k, ())
    refine this.trans ?_
    rw [show ((Tensor.le (o_t.row BT) (o_t.col BT)).and
        ((m_t.col BT).and (m_t.row BT))).get (i, k, ()) = false from hm]
    simp [zf32, FloatV.litF32_ofPat_zero]
    rfl

/-- **The load of `b_v`** (line 177): `b_v[k, c] = v[token k, head, column c]`, `+0` past the sequence
or past the value columns. -/
theorem safe_load_v (hd : d.ok) (hpre : Pre d V.m0) (hg : Geo.Ok V g r)
    {q k v h o : Ptr .bf16} {o_t : Tensor [BT] I64} {m_t : Tensor [BT] Bool} {o_v : Tensor [d.bk] I64}
    (hl : TailLanes d g q k v h o o_t m_t o_v) (hm : m = V.m0)
    {k' : Tensor [BT, d.bk] BF16 → Prog α}
    (hk : ∀ bv : Tensor [BT, d.bk] BF16, (∀ (k : Fin BT) (c : Fin d.bk), bv.get2 k c = vTile V g k c) →
      Safe E (Rs d) W Q m (k' bv)) :
    Safe E (Rs d) W Q m (tl.convert .f32 .bf16 (tl.full [BT, d.bk] zf32) >>= fun z =>
      tl.load (v + o_t.col d.bk * (IntV.ofNat (d.HV * d.V) : I64) + o_v.row BT)
        (some ((m_t.col d.bk).and ((o_v.ltS (IntV.ofNat d.V : I64)).row BT))) (some z) >>= k') := by
  subst hm
  have hV0 := hd.V_pos
  have hTn : 1 ≤ g.Tn := by have := hg.start_lt; omega
  have hqh' : g.ih < d.HV := hg.ih_lt
  have hHV := HV_lt16 hd
  have hBT := BT_le hd
  have hVV : d.HV * d.V ≤ 2 ^ 25 := by
    have := hd.V_le
    calc d.HV * d.V ≤ 2 ^ 16 * 512 := Nat.mul_le_mul (by omega) (by omega)
      _ = 2 ^ 25 := by norm_num
  have hHVV63 : d.HV * d.V < 2 ^ (64 - 1) := lt_of_le_of_lt hVV (by norm_num)
  have hTn35 : g.Tn ≤ 2 ^ 35 := le_trans (by have := hg.end_le; omega) hBT
  have hfit : (g.Tn - 1) * (d.HV * d.V) < 2 ^ (64 - 1) := by
    have h1 : (g.Tn - 1) * (d.HV * d.V) ≤ 2 ^ 35 * 2 ^ 25 :=
      Nat.mul_le_mul (by omega : g.Tn - 1 ≤ 2 ^ 35) hVV
    exact lt_of_le_of_lt h1 (by norm_num)
  have hV63 : d.V < 2 ^ (64 - 1) := by have := hd.V_le; omega
  have hlen : g.Tn = 0 ∨ d.V = 0 ∨ (g.bos * d.HV + g.ih) * d.V + (g.Tn - 1) * (d.HV * d.V) +
      (d.V - 1) * 1 < d.v.len := Or.inr (Or.inr (by
    rw [Nat.mul_one]; exact slab_last_lt hTn hqh' hV0 hg.end_le hd.v_len))
  refine safe_load_tileV d.v V.vv (flatBF_holds V hpre.v_valid) rfl (ρ := fun i : Fin BT => g.it * BT + i)
    (κ := fun c : Fin d.bk => g.iv * d.bk + c) (M := g.Tn) (N := d.V)
    (e := (g.bos * d.HV + g.ih) * d.V) (s0 := d.HV * d.V) (s1 := 1) ?_
    (maskAt_colrow (a := m_t) (b := o_v.ltS (IntV.ofNat d.V : I64)) (mt_get hl) ?_) ?_
    hpre.v_valid ?_ fun bv hbv => hk bv fun k c => ?_
  · -- pointers
    refine Tile2.ptr_lane_seq_of_on d.v hl.hv
      (fun i j hi => Tile2.colMul_toInt_on hl.ot (IntV.toInt_ofNat (w := 64) hHVV63) hfit i j hi)
      (fun i j _ => Tile2.row_toInt (κ := fun c : Fin d.bk => g.iv * d.bk + c) hl.ov i j)
  · intro c
    rw [Tensor.get1_ltS, IntV.lt_eq, hl.ov c, IntV.toInt_ofNat (w := 64) hV63]
    simp only [Nat.cast_lt]
  · exact hlen
  · refine (d.v.elems_mono ?_).trans (fun x hx => Or.inr (Or.inr (Or.inl hx)))
    rintro x ⟨i, c, hi, hc, rfl⟩
    have hi' : g.it * BT + (i : Nat) < g.Tn := hi
    have hc' : g.iv * d.bk + (c : Nat) < d.V := hc
    refine ⟨g.bos + (g.it * BT + i), g.ih, g.iv * d.bk + c, ?_, hqh', hc', ?_⟩
    · have := hg.end_le; omega
    · unfold vIdx; ring
  · have hidx : (g.bos * d.HV + g.ih) * d.V + (g.it * BT + k) * (d.HV * d.V) +
        (g.iv * d.bk + c) * 1 = vIdx d (g.lo + k) g.ih (g.iv * d.bk + c) := by
      unfold vIdx Geo.lo; ring
    rw [hbv k c]
    unfold vTile Geo.rowOk Geo.colOk Vv.v
    rw [hidx]


/-- **The store and what it leaves** (lines 178–181): from the results of the statements after the
load of `b_v` (`x1 = bo * σ`, `a16 = cvt (where mask bA 0)`, `Dt = dot a16 bv`, `x2 = Dt * σ`,
`xs = x1 + x2` (fusable), `o16 = cvt xs`), the store of `o16` into the program's tile leaves `Qg`. -/
theorem safe_store_o (hP : Device E.P) (hd : d.ok) (hpre : Pre d V.m0) (hg : Geo.Ok V g r)
    {q k v h o : Ptr .bf16} {o_t : Tensor [BT] I64} {m_t : Tensor [BT] Bool} {o_v : Tensor [d.bk] I64}
    (hl : TailLanes d g q k v h o o_t m_t o_v) (hm : m = V.m0)
    {bo : Tensor [BT, d.bk] F32} {bA : Tensor [BT, BT] F32}
    (hOG : OGate V g r bo) (hAG : AGate V g r bA)
    {bv : Tensor [BT, d.bk] BF16} (hbv : ∀ (k : Fin BT) (c : Fin d.bk), bv.get2 k c = vTile V g k c)
    {x1 : Tensor [BT, d.bk] F32}
    (hx1 : ∀ (i : Fin BT) (c : Fin d.bk),
      FloatV.NaNEq (FloatV.mul (bo.get2 i c) (FloatV.hostF32 d.scale)) (x1.get2 i c))
    {a16 : Tensor [BT, BT] BF16}
    (ha16 : ∀ i k : Fin BT, FloatV.NaNEq (FloatV.cvtWith .rn ((tl.where
      (((o_t.row BT).le (o_t.col BT)).and ((m_t.col BT).and (m_t.row BT))) bA (bc zf32)).get2 i k))
      (a16.get2 i k))
    {Dt : Tensor [BT, d.bk] F32} (hDt : E.P.dot cfgBF16 a16 bv (tl.zeros [BT, d.bk] .f32) Dt)
    {x2 : Tensor [BT, d.bk] F32}
    (hx2 : ∀ (i : Fin BT) (c : Fin d.bk),
      FloatV.NaNEq (FloatV.mul (Dt.get2 i c) (FloatV.hostF32 d.scale)) (x2.get2 i c))
    {xs : Tensor [BT, d.bk] F32}
    (hxs : ∀ (i : Fin BT) (c : Fin d.bk), AddRel E.fusion (x1.get2 i c) (x2.get2 i c) (xs.get2 i c))
    {o16 : Tensor [BT, d.bk] BF16}
    (ho16 : ∀ (i : Fin BT) (c : Fin d.bk),
      FloatV.NaNEq (FloatV.cvtWith .rn (xs.get2 i c)) (o16.get2 i c)) :
    Safe E (Rs d) (Wg d g) (fun _ m' => Qg V g r m') m
      (tl.store (o + o_t.col d.bk * (IntV.ofNat (d.HV * d.V) : I64) + o_v.row BT) o16
        (some ((m_t.col d.bk).and ((o_v.ltS (IntV.ofNat d.V : I64)).row BT)))) := by
  subst hm
  obtain ⟨hAG2, hzero⟩ := awhere hl hAG
  have hV0 := hd.V_pos
  have hTn : 1 ≤ g.Tn := by have := hg.start_lt; omega
  have hqh' : g.ih < d.HV := hg.ih_lt
  have hHV := HV_lt16 hd
  have hBT := BT_le hd
  have hVV : d.HV * d.V ≤ 2 ^ 25 := by
    have := hd.V_le
    calc d.HV * d.V ≤ 2 ^ 16 * 512 := Nat.mul_le_mul (by omega) (by omega)
      _ = 2 ^ 25 := by norm_num
  have hHVV63 : d.HV * d.V < 2 ^ (64 - 1) := lt_of_le_of_lt hVV (by norm_num)
  have hTn35 : g.Tn ≤ 2 ^ 35 := le_trans (by have := hg.end_le; omega) hBT
  have hfit : (g.Tn - 1) * (d.HV * d.V) < 2 ^ (64 - 1) := by
    have h1 : (g.Tn - 1) * (d.HV * d.V) ≤ 2 ^ 35 * 2 ^ 25 :=
      Nat.mul_le_mul (by omega : g.Tn - 1 ≤ 2 ^ 35) hVV
    exact lt_of_le_of_lt h1 (by norm_num)
  have hV63 : d.V < 2 ^ (64 - 1) := by have := hd.V_le; omega
  refine safe_last ?_
  have hHVV : d.V * 1 ≤ d.HV * d.V := by
    have := hd.HV_pos
    calc d.V * 1 = 1 * d.V := by ring
      _ ≤ d.HV * d.V := Nat.mul_le_mul_right _ this
  have hlenO : g.Tn = 0 ∨ d.V = 0 ∨ (g.bos * d.HV + g.ih) * d.V + (g.Tn - 1) * (d.HV * d.V) +
      (d.V - 1) * 1 < d.o.len := Or.inr (Or.inr (by
    rw [Nat.mul_one]; exact slab_last_lt hTn hqh' hV0 hg.end_le hd.o_len))
  refine safe_store_tileAt d.o (ρ := fun i : Fin BT => g.it * BT + i)
    (κ := fun c : Fin d.bk => g.iv * d.bk + c) (M := g.Tn) (N := d.V)
    (e := (g.bos * d.HV + g.ih) * d.V) (s0 := d.HV * d.V) (s1 := 1) ?_
    (maskAt_colrow (a := m_t) (b := o_v.ltS (IntV.ofNat d.V : I64)) (mt_get hl) ?_) hlenO
    (Tile2.inj_rowMajor (by norm_num) hHVV) ?_ ?_ hpre.o_valid ?_ ?_
  · refine Tile2.ptr_lane_seq_of_on d.o hl.ho
      (fun i j hi => Tile2.colMul_toInt_on hl.ot (IntV.toInt_ofNat (w := 64) hHVV63) hfit i j hi)
      (fun i j _ => Tile2.row_toInt (κ := fun c : Fin d.bk => g.iv * d.bk + c) hl.ov i j)
  · intro c
    rw [Tensor.get1_ltS, IntV.lt_eq, hl.ov c, IntV.toInt_ofNat (w := 64) hV63]
    simp only [Nat.cast_lt]
  · intro i i' _ _ h; exact Fin.ext (by have := h; omega)
  · intro c c' _ _ h; exact Fin.ext (by have := h; omega)
  · refine d.o.elems_mono ?_
    rintro x ⟨i, c, hi, hc, rfl⟩
    refine ⟨i, c, i.isLt, c.isLt, hi, hc, ?_⟩
    unfold oIdx Geo.lo
    ring
  · intro m' hread hframe hpres
    refine safe_ret ?_
    intro i c hi hc hrow hcol
    refine ⟨o16.get2 ⟨i, hi⟩ ⟨c, hc⟩, ?_, fun hin => ?_⟩
    · have := hread ⟨i, hi⟩ ⟨c, hc⟩ hrow hcol
      have hidx : (g.bos * d.HV + g.ih) * d.V + (g.it * BT + i) * (d.HV * d.V) +
          (g.iv * d.bk + c) * 1 = oIdx d (g.lo + i) g.ih (g.iv * d.bk + c) := by
        unfold oIdx Geo.lo; ring
      rw [hidx] at this; exact this
    · exact epi_lane hP hd hg (i := ⟨i, hi⟩) (c := ⟨c, hc⟩) hrow hcol hin hOG hAG2
        (hzero ⟨i, hi⟩) (fun k => ha16 ⟨i, hi⟩ k) (fun k => hbv k ⟨c, hc⟩) hDt
        (hx1 ⟨i, hi⟩ ⟨c, hc⟩) (hx2 ⟨i, hi⟩ ⟨c, hc⟩) (hxs ⟨i, hi⟩ ⟨c, hc⟩)
        (ho16 ⟨i, hi⟩ ⟨c, hc⟩)

end Claims.ChunkFwdO
