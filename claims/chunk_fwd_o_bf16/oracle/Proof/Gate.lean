import Proof.Consts
import TVA.Proof
import Proof.GateDefs
import Proof.Lanes
import Proof.LoopSafe
import Proof.NumDefs
import Proof.GammaIdx

/-!
# The gates

What the gate blocks of the kernel leave (`USE_G`, lines 160–165, and `USE_G_GAMMA`, lines 166–170):
the load of `b_g` (`safe_load_g`), and for each block a lemma (`gateG_post`, `gateGamma_post`,
`gateNone_post`) that turns the results of its statements, as the walk of the generated code
produces them, into `OGate`, `AGate`: the gate is computed with `tl.exp2` and multiplies `b_o` and
`b_A`.
-/

open TVA
namespace Claims.ChunkFwdO

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
variable {d : Inst} {V : Vv d} {g : Geo} {r : Nat}

/-- Row `i` of `g[token, head]`: the gate exponent, or `+0` past the sequence. -/
noncomputable def gTile (V : Vv d) (g : Geo) (i : Nat) : F32 :=
  if g.rowOk i then V.g (g.lo + i) g.ih else FloatV.ofPat 0

/-- **The load of `b_g`** (line 163). -/
theorem safe_load_g (hd : d.ok) (hpre : Pre d V.m0) (hg : Geo.Ok V g r) (hG : d.useG = true)
    {q k v h o : Ptr .bf16} {o_t : Tensor [BT] I64} {m_t : Tensor [BT] Bool} {o_v : Tensor [d.bk] I64}
    (hl : TailLanes d g q k v h o o_t m_t o_v) (hm : m = V.m0) {i_h bos : I64}
    (hih : i_h.toInt = (g.ih : Int)) (hbos : bos.toInt = (g.bos : Int))
    {k' : Tensor [BT] F32 → Prog α}
    (hk : ∀ bg : Tensor [BT] F32, (∀ i : Fin BT, bg.get1 i = gTile V g i) →
      Safe E (Rs d) W Q m (k' bg)) :
    Safe E (Rs d) W Q m (tl.load (d.g.ptr 0 + (bos * (IntV.ofNat d.HV : I64) + i_h) +
        o_t * (IntV.ofNat d.HV : I64)) (some m_t) (some (bc zf32)) >>= k') := by
  subst hm
  have hgv := hpre.g_valid hG
  have hgh := flatF32_holds V hgv
  have hHV := HV_lt16 hd
  have hBT := BT_le hd
  have hend := hg.end_le
  have hHV' : (IntV.ofNat d.HV : I64).toInt = (d.HV : Int) :=
    IntV.toInt_ofNat (w := 64) (by omega)
  have hbH : (bos * (IntV.ofNat d.HV : I64)).toInt = ((g.bos * d.HV : Nat) : Int) :=
    IntV.mul_nat hbos hHV' (by
      have : g.bos * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) (by omega)
      omega)
  have hsum : (bos * (IntV.ofNat d.HV : I64) + i_h).toInt = ((g.bos * d.HV + g.ih : Nat) : Int) :=
    IntV.add_nat hbH hih (by
      have : g.bos * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) (by omega)
      have := hg.ih_lt
      omega)
  have hlane : ∀ i : Fin BT, g.rowOk i →
      ((o_t * (IntV.ofNat d.HV : I64)).get1 i).toInt = (((g.it * BT + i) * d.HV : Nat) : Int) := by
    intro i hi
    rw [Tensor.get1_muls]
    refine IntV.mul_nat (hl.ot i) hHV' ?_
    have h1 : g.it * BT + i < 2 ^ 35 := by unfold Geo.rowOk at hi; omega
    have : (g.it * BT + i) * d.HV ≤ 2 ^ 35 * 2 ^ 16 := Nat.mul_le_mul (by omega) (by omega)
    omega
  have hptr : ∀ i : Idx [BT], decide (g.rowOk i.1) = true →
      (d.g.ptr 0 + (bos * (IntV.ofNat d.HV : I64) + i_h) + o_t * (IntV.ofNat d.HV : I64)).get i =
        d.g.ptr (((g.lo + i.1) * d.HV + g.ih : Nat) : Int) := by
    rintro ⟨i, ⟨⟩⟩ hi
    have hi' : g.rowOk i := of_decide_eq_true hi
    show ((d.g.ptr 0).offset (bos * (IntV.ofNat d.HV : I64) + i_h).toInt).offset
      ((o_t * (IntV.ofNat d.HV : I64)).get1 i).toInt = _
    rw [hsum, hlane i hi', Buf.ptr_offset, Buf.ptr_offset]
    congr 1
    unfold Geo.lo; push_cast; ring
  have hlt : ∀ i : Idx [BT], decide (g.rowOk i.1) = true → (g.lo + i.1) * d.HV + g.ih < d.g.len := by
    rintro ⟨i, ⟨⟩⟩ hi
    have hi' : g.rowOk i := of_decide_eq_true hi
    have hl' := hd.g_len hG
    have h0 : g.it * 64 + i < g.Tn := hi'
    have hlo : g.lo = g.bos + 64 * g.it := rfl
    have h1 : g.lo + i + 1 ≤ d.B * d.T := by have := hg.end_le; omega
    have h2 : (g.lo + i + 1) * d.HV ≤ d.B * d.T * d.HV := Nat.mul_le_mul_right _ h1
    have h3 : (g.lo + i + 1) * d.HV = (g.lo + i) * d.HV + d.HV := by ring
    have := hg.ih_lt
    show (g.lo + i) * d.HV + g.ih < d.g.len
    omega
  refine safe_load_buf d.g (Buf.addrs_of_get d.g (fun i => ?_) hptr) hlt hgv ?_ fun bg h1 h2 => ?_
  · rcases i with ⟨i, ⟨⟩⟩
    show m_t.get1 i = _
    rw [mt_get hl]; rfl
  · refine (d.g.elems_mono (fun j hj => ?_)).trans
      (fun x hx => Or.inr (Or.inr (Or.inr (Or.inr (Or.inl ⟨hG, hx⟩)))))
    obtain ⟨⟨i, ⟨⟩⟩, hi, rfl⟩ := hj
    have hi' : g.rowOk i := of_decide_eq_true hi
    refine ⟨g.lo + i, g.ih, ?_, hg.ih_lt, ?_⟩
    · have h0 : g.it * 64 + i < g.Tn := hi'
      have hlo : g.lo = g.bos + 64 * g.it := rfl
      have := hg.end_le; omega
    · unfold gIdx; rfl
  · refine hk bg fun i => ?_
    by_cases hi : g.rowOk i
    · have := h1 (i, ()) (by simpa using hi)
      rw [hgh _ (hlt (i, ()) (by simpa using hi))] at this
      unfold gTile; simp only [hi, ↓reduceIte]
      exact (Option.some.inj this).symm
    · have := h2 (i, ()) (by simpa using hi) _ rfl
      unfold gTile; simp only [hi, ↓reduceIte]
      exact this

/-! ## The loop's result in the gates' form -/

theorem nK_mul_le {d : Inst} (hd : d.ok) : nK d * d.bk ≤ 256 := by
  have := hd.K_le
  unfold nK
  rcases hd.bk3 with h | h | h <;> rw [h] <;> omega

/-- The loop's result for the inter-chunk dot, as `QS`, `PQS` with the constants `cD`, `2^-116`. -/
theorem oinv_cD (hd : d.ok) {bo : Tensor [BT, d.bk] F32} (hO : OInv V g r (nK d) bo)
    {i : Fin BT} {c : Fin d.bk} (hrow : g.rowOk i) (hcol : g.colOk d c)
    (hok : OkO V r (g.lo + i) g.ih (g.iv * d.bk + c)) :
    (bo.get2 i c).isFinite = true ∧
      |(bo.get2 i c).toReal - V.QS r (g.lo + i) g.ih (g.iv * d.bk + c)| ≤
        33 / 500000 * V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) + 2 ^ (-116 : ℤ) := by
  obtain ⟨hf, hb⟩ := hO i c hrow hcol hok
  rw [SQ_eq_QS _ _ _ _ (K_le_nK hd), MQ_eq_PQS _ _ _ _ (K_le_nK hd)] at hb
  have hP : 0 ≤ PQSq V r (g.lo + i) g.ih (g.iv * d.bk + c) :=
    Finset.sum_nonneg fun x _ => mul_nonneg (L_nonneg _) (L_nonneg _)
  have h2 := hb.trans (loop_to_cD hd.bk3 (nK_mul_le hd) hP)
  refine ⟨hf, ?_⟩
  have h3 : ((|(bo.get2 i c).toRat - QSq V r (g.lo + i) g.ih (g.iv * d.bk + c)| : ℚ) : ℝ) ≤
      ((33 / 500000 * PQSq V r (g.lo + i) g.ih (g.iv * d.bk + c) + 2 ^ (-116 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast h2
  push_cast at h3
  rw [QS_eq, PQS_eq]
  simpa [FloatV.toReal] using h3

/-- The loop's result for a score, as `Aqk`, `PA` with the constants `cD`, `2^-116`. -/
theorem ainv_cD (hd : d.ok) {bA : Tensor [BT, BT] F32} (hA : AInv V g (nK d) bA)
    {i i' : Fin BT} (hrow : g.rowOk i) (hle : i' ≤ i)
    (hok : OkA V (g.lo + i) (g.lo + i') g.ih) :
    (bA.get2 i i').isFinite = true ∧
      |(bA.get2 i i').toReal - V.Aqk (g.lo + i) (g.lo + i') g.ih| ≤
        33 / 500000 * V.PA (g.lo + i) (g.lo + i') g.ih + 2 ^ (-116 : ℤ) := by
  obtain ⟨hf, hb⟩ := hA i i' hrow hle hok
  rw [SA_eq_Aqk _ _ _ (K_le_nK hd), MA_eq_PA _ _ _ (K_le_nK hd)] at hb
  have hP : 0 ≤ PAq V (g.lo + i) (g.lo + i') g.ih :=
    Finset.sum_nonneg fun x _ => mul_nonneg (L_nonneg _) (L_nonneg _)
  have h2 := hb.trans (loop_to_cD hd.bk3 (nK_mul_le hd) hP)
  refine ⟨hf, ?_⟩
  have h3 : ((|(bA.get2 i i').toRat - Aqkq V (g.lo + i) (g.lo + i') g.ih| : ℚ) : ℝ) ≤
      ((33 / 500000 * PAq V (g.lo + i) (g.lo + i') g.ih + 2 ^ (-116 : ℤ) : ℚ) : ℝ) := by
    exact_mod_cast h2
  push_cast at h3
  rw [Aqk_eq, PA_eq]
  simpa [FloatV.toReal] using h3

/-- For a valid instance, `useG` being set forces `useGamma` to be false. -/
theorem useGamma_false_of_useG (hd : d.ok) (hG : d.useG = true) : d.useGamma = false := by
  have := hd.one_gate
  cases h : d.useGamma
  · rfl
  · exact absurd ⟨hG, h⟩ this

/-- When `useGamma` is false, the gamma error `gamErr` is zero. -/
theorem gamErr_zero {j : Nat} (h : d.useGamma = false) : V.gamErr j = 0 := by
  simp [Vv.gamErr, Claims.ChunkFwdO.gamErr, h]

/-- When `useG` is set, the gate is `2` to the power `g[t, j]`. -/
theorem gate_useG {r t j : Nat} (hG : d.useG = true) :
    V.gate r t j = (2 : ℝ) ^ (V.g t j).toReal := by
  simp [Vv.gate, Claims.ChunkFwdO.gate, hG]

/-- When `useG` is set, the weight is `2` to the power of the difference `g[t, j] - g[s, j]`. -/
theorem wgt_useG {r t s j : Nat} (hG : d.useG = true) :
    V.wgt r t s j = (2 : ℝ) ^ ((V.g t j).toReal - (V.g s j).toReal) := by
  simp [Vv.wgt, Claims.ChunkFwdO.wgt, hG]

/-- `|QS|` is at most `PQS`. -/
theorem abs_QS_le (V : Vv d) (r t j e : Nat) : |V.QS r t j e| ≤ V.PQS r t j e := by
  have := abs_SQ_le V r t j e d.K
  rw [SQ_eq_QS _ _ _ _ le_rfl, MQ_eq_PQS _ _ _ _ le_rfl] at this
  rw [QS_eq, PQS_eq]
  exact_mod_cast this

/-- `|Aqk|` is at most `PA`. -/
theorem abs_Aqk_le (V : Vv d) (t s j : Nat) : |V.Aqk t s j| ≤ V.PA t s j := by
  have := abs_SA_le V t s j d.K
  rw [SA_eq_Aqk _ _ _ le_rfl, MA_eq_PA _ _ _ le_rfl] at this
  rw [Aqk_eq, PA_eq]
  exact_mod_cast this

/-- `PQS` is nonnegative. -/
theorem PQS_nonneg (V : Vv d) (r t j e : Nat) : 0 ≤ V.PQS r t j e := by
  rw [PQS_eq]
  exact_mod_cast Finset.sum_nonneg fun _ _ => mul_nonneg (L_nonneg _) (L_nonneg _)

/-- `PA` is nonnegative. -/
theorem PA_nonneg (V : Vv d) (t s j : Nat) : 0 ≤ V.PA t s j := by
  rw [PA_eq]
  exact_mod_cast Finset.sum_nonneg fun _ _ => mul_nonneg (L_nonneg _) (L_nonneg _)

/-- A rounded difference of a gate exponent stays below `65`. -/
theorem r_le_65 {gt gs r : ℝ} (hd : gt - gs ≤ 64)
    (hr : |r - (gt - gs)| ≤ 2 ^ (-24 : ℤ) * |gt - gs| + 2 ^ (-150 : ℤ)) : r ≤ 65 := by
  have h1 := (abs_le.mp hr).2
  have h2 : (2 : ℝ) ^ (-24 : ℤ) ≤ 1 / 1000 := by norm_num
  have h3 : (2 : ℝ) ^ (-150 : ℤ) ≤ 1 / 100 := by norm_num
  rcases le_or_gt 0 (gt - gs) with h | h
  · rw [abs_of_nonneg h] at h1
    have := mul_le_mul_of_nonneg_right h2 h
    generalize (2:ℝ)^(-24:ℤ) = A at *
    generalize (2:ℝ)^(-150:ℤ) = B at *
    generalize gt - gs = x at *
    linarith
  · rw [abs_of_neg h] at h1
    have := mul_le_mul_of_nonneg_right h2 (neg_nonneg.mpr h.le)
    generalize (2:ℝ)^(-24:ℤ) = A at *
    generalize (2:ℝ)^(-150:ℤ) = B at *
    generalize gt - gs = x at *
    linarith


/-- The exponent facts of row `i` with `g` gates. -/
theorem grow (_hd : d.ok) (hg : Geo.Ok V g r) (hG : d.useG = true) {i : Nat} (hrow : g.rowOk i)
    (hr : RowIn V r (g.lo + i) g.ih) :
    (gTile V g i).isFinite = true ∧ (gTile V g i).toReal = (V.g (g.lo + i) g.ih).toReal ∧
      (V.g (g.lo + i) g.ih).toReal ≤ 64 ∧ |(V.g (g.lo + i) g.ih).toReal| ≤ 2 ^ 64 := by
  have hlo : V.rowLo r ≤ g.lo + i := by rw [hg.lo_eq]; omega
  obtain ⟨h64, hall⟩ := hr.2.2.2.1 hG
  obtain ⟨hf, habs, -⟩ := hall _ hlo (by omega)
  have : gTile V g i = V.g (g.lo + i) g.ih := by unfold gTile; simp [hrow]
  refine ⟨by rw [this]; exact hf, by rw [this], h64, habs⟩

/-- The exponent facts of an earlier key `i' ≤ i` with `g` gates. -/
theorem gcol (hg : Geo.Ok V g r) (hG : d.useG = true) {i i' : Nat} (hrow' : g.rowOk i')
    (hle : i' ≤ i) (hr : RowIn V r (g.lo + i) g.ih) :
    (gTile V g i').isFinite = true ∧ (gTile V g i').toReal = (V.g (g.lo + i') g.ih).toReal ∧
      |(V.g (g.lo + i') g.ih).toReal| ≤ 2 ^ 64 ∧
      (V.g (g.lo + i) g.ih).toReal - (V.g (g.lo + i') g.ih).toReal ≤ 64 := by
  have hlo : V.rowLo r ≤ g.lo + i' := by rw [hg.lo_eq]; omega
  obtain ⟨-, hall⟩ := hr.2.2.2.1 hG
  obtain ⟨hf, habs, hdiff⟩ := hall _ hlo (by omega)
  have : gTile V g i' = V.g (g.lo + i') g.ih := by unfold gTile; simp [hrow']
  refine ⟨by rw [this]; exact hf, by rw [this], habs, hdiff⟩

/-- **What the `USE_G` block leaves** (lines 160–165): from the results of its statements, as the
walk of the generated code produces them (`bg` the loaded exponents, `Gh = 2^bg`, `bo' = bo * Gh`,
`dd = bg[:, None] - bg[None, :]`, `Wh = 2^dd`, `bA' = bA * Wh`), `b_o` and `b_A` follow the gated
terms. -/
theorem gateG_post {P : Platform} (hP : Device P) (hd : d.ok) (hg : Geo.Ok V g r)
    (hG : d.useG = true)
    {bo : Tensor [BT, d.bk] F32} {bA : Tensor [BT, BT] F32}
    (hO : OInv V g r (nK d) bo) (hA : AInv V g (nK d) bA)
    {bg : Tensor [BT] F32} (hbg : ∀ i : Fin BT, bg.get1 i = gTile V g i)
    {Gh : Tensor [BT] F32} (hGh : ∀ i : Fin BT, P.math .exp2 .binary32 (bg.get1 i) (Gh.get1 i))
    {bo' : Tensor [BT, d.bk] F32}
    (hbo' : ∀ (i : Fin BT) (c : Fin d.bk),
      FloatV.NaNEq (FloatV.mul (bo.get2 i c) (Gh.get1 i)) (bo'.get2 i c))
    {dd : Tensor [BT, BT] F32}
    (hdd : ∀ i i' : Fin BT, FloatV.NaNEq (FloatV.sub (bg.get1 i) (bg.get1 i')) (dd.get2 i i'))
    {Wh : Tensor [BT, BT] F32}
    (hWh : ∀ i i' : Fin BT, P.math .exp2 .binary32 (dd.get2 i i') (Wh.get2 i i'))
    {bA' : Tensor [BT, BT] F32}
    (hbA' : ∀ i i' : Fin BT, FloatV.NaNEq (FloatV.mul (bA.get2 i i') (Wh.get2 i i')) (bA'.get2 i i')) :
    OGate V g r bo' ∧ AGate V g r bA' := by
  have hGm : d.useGamma = false := useGamma_false_of_useG hd hG
  refine ⟨?_, ?_⟩
  · intro i c hrow hcol hin
    have hr := hin.rowIn
    obtain ⟨hgf, hgv, hg64, hgabs⟩ := grow hd hg hG hrow hr
    have hex := hGh i
    rw [hbg i] at hex
    obtain ⟨hGf, hGb⟩ := hP.exp2F32.apply_le127 hex hgf (by rw [hgv]; linarith)
    rw [hgv] at hGb
    obtain ⟨hobF, hob⟩ := oinv_cD hd hO hrow hcol hin.okO
    have hmul := hbo' i c
    rw [gate_useG hG, gamErr_zero hGm]
    have hG0 : (0:ℝ) ≤ (2:ℝ) ^ (V.g (g.lo + i) g.ih).toReal := by positivity
    have hGP : V.gate r (g.lo + i) g.ih * V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) ≤ 2 ^ 100 :=
      hin.gPQS_le
    rw [gate_useG hG] at hGP
    have hP100 : V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) ≤ 2 ^ 100 := by
      exact hin.PQS_le
    have hG64 : (2:ℝ) ^ (V.g (g.lo + i) g.ih).toReal ≤ 2 ^ 64 := by
      calc (2:ℝ) ^ (V.g (g.lo + i) g.ih).toReal ≤ (2:ℝ) ^ ((64:ℕ):ℝ) :=
            Real.rpow_le_rpow_of_exponent_le (by norm_num) (by push_cast; exact hg64)
        _ = 2 ^ 64 := by norm_num
    have hQ : |V.QS r (g.lo + i) g.ih (g.iv * d.bk + c)| ≤
        V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) := by
      have := abs_QS_le V r (g.lo + i) g.ih (g.iv * d.bk + c)
      exact_mod_cast this
    have hP0 : (0:ℝ) ≤ V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) := by
      exact_mod_cast PQS_nonneg V r (g.lo + i) g.ih (g.iv * d.bk + c)
    refine og_lane hP0 hQ hG0 hG64 hGP hP100 (le_refl _)
      (by norm_num) hobF hob hGf ?_ hmul
    have h22 : (2:ℝ) ^ (-22:ℤ) * (2:ℝ) ^ (V.g (g.lo + i) g.ih).toReal ≤
        (2 ^ (-21:ℤ) + 0 / 2) * (2:ℝ) ^ (V.g (g.lo + i) g.ih).toReal :=
      mul_le_mul_of_nonneg_right (by norm_num) hG0
    exact hGb.trans (by gcongr)
  · intro i i' hrow hle hr
    have hrow' : g.rowOk i' := by
      have : (i' : Nat) ≤ i := hle
      unfold Geo.rowOk at *; omega
    have hs1 : V.rowLo r ≤ g.lo + i' := by rw [hg.lo_eq]; omega
    have hs2 : g.lo + i' < g.lo + i + 1 := by have : (i' : Nat) ≤ i := hle; omega
    obtain ⟨hgf, hgv, hg64, hgabs⟩ := grow hd hg hG hrow hr
    obtain ⟨hgf', hgv', habs', hdiff⟩ := gcol hg hG hrow' hle hr
    have hdd' : FloatV.NaNEq (FloatV.sub (bg.get1 i) (bg.get1 i')) (dd.get2 i i') :=
      hdd i i'
    rw [hbg i, hbg i'] at hdd'
    have hroom : |(gTile V g i).toReal - (gTile V g i').toReal| ≤ 2 ^ 105 := by
      rw [hgv, hgv']
      have h1 := abs_le.mp hgabs
      have h2 := abs_le.mp habs'
      rw [abs_le]
      constructor <;> nlinarith [(by norm_num : (2:ℝ) ^ 64 + 2 ^ 64 ≤ 2 ^ 105)]
    obtain ⟨hddF, hddb⟩ := hdd'.sub_err_f32 hgf hgf' (hroom.trans (by norm_num))
    rw [hgv, hgv'] at hddb
    have h65 := r_le_65 hdiff hddb
    have hex := hWh i i'
    obtain ⟨hWf, hWb⟩ := hP.exp2F32.apply_le127 hex hddF (by linarith)
    obtain ⟨-, hwb⟩ := w_g_num hg64 habs' hdiff hddb hWb
    obtain ⟨habF, hab⟩ := ainv_cD hd hA hrow hle (hr.okA hs1 hs2)
    have hmul := hbA' i i'
    have hw : V.wgt r (g.lo + i) (g.lo + i') g.ih =
        (2:ℝ) ^ ((V.g (g.lo + i) g.ih).toReal - (V.g (g.lo + i') g.ih).toReal) :=
      wgt_useG hG
    obtain ⟨hPA100, hwPA⟩ := hr.2.2.2.2 _ hs1 hs2
    rw [hw, gamErr_zero hGm]
    rw [hw] at hwPA
    have hw0 : (0:ℝ) ≤ (2:ℝ) ^ ((V.g (g.lo + i) g.ih).toReal -
        (V.g (g.lo + i') g.ih).toReal) := by positivity
    have hw64 : (2:ℝ) ^ ((V.g (g.lo + i) g.ih).toReal -
        (V.g (g.lo + i') g.ih).toReal) ≤ 2 ^ 64 := by
      calc _ ≤ (2:ℝ) ^ ((64:ℕ):ℝ) :=
            Real.rpow_le_rpow_of_exponent_le (by norm_num) (by push_cast; exact hdiff)
        _ = 2 ^ 64 := by norm_num
    have hPA0 : (0:ℝ) ≤ V.PA (g.lo + i) (g.lo + i') g.ih := by
      exact_mod_cast PA_nonneg V _ _ _
    have hA' : |V.Aqk (g.lo + i) (g.lo + i') g.ih| ≤ V.PA (g.lo + i) (g.lo + i') g.ih := by
      exact_mod_cast abs_Aqk_le V _ _ _
    refine ag_lane hPA0 hA' hw0 hw64 hwPA (by exact_mod_cast hPA100) (le_refl _) (by norm_num)
      habF hab hWf ?_ hmul
    have h16 : (2:ℝ) ^ (-16:ℤ) ≤ 2 ^ (-16:ℤ) + 72 / 100 * 0 := by norm_num
    simpa using hwb


/-- With only `useGamma` set, the gate is `2` to the power `γ_j · (i + 1)`, `i` the local position. -/
theorem gate_gamma {r t j : Nat} (hG : d.useG = false) (hGm : d.useGamma = true) :
    V.gate r t j = (2 : ℝ) ^ ((V.gg j).toReal * (((t : ℤ) - (V.rowLo r : ℤ) + 1 : ℤ) : ℝ)) := by
  simp [Vv.gate, Claims.ChunkFwdO.gate, Claims.ChunkFwdO.gam, hG, hGm]

/-- With only `useGamma` set, the weight is `2` to the power `γ_j · (t - s)`. -/
theorem wgt_gamma {r t s j : Nat} (hG : d.useG = false) (hGm : d.useGamma = true) :
    V.wgt r t s j = (2 : ℝ) ^ ((V.gg j).toReal * (((t : ℤ) - (s : ℤ) : ℤ) : ℝ)) := by
  simp [Vv.wgt, Claims.ChunkFwdO.wgt, Claims.ChunkFwdO.gam, hG, hGm]

/-- A rounded `γ·n` stays below `65` when `γ·n ≤ 64`. -/
theorem x_le_65 {x r : ℝ} (hx : x ≤ 64)
    (hr : |r - x| ≤ 2 ^ (-24 : ℤ) * |x| + 2 ^ (-150 : ℤ)) : r ≤ 65 := by
  have := r_le_65 (gt := x) (gs := 0) (r := r) (by simpa using hx) (by simpa using hr)
  exact this

/-- `γ·n ≤ 64` for `γ ≤ 1`, `0 ≤ n ≤ 64`. -/
theorem gn_le {γ n : ℝ} (hγ1 : γ ≤ 1) (hn0 : 0 ≤ n) (hn : n ≤ 64) : γ * n ≤ 64 := by
  nlinarith [mul_nonneg (sub_nonneg.2 hγ1) hn0]

/-- `|γ·n| ≤ 4096`. -/
theorem gn_abs {γ n : ℝ} (hγ : |γ| ≤ 64) (hn0 : 0 ≤ n) (hn : n ≤ 64) : |γ * n| ≤ 4096 := by
  rw [abs_mul, abs_of_nonneg hn0]
  nlinarith [abs_nonneg γ]

/-- A rounded `γ·n` is below `2^13` in magnitude. -/
theorem bg_abs {γ n bg : ℝ} (hγ : |γ| ≤ 64) (hn0 : 0 ≤ n) (hn : n ≤ 64)
    (hbg : |bg - γ * n| ≤ 2 ^ (-24 : ℤ) * |γ * n| + 2 ^ (-150 : ℤ)) : |bg| ≤ 2 ^ 13 := by
  have h1 := gn_abs hγ hn0 hn
  have h2 : (2:ℝ) ^ (-24 : ℤ) ≤ 1 / 1000 := by norm_num
  have h3 : (2:ℝ) ^ (-150 : ℤ) ≤ 1 / 100 := by norm_num
  have h4 := abs_sub_abs_le_abs_sub bg (γ * n)
  have h5 := mul_le_mul_of_nonneg_right h2 (abs_nonneg (γ * n))
  generalize (2:ℝ) ^ (-24 : ℤ) = A at *
  generalize (2:ℝ) ^ (-150 : ℤ) = B at *
  generalize |γ * n| = x at *
  have : |bg| ≤ 4200 := by nlinarith
  linarith

/-- The fused difference of two gate exponents stays below `65`. -/
theorem gam_dd_le {γ n n' bi bj r : ℝ} (hγ : |γ| ≤ 64) (hγ1 : γ ≤ 1) (hn' : 1 ≤ n')
    (hnn : n' ≤ n) (hn : n ≤ 64)
    (hbi : |bi - γ * n| ≤ 2 ^ (-24 : ℤ) * |γ * n| + 2 ^ (-150 : ℤ))
    (hbj : |bj - γ * n'| ≤ 2 ^ (-24 : ℤ) * |γ * n'| + 2 ^ (-150 : ℤ))
    (hr : |r - (bi + -bj)| ≤ 3 * 2 ^ (-24 : ℤ) * (|bi| + |-bj|) + 4 * 2 ^ (-150 : ℤ)) : r ≤ 65 := by
  have hbi' := bg_abs hγ (by linarith) hn hbi
  have hbj' := bg_abs hγ (by linarith) (by linarith) hbj
  have h1 := gn_abs hγ (by linarith) hn
  have h1' := gn_abs hγ (by linarith) (by linarith : n' ≤ 64)
  have h6 : γ * (n - n') ≤ 63 := by
    nlinarith [mul_nonneg (sub_nonneg.2 hγ1) (sub_nonneg.2 hnn)]
  have h2 : (2:ℝ) ^ (-24 : ℤ) ≤ 1 / 10000000 := by norm_num
  have h3 : (2:ℝ) ^ (-150 : ℤ) ≤ 1 / 10000000 := by norm_num
  rw [abs_neg] at hr
  have e1 := (abs_le.mp hbi).2
  have e2 := (abs_le.mp hbj).1
  have e3 := (abs_le.mp hr).2
  have m1 := mul_le_mul_of_nonneg_right h2 (abs_nonneg (γ * n))
  have m2 := mul_le_mul_of_nonneg_right h2 (abs_nonneg (γ * n'))
  have m3 : (2:ℝ) ^ (-24 : ℤ) * (|bi| + |bj|) ≤ 1 / 10000000 * (2 ^ 13 + 2 ^ 13) :=
    mul_le_mul h2 (by linarith) (by positivity) (by norm_num)
  generalize (2:ℝ) ^ (-24 : ℤ) = A at *
  generalize (2:ℝ) ^ (-150 : ℤ) = B at *
  nlinarith


/-- The exponent facts of the `g_gamma` gate. -/
theorem gam_row (hGm : d.useGamma = true) {t j : Nat} (hr : RowIn V r t j) :
    (V.gg j).isFinite = true ∧ |(V.gg j).toReal| ≤ 64 ∧ (V.gg j).toReal ≤ 1 :=
  hr.2.2.1 hGm


/-- **What the `USE_G_GAMMA` block leaves** (lines 166–170): from the results of its statements, as
the walk of the generated code produces them (`γ = g_gamma[i_h]` loaded, `nf = 1, …, 64`,
`bg = γ · nf`, `Gh = 2^bg`, `bo' = bo * Gh`, `dd = bg[:, None] - bg[None, :]` (fusable), `Wh = 2^dd`,
`bA' = bA * Wh`), `b_o` and `b_A` follow the gated terms. -/
theorem gateGamma_post {P : Platform} (hP : Device P) (hd : d.ok) (hg : Geo.Ok V g r)
    (hGm : d.useGamma = true)
    {bo : Tensor [BT, d.bk] F32} {bA : Tensor [BT, BT] F32}
    (hO : OInv V g r (nK d) bo) (hA : AInv V g (nK d) bA)
    {nf : Tensor [BT] F32} (hnf : ∀ i : Fin BT, (nf.get1 i).isFinite = true ∧
      (nf.get1 i).toRat = ((i : Nat) + 1 : ℚ))
    {bg : Tensor [BT] F32}
    (hbg : ∀ i : Fin BT, FloatV.NaNEq (FloatV.mul (V.gg g.ih) (nf.get1 i)) (bg.get1 i))
    {Gh : Tensor [BT] F32} (hGh : ∀ i : Fin BT, P.math .exp2 .binary32 (bg.get1 i) (Gh.get1 i))
    {bo' : Tensor [BT, d.bk] F32}
    (hbo' : ∀ (i : Fin BT) (c : Fin d.bk),
      FloatV.NaNEq (FloatV.mul (bo.get2 i c) (Gh.get1 i)) (bo'.get2 i c))
    {fusion : Bool} {dd : Tensor [BT, BT] F32}
    (hdd : ∀ i i' : Fin BT, AddRel fusion (bg.get1 i) (FloatV.neg (bg.get1 i')) (dd.get2 i i'))
    {Wh : Tensor [BT, BT] F32}
    (hWh : ∀ i i' : Fin BT, P.math .exp2 .binary32 (dd.get2 i i') (Wh.get2 i i'))
    {bA' : Tensor [BT, BT] F32}
    (hbA' : ∀ i i' : Fin BT, FloatV.NaNEq (FloatV.mul (bA.get2 i i') (Wh.get2 i i')) (bA'.get2 i i')) :
    OGate V g r bo' ∧ AGate V g r bA' := by
  have hG' : d.useG = false := by
    have := hd.one_gate
    cases h : d.useG
    · rfl
    · exact absurd ⟨h, hGm⟩ this
  -- the exponent of row `i`
  have hbgrow : ∀ i : Fin BT, (V.gg g.ih).isFinite = true ∧ |(V.gg g.ih).toReal| ≤ 64 ∧
      (V.gg g.ih).toReal ≤ 1 →
      (bg.get1 i).isFinite = true ∧
      |(bg.get1 i).toReal - (V.gg g.ih).toReal * ((i : ℝ) + 1)| ≤
        2 ^ (-24 : ℤ) * |(V.gg g.ih).toReal * ((i : ℝ) + 1)| + 2 ^ (-150 : ℤ) := by
    intro i ⟨hγF, hγ64, hγ1⟩
    obtain ⟨hnF, hnv⟩ := hnf i
    have hnr : (nf.get1 i).toReal = (i : ℝ) + 1 := by
      unfold FloatV.toReal; rw [hnv]; push_cast; rfl
    have hn64 : (i : ℝ) + 1 ≤ 64 := by
      have := i.isLt; simp only [BT] at this; have : (i : ℝ) + 1 ≤ 64 := by exact_mod_cast this
      exact this
    have hn0 : (0 : ℝ) ≤ (i : ℝ) := Nat.cast_nonneg _
    have hγR : (V.gg g.ih).toReal = (V.gg g.ih).toReal := rfl
    have hmax : |(V.gg g.ih).toReal * (nf.get1 i).toReal| ≤ 2 ^ 105 := by
      rw [hγR, hnr, abs_mul]
      have := abs_nonneg (V.gg g.ih).toReal
      rw [abs_of_nonneg (by linarith : (0:ℝ) ≤ (i:ℝ) + 1)]
      nlinarith [(by norm_num : (64:ℝ) * 64 ≤ 2 ^ 105)]
    have := (hbg i).mul_err_f32 hγF hnF (hmax.trans (by norm_num))
    rw [hγR, hnr] at this
    exact this
  have hn_bd : ∀ i : Fin BT, (0:ℝ) ≤ (i:ℝ) + 1 ∧ (i:ℝ) + 1 ≤ 64 := by
    intro i
    have := i.isLt; simp only [BT] at this
    exact ⟨by positivity, by exact_mod_cast this⟩
  have hΓdef : V.gamErr g.ih = 2 ^ (-15 : ℤ) * |(V.gg g.ih).toReal| := by
    simp only [Vv.gamErr, Claims.ChunkFwdO.gamErr, Claims.ChunkFwdO.gam, hGm, ↓reduceIte]; norm_num
  have hexp : ∀ (i : Fin BT), (V.gg g.ih).toReal *
      (((g.lo + (i : Nat) : ℤ) - (V.rowLo r : ℤ) + 1 : ℤ) : ℝ) = (V.gg g.ih).toReal * ((i : ℝ) + 1) := by
    intro i
    rw [hg.lo_eq]; push_cast; ring
  refine ⟨?_, ?_⟩
  · intro i c hrow hcol hin
    have hr := hin.rowIn
    have hγ := gam_row hGm hr
    obtain ⟨hγF, hγ64, hγ1⟩ := hγ
    obtain ⟨hbgF, hbgb⟩ := hbgrow i ⟨hγF, hγ64, hγ1⟩
    obtain ⟨hn0, hn64⟩ := hn_bd i
    have hle65 := x_le_65 (gn_le hγ1 hn0 hn64) hbgb
    obtain ⟨hGf, hGb⟩ := hP.exp2F32.apply_le127 (hGh i) hbgF (le_trans hle65 (by norm_num))
    have hi0 : (0:ℝ) ≤ (i:ℝ) := Nat.cast_nonneg _
    obtain ⟨-, hGb'⟩ := gam_G_num hγ64 hγ1 (by linarith) hn64 hbgb hGb
    obtain ⟨hobF, hob⟩ := oinv_cD hd hO hrow hcol hin.okO
    have hmul := hbo' i c
    have hgate : V.gate r (g.lo + i) g.ih = (2:ℝ) ^ ((V.gg g.ih).toReal * ((i : ℝ) + 1)) := by
      rw [gate_gamma hG' hGm, hg.lo_eq]; push_cast; ring_nf
    have hGP : V.gate r (g.lo + i) g.ih * V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) ≤ 2 ^ 100 :=
      hin.gPQS_le
    have hP100 : V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) ≤ 2 ^ 100 := by
      exact hin.PQS_le
    have hG0 : (0:ℝ) ≤ V.gate r (g.lo + i) g.ih := by rw [hgate]; positivity
    have hG64 : V.gate r (g.lo + i) g.ih ≤ 2 ^ 64 := by
      rw [hgate]
      calc _ ≤ (2:ℝ) ^ ((64:ℕ):ℝ) :=
            Real.rpow_le_rpow_of_exponent_le (by norm_num) (by push_cast; exact gn_le hγ1 hn0 hn64)
        _ = 2 ^ 64 := by norm_num
    have hQ : |V.QS r (g.lo + i) g.ih (g.iv * d.bk + c)| ≤
        V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) := by
      exact_mod_cast abs_QS_le V r (g.lo + i) g.ih (g.iv * d.bk + c)
    have hP0 : (0:ℝ) ≤ V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) := by
      exact_mod_cast PQS_nonneg V r (g.lo + i) g.ih (g.iv * d.bk + c)
    have hΓ0 : 0 ≤ V.gamErr g.ih := by rw [hΓdef]; positivity
    have hΓ9 : V.gamErr g.ih ≤ 2 ^ (-9 : ℤ) := by
      rw [hΓdef]
      have : (2:ℝ) ^ (-15 : ℤ) * 64 = 2 ^ (-9 : ℤ) := by norm_num
      nlinarith [zpow_pos (by norm_num : (0:ℝ) < 2) (-15 : ℤ)]
    refine og_lane hP0 hQ hG0 hG64 hGP hP100 hΓ0 hΓ9 hobF hob hGf ?_ hmul
    rw [hΓdef, hgate]
    simpa using hGb'
  · intro i i' hrow hle hr
    have hrow' : g.rowOk i' := by
      have : (i' : Nat) ≤ i := hle
      unfold Geo.rowOk at *; omega
    have hs1 : V.rowLo r ≤ g.lo + i' := by rw [hg.lo_eq]; omega
    have hs2 : g.lo + i' < g.lo + i + 1 := by have : (i' : Nat) ≤ i := hle; omega
    have hγ := gam_row hGm hr
    obtain ⟨hγF, hγ64, hγ1⟩ := hγ
    obtain ⟨hbiF, hbi⟩ := hbgrow i ⟨hγF, hγ64, hγ1⟩
    obtain ⟨hbjF, hbj⟩ := hbgrow i' ⟨hγF, hγ64, hγ1⟩
    obtain ⟨hn0, hn64⟩ := hn_bd i
    obtain ⟨hn0', hn64'⟩ := hn_bd i'
    have hi0 : (0:ℝ) ≤ (i:ℝ) := Nat.cast_nonneg _
    have hi'0 : (0:ℝ) ≤ (i':ℝ) := Nat.cast_nonneg _
    have hi'i : (i' : ℝ) ≤ i := by exact_mod_cast hle
    have hbi_abs := bg_abs hγ64 hn0 hn64 hbi
    have hbj_abs := bg_abs hγ64 hn0' hn64' hbj
    have hdd' : AddRel fusion (bg.get1 i) (FloatV.neg (bg.get1 i')) (dd.get2 i i') :=
      hdd i i'
    have hnegF : (FloatV.neg (bg.get1 i')).isFinite = true := by rw [FloatV.isFinite_neg]; exact hbjF
    have hnegR : (FloatV.neg (bg.get1 i')).toReal = -(bg.get1 i').toReal := FloatV.toReal_neg _
    obtain ⟨hddF, hddb⟩ := addc32_lane hbiF hnegF (by
      rw [hnegR, abs_neg]; linarith [(by norm_num : (2:ℝ) ^ 13 + 2 ^ 13 ≤ 2 ^ 105)]) hdd'
    rw [hnegR] at hddb
    have h65 := gam_dd_le hγ64 hγ1 (by linarith : (1:ℝ) ≤ (i':ℝ) + 1) (by linarith)
      hn64 hbi hbj hddb
    obtain ⟨hWf, hWb⟩ := hP.exp2F32.apply_le127 (hWh i i') hddF (by linarith)
    obtain ⟨-, hwb⟩ := gam_w_num hγ64 hγ1 (by linarith : (1:ℝ) ≤ (i':ℝ) + 1) (by linarith) hn64
      hbi hbj hddb hWb
    obtain ⟨habF, hab⟩ := ainv_cD hd hA hrow hle (hr.okA hs1 hs2)
    have hmul := hbA' i i'
    have hw : V.wgt r (g.lo + i) (g.lo + i') g.ih =
        (2:ℝ) ^ ((V.gg g.ih).toReal * (((i:ℝ) + 1) - ((i':ℝ) + 1))) := by
      rw [wgt_gamma hG' hGm]; push_cast; ring_nf
    obtain ⟨hPA100, hwPA⟩ := hr.2.2.2.2 _ hs1 hs2
    have hΓ0 : 0 ≤ V.gamErr g.ih := by rw [hΓdef]; positivity
    have hΓ9 : V.gamErr g.ih ≤ 2 ^ (-9 : ℤ) := by
      rw [hΓdef]
      have : (2:ℝ) ^ (-15 : ℤ) * 64 = 2 ^ (-9 : ℤ) := by norm_num
      nlinarith [zpow_pos (by norm_num : (0:ℝ) < 2) (-15 : ℤ)]
    have hw0 : (0:ℝ) ≤ V.wgt r (g.lo + i) (g.lo + i') g.ih := by rw [hw]; positivity
    have hw64 : V.wgt r (g.lo + i) (g.lo + i') g.ih ≤ 2 ^ 64 := by
      rw [hw]
      have hd64 : (V.gg g.ih).toReal * (((i:ℝ) + 1) - ((i':ℝ) + 1)) ≤ 64 :=
        gn_le hγ1 (by linarith) (by linarith)
      calc _ ≤ (2:ℝ) ^ ((64:ℕ):ℝ) :=
            Real.rpow_le_rpow_of_exponent_le (by norm_num) (by push_cast; exact hd64)
        _ = 2 ^ 64 := by norm_num
    have hPA0 : (0:ℝ) ≤ V.PA (g.lo + i) (g.lo + i') g.ih := by
      exact_mod_cast PA_nonneg V _ _ _
    have hA' : |V.Aqk (g.lo + i) (g.lo + i') g.ih| ≤ V.PA (g.lo + i) (g.lo + i') g.ih := by
      exact_mod_cast abs_Aqk_le V _ _ _
    refine ag_lane hPA0 hA' hw0 hw64 hwPA (by exact_mod_cast hPA100) hΓ0 hΓ9 habF hab hWf ?_ hmul
    rw [hΓdef, hw]
    have : (i:ℝ) + 1 - ((i':ℝ) + 1) = (i:ℝ) + 1 - ((i':ℝ) + 1) := rfl
    simpa using hwb


/-- **Neither gate** (no `g`, no `g_gamma`): the loop's results are the gated terms (the gate is `1`). -/
theorem gateNone_post (hd : d.ok) (hg : Geo.Ok V g r) (hG' : d.useG = false)
    (hGm' : d.useGamma = false)
    {bo : Tensor [BT, d.bk] F32} {bA : Tensor [BT, BT] F32}
    (hO : OInv V g r (nK d) bo) (hA : AInv V g (nK d) bA) :
    OGate V g r bo ∧ AGate V g r bA := by
  refine ⟨?_, ?_⟩
  · intro i c hrow hcol hin
    obtain ⟨hf, hb⟩ := oinv_cD hd hO hrow hcol hin.okO
    have hP0 : (0:ℝ) ≤ V.PQS r (g.lo + i) g.ih (g.iv * d.bk + c) := by
      exact_mod_cast PQS_nonneg V _ _ _ _
    have h1 : V.gate r (g.lo + i) g.ih = 1 := by simp [Vv.gate, Claims.ChunkFwdO.gate, hG', hGm']
    rw [h1, gamErr_zero hGm']
    exact ⟨hf, gate_o_none hP0 le_rfl hb⟩
  · intro i i' hrow hle hr
    have hs1 : V.rowLo r ≤ g.lo + i' := by rw [hg.lo_eq]; omega
    have hs2 : g.lo + i' < g.lo + i + 1 := by have : (i' : Nat) ≤ i := hle; omega
    obtain ⟨hf, hb⟩ := ainv_cD hd hA hrow hle (hr.okA hs1 hs2)
    have hP0 : (0:ℝ) ≤ V.PA (g.lo + i) (g.lo + i') g.ih := by
      exact_mod_cast PA_nonneg V _ _ _
    have h1 : V.wgt r (g.lo + i) (g.lo + i') g.ih = 1 := by simp [Vv.wgt, Claims.ChunkFwdO.wgt, hG', hGm']
    rw [h1, gamErr_zero hGm']
    exact ⟨hf, gate_a_none hP0 le_rfl hb⟩


end Claims.ChunkFwdO
