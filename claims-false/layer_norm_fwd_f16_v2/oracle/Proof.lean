import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

The conditions bound `M` and `N` (each an `int32` argument, `M ≤ 2^22`, `N ≤ 32768`) but not the
product `row * stride` of lines 63-64, an `int32` product in the kernel. Counterexample:
`N = BLOCK = 1024`, `M = 2^21 + 1`, `x` at `2^20`. Program `2^21` computes
`2^21 * 1024 = 2^31` in `int32`, which wraps to `-2^31`, and advances `X` by it. Its first memory
access is the masked load of line 70 in the first (and only) iteration of line 68's loop: lane 0
(enabled, `0 < N`) reads `x`'s element `-2^31`, at a negative address: undefined behaviour. Before
it the program takes two silent steps, the `env` and the `pick` of the conversion of `other=0.` to
`float16`. The loop is peeled once (`forRange_peel`), and the step lemmas are stated on `bind`s, so
that the kernel matches each step syntactically.
-/

namespace Claims.LayerNormFwdF16V2

open TVA

/-- The counterexample: `2^21 + 1` rows of `1024` columns, each storage at its own address. -/
def bad : Inst where
  M := 2 ^ 21 + 1
  N := 1024
  BLOCK := 1024
  eps := FloatV.ofPat 0x3EE4F8B588E368F1
  x := ⟨2 ^ 20, (2 ^ 21 + 1) * 1024⟩
  w := ⟨2 * 2 ^ 34, 1024⟩
  b := ⟨3 * 2 ^ 34, 1024⟩
  y := ⟨4 * 2 ^ 34, (2 ^ 21 + 1) * 1024⟩
  mean := ⟨5 * 2 ^ 34, 2 ^ 21 + 1⟩
  rstd := ⟨6 * 2 ^ 34, 2 ^ 21 + 1⟩

/-- The value of the double `eps` of `bad`, exactly. -/
theorem bad_eps_toReal : ((FloatV.ofPat 0x3EE4F8B588E368F1 : F64).toReal : ℝ) = (5902958103587057 : ℝ) / 590295810358705651712 := by
  have h : (FloatV.ofPat 0x3EE4F8B588E368F1 : F64).toRat = (5902958103587057 : ℚ) / 590295810358705651712 := by decide +kernel
  rw [FloatV.toReal, h]; norm_num


theorem bad_eps_fin : bad.eps.isFinite = true := by decide

/-- `bad` is covered: no condition rules the product `row * stride` out. -/
theorem bad_ok : bad.ok where
  N_int32 := by norm_num [bad, depth, gam, bad_eps_toReal]
  n_ge := by norm_num [bad, depth, gam, bad_eps_toReal]
  n_le := by norm_num [bad, depth, gam, bad_eps_toReal]
  block_pow2 := by norm_num [bad, depth, gam, bad_eps_toReal] <;> exact pow2_of_lt (by decide)
  n_le_block := by norm_num [bad, depth, gam, bad_eps_toReal]
  block_lt := by norm_num [bad, depth, gam, bad_eps_toReal]
  m_pos := by norm_num [bad, depth, gam, bad_eps_toReal]
  n_dim := by norm_num [bad, depth, gam, bad_eps_toReal]
  m_ctx := by norm_num [bad, depth, gam, bad_eps_toReal]
  eps_range := by norm_num [bad, depth, gam, bad_eps_toReal] <;> decide +kernel
  translated := by norm_num [bad, Translated.Claims.LayerNormFwdF16V2._layer_norm_fwd_fused_ok, Translated.Claims.LayerNormFwdF16V2.gen__layer_norm_fwd_fused_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  x_fits := by intros; simp only [xIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  w_fits := by intros; simp only [wIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  b_fits := by intros; simp only [bIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  y_fits := by intros; simp only [yIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  mean_fits := by intros; simp only [meanIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  rstd_fits := by intros; simp only [rstdIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  y_x_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [yIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [xIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  y_w_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [yIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [wIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  y_b_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [yIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [bIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  y_mean_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [yIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [meanIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  y_rstd_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [yIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [rstdIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  mean_x_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [meanIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [xIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  mean_w_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [meanIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [wIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  mean_b_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [meanIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [bIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  mean_rstd_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [meanIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [rstdIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  rstd_x_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [rstdIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [xIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  rstd_w_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [rstdIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [wIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  rstd_b_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [rstdIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [bIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad, depth, gam, bad_eps_toReal]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    all_goals exact tritonOk_of (by decide) (by decide)

/-- Every aligned `float16` read of `testMem` gives `+0`. -/
theorem oracleMem_read {p : Buf .f16} {i : Nat} (h1 : 0 ≤ (p.ptr (i : Int)).addr)
    (h2 : (p.ptr (i : Int)).addr + 2 ≤ 2 ^ 64) (h3 : (p.ptr (i : Int)).addr % 2 = 0) :
    testMem.read .f16 (p.ptr (i : Int)).addr = some (DType.ofBits .f16 (TVA.Bytes.leValue [0, 0])) := by
  have hb : testMem.readBytes (p.ptr (i : Int)).addr 2 = some [0, 0] := by
    simp [Mem.readBytes, testMem]
  have ha : Mem.Aligned .f16 (p.ptr (i : Int)).addr := ⟨h1, h2, h3⟩
  unfold Mem.read
  rw [show DType.f16.bytes = 2 from rfl]
  simp only [ha, ite_true, hb, Option.map_some]

theorem zero16_facts : (DType.ofBits .f16 (TVA.Bytes.leValue [0, 0]) : F16).isFinite = true ∧
    (DType.ofBits .f16 (TVA.Bytes.leValue [0, 0]) : F16).toReal = 0 :=
  ⟨FloatV.isFinite_zero_f16, FloatV.toReal_ofPat_zero⟩

theorem bad_pre : Pre bad testMem := by
  have hv : ∀ {dt : DType} (b : Buf dt), 0 ≤ b.base → b.base + b.len * dt.bytes ≤ 2 ^ 64 →
      b.base % dt.bytes = 0 → b.Valid testMem :=
    fun b h1 h2 h3 => ⟨h1, h2, h3, fun _ _ => by simp [testMem]⟩
  refine ⟨hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    fun _ _ => DType.ofBits .f16 (TVA.Bytes.leValue [0, 0]), fun _ => DType.ofBits .f16 (TVA.Bytes.leValue [0, 0]),
    fun _ => DType.ofBits .f16 (TVA.Bytes.leValue [0, 0]), ?_, ?_, ?_, ?_⟩
  · intro i0 i1 h0 h1
    change i0 < 2 ^ 21 + 1 at h0
    change i1 < 1024 at h1
    apply oracleMem_read <;> simp only [Buf.ptr, xIdx, bad, DType.bytes] <;> push_cast <;> omega
  · intro i0 h0
    change i0 < 1024 at h0
    apply oracleMem_read <;> simp only [Buf.ptr, wIdx, bad, DType.bytes] <;> push_cast <;> omega
  · intro i0 h0
    change i0 < 1024 at h0
    apply oracleMem_read <;> simp only [Buf.ptr, bIdx, bad, DType.bytes] <;> push_cast <;> omega
  · obtain ⟨hf, hr⟩ := zero16_facts
    refine ⟨fun _ _ _ _ => hf, fun _ _ => ⟨hf, hf⟩, fun t ht => ?_⟩
    intro j hj
    simp [YRoom, wv_ok, bv_ok, zRef_ok, zTol_ok, xR_ok, meanRef_ok, varRef_ok, rstdRef_ok, absMean_ok,
      meanTol_ok, cond_ok, mTerm_ok, rstdTol_ok, gam_ok, bad_eps_fin, hf, hr, wv, bv]

/-- A step of a program equal to one that steps. -/
theorem step_of_eq {E : Env} {m : Mem} {α : Type} {p q : Prog α} {r : Out α}
    (h : p = q) (hs : Step E m q r) : Step E m p r := h ▸ hs

/-- The `pick` step of a conversion `float32 → float16`: one rounding of each lane. -/
theorem step_cvt_f16 {E : Env} {m : Mem} {s : Shape} {β : Type} (x : Tensor s DType.f32.Val)
    (f : Tensor s DType.f16.Val → Prog β) :
    Step E m ((Prog.pick (Site.convert E.P s .f32 .f16 x) Prog.ret).bind f)
      (.next m (f (x.map fun v => (FloatV.cvt v : F16))) .silent) := by
  show Step E m (Prog.pick (Site.convert E.P s .f32 .f16 x) (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.convert E.P s .f32 .f16 x) (k := fun b => (Prog.ret b).bind f)
    (x.map fun (v : F32) => (FloatV.cvt v : F16)) (fun i => by
    show FloatRel E.P .binary32 .binary16 (x.get i) (FloatV.cvt (x.get i))
    unfold FloatRel
    rw [ite_eq_right (by decide)]
    exact Or.inl ⟨by decide, by decide, FloatV.NaNEq.refl _⟩)

theorem forN_succ' {σ : Type} (n : Nat) (body : Nat → σ → Prog σ) (init : σ) :
    tl.forN (n + 1) body init = (body 0 init).bind (fun s => tl.forN n (fun t => body (t + 1)) s) := by
  induction n generalizing init with
  | zero => simp [tl.forN]
  | succ n ih =>
    rw [tl.forN, ih, Prog.bind_assoc]
    rfl

theorem forRange_peel {sg : Bool} {w : Nat} (lo hi step : IntV sg w) (n : Nat)
    (hok : tl.RangeOk lo hi step) (ht : tl.tripCount lo.toInt hi.toInt step.toInt = n + 1)
    {σ : Type} (init : σ) (body : IntV sg w → σ → Prog σ) :
    tl.forRange lo hi step init body =
      (body (IntV.ofInt (lo.toInt + ((0 : Nat) : Int) * step.toInt)) init).bind
        (fun s => tl.forN n (fun t => body (IntV.ofInt (lo.toInt + ((t + 1 : Nat) : Int) * step.toInt))) s) := by
  unfold tl.forRange
  rw [ite_eq_left hok, ht, forN_succ']

theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) testMem .ub := by
  have hpeel := forRange_peel (IntV.ofInt 0 : I32) (IntV.ofNat bad.N) (IntV.ofNat bad.BLOCK) 0
    (by decide) (by decide) (σ := Tensor [bad.BLOCK] F32)
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) testMem) []
      ⟨testMem, Function.update (Config.start (model bad) (launch bad) testMem).progs
        ⟨2 ^ 21, by decide⟩ ((Config.start (model bad) (launch bad) testMem).progs ⟨2 ^ 21, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := Reach.step_update r0 (step_of_eq (by
    simp only [Config.start, model, Translated.Claims.LayerNormFwdF16V2._layer_norm_fwd_fused,
      Translated.Claims.LayerNormFwdF16V2.gen__layer_norm_fwd_fused,
      Translated.Claims.LayerNormFwdF16V2.gen__layer_norm_fwd_fused_L68, Prog.bind_eq, hpeel,
      Prog.bind_assoc]
    rfl) Step.env)
  have r2 := Reach.step_update r1 (step_cvt_f16 _ _)
  refine ⟨_, _, r2, ⟨2 ^ 21, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact Step.loadUB ⟨((0 : Fin 1024), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute : ¬ claim.Holds :=
  Claim.not_holds_of_ub claim Device.ref_ok bad_ok bad_pre (bad_ub _)

end Claims.LayerNormFwdF16V2
