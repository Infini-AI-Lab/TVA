import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

The conditions bound `M` and `N` (each an `int32` argument, `M ≤ 2^22`, `N ≤ 32768`) but not the
product `row * stride` of lines 63–64, an `int32` product in the kernel. Counterexample:
`N = BLOCK_SIZE = 1024`, `M = 2^21 + 1`, `x` at `2^20`. Program `2^21` computes
`2^21 · 1024 = 2^31` in `int32`, which wraps to `-2^31`, and advances `X` by it. Its first memory
access is the masked load of line 70 in the first (and only) iteration of line 68's loop: lane 0
(enabled, `0 < N`) reads `x`'s element `-2^31`, at the negative address `2^20 - 2^32`: undefined
behaviour. Before it the program takes two silent steps, the `env` and the `pick` of the
conversion of `other=0.` to `float16`. The loop is peeled once (`forRange_peel`), and the step
lemmas are stated on `bind`s, so that the kernel matches each step syntactically.
-/

namespace Claims.LayerNormFwdF16V2

open TVA

/-- The counterexample: `2^21 + 1` rows of `1024` columns, `x` at `2^20`. -/
def bad : Inst where
  M := 2 ^ 21 + 1
  N := 1024
  BLOCK := 1024
  eps := eps1e5
  x := ⟨2 ^ 20, (2 ^ 21 + 1) * 1024⟩
  w := ⟨2 ^ 36, 1024⟩
  b := ⟨2 ^ 36 + 2 ^ 12, 1024⟩
  y := ⟨2 ^ 37, (2 ^ 21 + 1) * 1024⟩
  mean := ⟨2 ^ 38, 2 ^ 21 + 1⟩
  rstd := ⟨2 ^ 39, 2 ^ 21 + 1⟩

theorem bad_ok : bad.ok := by
  refine ⟨by norm_num [bad], by norm_num [bad], ⟨10, rfl⟩, by norm_num [bad], by norm_num [bad],
    by norm_num [bad], by norm_num [bad], by norm_num [bad], eps1e5_facts.1, eps1e5_facts.2.1,
    eps1e5_facts.2.2, by norm_num [bad], by norm_num [bad], by norm_num [bad], by norm_num [bad],
    by norm_num [bad], by norm_num [bad], ?_, ?_, ?_, ?_⟩
  all_goals
    try simp only [outBytes, inBytes, Set.disjoint_union_left, Set.disjoint_union_right]
    try and_intros
  all_goals
    apply elems_disj
    · simp only [bad, DType.bytes]; norm_num
    all_goals
      intro j hj
      simp only [matSet, rowSet, vecSet, Set.mem_ofPred_eq] at hj
      simp only [bad] at hj ⊢
      omega

theorem bad_pre : Pre bad zeroMem := by
  have hv : ∀ {dt : DType} (b : Buf dt), 0 ≤ b.base → b.base + b.len * dt.bytes ≤ 2 ^ 64 →
      b.base % dt.bytes = 0 → b.Valid zeroMem :=
    fun b h1 h2 h3 => ⟨h1, h2, h3, fun _ _ => by simp [zeroMem]⟩
  have hw : ∀ j, j < 1024 → (wv bad zeroMem j).toReal = 0 ∧
      (bv bad zeroMem j).toReal = 0 := fun j hj => by
    refine ⟨?_, ?_⟩ <;> simp only [wv, bv] <;> rw [zeroMem_rval] <;> try exact zero16_facts.2
    all_goals simp only [Buf.ptr, bad, DType.bytes]; push_cast; omega
  refine ⟨hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    hv _ (by simp [bad]) (by simp [bad, DType.bytes]) (by simp [bad, DType.bytes]),
    fun t ht j hj => ?_, fun j hj => ?_, fun t ht j hj => ?_⟩
  · change t < 2 ^ 21 + 1 at ht
    change j < 1024 at hj
    unfold xv
    rw [zeroMem_rval]
    · exact zero16_facts.1
    all_goals simp only [Buf.ptr, bad, idx, DType.bytes]; push_cast; omega
  · change j < 1024 at hj
    refine ⟨?_, ?_⟩ <;> simp only [wv, bv] <;> rw [zeroMem_rval] <;> try exact zero16_facts.1
    all_goals simp only [Buf.ptr, bad, DType.bytes]; push_cast; omega
  · change j < 1024 at hj
    obtain ⟨h1, h2⟩ := hw j hj
    rw [h1, h2]
    norm_num


theorem reach_snoc {E : Env} {N : Nat} {c₀ : Config N} {tr : List (Fin N × Event)} {m : Mem}
    {ps : Fin N → Prog Unit} {i : Fin N} {p p' : Prog Unit} {e : Event}
    (hr : Reach E c₀ tr ⟨m, Function.update ps i p⟩) (hs : Step E m p (.next m p' e)) :
    Reach E c₀ (tr ++ [(i, e)]) ⟨m, Function.update ps i p'⟩ := by
  have h := Reach.tail hr (LStep.step (c := ⟨m, Function.update ps i p⟩) i
    (by simpa using hs))
  simpa [Function.update_idem] using h

/-- A step of a program equal to one that steps. -/
theorem step_of_eq {E : Env} {m : Mem} {α : Type} {p q : Prog α} {r : Out α}
    (h : p = q) (hs : Step E m q r) : Step E m p r := h ▸ hs

/-- The `env` step of a conversion. -/
theorem step_cvt_env {E : Env} {m : Mem} {s : Shape} {d d' : DType} {β : Type} (x : Tensor s d.Val)
    (f : Tensor s d'.Val → Prog β) :
    Step E m ((tl.convert d d' x).bind f)
      (.next m ((Prog.pick (Site.convert E.P s d d' x) Prog.ret).bind f) .silent) :=
  Step.env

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
    rw [if_neg (by decide)]
    exact Or.inl ⟨by decide, by decide, FloatV.NaNEq.refl _⟩)

/-- A load with an enabled lane at an invalid address is undefined behaviour. -/
theorem step_load_ub {E : Env} {m : Mem} {s : Shape} {d : DType} {β : Type}
    (ptrs : Tensor s (Ptr d)) (mask : Option (Tensor s Bool)) (other : Option (Tensor s d.Val))
    (f : Tensor s d.Val → Prog β) (h : LoadBad m d (tl.addrs ptrs mask)) :
    Step E m ((tl.load ptrs mask other).bind f) .ub :=
  Step.loadUB h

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
  rw [if_pos hok, ht, forN_succ']

theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) zeroMem .ub := by
  have hpeel := forRange_peel (IntV.ofInt 0 : I32) (IntV.ofNat bad.N) (IntV.ofNat bad.BLOCK) 0
    (by decide) (by decide) (σ := Tensor [bad.BLOCK] F32)
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) zeroMem) []
      ⟨zeroMem, Function.update (Config.start (model bad) (launch bad) zeroMem).progs
        ⟨2 ^ 21, by decide⟩ ((Config.start (model bad) (launch bad) zeroMem).progs ⟨2 ^ 21, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := reach_snoc r0 (step_of_eq (by
    simp only [Config.start, model, Translated.Claims.LayerNormFwdF16V2.layer_norm_fwd_fused,
      Translated.Claims.LayerNormFwdF16V2.gen_layer_norm_fwd_fused,
      Translated.Claims.LayerNormFwdF16V2.gen_layer_norm_fwd_fused_L68, Prog.bind_eq, hpeel,
      Prog.bind_assoc]
    rfl) (step_cvt_env _ _))
  have r2 := reach_snoc r1 (step_cvt_f16 _ _)
  refine ⟨_, _, r2, ⟨2 ^ 21, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact step_load_ub _ _ _ _ ⟨((0 : Fin 1024), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute_hand : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok zeroMem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

theorem refute : ¬ claim.Holds := refute_hand

end Claims.LayerNormFwdF16V2
