import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

The conditions bound `K ≤ 2^20` and `D ≤ 2^17` but not their product, and the launch passes
`input.stride(0) = K * D` as an `int32`. Counterexample: `T = 2`, `K = 2^20`, `D = 2^11`
(`K * D = 2^31`), `BLOCK_M = BLOCK_DIM = 1`, `input` at `2^20`. The argument `int32(2^31)` is
`-2^31`; the kernel widens it to `int64` (still `-2^31`). Program `1` (token `1`, column `0`)
advances `input_ptr` by `1 * (-2^31)` elements. Before its first memory access it takes ten silent
steps: the `env` and `pick` of the four `int32 → int64` conversions (the three strides and
`offs_token`), then, in the first trip of the `topk_num` loop (peeled with `forRange_peel`), of the
loop index's conversion and of `other=0.`'s conversion to `bfloat16`. Its first load then has lane
`0` enabled (`1 < 2`, `0 < 2^11`) at the address `2^20 - 2^32 < 0`: undefined behaviour.
-/

namespace Claims.MoeSumReduceV2

open TVA

/-- The counterexample: two tokens of `2^20` rows of `2^11` columns, blocks of one element. -/
def bad : Inst where
  T := 2
  K := 2 ^ 20
  D := 2 ^ 11
  BLOCK_M := 1
  BLOCK_DIM := 1
  routed_scaling_factor := FloatV.ofPat 0x3FF0000000000000
  input := ⟨2 ^ 20, 2 * 2 ^ 31⟩
  output := ⟨2 ^ 40, 2 * 2 ^ 11⟩

/-- `bad` is covered: no condition bounds the product `K * D`. -/
theorem bad_ok : bad.ok where
  T_int32 := by norm_num [bad]
  K_int32 := by norm_num [bad]
  D_int32 := by norm_num [bad]
  T_pos := by norm_num [bad]
  K_le := by norm_num [bad]
  D_dim := by norm_num [bad]
  T_ctx := by norm_num [bad]
  translated := by norm_num [bad, Translated.Claims.MoeSumReduceV2.moe_sum_reduce_kernel_ok, Translated.Claims.MoeSumReduceV2.gen_moe_sum_reduce_kernel_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  input_fits := by intros; simp only [inputIdx, bad] at *; omega
  output_fits := by intros; simp only [outputIdx, bad] at *; omega
  output_input_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [outputIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, i2, h0, h1, h2, rfl⟩; simp only [inputIdx, bad] at *; omega)
  grid_x := by norm_num [bad]
  grid_y := by norm_num [bad]
  grid_size := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl
    all_goals exact tritonOk_of (by decide) (by decide)

/-- Every storage of `bad` is valid in `testMem`. -/
theorem bad_pre : Pre bad testMem :=
  ⟨⟨by norm_num [bad], by norm_num [bad, DType.bytes], by norm_num [bad, DType.bytes],
      fun _ _ => by simp [testMem]⟩,
    ⟨by norm_num [bad], by norm_num [bad, DType.bytes], by norm_num [bad, DType.bytes],
      fun _ _ => by simp [testMem]⟩⟩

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

/-- The `pick` step of a conversion `int32 → int64`: each lane's integer, exactly. -/
theorem step_cvt_i64 {E : Env} {m : Mem} {s : Shape} {β : Type} (x : Tensor s DType.i32.Val)
    (f : Tensor s DType.i64.Val → Prog β) :
    Step E m ((Prog.pick (Site.convert E.P s .i32 .i64 x) Prog.ret).bind f)
      (.next m (f (x.map fun (v : I32) => (IntV.ofInt v.toInt : I64))) .silent) := by
  show Step E m (Prog.pick (Site.convert E.P s .i32 .i64 x) (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.convert E.P s .i32 .i64 x) (k := fun b => (Prog.ret b).bind f)
    (x.map fun (v : I32) => (IntV.ofInt v.toInt : I64)) (fun i => by
    show (x.map fun (v : I32) => (IntV.ofInt v.toInt : I64)).get i = IntV.ofInt (x.get i).toInt
    simp [Tensor.get_map])

/-- The `pick` step of a conversion `float32 → bfloat16`: one rounding of each lane. -/
theorem step_cvt_bf16 {E : Env} {m : Mem} {s : Shape} {β : Type} (x : Tensor s DType.f32.Val)
    (f : Tensor s DType.bf16.Val → Prog β) :
    Step E m ((Prog.pick (Site.convert E.P s .f32 .bf16 x) Prog.ret).bind f)
      (.next m (f (x.map fun v => (FloatV.cvt v : BF16))) .silent) := by
  show Step E m (Prog.pick (Site.convert E.P s .f32 .bf16 x) (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.convert E.P s .f32 .bf16 x) (k := fun b => (Prog.ret b).bind f)
    (x.map fun (v : F32) => (FloatV.cvt v : BF16)) (fun i => by
    show FloatRel E.P .binary32 .bfloat16 (x.get i) (FloatV.cvt (x.get i))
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
    Outcomes ((launch bad).env P) (model bad) (launch bad) testMem .ub := by
  have hpeel := forRange_peel (IntV.ofInt 0 : I32) (IntV.ofNat bad.K : I32) (IntV.ofInt 1 : I32) (2 ^ 20 - 1)
    (by decide) (by decide) (σ := Tensor [bad.BLOCK_M, bad.BLOCK_DIM] F32)
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) testMem) []
      ⟨testMem, Function.update (Config.start (model bad) (launch bad) testMem).progs
        ⟨1, by decide⟩ ((Config.start (model bad) (launch bad) testMem).progs ⟨1, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := reach_snoc r0 (step_of_eq (by
    simp only [Config.start, model, Translated.Claims.MoeSumReduceV2.moe_sum_reduce_kernel,
      Translated.Claims.MoeSumReduceV2.gen_moe_sum_reduce_kernel,
      Translated.Claims.MoeSumReduceV2.gen_moe_sum_reduce_kernel_L89, Prog.bind_eq, hpeel,
      Prog.bind_assoc]
    rfl) (step_cvt_env _ _))
  have r2 := reach_snoc r1 (step_cvt_i64 _ _)
  have r3 := reach_snoc r2 (step_cvt_env _ _)
  have r4 := reach_snoc r3 (step_cvt_i64 _ _)
  have r5 := reach_snoc r4 (step_cvt_env _ _)
  have r6 := reach_snoc r5 (step_cvt_i64 _ _)
  have r7 := reach_snoc r6 (step_cvt_env _ _)
  have r8 := reach_snoc r7 (step_cvt_i64 _ _)
  have r9 := reach_snoc r8 (step_cvt_env _ _)
  have r10 := reach_snoc r9 (step_cvt_i64 _ _)
  have r11 := reach_snoc r10 (step_cvt_env _ _)
  have r12 := reach_snoc r11 (step_cvt_bf16 _ _)
  refine ⟨_, _, r12, ⟨1, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact step_load_ub _ _ _ _ ⟨((0 : Fin 1), (0 : Fin 1), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute_hand : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok testMem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

theorem refute : ¬ claim.Holds := refute_hand

end Claims.MoeSumReduceV2
