import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

The conditions bound the `int32` row offset `i_b * stride_b` of `b` but not `i_b * stride_a` of
`a`. Counterexample: `batch = 3`, one head, `stride_a = 2^30` (an `int32` argument), `a` of
`2^31 + 1` elements. Program `(2, 0, 0)` computes `2 * 2^30` in `int32`, which wraps to `-2^31`;
its enabled lane 0 then loads `a`'s element `-2^31`, at the negative address `2^20 - 2^32`:
undefined behaviour. Before it the program takes one step, the load of `A_log` (valid).
-/

namespace Claims.GdnGatingV2

open TVA

/-- A memory in which every byte is present (and `0`). -/
def zeroMem : Mem := fun _ => some 0

theorem readBytes_zeroMem : ∀ (n : Nat) (a : Int),
    zeroMem.readBytes a n = some (List.replicate n 0) := by
  intro n
  induction n with
  | zero => intro a; rfl
  | succ n ih =>
    intro a
    show (match zeroMem a, zeroMem.readBytes (a + 1) n with
      | some b, some bs => some (b :: bs)
      | _, _ => none) = _
    rw [ih (a + 1)]
    rfl

theorem zeroMem_read {d : DType} {a : Int} (h : Mem.Aligned d a) :
    zeroMem.read d a = some (DType.ofBits d 0) := by
  simp only [Mem.read, h, ↓reduceIte, readBytes_zeroMem, Option.map_some]
  have hlv : ∀ n : Nat, Bytes.leValue (List.replicate n 0) = 0 := by
    intro n
    induction n with
    | zero => rfl
    | succ n ih => simp only [List.replicate, Bytes.leValue, ih]; norm_num
  rw [hlv]

theorem valid_zeroMem {d : DType} (b : Buf d) (h0 : 0 ≤ b.base)
    (h1 : b.base + b.len * d.bytes ≤ 2 ^ 64) (h2 : b.base % d.bytes = 0) : b.Valid zeroMem :=
  ⟨h0, h1, h2, fun _ _ => by simp [zeroMem]⟩

theorem maxVal_ge : (2 : ℝ) ≤ (Format.binary32.maxVal : ℝ) := by
  have : (2 : ℚ) ≤ Format.binary32.maxVal := by decide +kernel
  exact_mod_cast this

theorem zero_f32 : (DType.ofBits .f32 0 : F32).isFinite = true ∧
    (DType.ofBits .f32 0 : F32).toReal = 0 := by
  refine ⟨by decide, ?_⟩
  have : (DType.ofBits .f32 0 : F32).toRat = 0 := by decide +kernel
  simp [FloatV.toReal, this]

theorem zero_bf16 : (DType.ofBits .bf16 0 : BF16).isFinite = true ∧
    (DType.ofBits .bf16 0 : BF16).toReal = 0 := by
  refine ⟨by decide, ?_⟩
  have : (DType.ofBits .bf16 0 : BF16).toRat = 0 := by decide +kernel
  simp [FloatV.toReal, this]

/-- `ExpRoom` at `0`. -/
theorem expRoom_zero (d : Inst) : ExpRoom d 0 := by
  unfold ExpRoom
  rw [Real.exp_zero, abs_zero]
  refine le_trans ?_ maxVal_ge
  norm_num

/-- The counterexample: 3 tokens, 1 head, `a` with row stride `2^30`. -/
def bad : Inst where
  batch := 3
  H := 1
  stride_a := 2 ^ 30
  stride_b := 1
  A_log := ⟨2 ^ 36, 1⟩
  dt_bias := ⟨2 ^ 36 + 2 ^ 10, 1⟩
  a := ⟨2 ^ 20, 2 ^ 31 + 1⟩
  b := ⟨2 ^ 37, 3⟩
  g := ⟨2 ^ 38, 3⟩
  bout := ⟨2 ^ 39, 3⟩

theorem bad_ok : bad.ok where
  stride_a_int32 := by norm_num [bad]
  stride_b_int32 := by norm_num [bad]
  batch_ctx := by norm_num [bad]
  flat_le := by norm_num [bad]
  brow_le := by norm_num [bad]
  translated := by norm_num [bad, Translated.Claims.GdnGatingV2.fused_gdn_gating_kernel_ok, Translated.Claims.GdnGatingV2.gen_fused_gdn_gating_kernel_ok] <;> dsimp only [bad] <;> norm_num [Translated.Claims.GdnGatingV2.fused_gdn_gating_kernel_ok, Translated.Claims.GdnGatingV2.gen_fused_gdn_gating_kernel_ok]
  A_log_fits := by intros; simp only [A_logIdx, bad] at *; omega
  a_fits := by intros; simp only [aIdx, bad] at *; omega
  b_fits := by intros; simp only [bIdx, bad] at *; omega
  dt_bias_fits := by intros; simp only [dt_biasIdx, bad] at *; omega
  g_fits := by intros; simp only [gIdx, bad] at *; omega
  bout_fits := by intros; simp only [boutIdx, bad] at *; omega
  g_A_log_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [gIdx, bad] at *; omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [A_logIdx, bad] at *; omega)
  g_a_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [gIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [aIdx, bad] at *; omega)
  g_b_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [gIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [bIdx, bad] at *; omega)
  g_dt_bias_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [gIdx, bad] at *; omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [dt_biasIdx, bad] at *; omega)
  g_bout_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [gIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [boutIdx, bad] at *; omega)
  bout_A_log_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [boutIdx, bad] at *; omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [A_logIdx, bad] at *; omega)
  bout_a_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [boutIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [aIdx, bad] at *; omega)
  bout_b_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [boutIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [bIdx, bad] at *; omega)
  bout_dt_bias_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [boutIdx, bad] at *; omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [dt_biasIdx, bad] at *; omega)
  grid_x := by norm_num [bad]
  grid_y := by norm_num [bad]
  grid_size := by norm_num [bad]
  grid_z := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    all_goals exact tritonOk_of (by decide) (by decide)

theorem bad_pre : Pre bad zeroMem := by
  have bf : DType.bytes DType.bf16 = 2 := rfl
  have b4 : DType.bytes DType.f32 = 4 := rfl
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, fun _ => DType.ofBits .f32 0, fun _ _ => DType.ofBits .bf16 0,
    fun _ => DType.ofBits .bf16 0, fun _ _ => DType.ofBits .bf16 0, ?_, ?_, ?_, ?_, ?_⟩
  all_goals try (apply valid_zeroMem <;> simp only [bad, bf, b4] <;> norm_num)
  · intro i hi
    simp only [bad, A_logIdx] at hi ⊢
    exact zeroMem_read ⟨by simp only [Buf.ptr_addr, b4]; omega, by simp only [Buf.ptr_addr, b4]; omega,
      by simp only [Buf.ptr_addr, b4]; omega⟩
  · intro i h hi hh
    simp only [bad, aIdx] at hi hh ⊢
    exact zeroMem_read ⟨by simp only [Buf.ptr_addr, bf]; push_cast; omega,
      by simp only [Buf.ptr_addr, bf]; push_cast; omega, by simp only [Buf.ptr_addr, bf]; push_cast; omega⟩
  · intro i hi
    simp only [bad, dt_biasIdx] at hi ⊢
    exact zeroMem_read ⟨by simp only [Buf.ptr_addr, bf]; omega, by simp only [Buf.ptr_addr, bf]; omega,
      by simp only [Buf.ptr_addr, bf]; omega⟩
  · intro i h hi hh
    simp only [bad, bIdx] at hi hh ⊢
    exact zeroMem_read ⟨by simp only [Buf.ptr_addr, bf]; push_cast; omega,
      by simp only [Buf.ptr_addr, bf]; push_cast; omega, by simp only [Buf.ptr_addr, bf]; push_cast; omega⟩
  · refine ⟨fun h hh => ⟨zero_f32.1, zero_f32.1, by rw [zero_f32.2]; exact expRoom_zero _⟩,
      fun i hi h hh => ⟨⟨zero_bf16.1, zero_bf16.1⟩, zero_bf16.1, zero_bf16.1, ?_⟩,
      fun i hi h hh => ⟨zero_bf16.1, zero_bf16.1, by rw [zero_bf16.2, neg_zero]; exact expRoom_zero _⟩⟩
    rw [zero_bf16.2]
    norm_num

theorem reach_snoc {E : Env} {N : Nat} {c₀ : Config N} {tr : List (Fin N × Event)} {m : Mem}
    {ps : Fin N → Prog Unit} {i : Fin N} {p p' : Prog Unit} {e : Event}
    (hr : Reach E c₀ tr ⟨m, Function.update ps i p⟩) (hs : Step E m p (.next m p' e)) :
    Reach E c₀ (tr ++ [(i, e)]) ⟨m, Function.update ps i p'⟩ := by
  have h := Reach.tail hr (LStep.step (c := ⟨m, Function.update ps i p⟩) i
    (by simpa using hs))
  simpa [Function.update_idem] using h

theorem aligned_of_all {d : DType} {o : Option Int} {a : Int} (h : o = some a)
    (hall : o.all (fun a => decide (Mem.Aligned d a)) = true) : Mem.Aligned d a := by
  subst h; simpa using hall

theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) zeroMem .ub := by
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) zeroMem) []
      ⟨zeroMem, Function.update (Config.start (model bad) (launch bad) zeroMem).progs
        ⟨2, by decide⟩ ((Config.start (model bad) (launch bad) zeroMem).progs ⟨2, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := reach_snoc r0 (Step.load (Tensor.full (DType.ofBits .f32 0)) (by
    intro i a h
    rw [Tensor.get_full]
    refine zeroMem_read (aligned_of_all h ?_)
    clear h
    revert i
    decide))
  refine ⟨_, _, r1, ⟨2, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact Step.loadUB ⟨((0 : Fin 8), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok zeroMem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

end Claims.GdnGatingV2
