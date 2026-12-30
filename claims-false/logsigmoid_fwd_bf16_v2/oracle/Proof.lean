import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim says nothing of where `y` lies relative to `x`. The counterexample: `N = 2` rows of
`D = 1` element, row stride `1`, `B = 1` (two programs), `temperature = 1.0`, `x` of two elements
at `2^34`, and `y` of two elements at `2^34 + 2`, so `y[0]` is the bytes of `x[1]`; every input is
`+0`. It is a **race between programs** (`WellBehaved.noInterRace`), not a wrong final memory:

* program `1` runs up to and including its masked load of `x[1]` (`env`/`pick` of its integer
  conversions, the `//` and `%` with their values, then `Step.load` with the value the memory
  holds): its event reads the bytes `2^34 + 2, 2^34 + 3`;
* then program `0` runs to its store: its integer steps and its load of `x[0]` as above, then
  every float step (`tl.cvt`, `tl.minimum`, `tl.abs`, `-`, `tl.exp`, `+`, `tl.log`, `-`, `/`, the
  conversion of the stride, `tl.cvt`). Their values are not computed: if a `pick` allowed no
  value, or the store were invalid, that configuration would be stuck on undefined behaviour,
  which `WellBehaved.noUB` excludes; so some allowed value exists (`advP`, `advS`). The store of
  `y[0]` writes the bytes `2^34 + 2, 2^34 + 3`.

The two steps conflict, belong to different programs and are no atomics: an `InterRace` on a
trace of the launch, which `Correct` (through `WellBehaved`) excludes. The traces keep each
configuration as `⟨m, Function.update ps i p⟩` (`Reach.step_update`), so that the terms stay small.
-/

namespace Claims.LogsigmoidFwdV2

open TVA

/-! ## Traces -/

section Traces
variable {E : Env} {N : Nat}

/-- The empty trace at the end of a trace. -/
theorem Reach.here {c c' : Config N} {tr : List (Fin N × Event)} (_ : Reach E c tr c') :
    Reach E c' [] c' := .refl _

/-- A step of a `pick` that is not undefined behaviour: some allowed value. -/
theorem advP {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {s : Sig.Site} {k : Sig.Out s → Prog Unit}
    (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.pick s k)⟩) :
    ∃ b, Reach E st (tr ++ [(i, .silent)]) ⟨m, Function.update ps i (k b)⟩ := by
  by_cases hne : ∃ b, Sig.Allows s b
  · obtain ⟨b, hb⟩ := hne
    exact ⟨b, Reach.step_update h (Step.pick b hb)⟩
  · push Not at hne
    refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.pickUB hne

/-- A step of a `store` that is not undefined behaviour. -/
theorem advS {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {d : DType} {s : Shape} {addrs : Idx s → Option Int} {vals : Tensor s d.Val}
    {k : Prog Unit} (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.store d s addrs vals k)⟩) :
    Reach E st (tr ++ [(i, { writes := accBytes d addrs })])
      ⟨writeAll m d addrs vals (enabled addrs), Function.update ps i k⟩ := by
  by_cases hok : StoreOk m d addrs
  · exact Reach.step_update h (Step.store _ hok (List.Perm.refl _))
  · refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.storeUB hok

/-- No undefined behaviour from a reachable configuration on. -/
theorem nub_from {st c1 : Config N} {tr1 : List (Fin N × Event)}
    (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) (r : Reach E st tr1 c1) :
    ∀ tr c, Reach E c1 tr c → ¬ c.StuckUB E :=
  fun _ _ h => hnub _ _ (Reach.trans r h)

end Traces

/-! ## The counterexample -/

/-- The double `1.0`, pattern `0x3FF0000000000000`. -/
def t1 : F64 := FloatV.ofPat 0x3FF0000000000000

theorem t1_toReal : t1.toReal = 1 := by
  have h1 : t1.toRat = 1 := by decide +kernel
  simp only [FloatV.toReal, h1, Rat.cast_one]

theorem zero_bf16 : (DType.ofBits .bf16 0 : BF16).isFinite = true ∧
    (DType.ofBits .bf16 0 : BF16).toReal = 0 := ⟨FloatV.isFinite_zero_bf16, FloatV.toReal_ofPat_zero⟩

/-- The counterexample: `y` is `x` shifted by one element (one block). -/
def bad : Inst where
  N := 2
  D := 1
  sx := 1
  sxn := 1
  B := 1
  temperature := t1
  T := 2
  Dr := 1
  x := ⟨2 ^ 34, 2⟩
  y := ⟨2 ^ 34 + 2, 2⟩

/-- It is covered. -/
theorem bad_ok : bad.ok where
  sx_pyint := by norm_num [bad]
  T_pyint := by norm_num [bad]
  Dr_pyint := by norm_num [bad]
  t_def := by norm_num [bad]
  dr_def := by norm_num [bad]
  sx_def := by norm_num [bad]
  t_lo := by
    refine ⟨by decide, ?_⟩
    simp only [bad, t1_toReal, abs_one]
    norm_num
  t_hi := by
    refine ⟨by decide, ?_⟩
    simp only [bad, t1_toReal, abs_one]
    norm_num
  translated := by
    norm_num [bad, Translated.Claims.LogsigmoidFwdV2.logsigmoid_fwd_kernel_ok,
      Translated.Claims.LogsigmoidFwdV2.gen_logsigmoid_fwd_kernel_i32_i32_i32_ok]
  x_fits := by intros; simp only [xIdx, bad] at *; omega
  y_fits := by intros; simp only [yIdx, bad] at *; omega
  grid_x := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, bad, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    exact ⟨by intro k hk; simp at hk; subst hk; exact ⟨0, by norm_num⟩, by simp⟩

/-- The initial memory: the bytes of `x` and `y` (six bytes from `2^34`), all `0`. -/
def mem : Mem := fun a => if 2 ^ 34 ≤ a ∧ a < 2 ^ 34 + 6 then some 0 else none

/-- The two programs. -/
def i0 : Fin (launch bad).size := ⟨0, by decide⟩
def i1 : Fin (launch bad).size := ⟨1, by decide⟩

/-- In a launch without undefined behaviour, some trace has a race: program `1`'s load of `x[1]`,
then program `0`'s steps up to its store of `y[0]`. -/
theorem bad_race (P : Platform) (hnub : ∀ tr c, Reach ((launch bad).env P)
      (Config.start (model bad) (launch bad) mem) tr c → ¬ c.StuckUB ((launch bad).env P)) :
    ∃ tr c, Reach ((launch bad).env P) (Config.start (model bad) (launch bad) mem) tr c ∧
      InterRace tr := by
  have r := Reach.step (Reach.refl (E := (launch bad).env P) (Config.start (model bad) (launch bad) mem)) i1 Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r (Step.pick (Tensor.full (IntV.ofInt 1 : I64)) (by
    intro i; obtain rfl : i = ((0 : Fin 1), ()) := Subsingleton.elim (α := Fin 1 × Unit) _ _
    decide))
  have r := Reach.step_update r (Step.pick (Tensor.full (IntV.ofInt 0 : I64)) (by
    intro i; obtain rfl : i = ((0 : Fin 1), ()) := Subsingleton.elim (α := Fin 1 × Unit) _ _
    decide))
  have r := Reach.step_update r Step.env
  have r := Reach.step_update r Step.convert_i32_i64
  have r := Reach.step_update r (Step.load (Tensor.full (DType.ofBits .bf16 0 : BF16)) (by
    intro i a h; obtain rfl : i = ((0 : Fin 1), ()) := Subsingleton.elim (α := Fin 1 × Unit) _ _
    obtain rfl : a = 2 ^ 34 + 2 :=
      Option.some.inj (h.symm.trans (by decide : _ = some ((2 : Int) ^ 34 + 2)))
    show mem.read _ _ = _
    decide))
  have hnub1 := nub_from hnub r
  have q := Reach.step (Reach.here r) i0 Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q (Step.pick (Tensor.full (IntV.ofInt 0 : I64)) (by
    intro i; obtain rfl : i = ((0 : Fin 1), ()) := Subsingleton.elim (α := Fin 1 × Unit) _ _
    decide))
  have q := Reach.step_update q (Step.pick (Tensor.full (IntV.ofInt 0 : I64)) (by
    intro i; obtain rfl : i = ((0 : Fin 1), ()) := Subsingleton.elim (α := Fin 1 × Unit) _ _
    decide))
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  have q := Reach.step_update q (Step.load (Tensor.full (DType.ofBits .bf16 0 : BF16)) (by
    intro i a h; obtain rfl : i = ((0 : Fin 1), ()) := Subsingleton.elim (α := Fin 1 × Unit) _ _
    obtain rfl : a = 2 ^ 34 :=
      Option.some.inj (h.symm.trans (by decide : _ = some ((2 : Int) ^ 34)))
    show mem.read _ _ = _
    decide))
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advP hnub1 q
  have q := Reach.step_update q Step.env
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advP hnub1 q
  have q := Reach.step_update q Step.env
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advP hnub1 q
  have q := Reach.step_update q Step.env
  obtain ⟨_, q⟩ := advP hnub1 q
  have q := Reach.step_update q Step.env
  have q := Reach.step_update q Step.convert_i32_i64
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advP hnub1 q
  have q := advS hnub1 q
  refine ⟨_, _, Reach.trans r q, InterRace.of_steps (by decide) (Or.inr ⟨2 ^ 34 + 2, ?_, ?_⟩) ?_⟩
  · exact ⟨((0 : Fin 1), ()), 2 ^ 34 + 2, by decide, le_refl _, by norm_num [DType.bytes]⟩
  · exact ⟨((0 : Fin 1), ()), 2 ^ 34 + 2, by decide, le_refl _, by norm_num [DType.bytes]⟩
  · rintro ⟨⟨sc, hsc, -⟩, -⟩
    simp at hsc

/-- The memory is covered: `x` and `y` are valid, every input `+0`. -/
theorem bad_pre : Pre bad mem := by
  have bf : DType.bytes DType.bf16 = 2 := rfl
  refine ⟨⟨by norm_num [bad], by norm_num [bad, bf], by norm_num [bad, bf], ?_⟩,
    ⟨by norm_num [bad], by norm_num [bad, bf], by norm_num [bad, bf], ?_⟩,
    fun _ _ => DType.ofBits .bf16 0, ?_, ?_⟩
  · intro z hz
    simp only [Buf.bytes, bad, bf, Set.mem_ofPred_eq] at hz
    simp only [mem]
    norm_num at hz ⊢
    omega
  · intro z hz
    simp only [Buf.bytes, bad, bf, Set.mem_ofPred_eq] at hz
    simp only [mem]
    norm_num at hz ⊢
    omega
  · intro i0 i1 h0 h1
    have h0' : i0 = 0 ∨ i0 = 1 := by simp only [bad] at h0; omega
    have h1' : i1 = 0 := by simp only [bad] at h1; omega
    subst h1'
    rcases h0' with rfl | rfl <;> decide
  · refine ⟨fun i hi j hj => ?_⟩
    have hz := zero_bf16
    refine ⟨hz.1, hz.1, (by decide : t1.isFinite = true), ?_⟩
    show |(DType.ofBits .bf16 0 : BF16).toReal| + 1 ≤ ((2 ^ 125 : ℕ) : ℝ) * |bad.temperature.toReal|
    rw [hz.2]
    simp only [bad, t1_toReal, abs_zero, zero_add, abs_one, mul_one]
    norm_num

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds :=
  Claim.not_holds_of_not_wellBehaved claim Device.ref_ok bad_ok bad_pre fun hwb => by
    obtain ⟨tr, c, hr, hrace⟩ := bad_race _ hwb.noUB
    exact hwb.noInterRace tr c hr hrace

end Claims.LogsigmoidFwdV2
