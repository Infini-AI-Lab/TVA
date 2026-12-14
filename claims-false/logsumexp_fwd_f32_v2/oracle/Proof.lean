import Claim
import TVA.Proof

namespace Claims.LogsumexpFwdV2

open TVA

/-! ## Walking one program of a launch -/

section Walk
variable {E : Env} {N : Nat} {st : Config N} {i : Fin N}

/-- Some trace from `st` reaches a state with memory `m` in which program `i` has `p` left. -/
def Walk (E : Env) (st : Config N) (i : Fin N) (m : Mem) (p : Prog Unit) : Prop :=
  ∃ tr c, Reach E st tr c ∧ c.mem = m ∧ c.progs i = p

theorem Walk.start : Walk E st i st.mem (st.progs i) := ⟨[], st, .refl _, rfl, rfl⟩

theorem Walk.step {m m' : Mem} {p p' : Prog Unit} {e : Event} (h : Walk E st i m p)
    (hs : Step E m p (.next m' p' e)) : Walk E st i m' p' := by
  obtain ⟨tr, c, hr, rfl, hp⟩ := h
  refine ⟨_, _, hr.tail (LStep.step i (by rw [hp]; exact hs)), rfl, by simp⟩

theorem Walk.ub {m : Mem} {p : Prog Unit} (h : Walk E st i m p) (hs : Step E m p .ub) :
    ∃ tr c, Reach E st tr c ∧ c.StuckUB E := by
  obtain ⟨tr, c, hr, rfl, hp⟩ := h
  exact ⟨tr, c, hr, i, by rw [hp]; exact hs⟩

end Walk

/-! ## The counterexample -/

/-- One row of one element, one block (`BD = 1`), no scale, and an `x` of no element. -/
def bad : Inst where
  N := 1
  D := 1
  BD := 1
  hasScale := false
  scale := FloatV.ofPat 0
  x := ⟨2 ^ 34, 0⟩
  z := ⟨2 ^ 35, 1⟩

theorem bad_ok : bad.ok where
  d_pos := by decide
  d_lt := by decide
  bd_pow2 := ⟨0, rfl⟩
  bd_le := by decide
  scale_ok := fun h => absurd h (by decide)
  translated := by
    norm_num [bad, Translated.Claims.LogsumexpFwdV2.logsumexp_fwd_kernel_ok,
      Translated.Claims.LogsumexpFwdV2.gen_logsumexp_fwd_kernel_no_hasScale_ok]
  z_fits := by intros; simp only [zIdx, bad] at *; omega
  z_x_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, i1, h0, h1, rfl⟩, hw⟩ ⟨k, ⟨i0', i1', h0', h1', rfl⟩, hw'⟩
    simp only [Buf.ptr, Mem.span, bad, zIdx, xIdx, Set.mem_ofPred_eq, DType.bytes] at hw hw' h0 h1 h0' h1'
    omega
  grid_x := by decide
  grid_y := by decide
  grid_size := by decide
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    exact ⟨fun k hk => ⟨0, by simpa [bad] using hk⟩, by simp [bad]⟩

/-- The initial memory: exactly `z`'s four bytes are present. -/
def mem : Mem := fun a => if 2 ^ 35 ≤ a ∧ a < 2 ^ 35 + 4 then some 0 else none

theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩
  all_goals first
    | (intro w hw
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hw
       simp only [mem]
       split_ifs with h
       · simp
       · omega)
    | norm_num [bad, DType.bytes]

/-- The launch reaches undefined behaviour: program `0` converts its program ids and
`tl.arange` and the constexpr `D` to `int64`, then loads `x[0]`, a byte the launch was not given. -/
theorem bad_ub (P : Platform) : ∃ tr c,
    Reach ((launch bad).env P) (Config.start (model bad) (launch bad) mem) tr c ∧
      c.StuckUB ((launch bad).env P) := by
  have h0 := (Walk.start (E := (launch bad).env P)
    (st := Config.start (model bad) (launch bad) mem) (i := ⟨0, by decide⟩))
  have h1 := h0.step Step.env
  have h2 := h1.step (Step.pick (Tensor.scalar (IntV.ofInt 0)) (by intro _; rfl))
  have h3 := h2.step Step.env
  have h4 := h3.step (Step.pick (Tensor.scalar (IntV.ofInt 0)) (by intro _; rfl))
  have h5 := h4.step Step.env
  have h6 := h5.step (Step.pick (Tensor.full (IntV.ofInt 0)) (by
    rintro ⟨⟨k, hk⟩, ⟨⟩⟩
    obtain rfl : k = 0 := by have : k < 1 := hk; omega
    rfl))
  have h7 := h6.step Step.env
  have h8 := h7.step (Step.pick (Tensor.scalar (IntV.ofInt 1)) (by intro _; rfl))
  exact h8.ub (Step.loadUB ⟨((0 : Fin 1), ()), 2 ^ 34, by decide, by decide⟩)

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, hwb, -⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨tr, c, hr, hu⟩ := bad_ub Device.refPlatform
  exact hwb.noUB tr c hr hu

end Claims.LogsumexpFwdV2
