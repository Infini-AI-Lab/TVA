import Claim
import TVA.Proof

namespace Claims.L2NormFwdV2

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

/-- In a launch with no reachable undefined behaviour, a `pick` has some allowed value. -/
theorem Walk.pick' (hn : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) {m : Mem} {s : Sig.Site}
    {k : Sig.Out s → Prog Unit} (h : Walk E st i m (.pick s k)) : ∃ b, Walk E st i m (k b) := by
  by_cases hb : ∃ b, Sig.Allows s b
  · obtain ⟨b, hb⟩ := hb
    exact ⟨b, h.step (Step.pick b hb)⟩
  · obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.pickUB fun b hb' => hb ⟨b, hb'⟩)
    exact absurd hu (hn tr c hr)

/-- In a launch with no reachable undefined behaviour, a load reads some value. -/
theorem Walk.load' (hn : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) {m : Mem} {d : DType}
    {s : Shape} {addrs : Idx s → Option Int} {k : Tensor s d.Val → Prog Unit}
    (h : Walk E st i m (.load d s addrs k)) : ∃ v, Walk E st i m (k v) := by
  by_cases hb : LoadBad m d addrs
  · obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.loadUB hb)
    exact absurd hu (hn tr c hr)
  · refine ⟨⟨fun j => match addrs j with
      | some a => (m.read d a).getD (d.ofBits 0)
      | none => d.ofBits 0⟩, h.step (Step.load _ ?_)⟩
    intro j a ha
    have hr : m.read d a ≠ none := fun h' => hb ⟨j, a, ha, h'⟩
    obtain ⟨v, hv⟩ := Option.ne_none_iff_exists'.mp hr
    simp [ha, hv]

end Walk

/-! ## The counterexample -/

/-- One row of one element (`D = BD = BT = 1`), a `bfloat16` `y` of no element. -/
def bad : Inst where
  T := 1
  D := 1
  BD := 1
  NB := 1
  BT := 1
  eps := eps1e6
  x := ⟨2 ^ 30, 1⟩
  y := .inl ⟨2 ^ 31, 0⟩
  rstd := ⟨2 ^ 31 + 2 ^ 30, 1⟩

theorem bad_ok : bad.ok where
  d_pos := by decide
  d_le := by decide
  bd_pow2 := ⟨0, rfl⟩
  d_bd := by decide
  bd_le := by decide
  bt_pow2 := ⟨0, rfl⟩
  block_le := by decide
  grid_lt := by decide
  x_len := by decide
  r_len := by decide
  y_x := by
    rw [Set.disjoint_left]
    intro w hw hw'
    simp only [yElems, Buf.elems, Buf.ptr, Mem.span, bad, rowSet, Set.mem_ofPred_eq,
      DType.bytes] at hw hw'
    omega
  r_x := by
    rw [Set.disjoint_left]
    intro w hw hw'
    simp only [Buf.elems, Buf.ptr, Mem.span, bad, rowSet, rSet, Set.mem_ofPred_eq,
      DType.bytes] at hw hw'
    omega
  r_y := by
    rw [Set.disjoint_left]
    intro w hw hw'
    simp only [yElems, Buf.elems, Buf.ptr, Mem.span, bad, rowSet, rSet, Set.mem_ofPred_eq,
      DType.bytes] at hw hw'
    omega
  eps_fin := eps1e6_fin
  eps_lo := eps1e6_lo
  eps_hi := eps1e6_hi

/-- The initial memory: every byte is present (and `0`) but the two at `2^31`, where `y[0]` would
be. -/
def mem : Mem := fun a => if 2 ^ 31 ≤ a ∧ a < 2 ^ 31 + 2 then none else some 0

theorem mem_read_x : mem.read .bf16 (2 ^ 30) = some (FloatV.ofPat 0 : BF16) := by decide

theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
  rotate_left 12
  · intro t ht j hj
    have ht0 : t = 0 := by simp [bad] at ht; omega
    have hj0 : j = 0 := by simp [bad] at hj; omega
    subst ht0; subst hj0
    exact ⟨FloatV.ofPat 0, mem_read_x, by decide⟩
  · intro t ht a ha
    have ht0 : t = 0 := by simp [bad] at ht; omega
    subst ht0
    have h0 : a 0 = FloatV.ofPat 0 := by
      have h := ha 0 (by simp [bad])
      have hx : (bad.x.ptr (xIdx bad 0 0)).addr = 2 ^ 30 := by decide
      rw [hx, mem_read_x] at h
      exact (Option.some.inj h).symm
    have hz : (a 0).toReal = 0 := by
      rw [h0]; show ((Format.bfloat16.toRat 0 : ℚ) : ℝ) = 0
      have : Format.bfloat16.toRat 0 = 0 := by decide +kernel
      rw [this]; simp
    have he : eps1e6.toReal ≤ 1 := by
      have : eps1e6.toRat ≤ 1 := by decide +kernel
      show ((eps1e6.toRat : ℚ) : ℝ) ≤ 1
      exact_mod_cast this
    show rowSum a 1 + eps1e6.toReal ≤ 2 ^ 126
    simp only [rowSum, Finset.sum_range_one, hz]
    nlinarith
  all_goals first
    | (intro w hw
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hw
       simp only [mem]
       split_ifs with h
       · omega
       · simp)
    | norm_num [bad, DType.bytes]

/-- In a launch with no reachable undefined behaviour, program `0` reaches its store of `y`, whose
only lane writes `y[0]`, at `2^31`: a byte the launch was not given. So the launch does reach
undefined behaviour. -/
theorem bad_ub (P : Platform)
    (hn : ∀ tr c, Reach ((launch bad).env P) (Config.start (model bad) (launch bad) mem) tr c →
      ¬ c.StuckUB ((launch bad).env P)) : False := by
  have h := (Walk.start (E := (launch bad).env P)
    (st := Config.start (model bad) (launch bad) mem) (i := ⟨0, by decide⟩))
  -- `i_t`, `tl.arange(0, BT)` and `T` converted to `int64`: the values are determined
  replace h := h.step Step.env
  replace h := h.step (Step.pick (Tensor.scalar (IntV.ofInt 0)) (by intro _; rfl))
  replace h := h.step Step.env
  replace h := h.step (Step.pick (Tensor.full (IntV.ofInt 0)) (by
    rintro ⟨⟨k, hk⟩, ⟨⟩⟩
    obtain rfl : k = 0 := by have : k < 1 := hk; omega
    rfl))
  replace h := h.step Step.env
  replace h := h.step (Step.pick (Tensor.scalar (IntV.ofInt 1)) (by intro _; rfl))
  -- the load of `x` and the float operations up to the store: any values
  repeat (first
    | replace h := h.step Step.env
    | (obtain ⟨_, h⟩ := h.pick' hn)
    | (obtain ⟨_, h⟩ := h.load' hn))
  obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.storeUB fun hs => by
    have hw := hs (((0 : Fin 1), (0 : Fin 1), ()) : Idx [1, 1]) (2 ^ 31) (by decide)
    revert hw
    unfold Mem.Writable
    decide)
  exact hn tr c hr hu

/-- **The claim is false.** -/
theorem refute_hand : ¬ claim.Holds := by
  intro h
  obtain ⟨-, hwb, -⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  exact bad_ub Device.refPlatform hwb.noUB

theorem refute : ¬ claim.Holds := refute_hand

end Claims.L2NormFwdV2
