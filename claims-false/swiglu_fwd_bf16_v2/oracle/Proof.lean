import Claim
import TVA.Proof

namespace Claims.SwigluFwdV2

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

/-- One row of one element (`N = D = B = 1`), row strides `1`, and a `z` of no element. -/
def bad : Inst where
  N := 1
  D := 1
  B := 1
  sx := 1
  sy := 1
  sx_arg := 1
  sy_arg := 1
  T := 1
  x := ⟨2 ^ 44, 1⟩
  y := ⟨2 ^ 45, 1⟩
  z := ⟨2 ^ 46, 0⟩

theorem bad_ok : bad.ok where
  sx_arg_pyint := by norm_num [bad]
  sy_arg_pyint := by norm_num [bad]
  T_pyint := by norm_num [bad]
  d_pos := by decide
  d_lt := by decide
  t_eq := by decide
  sx_eq := by decide
  sy_eq := by decide
  translated := by
    simp [bad, Translated.Claims.SwigluFwdV2.swiglu_fwd_kernel_ok, Translated.Claims.SwigluFwdV2.gen_swiglu_fwd_kernel_i32_i32_i32_ok]
  x_fits := fun r c hr hc => by simp only [bad, xIdx] at *; omega
  y_fits := fun r c hr hc => by simp only [bad, yIdx] at *; omega
  z_x_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨r0, c0, hr0, hc0, rfl⟩, hw⟩ ⟨k, ⟨r, c, hr, hc, rfl⟩, hw'⟩
    simp only [Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes, zIdx, xIdx] at *
    omega
  z_y_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨r0, c0, hr0, hc0, rfl⟩, hw⟩ ⟨k, ⟨r, c, hr, hc, rfl⟩, hw'⟩
    simp only [Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes, zIdx, yIdx] at *
    omega
  grid_x := by decide
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    exact ⟨by intro k hk; simp at hk; exact ⟨0, by simp [hk, bad]⟩, by simp [bad]⟩

/-- The initial memory: every byte is present (and `0`) but the two at `2^46`, where `z[0]` would
be. -/
def mem : Mem := fun a => if 2 ^ 46 ≤ a ∧ a < 2 ^ 46 + 2 then none else some 0

theorem mem_read_x : mem.read .bf16 (2 ^ 44) = some (FloatV.ofPat 0 : BF16) := by decide
theorem mem_read_y : mem.read .bf16 (2 ^ 45) = some (FloatV.ofPat 0 : BF16) := by decide

theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ?_⟩
  rotate_left 12
  · have hx : ∀ i0 i1, i0 < bad.N → i1 < bad.D → (bad.x.ptr (xIdx bad i0 i1)).addr = 2 ^ 44 := by
      intro i0 i1 h0 h1
      have : i0 = 0 := by simp [bad] at h0; omega
      have : i1 = 0 := by simp [bad] at h1; omega
      subst_vars; decide
    have hy : ∀ i0 i1, i0 < bad.N → i1 < bad.D → (bad.y.ptr (yIdx bad i0 i1)).addr = 2 ^ 45 := by
      intro i0 i1 h0 h1
      have : i0 = 0 := by simp [bad] at h0; omega
      have : i1 = 0 := by simp [bad] at h1; omega
      subst_vars; decide
    refine ⟨fun _ _ => FloatV.ofPat 0, fun _ _ => FloatV.ofPat 0,
      fun i0 i1 h0 h1 => by rw [hx i0 i1 h0 h1]; exact mem_read_x,
      fun i0 i1 h0 h1 => by rw [hy i0 i1 h0 h1]; exact mem_read_y, ?_⟩
    refine ⟨fun r hr c hc => ⟨⟨by beta_reduce; decide, by beta_reduce; decide⟩, ⟨⟨by beta_reduce; decide, by beta_reduce; decide⟩, ?_⟩⟩⟩
    have hz : (FloatV.ofPat 0 : BF16).toReal = 0 := by
      show ((Format.bfloat16.toRat 0 : ℚ) : ℝ) = 0
      have : Format.bfloat16.toRat 0 = 0 := by decide +kernel
      rw [this]; simp
    simp only [zref, hz, zero_mul, zero_div, abs_zero]
    positivity
  all_goals first
    | (intro w hw
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hw
       simp only [mem]
       split_ifs with h
       · omega
       · simp)
    | norm_num [bad, DType.bytes]

/-- In a launch with no reachable undefined behaviour, program `0` reaches its store of `z`, whose
only lane writes `z[0]`, at `2^46`: a byte the launch was not given. So the launch does reach
undefined behaviour. -/
theorem bad_ub (P : Platform)
    (hn : ∀ tr c, Reach ((launch bad).env P) (Config.start (model bad) (launch bad) mem) tr c →
      ¬ c.StuckUB ((launch bad).env P)) : False := by
  have h := (Walk.start (E := (launch bad).env P)
    (st := Config.start (model bad) (launch bad) mem) (i := ⟨0, by decide⟩))
  -- the index arithmetic: `i_n`, `tl.arange(0, B)` and `T` converted to `int64`, then `offs // D`
  -- and `offs % D`; the values are determined
  replace h := h.step Step.env
  replace h := h.step (Step.pick (Tensor.scalar (IntV.ofInt 0)) (by intro _; rfl))
  replace h := h.step Step.env
  replace h := h.step (Step.pick (Tensor.full (IntV.ofInt 0)) (by
    rintro ⟨⟨k, hk⟩, ⟨⟩⟩
    obtain rfl : k = 0 := by have : k < 1 := hk; omega
    rfl))
  replace h := h.step Step.env
  replace h := h.step (Step.pick (Tensor.scalar (IntV.ofInt 1)) (by intro _; rfl))
  replace h := h.step (Step.pick (Tensor.full (IntV.ofInt 0)) (by
    rintro ⟨⟨k, hk⟩, ⟨⟩⟩
    obtain rfl : k = 0 := by have : k < 1 := hk; omega
    revert hk; decide))
  replace h := h.step (Step.pick (Tensor.full (IntV.ofInt 0)) (by
    rintro ⟨⟨k, hk⟩, ⟨⟩⟩
    obtain rfl : k = 0 := by have : k < 1 := hk; omega
    revert hk; decide))
  -- the strides of `x` and `y`, the loads of `x` and `y`, and the float operations up to
  -- `stride_z_row`: any values
  iterate 18 (first
    | replace h := h.step Step.env
    | (obtain ⟨_, h⟩ := h.pick' hn)
    | (obtain ⟨_, h⟩ := h.load' hn))
  -- `stride_z_row = D` converted to `int64`
  replace h := h.step Step.env
  replace h := h.step (Step.pick (Tensor.scalar (IntV.ofInt 1)) (by intro _; rfl))
  -- the conversion to `bfloat16`: any value
  iterate 2 (obtain ⟨_, h⟩ := h.pick' hn)
  obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.storeUB fun hs => by
    have hw := hs (((0 : Fin 1), ()) : Idx [1]) (2 ^ 46) (by decide)
    revert hw
    unfold Mem.Writable
    decide)
  exact hn tr c hr hu

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, hwb, -⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  exact bad_ub Device.refPlatform hwb.noUB

end Claims.SwigluFwdV2
