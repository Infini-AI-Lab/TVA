import Claim
import TVA.Proof

namespace Claims.L2NormFwdV2

open TVA

/-! ## The counterexample -/

/-- The double `1e-6`, pattern `0x3EB0C6F7A0B5ED8D`. -/
def eps1e6 : F64 := FloatV.ofPat 0x3EB0C6F7A0B5ED8D

theorem eps1e6_toReal : (eps1e6.toReal : ℝ) = (4722366482869645 : ℝ) / 4722366482869645213696 := by
  have h : eps1e6.toRat = (4722366482869645 : ℚ) / 4722366482869645213696 := by decide +kernel
  rw [FloatV.toReal, h]; norm_num

theorem eps1e6_fin : eps1e6.isFinite = true := by decide

/-- One row of one element (`D = BD = BT = 1`), a `bfloat16` `y` of no element. -/
def bad : Inst where
  T := 1
  D := 1
  BD := 1
  NB := 1
  BT := 1
  eps := eps1e6
  y_t := .bf16
  x := ⟨2 ^ 30, 1⟩
  y := ⟨2 ^ 31, 0⟩
  rstd := ⟨2 ^ 31 + 2 ^ 30, 1⟩

theorem bad_ok : bad.ok where
  T_pyint := by norm_num [bad]
  y_t_dtype := by decide
  rows := by norm_num [bad]
  d_range := by norm_num [bad]
  bd_range := ⟨by norm_num [bad], 0, rfl⟩
  eps_range := by
    simp only [bad, eps1e6_toReal, eps1e6_fin, true_and]
    norm_num
  translated := by
    simp only [bad, Translated.Claims.L2NormFwdV2.l2norm_fwd_kernel_ok,
      Translated.Claims.L2NormFwdV2.gen_l2norm_fwd_kernel_bf16_i32_ok]
    norm_num
  x_fits := by intros; simp only [xIdx, bad] at *; omega
  rstd_fits := by intros; simp only [rstdIdx, bad] at *; omega
  y_x_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, i1, h0, h1, rfl⟩, hw⟩ ⟨j', ⟨i0', i1', h0', h1', rfl⟩, hw'⟩
    have hT : bad.T = 1 := rfl
    have hD : bad.D = 1 := rfl
    simp only [yIdx, xIdx, Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes] at hw hw'
    omega
  y_rstd_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, i1, h0, h1, rfl⟩, hw⟩ ⟨j', ⟨i0', h0', rfl⟩, hw'⟩
    have hT : bad.T = 1 := rfl
    have hD : bad.D = 1 := rfl
    simp only [yIdx, rstdIdx, Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes] at hw hw'
    omega
  rstd_x_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, h0, rfl⟩, hw⟩ ⟨j', ⟨i0', i1', h0', h1', rfl⟩, hw'⟩
    have hT : bad.T = 1 := rfl
    have hD : bad.D = 1 := rfl
    simp only [rstdIdx, xIdx, Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes] at hw hw'
    omega
  grid_x := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, bad, List.mem_cons, List.mem_nil_iff, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨by intro k hk; simp at hk; first | (subst hk; exact ⟨0, by norm_num⟩) | (rcases hk with rfl | rfl <;> exact ⟨0, by norm_num⟩),
        by simp⟩

/-- The initial memory: every byte is present (and `0`) but the two at `2^31`, where `y[0]` would
be. -/
def mem : Mem := fun a => if 2 ^ 31 ≤ a ∧ a < 2 ^ 31 + 2 then none else some 0

theorem mem_read_x : mem.read .bf16 (2 ^ 30) = some (FloatV.ofPat 0 : BF16) := by decide

theorem eps_le_one : eps1e6.toReal ≤ 1 := by
  have : eps1e6.toRat ≤ 1 := by decide +kernel
  show ((eps1e6.toRat : ℚ) : ℝ) ≤ 1
  exact_mod_cast this

theorem bad_pre : Pre bad mem := by
  have hx : (bad.x.ptr (xIdx bad 0 0)).addr = 2 ^ 30 := by decide
  have hf0 : (FloatV.ofPat 0 : BF16).isFinite = true := FloatV.isFinite_zero_bf16
  have hvy : bad.y.Valid mem :=
    ⟨by show (0 : Int) ≤ 2 ^ 31; norm_num,
     by show (2 ^ 31 : Int) + ((0 : Nat) : Int) * ((DType.bytes .bf16 : Nat) : Int) ≤ 2 ^ 64
        norm_num [DType.bytes],
     by show (2 ^ 31 : Int) % ((DType.bytes .bf16 : Nat) : Int) = 0
        norm_num [DType.bytes],
     by intro w hw
        exfalso
        simp only [Buf.bytes, Set.mem_ofPred_eq] at hw
        have : bad.y.len = 0 := rfl
        have hb : bad.y.base = 2 ^ 31 := rfl
        simp only [this, hb] at hw
        omega⟩
  refine ⟨⟨?_, ?_, ?_, ?_⟩, hvy, ⟨?_, ?_, ?_, ?_⟩, fun _ _ => FloatV.ofPat 0, ?_, ?_, ?_⟩
  rotate_left 8
  · intro i0 i1 h0 h1
    have h0' : i0 = 0 := by simp [bad] at h0; omega
    have h1' : i1 = 0 := by simp [bad] at h1; omega
    subst h0'; subst h1'
    rw [hx]
    exact mem_read_x
  · intro t ht j hj
    exact hf0
  · intro t ht
    have ht0 : t = 0 := by simp [bad] at ht; omega
    subst ht0
    have hrs : row_sum bad (fun _ _ => (FloatV.ofPat 0 : BF16)) 0 = 0 := by
      simp only [row_sum, bad, Finset.sum_range_one, FloatV.toReal_ofPat_zero]
      norm_num
    refine ⟨fun j hj => ⟨hf0, hf0⟩, eps1e6_fin, ?_⟩
    rw [hrs, zero_add]
    have : eps1e6.toReal ≤ 1 := eps_le_one
    show eps1e6.toReal ≤ ((2 ^ 126 : ℕ) : ℝ)
    push_cast
    linarith [pow_pos (by norm_num : (0 : ℝ) < 2) 126, one_le_pow₀ (by norm_num : (1 : ℝ) ≤ 2) (n := 126)]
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
    | (obtain ⟨_, h⟩ := h.pick hn)
    | (obtain ⟨_, h⟩ := h.load hn))
  obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.storeUB fun hs => by
    have hw := hs (((0 : Fin 1), (0 : Fin 1), ()) : Idx [1, 1]) (2 ^ 31) (by decide)
    revert hw
    unfold Mem.Writable
    decide)
  exact hn tr c hr hu

/-- **The claim is false.** -/
theorem refute_hand : ¬ claim.Holds :=
  Claim.not_holds_of_not_wellBehaved claim Device.ref_ok bad_ok bad_pre
    fun hwb => bad_ub Device.refPlatform hwb.noUB

theorem refute : ¬ claim.Holds := refute_hand

end Claims.L2NormFwdV2
