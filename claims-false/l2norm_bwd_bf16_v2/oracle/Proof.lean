import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The counterexample: one row of one element (`T = D = BD = BT = 1`, all three dtypes `bfloat16`),
with the finite inputs `y[0] = dy[0] = 2^64` and `rstd[0] = 1`. In `float32` the row sum
`dy[0] * y[0] = 2^128` overflows to `+inf`, so `dx[0] = 2^64 - inf * 2^64 * 1 = -inf`, which
`bfloat16` keeps. Every input is finite (the `assume`s hold), but `Post`'s `dx_ok` asks `dx[0]` to
be finite.

The run of program `0` takes the IEEE result at each float site (an allowed value of each: up to
NaN payload, `AddRel.ieee` for the fusable subtraction, the one-leaf tree for the row sum) and ends
with the store of `dx[0]`. That reaches a configuration where the program is finished
(`Outcomes … (.ok fin)`), and `fin` holds `-inf` at `dx[0]`; `Correct` says every outcome satisfies
`Post`: a contradiction.
-/

namespace Claims.L2NormBwdV2

open TVA

/-! ## The counterexample -/

/-- The double `1e-6`, pattern `0x3EB0C6F7A0B5ED8D`. -/
def eps1e6 : F64 := FloatV.ofPat 0x3EB0C6F7A0B5ED8D

/-- One row of one element (`D = BD = BT = 1`), every dtype `bfloat16`. -/
def bad : Inst where
  T := 1
  D := 1
  BD := 1
  NB := 1
  BT := 1
  eps := eps1e6
  y_t := .bf16
  dy_t := .bf16
  dx_t := .bf16
  y := ⟨2 ^ 30, 1⟩
  rstd := ⟨2 ^ 31, 1⟩
  dy := ⟨3 * 2 ^ 30, 1⟩
  dx := ⟨2 ^ 32, 1⟩

theorem bad_ok : bad.ok where
  T_pyint := by norm_num [bad]
  y_t_dtype := by decide
  dy_t_dtype := by decide
  dx_t_dtype := by decide
  rows := by norm_num [bad]
  d_range := by norm_num [bad]
  bd_range := ⟨by norm_num [bad], 0, rfl⟩
  eps_fin := by decide +kernel
  translated := by
    simp only [bad, Translated.Claims.L2NormBwdV2.l2norm_bwd_kernel_ok,
      Translated.Claims.L2NormBwdV2.gen_l2norm_bwd_kernel_bf16_bf16_bf16_i32_ok]
    norm_num
  y_fits := by intros; simp only [yIdx, bad] at *; omega
  rstd_fits := by intros; simp only [rstdIdx, bad] at *; omega
  dy_fits := by intros; simp only [dyIdx, bad] at *; omega
  dx_fits := by intros; simp only [dxIdx, bad] at *; omega
  dx_y_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, i1, h0, h1, rfl⟩, hw⟩ ⟨j', ⟨i0', i1', h0', h1', rfl⟩, hw'⟩
    have hT : bad.T = 1 := rfl
    have hD : bad.D = 1 := rfl
    simp only [dxIdx, yIdx, Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes] at hw hw'
    omega
  dx_rstd_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, i1, h0, h1, rfl⟩, hw⟩ ⟨j', ⟨i0', h0', rfl⟩, hw'⟩
    have hT : bad.T = 1 := rfl
    have hD : bad.D = 1 := rfl
    simp only [dxIdx, Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes] at hw hw'
    omega
  dx_dy_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, i1, h0, h1, rfl⟩, hw⟩ ⟨j', ⟨i0', i1', h0', h1', rfl⟩, hw'⟩
    have hT : bad.T = 1 := rfl
    have hD : bad.D = 1 := rfl
    simp only [dxIdx, dyIdx, Buf.ptr, Mem.span, bad, Set.mem_ofPred_eq, DType.bytes] at hw hw'
    omega
  grid_x := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, bad, List.mem_cons, List.mem_nil_iff, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl <;>
      exact ⟨by intro k hk; simp at hk; subst hk; exact ⟨0, by norm_num⟩,
        by simp⟩

/-- `2^64` in `bfloat16` (pattern `0x5F80`). -/
def big : BF16 := FloatV.ofPat 0x5F80

/-- `1` in `float32` (pattern `0x3F800000`). -/
def one : F32 := FloatV.ofPat 0x3F800000

/-- The initial memory: every byte present; `y[0]` and `dy[0]` hold `2^64` (bytes `80 5F`),
`rstd[0]` holds `1` (bytes `00 00 80 3F`), every other byte is `0`. -/
def mem : Mem := fun a =>
  if a = 2 ^ 30 ∨ a = 3 * 2 ^ 30 ∨ a = 2 ^ 31 + 2 then some 0x80
  else if a = 2 ^ 30 + 1 ∨ a = 3 * 2 ^ 30 + 1 then some 0x5F
  else if a = 2 ^ 31 + 3 then some 0x3F
  else some 0

theorem mem_present (x : Int) : mem x ≠ none := by
  unfold mem; split_ifs <;> simp

theorem read_y : mem.read .bf16 (bad.y.ptr (yIdx bad 0 0)).addr = some big := by decide +kernel
theorem read_dy : mem.read .bf16 (bad.dy.ptr (dyIdx bad 0 0)).addr = some big := by decide +kernel
theorem read_rstd : mem.read .f32 (bad.rstd.ptr (rstdIdx bad 0)).addr = some one := by
  decide +kernel

theorem big_fin : big.isFinite = true := by decide +kernel
theorem one_fin : one.isFinite = true := by decide +kernel

theorem bad_pre : Pre bad mem := by
  refine ⟨Buf.valid_of_present _ (by decide) (by decide) (by decide) mem_present,
    Buf.valid_of_present _ (by decide) (by decide) (by decide) mem_present,
    Buf.valid_of_present _ (by decide) (by decide) (by decide) mem_present,
    Buf.valid_of_present _ (by decide) (by decide) (by decide) mem_present,
    fun _ _ => big, fun _ _ => big, fun _ => one, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i0 i1 h0 h1
    obtain rfl : i0 = 0 := by simp [bad] at h0; omega
    obtain rfl : i1 = 0 := by simp [bad] at h1; omega
    exact read_y
  · intro i0 i1 h0 h1
    obtain rfl : i0 = 0 := by simp [bad] at h0; omega
    obtain rfl : i1 = 0 := by simp [bad] at h1; omega
    exact read_dy
  · intro i0 h0
    obtain rfl : i0 = 0 := by simp [bad] at h0; omega
    exact read_rstd
  · intro _ _ _ _; exact big_fin
  · intro _ _ _ _; exact big_fin
  · intro _ _; exact one_fin

/-! ## The run -/

/-- The address of `dx[0]`. -/
def dx0 : Int := (bad.dx.ptr (dxIdx bad 0 0)).addr

/-- Program `0` runs to its end; `dx[0]` then holds a value that is not finite. -/
theorem bad_run : ∃ tr c, Reach ((launch bad).env Device.refPlatform)
    (Config.start (model bad) (launch bad) mem) tr c ∧ c.Done ∧
    (c.mem.read .bf16 dx0).map FloatV.isFinite = some false := by
  have h := (Walk.start (E := (launch bad).env Device.refPlatform)
    (st := Config.start (model bad) (launch bad) mem) (i := ⟨0, by decide⟩))
  -- `i_t`, `tl.arange(0, BT)` and `T`, converted to `int64`
  replace h := h.step Step.env
  replace h := h.step Step.convert_i32_i64
  replace h := h.step Step.env
  replace h := h.step Step.convert_i32_i64
  replace h := h.step Step.env
  replace h := h.step Step.convert_i32_i64
  -- the load of `y`, widened to `float32`
  replace h := h.step (Step.load_of_decide (Tensor.full big) (Idx.forall_one_one (by decide +kernel)))
  replace h := h.step (Step.guard (by decide))
  replace h := h.step Step.upToNaN
  -- the load of `rstd`
  replace h := h.step (Step.load_of_decide (Tensor.full one) (Idx.forall_one (by decide +kernel)))
  -- the load of `dy`, widened to `float32`
  replace h := h.step (Step.load_of_decide (Tensor.full big) (Idx.forall_one_one (by decide +kernel)))
  replace h := h.step (Step.guard (by decide))
  replace h := h.step Step.upToNaN
  -- `dy * rstd`, `dy * y`
  replace h := h.step Step.upToNaN
  replace h := h.step Step.upToNaN
  -- the row sum (`tl.sum1c`: the launch's fusion flag, then the platform's depth)
  replace h := h.step Step.env
  replace h := h.step Step.env
  replace h := h.step Step.fsum1_one
  -- `S * y`, `(S * y) * rstd`
  replace h := h.step Step.upToNaN
  replace h := h.step Step.upToNaN
  -- the fusable subtraction
  replace h := h.step Step.env
  replace h := h.step Step.addc
  -- the rounding to `bfloat16`, and the store
  replace h := h.step (Step.guard (by decide))
  replace h := h.step Step.upToNaN
  replace h := h.step (Step.store_of_decide (Idx.forall_one_one (by decide +kernel)))
  obtain ⟨tr, c, hr, hm, hp⟩ := h
  refine ⟨tr, c, hr, ?_, ?_⟩
  · intro i
    match i with
    | ⟨0, _⟩ => exact hp
  · rw [hm]
    decide +kernel

/-- `-inf`, and every other non-finite value, breaks `dx_ok`. -/
theorem refute : ¬ claim.Holds := by
  refine Claim.not_holds_of_ok claim Device.ref_ok bad_ok bad_pre ?_
  obtain ⟨tr, c, hr, hdone, hread⟩ := bad_run
  refine ⟨tr, c, hr, hdone, fun hpost => ?_⟩
  obtain ⟨yv, rv, dyv, dxv, -, -, -, hdx, ⟨hens⟩, -⟩ := hpost
  have h0 := hdx 0 0 (by decide) (by decide)
  have hfin : dx_tFin (dxv 0 0) = true := (hens 0 (by decide) 0 (by decide)).1
  have h0' : c.mem.read .bf16 dx0 = some (dxv 0 0) := h0
  rw [h0'] at hread
  have hf : (dxv 0 0).isFinite = false := Option.some.inj hread
  exact absurd hfin (by rw [show dx_tFin (dxv 0 0) = (dxv 0 0).isFinite from rfl, hf]; decide)

end Claims.L2NormBwdV2
