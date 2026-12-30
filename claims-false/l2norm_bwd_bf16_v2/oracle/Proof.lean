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

end Walk

/-! ## The steps taken -/

section Steps
variable {α : Type} {E : Env} {m : Mem}

/-- A guard that holds. -/
theorem step_guard {c : Prop} {dec : Decidable c} {k : Unit → Prog α} (h : c) :
    Step E m (.pick (@Site.guard c dec) k) (.next m (k ()) .silent) :=
  Step.pick (s := @Site.guard c dec) () h

/-- An exact float operation: its IEEE result. -/
theorem step_upToNaN {s : Shape} {f : Format} {v : Tensor s (FloatV f)}
    {k : Tensor s (FloatV f) → Prog α} :
    Step E m (.pick (Site.upToNaN s f v) k) (.next m (k v) .silent) :=
  Step.pick (s := Site.upToNaN s f v) v (fun _ => Or.inl rfl)

/-- A fusable addition: the IEEE sum. -/
theorem step_addc {s : Shape} {f : Format} {fusion : Bool} {x y : Tensor s (FloatV f)}
    {k : Tensor s (FloatV f) → Prog α} :
    Step E m (.pick (Site.addc s f fusion x y) k)
      (.next m (k (Tensor.map2 FloatV.add x y)) .silent) :=
  Step.pick (s := Site.addc s f fusion x y) _ (fun i => by
    show AddRel fusion (x.get i) (y.get i) ((Tensor.map2 FloatV.add x y).get i)
    rw [Tensor.get_map2]
    exact AddRel.ieee _ _ _)

/-- A row sum over one column: the one-leaf tree, the element itself. -/
theorem step_fsum1_1 {f : Format} {fusion : Bool} {depth mm : Nat} {x : Tensor [mm, 1] (FloatV f)}
    {k : Tensor [mm] (FloatV f) → Prog α} :
    Step E m (.pick (Site.fsum1 f fusion depth mm 1 x) k)
      (.next m (k (Tensor.of1 fun i => x.get2 i 0)) .silent) :=
  Step.pick (s := Site.fsum1 f fusion depth mm 1 x) _ (fun _ => ⟨.leaf 0, List.Perm.refl _, Nat.zero_le _, Tree.Eval.leaf 0⟩)

/-- The conversion of an `int32` tensor to `int64`: its values, sign-extended. -/
theorem conv_32_64 {P : Platform} {s : Shape} (x : Tensor s I32) {k : Tensor s I64 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .i64 x) k)
      (.next m (k (x.map fun v => IntV.ofInt v.toInt)) .silent) :=
  Step.pick (s := Site.convert P s .i32 .i64 x) _ (fun _ => rfl)

/-- A load whose enabled lanes read `v`. -/
theorem step_load {d : DType} [DecidableEq d.Val] {s : Shape} {addrs : Idx s → Option Int}
    {k : Tensor s d.Val → Prog α} (v : Tensor s d.Val)
    (h : ∀ i, (addrs i).all (fun a => decide (m.read d a = some (v.get i))) = true) :
    Step E m (.load d s addrs k) (.next m (k v) { reads := accBytes d addrs }) :=
  Step.load v (fun i a ha => by have := h i; rw [ha] at this; simpa using this)

/-- A store whose enabled lanes are writable, in index order. -/
theorem step_store {d : DType} {s : Shape} {addrs : Idx s → Option Int} {vals : Tensor s d.Val}
    {k : Prog α}
    (h : ∀ i, (addrs i).all (fun a => decide (Mem.Aligned d a ∧ ∀ j : Nat, j < d.bytes → m (a + j) ≠ none)) = true) :
    Step E m (.store d s addrs vals k)
      (.next (writeAll m d addrs vals (enabled addrs)) k { writes := accBytes d addrs }) :=
  Step.store _ (fun i a ha => by have := h i; rw [ha] at this; simpa [Mem.Writable] using this)
    (List.Perm.refl _)

/-- A statement about every index of a `[1, 1]` tile is one about its only index. -/
theorem idx11 {P : Idx [1, 1] → Prop} (h : P ((0 : Fin 1), (0 : Fin 1), ())) : ∀ i, P i := by
  rintro ⟨a, b, ⟨⟩⟩
  obtain rfl := Subsingleton.elim a 0
  obtain rfl := Subsingleton.elim b 0
  exact h

/-- A statement about every index of a `[1]` tile is one about its only index. -/
theorem idx1 {P : Idx [1] → Prop} (h : P ((0 : Fin 1), ())) : ∀ i, P i := by
  rintro ⟨a, ⟨⟩⟩
  obtain rfl := Subsingleton.elim a 0
  exact h

end Steps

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

theorem valid_mem {d : DType} (b : Buf d) (h0 : 0 ≤ b.base)
    (h1 : b.base + b.len * d.bytes ≤ 2 ^ 64) (h2 : b.base % d.bytes = 0) : b.Valid mem :=
  ⟨h0, h1, h2, fun x _ => mem_present x⟩

theorem read_y : mem.read .bf16 (bad.y.ptr (yIdx bad 0 0)).addr = some big := by decide +kernel
theorem read_dy : mem.read .bf16 (bad.dy.ptr (dyIdx bad 0 0)).addr = some big := by decide +kernel
theorem read_rstd : mem.read .f32 (bad.rstd.ptr (rstdIdx bad 0)).addr = some one := by
  decide +kernel

theorem big_fin : big.isFinite = true := by decide +kernel
theorem one_fin : one.isFinite = true := by decide +kernel

theorem bad_pre : Pre bad mem := by
  refine ⟨valid_mem _ (by decide) (by decide) (by decide), valid_mem _ (by decide) (by decide) (by decide),
    valid_mem _ (by decide) (by decide) (by decide), valid_mem _ (by decide) (by decide) (by decide),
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
  replace h := h.step (conv_32_64 _)
  replace h := h.step Step.env
  replace h := h.step (conv_32_64 _)
  replace h := h.step Step.env
  replace h := h.step (conv_32_64 _)
  -- the load of `y`, widened to `float32`
  replace h := h.step (step_load (Tensor.full big) (idx11 (by decide +kernel)))
  replace h := h.step (step_guard (by decide))
  replace h := h.step step_upToNaN
  -- the load of `rstd`
  replace h := h.step (step_load (Tensor.full one) (idx1 (by decide +kernel)))
  -- the load of `dy`, widened to `float32`
  replace h := h.step (step_load (Tensor.full big) (idx11 (by decide +kernel)))
  replace h := h.step (step_guard (by decide))
  replace h := h.step step_upToNaN
  -- `dy * rstd`, `dy * y`
  replace h := h.step step_upToNaN
  replace h := h.step step_upToNaN
  -- the row sum (`tl.sum1c`: the launch's fusion flag, then the platform's depth)
  replace h := h.step Step.env
  replace h := h.step Step.env
  replace h := h.step step_fsum1_1
  -- `S * y`, `(S * y) * rstd`
  replace h := h.step step_upToNaN
  replace h := h.step step_upToNaN
  -- the fusable subtraction
  replace h := h.step Step.env
  replace h := h.step step_addc
  -- the rounding to `bfloat16`, and the store
  replace h := h.step (step_guard (by decide))
  replace h := h.step step_upToNaN
  replace h := h.step (step_store (idx11 (by decide +kernel)))
  obtain ⟨tr, c, hr, hm, hp⟩ := h
  refine ⟨tr, c, hr, ?_, ?_⟩
  · intro i
    match i with
    | ⟨0, _⟩ => exact hp
  · rw [hm]
    decide +kernel

/-- `-inf`, and every other non-finite value, breaks `dx_ok`. -/
theorem refute_hand : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨tr, c, hr, hdone, hread⟩ := bad_run
  obtain ⟨fin, hfin, hpost⟩ := hout (.ok c.mem) ⟨tr, c, hr, hdone, rfl⟩
  cases hfin
  obtain ⟨yv, rv, dyv, dxv, -, -, -, hdx, ⟨hens⟩, -⟩ := hpost
  have h0 := hdx 0 0 (by decide) (by decide)
  have hfin : dx_tFin (dxv 0 0) = true := (hens 0 (by decide) 0 (by decide)).1
  have h0' : c.mem.read .bf16 dx0 = some (dxv 0 0) := h0
  rw [h0'] at hread
  have hf : (dxv 0 0).isFinite = false := Option.some.inj hread
  exact absurd hfin (by rw [show dx_tFin (dxv 0 0) = (dxv 0 0).isFinite from rfl, hf]; decide)

theorem refute : ¬ claim.Holds := refute_hand

end Claims.L2NormBwdV2
