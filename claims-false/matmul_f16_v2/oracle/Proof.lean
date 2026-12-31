import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim says nothing of the length of `a`'s storage. The counterexample: the host's contiguous
`1 × 128 × 128` launch (one program) with an `a` of **one** element, in a memory holding exactly
the three buffers' bytes. Program `0` takes only silent steps (its integer `//` and `%`, the eight
`tl.assume`s, the loop bound, the conversion of the load's `other`) before its first memory
access, the load of `a`'s first tile; that load's lane `(0, 1)` is enabled (`1 < K`) and reads
element `1` of `a`, two bytes after `a`'s end, which are not present: undefined behaviour
(`Step.loadUB`), so the launch has the outcome `ub`, which `Correct` excludes.
-/

namespace Claims.MatmulV2

open TVA

/-- The counterexample: the host's contiguous `1 × 128 × 128` launch with an `a` of one element. -/
def bad : Inst where
  M := 1
  N := 128
  K := 128
  stride_am := 128
  stride_ak := 1
  stride_bk := 128
  stride_bn := 1
  stride_cm := 128
  stride_cn := 1
  a := ⟨2 ^ 32, 1⟩
  b := ⟨2 ^ 34, 16384⟩
  c := ⟨2 ^ 36, 128⟩

/-- It is covered: every generated condition holds (`a`'s length is not one of them). -/
theorem bad_ok : bad.ok where
  M_int32 := by norm_num [bad, steps]
  N_int32 := by norm_num [bad, steps]
  K_int32 := by norm_num [bad, steps]
  stride_am_int32 := by norm_num [bad, steps]
  stride_ak_int32 := by norm_num [bad, steps]
  stride_bk_int32 := by norm_num [bad, steps]
  stride_bn_int32 := by norm_num [bad, steps]
  stride_cm_int32 := by norm_num [bad, steps]
  stride_cn_int32 := by norm_num [bad, steps]
  M_le := by norm_num [bad, steps]
  N_le := by norm_num [bad, steps]
  K_le := by norm_num [bad, steps]
  strides_pos := by norm_num [bad, steps]
  a_fit := by norm_num [bad, steps]
  b_fit := by norm_num [bad, steps]
  cm_fit := by norm_num [bad, steps]
  cn_fit := by norm_num [bad, steps]
  M_ctx := by norm_num [bad, steps]
  N_dim := by norm_num [bad, steps]
  K_dim := by norm_num [bad, steps]
  translated := by norm_num [bad, Translated.Claims.MatmulV2.matmul_kernel_ok, Translated.Claims.MatmulV2.gen_matmul_kernel_ok, tl.py.floordiv, Int.fdiv_eq_ediv]
  b_fits := by intros; simp only [bIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  c_fits := by intros; simp only [cIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  c_inj := by intros; simp only [cIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega
  c_a_disj := by
    rw [Set.disjoint_left]
    rintro w ⟨j, ⟨i0, i1, h0, h1, rfl⟩, hw⟩ ⟨k, ⟨i0', i1', h0', h1', rfl⟩, hw'⟩
    simp only [Buf.ptr, Mem.span, bad, cIdx, aIdx, Set.mem_ofPred_eq, DType.bytes] at hw hw' h0 h1 h0' h1'
    omega
  c_b_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes, Bool.false_eq_true, ↓reduceIte] at hz hz' <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [cIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [bIdx, bad, Bool.false_eq_true, ↓reduceIte] at * <;> omega)
  grid_x := by norm_num [bad, steps]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    rcases hs with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
    all_goals exact tritonOk_of (by decide) (by decide)


/-- The initial memory: exactly the bytes of the three buffers are present (all `0`). -/
def mem : Mem := fun z =>
  if (2 ^ 32 ≤ z ∧ z < 2 ^ 32 + 2) ∨ (2 ^ 34 ≤ z ∧ z < 2 ^ 34 + 32768) ∨
      (2 ^ 36 ≤ z ∧ z < 2 ^ 36 + 256) then some 0 else none

theorem bad_pre : Pre bad mem := by
  refine ⟨⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩, ⟨?_, ?_, ?_, ?_⟩⟩
  all_goals first
    | (intro z hz
       simp only [Buf.bytes, bad, DType.bytes, Set.mem_ofPred_eq] at hz
       simp only [mem]
       split_ifs with h
       · simp
       · omega)
    | norm_num [bad, DType.bytes]

/-- Program `0` runs its index arithmetic, its `tl.assume`s, the loop bound and the conversion of
the load's `other`, all silent steps, and arrives at the load of `a`, whose lane `(0, 1)` reads
element `1` of `a`: the two bytes after `a`'s end. -/
theorem bad_prog (P : Platform) : ∃ q, Silent ((launch bad).env P) mem
    ((model bad).body ((launch bad).ctx 0)) q ∧ Step ((launch bad).env P) mem q .ub := by
  refine ⟨?q, ?h1, ?h2⟩
  case h1 =>
    -- `num_pid_m`, `num_pid_n`, `group_id`, `pid_m`'s two `%`, `pid_n`'s `%` and `//`
    refine .step (Step.lanes (by decide)) ?_
    refine .step (Step.lanes (by decide)) ?_
    refine .step (Step.lanes (by decide)) ?_
    refine .step (Step.lanes (by decide)) ?_
    refine .step (Step.lanes (by decide)) ?_
    refine .step (Step.lanes (by decide)) ?_
    refine .step (Step.lanes (by decide)) ?_
    -- the eight `tl.assume`s
    refine .step (Step.guard (by decide)) ?_
    refine .step (Step.guard (by decide)) ?_
    refine .step (Step.guard (by decide)) ?_
    refine .step (Step.guard (by decide)) ?_
    refine .step (Step.guard (by decide)) ?_
    refine .step (Step.guard (by decide)) ?_
    refine .step (Step.guard (by decide)) ?_
    refine .step (Step.guard (by decide)) ?_
    -- `offs_am`, `offs_bn` (`%`), and the loop bound `cdiv(K, 64)`
    refine .step (Step.lanes (by decide +kernel)) ?_
    refine .step (Step.lanes (by decide +kernel)) ?_
    refine .step (Step.lanes (by decide)) ?_
    -- the loop runs (`RangeOk`), twice; its first trip converts `other` to `float16`
    simp only [Prog.bind, tl.forRange]
    rw [ite_eq_left (by decide)]
    generalize hT : tl.tripCount _ _ _ = T
    obtain rfl : T = 2 := by rw [← hT]; decide
    refine .step Step.env ?_
    refine .step Step.convert_f32_f16 ?_
    exact .refl _
  case h2 =>
    exact Step.loadUB ⟨(((0 : Fin 128), (1 : Fin 64), ()) : Idx [128, 64]), 2 ^ 32 + 2, by decide,
      by decide⟩

/-- The launch can end in undefined behaviour. -/
theorem bad_ub (P : Platform) : Outcomes ((launch bad).env P) (model bad) (launch bad) mem .ub := by
  obtain ⟨q, hs, hq⟩ := bad_prog P
  obtain ⟨tr, htr⟩ := Silent.reach hs (Config.start (model bad) (launch bad) mem).progs
    ⟨0, by decide⟩ rfl
  exact ⟨tr, _, htr, ⟨0, by decide⟩, by simpa using hq⟩

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds :=
  Claim.not_holds_of_ub claim Device.ref_ok bad_ok bad_pre (bad_ub _)

end Claims.MatmulV2
