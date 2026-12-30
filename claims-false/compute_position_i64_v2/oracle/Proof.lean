import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The counterexample: one request (`bs = 1`, one program) without prefixes, of length
`extend_seq_lens[0] = 1`; every other byte is `0`. `Post` asks `extend_start_loc[0]` to hold
`extend_seq_lens[0] = 1`, but the program stores its running sum over the requests before it,
`0`.

The run of program `0`: the conversion of `pid` (`env`, `pick`), the load of its length, the
conversion of the initial `0` (`env`, `pick`), the empty loop over `range(pid)`, `tl.cdiv` (a
`pick`), one trip of the block loop (`env`, `pick` for the conversion, the masked store of
`positions[0]`), then the conversion of the start (`env`, `pick`) and its store to
`extend_start_loc[0]`. That reaches a configuration where the program is finished
(`Outcomes … (.ok fin)`), and `fin` reads `0` at `extend_start_loc[0]`, which breaks `Post`;
`Correct` says every outcome satisfies `Post`: a contradiction.
-/

namespace Claims.ComputePositionV2

open TVA

/-- The counterexample: the spec's instance `setup_single_token` (one request, no prefixes, one position). -/
def bad : Inst := inst_setup_single_token

/-- The initial memory: every byte present, `0`, except the low byte of `extend_seq_lens[0]`
(at `4 * 2^34`), which is `1`. -/
def mem : Mem := fun a => if a = 4 * 2 ^ 34 then some 1 else some 0

theorem bad_ok : bad.ok := inst_setup_single_token_ok

theorem mem_present (x : Int) : mem x ≠ none := by
  unfold mem; split_ifs <;> simp

theorem valid_mem {d : DType} (b : Buf d) (h0 : 0 ≤ b.base)
    (h1 : b.base + b.len * d.bytes ≤ 2 ^ 64) (h2 : b.base % d.bytes = 0) : b.Valid mem :=
  ⟨h0, h1, h2, fun x _ => mem_present x⟩

/-- `extend_seq_lens[0]` reads `1`. -/
theorem seq0 : mem.read .i32 (bad.extend_seq_lens.ptr ((0 : Nat) : Int)).addr = some (IntV.ofInt 1) := by
  decide +kernel

/-- The values of the lengths: `1` at request `0`, `0` elsewhere (every other byte is `0`). -/
def seqv : Nat → I32 := fun i => if i = 0 then IntV.ofInt 1 else IntV.ofInt 0

theorem bad_pre : Pre bad mem := by
  refine ⟨?_, ?_, fun h => by simp [bad, inst_setup_single_token] at h, ?_, seqv, fun _ => IntV.ofInt 0, ?_,
    fun h => by simp [bad, inst_setup_single_token] at h, ⟨?_, ?_⟩⟩
  all_goals try (apply valid_mem <;> norm_num [bad, inst_setup_single_token, DType.bytes])
  · intro i hi
    have : i = 0 := by simp [bad, inst_setup_single_token] at hi; omega
    subst this
    exact seq0
  · intro b hb
    have : b = 0 := by simp [bad, inst_setup_single_token] at hb; omega
    subst this
    have h1 : len bad seqv 0 = 1 := by simp [len, seqv, IntV.toInt, IntV.ofInt]
    have h2 : pre bad (fun _ => IntV.ofInt 0) 0 = 0 := by simp [pre, bad, inst_setup_single_token]
    have h3 : start bad seqv 0 = 0 := by simp [start]
    refine ⟨⟨⟨?_, ?_⟩, ?_⟩, ?_⟩ <;> simp only [h1, h2, h3] <;> norm_num
  · have h1 : len bad seqv 0 = 1 := by simp [len, seqv, IntV.toInt, IntV.ofInt]
    have h3 : start bad seqv 1 = 1 := by simp [start, h1]
    show start bad seqv 1 ≤ ((1 : Nat) : Int)
    rw [h3]; norm_num

/-! ## The run -/

/-- A trace from `c'` after one step from `c` is a trace from `c`. -/
theorem Reach.head {N : Nat} {E : Env} {c c' c'' : Config N} {ev : Fin N × Event}
    {tr : List (Fin N × Event)} (s : LStep E c ev c') (h : Reach E c' tr c'') :
    Reach E c (ev :: tr) c'' := by
  induction h with
  | refl => exact Reach.tail (Reach.refl _) s
  | tail _ s' ih => exact Reach.tail ih s'

/-- Run program `i` one step, then go on from the configuration it leaves. -/
theorem run_step {N : Nat} {E : Env} {c : Config N} {Q : Config N → Prop} (i : Fin N)
    {m' : Mem} {p' : Prog Unit} {e : Event} (hs : Step E c.mem (c.progs i) (.next m' p' e))
    (h : ∃ tr c'', Reach E ⟨m', Function.update c.progs i p'⟩ tr c'' ∧ Q c'') :
    ∃ tr c'', Reach E c tr c'' ∧ Q c'' := by
  obtain ⟨tr, c'', hr, hq⟩ := h
  exact ⟨_, c'', Reach.head (LStep.step i hs) hr, hq⟩

/-- The conversion of an `int32` tensor to `int64`: its values, sign-extended. -/
theorem conv_32_64 {α : Type} {E : Env} {m : Mem} {P : Platform} {s : Shape} (x : Tensor s I32)
    {k : Tensor s I64 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .i64 x) k)
      (.next m (k (x.map fun v => IntV.ofInt v.toInt)) .silent) :=
  Step.pick _ (fun _ => rfl)

/-- The conversion of an `int64` tensor to `int32`: its values, wrapped. -/
theorem conv_64_32 {α : Type} {E : Env} {m : Mem} {P : Platform} {s : Shape} (x : Tensor s I64)
    {k : Tensor s I32 → Prog α} :
    Step E m (.pick (Site.convert P s .i64 .i32 x) k)
      (.next m (k (x.map fun v => IntV.ofInt v.toInt)) .silent) :=
  Step.pick _ (fun _ => rfl)

/-- A scalar partial computation (`//`) with the result `r`. -/
theorem lanes0 {α β : Type} {E : Env} {m : Mem} {g : Idx [] → Option β} (r : β)
    {k : Tensor [] β → Prog α} (h : g () = some r) :
    Step E m (.pick (Site.lanes [] β g) k) (.next m (k (Tensor.scalar r)) .silent) :=
  Step.pick _ (fun i => by cases i; exact h)

/-- The address of `extend_start_loc[0]` in `bad`. -/
def esl0 : Int := (bad.extend_start_loc.ptr 0).addr

/-- The run ends normally, with `0` in `extend_start_loc[0]`. -/
theorem bad_run (P : Platform) : ∃ tr c, Reach ((launch bad).env P)
    (Config.start (model bad) (launch bad) mem) tr c ∧ c.Done ∧
    c.mem.read .i32 esl0 = some (IntV.ofInt 0) := by
  -- line 73: `pid`, converted to `int64`
  refine run_step ⟨0, by decide⟩ Step.env ?r1
  refine run_step ⟨0, by decide⟩ (conv_32_64 _) ?r2
  -- line 76: the length `1`
  refine run_step ⟨0, by decide⟩ (Step.load (Tensor.scalar (IntV.ofInt 1 : I32)) ?l3) ?r3
  case l3 =>
    intro i a h; simp only [Option.some.injEq] at h; subst h; revert i
    dsimp only [Config.start]; decide
  -- line 79: the initial `0`, converted to `int64`; `range(0)` has no trip
  refine run_step ⟨0, by decide⟩ Step.env ?r4
  refine run_step ⟨0, by decide⟩ (conv_32_64 _) ?r5
  -- line 83: `tl.cdiv(1, 512) = 1`
  refine run_step ⟨0, by decide⟩ (lanes0 (IntV.ofInt 1 : I32) ?d6) ?r6
  case d6 => decide
  -- lines 84-90: one trip; the values converted to `int64`, then the masked store
  refine run_step ⟨0, by decide⟩ Step.env ?r7
  refine run_step ⟨0, by decide⟩ (conv_32_64 _) ?r8
  refine run_step ⟨0, by decide⟩ (Step.store _ ?s9 (List.Perm.refl _)) ?r9
  case s9 =>
    intro i a h
    simp only [tl.addrs] at h
    split_ifs at h with hm
    cases h
    refine ⟨?_, fun k _ => ?_⟩
    · revert hm; revert i; decide +kernel
    · simp only [Config.start]; exact mem_present _
  -- line 91: the start, converted to `int32`, and its store
  refine run_step ⟨0, by decide⟩ Step.env ?r10
  refine run_step ⟨0, by decide⟩ (conv_64_32 _) ?r11
  refine run_step ⟨0, by decide⟩ (Step.store _ ?s12 (List.Perm.refl _)) ?r12
  case s12 =>
    intro i a h; simp only [Option.some.injEq] at h; subst h
    dsimp only
    apply writeAll_writable
    exact ⟨by decide +kernel, fun k _ => by simp only [Config.start]; exact mem_present _⟩
  refine ⟨[], _, Reach.refl _, ?_, ?_⟩
  · intro i
    match i with
    | ⟨0, _⟩ => rfl
  · dsimp only
    decide +kernel

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨tr, c, hr, hdone, hread⟩ := bad_run Device.refPlatform
  obtain ⟨fin, hfin, hpost⟩ := hout (.ok c.mem) ⟨tr, c, hr, hdone, rfl⟩
  cases hfin
  obtain ⟨posv, stv, pfv, sqv, -, hrs, -, hrsq, ⟨-, hens⟩, -⟩ := hpost
  -- the final start reads `0`
  have hst : stv 0 = IntV.ofInt 0 := by
    have h0 := hrs 0 (by decide)
    rw [show (bad.extend_start_loc.ptr ((extend_start_locIdx bad 0 : Nat) : Int)).addr = esl0 from rfl,
      hread] at h0
    exact (Option.some.inj h0).symm
  -- the length reads `1`
  have hsq : sqv 0 = IntV.ofInt 1 := by
    have h0 := hrsq 0 (by decide)
    rw [show (bad.extend_seq_lens.ptr ((extend_seq_lensIdx bad 0 : Nat) : Int)).addr =
      (bad.extend_seq_lens.ptr ((0 : Nat) : Int)).addr from rfl, seq0] at h0
    exact (Option.some.inj h0).symm
  have h1 := hens 0 (by decide)
  rw [hst] at h1
  simp only [start, Finset.sum_range_succ, Finset.sum_range_zero, zero_add, len, hsq] at h1
  revert h1
  decide

end Claims.ComputePositionV2
