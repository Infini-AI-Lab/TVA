import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The counterexample is the spec's instance `setup_one_request` (`N = 1`, `max_num_reqs = 1`, two
programs): an empty query (`query_start_loc = [0, 0]`), slot `0`, and one computed token
(`num_computed_tokens[0] = 1`); every other byte is `0`. `Post` asks `pos[query_start_loc[0] + 0] = 1`
(`j = 0 ≤ qlen = 0`), but no program writes `pos`, which stays `0`.

The run: program `1` (the zeroing program) has no trip and is finished from the start; program `0`
takes its four loads and its store of `seq_lens[0]`, then its position loop has no trip. That
reaches a configuration where every program is finished (`Outcomes … (.ok fin)`), and `fin` breaks
`Post`; `Correct` says every outcome satisfies `Post`: a contradiction.
-/

namespace Claims.PreparePosSeqLensV2

open TVA

/-- The counterexample: the spec's instance of one request. -/
def bad : Inst := inst_setup_one_request

theorem bad_ok : bad.ok := inst_setup_one_request_ok

/-- The base address of `num_computed_tokens` in `bad`. -/
def c0 : Int := 5 * 2 ^ 34

theorem bad_nct : bad.num_computed_tokens = ⟨c0, 1⟩ := rfl

/-- The initial memory: every byte present, `0`, except the low byte of `num_computed_tokens[0]`,
which is `1`. -/
def mem : Mem := fun a => if a = c0 then some 1 else some 0

theorem valid_mem {d : DType} (b : Buf d) (h0 : 0 ≤ b.base)
    (h1 : b.base + b.len * d.bytes ≤ 2 ^ 64) (h2 : b.base % d.bytes = 0) : b.Valid mem :=
  ⟨h0, h1, h2, fun x _ => by unfold mem; split_ifs <;> simp⟩

theorem bad_pre : Pre bad mem := by
  refine ⟨?_, ?_, ?_, ?_, ?_, fun _ => 0, fun _ => 0, fun _ => 1, ?_, ?_, ?_, ?_⟩
  all_goals try (apply valid_mem <;> norm_num [bad, inst_setup_one_request, DType.bytes])
  · intro i0 hi0
    have : i0 < 2 := by simpa [bad, inst_setup_one_request] using hi0
    interval_cases i0 <;> decide
  · intro i0 hi0
    have : i0 = 0 := by simpa [bad, inst_setup_one_request] using hi0
    subst this; decide
  · intro i0 hi0
    have : i0 = 0 := by simpa [bad, inst_setup_one_request] using hi0
    subst this; decide
  · refine ⟨?_, ?_, ?_, ?_, ?_⟩
    · decide
    · intro r hr
      have : r = 0 := by simpa [bad, inst_setup_one_request] using hr
      subst this; decide
    · refine ⟨?_, ?_⟩ <;> decide
    · intro r hr
      have : r = 0 := by simpa [bad, inst_setup_one_request] using hr
      subst this; refine ⟨by decide, ?_⟩
      show (0 : I64).toInt < ((bad.C : Nat) : Int)
      decide
    · intro r hr
      have : r = 0 := by simpa [bad, inst_setup_one_request] using hr
      subst this
      show 0 ≤ ((1 : I32).toInt) ∧ (1 : I32).toInt ≤ ((2 ^ 22 : Nat) : Int)
      decide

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

/-- Program `1`, the zeroing program, has no trip: it is finished from the start. -/
theorem prog1_done : (model bad).body ((launch bad).ctx 1) = .ret () := rfl

/-- The address of `pos[0]` in `bad`. -/
def pos0 : Int := (bad.pos.ptr 0).addr

/-- The run ends normally: program `0`'s four loads and its store, program `1` finished from the
start; `pos[0]` still holds `0`. -/
theorem bad_run (P : Platform) : ∃ tr c, Reach ((launch bad).env P)
    (Config.start (model bad) (launch bad) mem) tr c ∧ c.Done ∧
    c.mem.read .i64 pos0 = some (IntV.ofInt 0) := by
  refine run_step ⟨0, by decide⟩ (Step.load (Tensor.scalar (IntV.ofInt 0 : I64)) ?l1) ?r1
  case l1 => intro i a h; simp only [Option.some.injEq] at h; subst h; revert i; decide
  refine run_step ⟨0, by decide⟩ (Step.load (Tensor.scalar (IntV.ofInt 1 : I32)) ?l2) ?r2
  case l2 => intro i a h; simp only [Option.some.injEq] at h; subst h; revert i; decide
  refine run_step ⟨0, by decide⟩ (Step.load (Tensor.scalar (IntV.ofInt 0 : I32)) ?l3) ?r3
  case l3 => intro i a h; simp only [Option.some.injEq] at h; subst h; revert i; decide
  refine run_step ⟨0, by decide⟩ (Step.load (Tensor.scalar (IntV.ofInt 0 : I32)) ?l4) ?r4
  case l4 => intro i a h; simp only [Option.some.injEq] at h; subst h; revert i; decide
  refine run_step ⟨0, by decide⟩ (Step.store _ ?s5 (List.Perm.refl _)) ?r5
  case s5 =>
    intro i a h; simp only [Option.some.injEq] at h; subst h
    refine ⟨by decide, fun k _ => ?_⟩
    simp only [Config.start, mem]; split_ifs <;> simp
  refine ⟨[], _, Reach.refl _, ?_, ?_⟩
  · intro i
    match i with
    | ⟨0, _⟩ => rfl
    | ⟨1, h⟩ =>
      have hne : (⟨1, h⟩ : Fin (launch bad).size) ≠ ⟨0, by decide⟩ := by simp
      simp only [Function.update_of_ne hne]
      dsimp only [Config.start]
      exact prog1_done
  · decide

theorem refute_hand : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨tr, c, hr, hdone, hread⟩ := bad_run Device.refPlatform
  obtain ⟨fin, hfin, hpost⟩ := hout (.ok c.mem) ⟨tr, c, hr, hdone, rfl⟩
  cases hfin
  obtain ⟨pos, seqv, idx, qf, nct, hrp, -, hri, hrq, hrc, ⟨-, hp, -⟩, -⟩ := hpost
  have e1 := hrp 0 (by decide)
  have e2 := hri 0 (by decide)
  have e3 := hrq 0 (by decide)
  have e4 := hrq 1 (by decide)
  have e5 := hrc 0 (by decide)
  have f1 : c.mem.read .i64 (bad.pos.ptr (posIdx bad 0)).addr = some (0 : I64) := hread
  have f2 : mem.read .i64 (bad.idx_mapping.ptr (idx_mappingIdx bad 0)).addr = some (0 : I64) := by decide
  have f3 : mem.read .i32 (bad.query_start_loc.ptr (query_start_locIdx bad 0)).addr = some (0 : I32) := by decide
  have f4 : mem.read .i32 (bad.query_start_loc.ptr (query_start_locIdx bad 1)).addr = some (0 : I32) := by decide
  have f5 : mem.read .i32 (bad.num_computed_tokens.ptr (num_computed_tokensIdx bad 0)).addr = some (1 : I32) := by decide
  rw [f1] at e1; rw [f2] at e2; rw [f3] at e3; rw [f4] at e4; rw [f5] at e5
  have hpos : pos 0 = 0 := (Option.some.inj e1).symm
  have hidx : idx 0 = 0 := (Option.some.inj e2).symm
  have hq0 : qf 0 = 0 := (Option.some.inj e3).symm
  have hq1 : qf 1 = 0 := (Option.some.inj e4).symm
  have hnct : nct 0 = 1 := (Option.some.inj e5).symm
  have := hp 0 (by decide) 0 (by simp [qlen, qsl, hq0, hq1])
  have h1 : (0 : I32).toInt = 0 := by decide
  have h2 : (0 : I64).toInt = 0 := by decide
  simp only [qsl, computed, slot, hq0, hidx, h1, h2, Int.toNat_zero, add_zero, zero_add,
    Nat.cast_zero] at this
  rw [hpos, hnct] at this
  revert this
  decide

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := refute_hand

end Claims.PreparePosSeqLensV2
