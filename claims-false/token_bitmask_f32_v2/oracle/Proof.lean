import Proof.Basic
import Proof.Run

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The kernel sets to `-∞` exactly the logits whose bit `c % 32` (the least significant first) is
`0`, and leaves every other byte as it was. The files `Proof/*` walk one program of any covered
launch (`safe_program`); `frame_correct` gathers them: every outcome is a normal end, and every byte
outside the cells some program writes (`W`: the tokens whose bit `c % 32` is `0`) is unchanged.

The counterexample: the spec's instance `setup_bs1_v32000` (one row, vocabulary `32000`), every
byte `0` except the low byte of `bitmask[0, 0]`, which is `1`. Token `0`'s bit `0` is `1`: no
program writes `logits[0, 0]`, so the final memory still reads `0.0` there. `Post` reads bit
`31 - 0 = 31` of `bitmask[0, 0] = 1`, which is `0`, and asks `logits[0, 0] = -∞`: a contradiction.
-/

namespace Claims.TokenBitmaskV2

open TVA

/-! ## Every covered launch: the frame of its writes -/

/-- A program's writes are logits elements. -/
theorem W_sub {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (p : Nat) :
    W d init p ⊆ d.logits.elems (logitsElems d) :=
  Buf.elems_mono d.logits (progElems_sub hd hpre)

/-- A program writes nothing any program reads. -/
theorem W_disj_R {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (p : Nat) :
    Disjoint (W d init p) (R d) := by
  refine Disjoint.mono_left (W_sub hd hpre p) ?_
  refine Disjoint.union_right hd.logits_bitmask_disj ?_
  cases h : d.hasIdx
  · simp only [Bool.false_eq_true, ↓reduceIte]
    exact Set.disjoint_empty _
  · simp only [↓reduceIte]
    exact hd.logits_indices_disj h

/-- Every covered launch ends normally, and every byte no program writes is unchanged. -/
theorem frame_correct {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (P : Platform) :
    Correct ((launch d).env P) (model d) (launch d) init
      (fun fin => ∀ x, (∀ p : Nat, x ∉ W d init p) → fin x = init x) := by
  refine correct_of_safe (fun _ => R d) (fun i => W d init (i : Nat))
    (fun i m => Q d init (i : Nat) m) (launch_valid hd) (fun i => safe_program hd hpre _ i)
    (fun i j hij => Disjoint.union_right (W_disj_R hd hpre i)
      (Buf.elems_disjoint d.logits (progElems_disjoint hd hpre (fun h => hij (Fin.ext h)))))
    (fun i => (W_disj_R hd hpre i).symm) ?_
  intro fin _ hfr x hx
  exact hfr x (fun i => hx i)

/-! ## The counterexample -/

/-- The instance: the spec's `setup_bs1_v32000`. -/
def bad : Inst := inst_setup_bs1_v32000

theorem bad_ok : bad.ok := inst_setup_bs1_v32000_ok

/-- The initial memory: every byte present and `0`, except the low byte of `bitmask[0, 0]`
(at `2 * 2^34`), which is `1`. -/
def mem : Mem := fun a => if a = 2 * 2 ^ 34 then some 1 else some 0

theorem mem_present (x : Int) : mem x ≠ none := by
  unfold mem; split_ifs <;> simp

theorem valid_mem {d : DType} (b : Buf d) (h0 : 0 ≤ b.base)
    (h1 : b.base + b.len * d.bytes ≤ 2 ^ 64) (h2 : b.base % d.bytes = 0) : b.Valid mem :=
  ⟨h0, h1, h2, fun x _ => mem_present x⟩

theorem bad_pre : Pre bad mem := by
  refine ⟨?_, ?_, fun h => by simp [bad, inst_setup_bs1_v32000] at h, fun _ => IntV.ofInt 0,
    fun h => by simp [bad, inst_setup_bs1_v32000] at h,
    ⟨fun h => by simp [bad, inst_setup_bs1_v32000] at h,
     fun h => by simp [bad, inst_setup_bs1_v32000] at h⟩⟩
  all_goals (apply valid_mem <;> norm_num [bad, inst_setup_bs1_v32000, DType.bytes])

/-- `bitmask[0, 0]` reads `1`. -/
theorem bm0 : mem.read .i32 (bad.bitmask.ptr ((bitmaskIdx bad 0 0 : Nat) : Int)).addr =
    some (IntV.ofInt 1) := by
  decide +kernel

/-- `logits[0, 0]` does not read `-∞` initially (its bytes are `0`). -/
theorem lg0 : mem.read .f32 (bad.logits.ptr ((logitsIdx bad 0 0 : Nat) : Int)).addr ≠
    some (FloatV.negInf : F32) := by
  decide +kernel

/-- Token `0`'s bit `0` is `1`: row `0`, token `0` is no cell a program writes. -/
theorem not_Mk {k c : Nat} (hM : Mk bad mem k c) (h0 : (0 : Int) = cell bad mem k c) : False := by
  have hrow : rowOf bad mem k = (k : Int) := by simp [rowOf, bad, inst_setup_bs1_v32000]
  have hk : k = 0 ∧ c = 0 := by
    unfold cell at h0
    rw [hrow] at h0
    simp only [bad, inst_setup_bs1_v32000] at h0
    omega
  obtain ⟨rfl, rfl⟩ := hk
  have hb := hM.2.2
  rw [hrow] at hb
  revert hb
  decide +kernel

/-- No program writes a byte of `logits[0, 0]`. -/
theorem not_W {x : Int} (hx : x ∈ Mem.span .f32 (bad.logits.ptr ((logitsIdx bad 0 0 : Nat) : Int)).addr)
    (p : Nat) : x ∉ W bad mem p := by
  rintro ⟨j, ⟨k, c, hM, -, hj⟩, hxj⟩
  by_cases hj0 : (j : Int) = ((logitsIdx bad 0 0 : Nat) : Int)
  · rw [hj0] at hj
    exact not_Mk hM (by rw [← hj]; rfl)
  · exact Set.disjoint_left.mp (bad.logits.span_disjoint hj0) hxj hx

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, hwb, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok mem bad_pre
  obtain ⟨-, -, hout'⟩ := frame_correct bad_ok bad_pre Device.refPlatform
  obtain ⟨o, ho⟩ := hwb.exists_outcome
  obtain ⟨fin, rfl, hpost⟩ := hout o ho
  obtain ⟨fin', hfin', hfr⟩ := hout' _ ho
  cases hfin'
  obtain ⟨lv, bv, iv, hrl, hrb, -, ⟨hens⟩, -⟩ := hpost
  -- the bitmask word reads `1`
  have hb : bv 0 0 = IntV.ofInt 1 := by
    have h0 := hrb 0 0 (by decide) (by decide)
    rw [bm0] at h0
    exact (Option.some.inj h0).symm
  -- `Post`'s bit of token `0` is `0`
  have hcl : cleared bad bv iv 0 0 := by
    unfold cleared
    have hr : Int.toNat (row bad iv 0) = 0 := by simp [row, bad, inst_setup_bs1_v32000]
    rw [hr, hb]
    decide
  have hneg := hens 0 (by decide) 0 (by decide) hcl
  have hr : Int.toNat (row bad iv 0) = 0 := by simp [row, bad, inst_setup_bs1_v32000]
  rw [hr] at hneg
  -- the final memory still reads `0.0` at `logits[0, 0]`
  have hl := hrl 0 0 (by decide) (by decide)
  rw [Mem.read_congr (fun x hx => hfr x (not_W hx)), hneg] at hl
  exact lg0 hl

end Claims.TokenBitmaskV2
