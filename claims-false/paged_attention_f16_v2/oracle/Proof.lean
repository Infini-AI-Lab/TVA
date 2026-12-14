import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The claim bounds the grid `(num_seqs, num_heads, 1)` only by `num_seqs·num_heads < 2^31` and
`num_seqs < 2^31`; CUDA also needs the grid's `y`, `num_heads`, below `2^16` (`Launch.Valid`). The
counterexample: one sequence and `2^16` heads (one key/value head, `HEAD_DIM = 128`,
`PAGE_SIZE = 16`, one page), in a memory of zeros. It is covered, but its launch is not valid,
which `Correct` requires.
-/

namespace Claims.PagedAttentionV2

open TVA

/-- The counterexample: one sequence, `2^16` heads. -/
def bad : Inst := canon 1 (2 ^ 16) 1 128 16 1 1 sc128

theorem bad_ok : bad.ok :=
  canon_ok 1 (2 ^ 16) 1 128 16 1 1 sc128 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    ⟨7, by norm_num, by norm_num⟩ ⟨4, by norm_num, by norm_num⟩ (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) sc128_ok (by norm_num) (by norm_num)

theorem bad_pre : Pre bad testMem := by
  have hv : ∀ {dt : DType} (b : Buf dt), 0 ≤ b.base → b.base + b.len * dt.bytes ≤ 2 ^ 64 →
      b.base % dt.bytes = 0 → b.Valid testMem := fun b h1 h2 h3 => ⟨h1, h2, h3, fun _ _ => by simp [testMem]⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  all_goals try exact hv _ (by simp [bad, canon]) (by simp [bad, canon, DType.bytes]) (by simp [bad, canon, DType.bytes])
  intro s hs
  have hs0 : s = 0 := by simp only [bad, canon] at hs; omega
  subst hs0
  obtain ⟨v, hrd, hv0⟩ := testMem_read (a := (bad.seq_lens.ptr ((0 : ℕ) : ℤ)).addr)
    ⟨by simp [bad, canon, Buf.ptr, DType.bytes], by simp [bad, canon, Buf.ptr, DType.bytes],
      by simp [bad, canon, Buf.ptr, DType.bytes]⟩
  refine ⟨v, hrd, by omega, by rw [hv0]; positivity, by rw [hv0]; norm_num, fun j hj => ?_⟩
  rw [hv0] at hj
  omega

/-- The launch is not valid: the grid's `y` is `2^16`. -/
theorem bad_invalid : ¬ (launch bad).Valid := by
  intro hv
  have := hv.2.1
  simp [launch, bad, canon] at this

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  exact bad_invalid (h Device.refPlatform Device.ref_ok bad bad_ok testMem bad_pre).1

end Claims.PagedAttentionV2
