import Proof.Helpers
import TVA.Proof

/-!
# Exact `float32` values: the constants `64.0` and `1.0`, and small integers

The constants Triton builds for the Python floats `64.0` and `1.0` are finite `float32` values of
value `64` and `1`; an integer of magnitude below `2^24` converts to `float32` exactly
(`itof_exact`), so `tl.cast(max_seq_len, tl.float32)` and the `float32` core count are exact.
-/

namespace Claims.NumKvSplits

open TVA

/-- `2^24` is below `float32`'s largest value. -/
theorem two24_le_maxVal32 : (2 : ℚ) ^ 24 ≤ Format.binary32.maxVal := by
  rw [Format.binary32_maxVal]; norm_num

/-- **An integer of magnitude at most `2^24` converts to `float32` exactly**, by any of the
alternatives `tl.ItofRel` allows. -/
theorem itof_exact {z : ℤ} (hz : |z| ≤ 2 ^ 24) {r : F32} (h : tl.ItofRel .binary32 z r) :
    r.isFinite = true ∧ r.toRat = z :=
  (tl.ItofRel.exact Format.binary32_std hz h).imp_right And.left

/-- The constant `c64` (`64.0`) is the finite value `64`. -/
theorem c64_val : c64.isFinite = true ∧ c64.toRat = 64 := by
  unfold c64; constructor <;> decide +kernel

/-- The constant `c1` (`1.0`) is the finite value `1`. -/
theorem c1_val : c1.isFinite = true ∧ c1.toRat = 1 := by
  unfold c1; rw [FloatV.litF32_one]
  exact ⟨FloatV.isFinite_ofRat_one_f32, FloatV.toRat_ofRat_one_f32⟩

end Claims.NumKvSplits
