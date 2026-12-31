import Proof.Helpers
import TVA.Proof

/-!
# Exact `float32` values: the constants `64.0` and `1.0`, and small integers

The constants Triton builds for the Python floats `64.0` and `1.0` are finite `float32` values of
value `64` and `1`. An integer of magnitude below `2^24` converts to `float32` exactly (the kit's
`tl.ItofRel.binary32_exact_rat`), so `tl.cast(max_seq_len, tl.float32)` and the `float32` core
count are exact.
-/

namespace Claims.NumKvSplits

open TVA

/-- The constant `c64` (`64.0`) is the finite value `64`. -/
theorem c64_val : c64.isFinite = true ∧ c64.toRat = 64 := by
  unfold c64; constructor <;> decide +kernel

/-- The constant `c1` (`1.0`) is the finite value `1`. -/
theorem c1_val : c1.isFinite = true ∧ c1.toRat = 1 := by
  unfold c1; rw [FloatV.litF32_one]
  exact ⟨FloatV.isFinite_ofRat_one_f32, FloatV.toRat_ofRat_one_f32⟩

end Claims.NumKvSplits
