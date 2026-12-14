import Claim

namespace Claims.GdnGating

open TVA

/-- The `float32` constant Triton builds for the Python number `1.0` (and the integer `1`): its
`float64` pattern `0x3FF0000000000000`, in the dtype of the operation (`float32`). It is `beta`,
`1 / beta` (the compile-time `1.0`), and the `1` of `1 + tl.exp(...)` and of `tl.sigmoid`'s
`1 / (1 + math.exp(-x))`. -/
def oneF32 : F32 := FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000)

/-- The `float32` constant Triton builds for the Python number `20.0`, the default `threshold`
(`float64` pattern `0x4034000000000000`). -/
def twentyF32 : F32 := FloatV.litF32 (FloatV.ofPat 0x4034000000000000)

/-- An instance (all zeros): the generated tolerance functions (`spRef`, `gRef`, `gTol`, ...) take an
instance they do not use; `spRefP := spRef d0`, ... are them without it, for the lemmas about
numbers. -/
def d0 : Inst where
  batch := 0
  H := 0
  stride_a := 0
  stride_b := 0
  A_log := ⟨0, 0⟩
  a := ⟨0, 0⟩
  b := ⟨0, 0⟩
  dt_bias := ⟨0, 0⟩
  g := ⟨0, 0⟩
  bout := ⟨0, 0⟩

/-- `tl.exp` of `t` has room in `float32` (`ExpRoom`, without the instance it ignores). -/
abbrev ExpRoomP : ℝ → Prop := ExpRoom d0
/-- The exact softplus (`spRef`). -/
noncomputable abbrev spRefP : ℝ → ℝ := spRef d0
/-- The exact decay (`gRef`). -/
noncomputable abbrev gRefP : ℝ → ℝ → ℝ := gRef d0
/-- The exact write strength (`sigRef`). -/
noncomputable abbrev sigRefP : ℝ → ℝ := sigRef d0
/-- The scale of `g`'s tolerance (`gMag`). -/
noncomputable abbrev gMagP : ℝ → ℝ → ℝ := gMag d0
/-- The relative tolerance of `g` (`gEps`). -/
noncomputable abbrev gEpsP : ℝ → ℝ := gEps d0
/-- The tolerance of `g` (`gTol`). -/
noncomputable abbrev gTolP : ℝ → ℝ → ℝ := gTol d0
/-- The tolerance of `beta_output` (`bTol`). -/
noncomputable abbrev bTolP : ℝ → ℝ := bTol d0

end Claims.GdnGating
