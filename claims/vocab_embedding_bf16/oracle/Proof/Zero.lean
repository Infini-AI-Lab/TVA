import Claim
import TVA.Proof

/-!
# The `bfloat16` `+0` the kernel uses as the load's masked-off value

`other = tl.convert .f32 .bf16 (tl.full [BLOCK_H] (litF32 (ofPat 0)))`: every element is the
`float32` `+0` rounded to `bfloat16`, which is `+0`.
-/

namespace Claims.VocabEmbedding

open TVA

/-- Rounding the `float32` `+0` to `bfloat16` gives the `bfloat16` `+0`. -/
theorem cvt_zero_f32_bf16 :
    (FloatV.cvt (FloatV.litF32 (FloatV.ofPat 0) : F32) : BF16) = FloatV.ofPat 0 := by
  rw [FloatV.litF32_ofPat_zero, FloatV.cvt_ofPat_zero Format.binary32_regular]

/-- Any conversion of the `float32` `+0` to `bfloat16` is `+0`. -/
theorem convRel_bf16_zero {P : Platform} {r : BF16}
    (h : ConvRel P .f32 .bf16 (FloatV.litF32 (FloatV.ofPat 0) : F32) r) :
    r = FloatV.ofPat 0 := by
  have hnf : (FloatV.cvt (FloatV.litF32 (FloatV.ofPat 0) : F32) : BF16).isNaN = false := by
    rw [cvt_zero_f32_bf16]
    rw [FloatV.isNaN_ofPat (f := Format.bfloat16) (by norm_num)]
    decide
  have h' := (FloatRel.iff_of_std (P := P) (f := .binary32) (g := .bfloat16) (by decide)
    (by decide) (by decide)).mp h
  rw [FloatV.NaNEq.eq h' hnf, cvt_zero_f32_bf16]

end Claims.VocabEmbedding
