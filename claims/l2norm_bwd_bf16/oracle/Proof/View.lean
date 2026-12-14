import Claim
import TVA.Proof
import Proof.Facts

/-!
# `l2norm_bwd_bf16`: a buffer read at its dtype

For a buffer `b : Buf t` with `t = t0`, the buffer `⟨b.base, b.len⟩ : Buf t0` has the same elements, the
same validity and the same pointers.
-/

namespace Claims.L2NormBwd

open TVA

theorem buf_valid_of {t t0 : DType} (b : Buf t) (h : t = t0) (m : Mem) :
    b.Valid m ↔ (⟨b.base, b.len⟩ : Buf t0).Valid m := by subst h; exact Iff.rfl

end Claims.L2NormBwd
