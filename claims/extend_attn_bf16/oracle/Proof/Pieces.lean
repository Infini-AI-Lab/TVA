import Proof.Base
import TVA

/-!
# The kernel body, cut into named pieces

The scalars the kernel computes before its early exit are the fields of `Sc`; `LoopSt` is what its
two loops carry; `maskNP` and `finalMaskP` name the expressions of the cached-part loop's masks that
the lane lemmas are about.
-/

namespace Claims.ExtendAttn

open TVA

/-- The scalars the kernel computes before its early exit (lines 195-207), in the model's types:
the grid axes, `cur_head // kv_group_num`, `qo_indptr[cur_seq]` and the number of new tokens,
`kv_indptr[cur_seq]` and the cached-part length, and their sum. -/
structure Sc (d : Inst) where
  cur_seq : I32
  cur_head : I32
  cur_block_m : I32
  cur_kv_head : I32
  cur_seq_extend_start_idx : QI d.cm
  cur_seq_len_extend : QI d.cm
  cur_seq_kv_start_idx : I32
  cur_seq_len_prefix : I32
  cur_seq_len : QI d.cm

/-- What the loops carry: the accumulator, `deno` and `e_max`. -/
abbrev LoopSt (d : Inst) : Type :=
  Tensor [d.BM, d.BD] F32 × Tensor [d.BM] F32 × Tensor [d.BM] F32

/-- `mask_n` of the cached-part loop (line 270): the trip's keys inside the cached-part. -/
def maskNP (d : Inst) (s : Sc d) (start_n : I32) : Tensor [BN] Bool :=
  (start_n + tl.arange 0 BN).ltS s.cur_seq_len_prefix

/-- `final_mask` of the cached-part loop (lines 272, 285-289): the block's rows, the trip's keys inside
the cached-part, and with a window the keys within it. -/
def finalMaskP (d : Inst) (s : Sc d) (mask_m : Tensor [d.BM] Bool) (start_n : I32) :
    Tensor [d.BM, BN] Bool :=
  let final_mask : Tensor [d.BM, BN] Bool := (mask_m.col BN).and ((maskNP d s start_n).row d.BM)
  if 0 < d.sw then
    final_mask.and (Tensor.le
      (s.cur_seq_len_prefix + s.cur_block_m * (IntV.ofNat d.BM : I32) +
        (tl.arange 0 d.BM : Tensor [d.BM] I32).col BN)
      (start_n + (tl.arange 0 BN : Tensor [BN] I32).row d.BM + (IntV.ofNat d.sw : I32)))
  else final_mask

end Claims.ExtendAttn
