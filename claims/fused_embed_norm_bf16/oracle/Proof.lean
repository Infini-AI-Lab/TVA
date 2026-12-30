import Claim
import TVA.Proof
import Proof.Defs
import Proof.Walk

/-!
# `fused_embed_norm_bf16`: the proof

The model (`_fused_embed_norm_kernel` with `HAS_NORM`, its helper `_rms_norm` inlined), the
conditions (`Pre`) and the specification (`Post`) are in `Claim.lean`. The route is
`correct_of_safe`: one program of the grid at a time.

1. Footprints (`Proof.Defs`): program `p` handles token `p`. It reads `ids[p]`, the table and the
   first `H` elements of `w` (`R`), writes its rows of `out` and `normed` (`W`), and leaves the
   values `Post` asks for (`Q`, `RowDone`). Rows of distinct programs are disjoint (`hdisj`,
   `hRW`), and the programs' results give `Post` (`hpost`).
2. Numeric bounds:
   - `float32` operations on real values (`Proof.Ops`): products, the widening of `bfloat16`, the
     rounding to `bfloat16`, the fusable addition, `div.full.f32` (`Device.DivFull`), `tl.rsqrt`
     (`Device.RsqrtF32`), and `eps` in `float32`; the divisor `H`, an exact `float32` constant
     (`Proof.Const`);
   - the row sum (`Proof.Sum`): a tree of depth at most `⌈log₂ BLOCK⌉ ≤ 17` (`Device.SumDepth`),
     within `54·2^-24·A + 2^-129` of the exact sum of squares `A`;
   - the factor (`Proof.Rstd`): `/ H`, `+ eps` and `rsqrt`, within `2^-18` relative;
   - each element (`Proof.Elem`): the two products and the rounding to `bfloat16`.
3. The leaf (`Proof.Leaf`, `qn`): from the values the walk computed, the final memory satisfies
   `RowDone`: the gathered row is the table's row, bit for bit, and the normalised row is within its
   tolerance where `rowOk` holds.
4. The walk (`Proof.Walk`, `safe_program`): each program is `Safe`, one `tl.*` operation at a
   time, with the index arithmetic of the `int64` row offsets and `int32` columns.
5. `main`: the launch is valid (`launch_valid`), the footprints are disjoint, and
   `correct_of_safe` composes the programs.
-/

namespace Claims.FusedEmbedNorm

open TVA

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (R d init) (W d init) (Q d init) (launch_valid hd) (fun i => ?_)
    (fun i j hij => hdisj hd init i j hij) (fun i => hRW hd init i)
    (fun fin hloc hfr => hpost hd hpre hloc hfr)
  exact safe_program hd hpre P hP i

end Claims.FusedEmbedNorm
