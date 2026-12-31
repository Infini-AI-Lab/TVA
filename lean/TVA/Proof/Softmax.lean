import TVA.Proof.Softmax.Exp
import TVA.Proof.Softmax.Exact
import TVA.Proof.Softmax.Error
import TVA.Proof.Softmax.TwoRate
import TVA.Proof.Softmax.Lane
import TVA.Proof.Softmax.Gap
import TVA.Proof.Softmax.RowMax

/-!
# Online softmax

An attention kernel computes, for each query row, the softmax-weighted sum of the values without
ever holding a whole score row: it walks the keys block by block, keeping a running maximum `m`, a
running sum `l` of `exp (s − m)` and an accumulator `acc` of `exp (s − m)·v`, and rescales `l` and
`acc` by `exp (m_old − m_new)` whenever the maximum grows. At the end it divides `acc` by `l`.

Why this is right: subtracting a reference from every score multiplies numerator and denominator
of the softmax ratio by the same factor, so the ratio does not depend on the reference; the
rescaling keeps `l` and `acc` as the full sums at the current reference. With rounding, the same
recurrence holds up to per-trip errors, and because a running maximum never decreases the
rescaling never amplifies them.

This is mathematics over `ℝ` (Mathlib only). A kernel connects it to its float values with the
float error lemmas and the device facts (`tl.math.exp2`, `tl.dot`, `tl.sum`).

* `TVA.Proof.Softmax.Exp`: bounds on the exponential of a rounded argument; `exp2` as `exp`.
* `TVA.Proof.Softmax.Exact`: `softmax`, `wavg`, the closed forms `lsum`, `asum`, the exact
  invariant (`l_eq`, `acc_eq`, `ratio_eq`) and keys in blocks (`wavg_blocks`).
* `TVA.Proof.Softmax.Error`: the running error bound (`accum`, `l_err`, `acc_err`), one trip from
  its parts (`step_err`, `l_trip`) and the output's error (`err_final`, `err_final_mono`).
* `TVA.Proof.Softmax.TwoRate`: the same with two rates per trip, a carried rate on the rescaled state
  (compounded) and a block rate on the new block (charged once): `accum2`, `l_err2`, `acc_err2`,
  `step_err2`, `l_trip2`, `err_final_mono2`. Use it when the block's weights or `tl.dot` are much
  less precise than the rescaling, as in attention with `bfloat16`/`float16` weights.

* `TVA.Proof.Softmax.Lane`: one lane `tl.exp(x − m)` on `float32` from the `tl.*` results and the
  device facts: `exp_sub_lane` (`tl.sub`, any gap), `exp_sub_negInf` (a masked lane), `subc_approx`
  and `exp_subc_lane` (`tl.subc` of approximations), `exp_masked_lane` and `exp_subc_masked` (a
  masked lane through `tl.subc`).
* `TVA.Proof.Softmax.Gap`: a lane with a gap bound `m − x ≤ Z ≤ 2^16`: `exp_sub_lane_gap`
  (`2^-22·(101/100 + 19/25·Z)·e^(x−m) + 2^-140`), `exp_sub_lane_mul` (multiplicative form
  `p = e^(x−m)·f + ρ`), `exp_sub_negInf_eq` (a masked lane is exactly `+0`), `exists_clamp`.
* `TVA.Proof.Softmax.RowMax`: `max_new` (`tl.maximum` of a running maximum that may be `−∞`),
  `running_max` (after a padded row), `row_max_padded` (partial maxima that may all be `−∞`).

Everything is in the namespace `TVA.Softmax`.
-/
