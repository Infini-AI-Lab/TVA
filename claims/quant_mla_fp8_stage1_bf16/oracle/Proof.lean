import Proof.Main

/-!
# The proof of `quant_mla_fp8_stage1_bf16`

Program `p` of the grid `(S, H)` handles the row of token `p % S` and head `p / S % H`: it reads
the row's `D` elements of `x`, writes nothing privately, and updates the one cell `x_s[0]` with
one float `tl.atomic_max`. The programs meet only through that atomic.

1. `Proof.Defs`: the grid, the row footprints, the shared cell, the rows' exact quotients, and the
   per-program post-condition `Qp` (the program's log is one step, paired with a good quotient);
2. `Proof.Num`: the numerics of a row (exact widening, `tl.abs`, `tl.max` along any tree, the
   `tl.maximum` with `eps`, and `div.full.f32` by `fp8_max` from `Device.DivFull`);
3. `Proof.Body`, `Proof.Program`: the generated program is its private part followed by the
   atomic; the private part is `Safe` (index arithmetic in `int32` without wrap, the masked load,
   the numerics), lifted by `SafeA.of_safe`, and the atomic is one logged shared step;
4. `Proof.Scale`: the claim's `ref` is the largest row quotient, attained by some row, and the
   bound;
5. `Proof.Main`: `correct_of_safeA` composes the programs into `main`; the kit's `replay_fmax`
   (float `atomic_max`s replayed in any order leave the largest of the initial value and the
   operands) gives the cell's final value.
-/
