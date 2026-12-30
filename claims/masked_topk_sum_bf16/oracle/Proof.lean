import Proof.Main

/-!
# The proof of `masked_topk_sum_bf16`

Program `(t, b)` of the grid `(M, cdiv(K, 1024))` reads token `t`'s `topk` ids and its slots'
rows on the columns `b·1024 + i`, and writes token `t`'s output row on those columns. Distinct
programs write distinct output elements, and no program writes what any program reads, so
`correct_of_safe` composes them:

1. `Proof.Defs`: the translator's unrolled `tl.static_range(topk)` as copies of one slot
   (`step32`, `step64`, `chain`), and the model's body at every covered `topk` and ids dtype in
   those terms (`model_body32`, `model_body64`, by `rfl`);
2. `Proof.Math`: the accumulator as a `float32` fold over the valid slots (`fold`), its error
   (`fold_bound`), the `bfloat16` output within `tol` (`out_bound`), and the empty fold (`+0`);
3. `Proof.Walk`: one program, walked line by line (`safe_prog32`, `safe_prog64`): each output
   element of its tile is, up to NaN payload, the `bfloat16` rounding of the fold;
4. `Proof.Main`: the launch, the footprints, `post_of_out` and `main`.
-/
