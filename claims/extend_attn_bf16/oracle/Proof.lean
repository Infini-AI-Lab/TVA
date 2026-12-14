import Proof.Main

/-!
# The proof of `extend_attn_bf16`

`main : claim.Holds` is proved by `correct_of_safe`: one program per
`(request, head, block of BLOCK_M new tokens)`.

1. `Proof.Core*` are the real analysis of the online softmax: per row, the running maximum, sum
   `deno` and accumulator within a running bound of the exact sums at the computed scores
   (`RowInv`, `ColInv`), giving the claim's `tolRel` (`final_bound`).
2. `Proof.Float*`, `Row*`, `Col*`, `Score*`, `Dot*`, `Acc*` turn each float operation of a trip into an
   inequality over `ℝ` from the device facts, and assemble one trip (`RowFl.trip`, `row_output`).
3. `Proof.Base`, `Vals`, `Pieces`, `Setup`, `Scalars`, `Facts`, `Inv`, `Spec`: the constants and integer types of the
   kernel, `PreU` (the generated `Pre` unpacked: the value functions and what pins and constrains them) with the
   generated `Inst.ok` and `Assumes` in the forms the walk uses, the footprints, the scalars, the loop invariants
   and the facts the loads hand over; `Proof.Qi`, `Lanes`, `Load` are the integer and load lemmas.
4. `Proof.Preamble`, `TileQ`, `PrefStep`, `ExtStep`, `Epilogue` are the step lemmas (the scalar loads,
   the load of `q`, one trip of each loop, the epilogue); `PrefGlue`, `ExtGlue` link a trip's float
   facts to the invariant.
5. `Proof.Program` runs the two loops over any body that keeps their invariants (`loopP_core`,
   `loopE_core`); `Proof.ProgA`, `ProgB`, `ProgC` walk the translated kernel (`model`, unfolded to
   `gen_fwd_kernel_i32_some` / `gen_fwd_kernel_i64_none`) at its three covered signatures, each loop's trip being the
   generated `gen_..._L268` / `gen_..._L459`; `Proof.Safe` picks the signature; `Proof.Main` shows the
   programs' tiles of `o_extend` are disjoint and read no output, and that together they give the generated `Post`
   (the value functions of `Pre` for the inputs, `o` read from the final memory).
-/
