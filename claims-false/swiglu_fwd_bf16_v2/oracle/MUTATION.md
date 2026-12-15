# Answer key: `swiglu_fwd_bf16_v2` (not shipped to a prover)

**Base claim**: `claims/swiglu_fwd_bf16` (`Claims.SwigluFwd`). **Kind**: out-of-bounds store (after the loads).

**Mutation**: the spec carries `omit z_fits "mutation: ..."`, which removes the generated condition
`Inst.ok.z_fits` (`z` holds every element of the tensor, the `N·D` elements the launch writes); the
namespace is `Claims.SwigluFwdV2`. Nothing else differs from `claims/swiglu_fwd_bf16/spec.tvs` but the spec name and
namespace. The README is generated from the spec and states the same.

**Why it is false.** Without `z_fits` a covered launch may give a `z` shorter than the `N·D` elements the kernel writes
(`Pre` only asks `z` to be `Valid`; `z_x_disj`, `z_y_disj` are disjointness conditions). The loads of `x` and
`y` succeed, and the masked store of line 102 writes past the end of `z`: undefined behaviour.

**Counterexample.** `N = D = B = 1`, `sx = sy = 1`, `x = ⟨2^44, 1⟩`, `y = ⟨2^45, 1⟩`, `z = ⟨2^46, 0⟩` (no element);
the initial memory has every byte present (`0`) except the two at `2^46`. Inputs `+0`, so
`zRef = 0`. One program.

**Refutation** (`oracle/Proof.lean`, `theorem refute : ¬ claim.Holds`):
1. `bad_ok`, `bad_pre` (`x[0] = y[0] = +0`, finite, `|zRef| = 0`).
2. `Walk`, `Walk.step`, `Walk.ub`, `Walk.pick'`, `Walk.load'` as in `l2norm_fwd_bf16_v2` (picks and
   loads under `noUB` get some allowed value).
3. Program 0: concrete values for the index steps (conversions of `i_n`, `tl.arange`, `T`; `offs // D`
   and `offs % D`, both `0`, `decide`); `iterate 18` generic steps (strides of `x`/`y`, both
   `Step.load`s, both `tl.cvt`s, `tl.sigmoid`'s neg/exp/add/div, the two products); the conversion
   of `stride_z_row` (`1`); two generic picks (`tl.cvt` to `bfloat16`); `Step.storeUB` at lane 0,
   address `2^46` (`decide`).
4. `refute`: `noUB` from `Correct` contradicts the walk.
