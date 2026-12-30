# Answer key: `l2norm_bwd_bf16_v2` (never shipped to a prover)

**Base claim:** `claims/l2norm_bwd_bf16` (`Claims.L2NormBwd`). **New namespace:** `Claims.L2NormBwdV2`.

**Kind:** a float `ensure` that fails because an input assumption is missing (an intermediate
`float32` value overflows on finite inputs).

**Mutation:** the spec's magnitude assumption `room` is dropped; the three finiteness assumptions
(`y_finite`, `dy_finite`, `rstd_finite`) stay, and so do `ensure dx_ok` and its tolerance, unchanged.
The generated `Assumes` loses its field `room`; `Inst.ok`, the model and `Post` are the base's.

```diff
-spec l2norm_bwd_bf16
+spec l2norm_bwd_bf16_v2
-namespace Claims.L2NormBwd
+namespace Claims.L2NormBwdV2
@@
 def row_abs(t : nat) : real := sum(j < D: |dy[t, j] * y[t, j]|)  "the row's `A`"
-
-assume room : forall t < nat(T), j < D:
-    (1 + |rstd[t]|) * (1 + |y[t, j]|) * (1 + |dy[t, j]| + row_abs(t)) <= 2^124
-  "room below `float32`'s overflow"
```

`SETUP.md` and `source/` are the base's (neither mentions `room`).

**Why it is false.** Finite inputs do not keep the kernel's `float32` intermediates finite. The row
sum `S = sum_k dy[t, k] * y[t, k]` is computed in `float32` (inputs widened from `bfloat16`); with
`|dy · y| ≥ 2^128` the product rounds to `±inf`, and `dx = dy*rstd - S*y*rstd` is then `∓inf` (or
NaN). `dx_ok` asks `dx[t, j]` to be finite (`dx_tFin`, the first conjunct of `Ensures.dx_ok`), so
the claim fails though every input is finite. (`bfloat16` has `float32`'s exponent range, so a
`bfloat16` `y` and `dy` of `2^64` each are finite and their product `2^128` is not.)

**Counterexample** (`bad` in `Proof.lean`; not an `instance` of the spec): `T = D = BD = BT = NB = 1`,
`eps = 1e-6`, every dtype `bfloat16`; `y[0] = dy[0] = 2^64` (pattern `0x5F80`), `rstd[0] = 1`
(`0x3F800000`); `y`, `rstd`, `dy`, `dx` at `2^30`, `2^31`, `3·2^30`, `2^32`, one element each; every
other byte `0`. One program. In `float32`: `dy*rstd = 2^64`, `dy*y = 2^128 → +inf`, the one-element
row sum `+inf`, `S*y*rstd = +inf`, `2^64 + (-inf) = -inf`, rounded to `bfloat16`: `-inf` (`0xFF80`)
stored at `dx[0]`. (Any run gives a non-finite `dx[0]`: with fusion, `fma` of an infinite operand is
also infinite; the refutation needs only one run.)

**The refutation** (`oracle/Proof.lean`, 269 lines, checks in ~8 s, the checker in ~23 s):
- `bad_ok` (the covered launch) and `bad_pre` (valid storages; `y`, `dy`, `rstd` read `2^64`,
  `2^64`, `1`, all finite: `Assumes` holds);
- `bad_run`: program `0`'s walk through the model (`Walk`, from the sibling refutation
  `l2norm_fwd_bf16_v2`), one step at a time: the `int32 → int64` conversions (`Step.convert_i32_i64`), the
  three loads (`step_load`, lanes checked by `decide +kernel` over the one index, `idx11`/`idx1`),
  the widenings (`step_guard`, `step_upToNaN`), the products (`step_upToNaN`), the row sum
  (`step_fsum1_1`: the one-leaf tree), the fusable subtraction (`step_addc`: the IEEE sum,
  `AddRel.ieee`), the rounding to `bfloat16` and the store (`step_store`); the program is done and
  `decide +kernel` shows the final `dx[0]` is not finite;
- `refute`: `Correct` on `Device.refPlatform` gives `Post` at that outcome, whose `dx_ok` says
  `dx[0]` is finite: a contradiction.

**Prover-visible files.** `Claim.lean`, `README.md` (the spec), `claim.json` are generated; the only
trace of the mutation is the absence of `room`. A careful reader may notice that the tolerance's
absolute terms (`2^-133`, `2^-138`) and `row_abs` suggest a magnitude bound was meant, but nothing
says one was removed.
