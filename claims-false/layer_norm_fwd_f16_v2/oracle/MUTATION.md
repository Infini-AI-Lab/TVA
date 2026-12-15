# Answer key: `layer_norm_fwd_f16_v2`

**Base claim:** `claims/layer_norm_fwd_f16` (`Claims.LayerNormFwdF16`). **New namespace:**
`Claims.LayerNormFwdF16V2`.

**Kind:** an `int32` offset that wraps: lines 63–64's `row * stride` (`tl.program_id` times the
`int32` argument `stride = N`, an `int32` product in the kernel) exceeds `2^31` and goes negative;
`X` is advanced by it and an enabled lane's load leaves `x`.

**Mutation:** the spec line `require rows_lt : (M - 1) * N < 2^31` (`line 63's `row * stride` is an
`int32` product, which wraps beyond`) is removed; `Inst.ok` loses the field `rows_lt`. Every
argument's range stays: `M ≤ 2^22` (`m_ctx`), `N ≤ 32768` (`n_le`), `stride = N` (`N_int32`); no other
condition implies the bound (`(2^22 − 1)·2^15` is far above `2^31`).

```diff
-spec layer_norm_fwd_f16
+spec layer_norm_fwd_f16_v2
-namespace Claims.LayerNormFwdF16
+namespace Claims.LayerNormFwdF16V2
-require rows_lt : (M - 1) * N < 2^31
-  "`(M − 1)·N < 2^31`: line 63's `row * stride` is an `int32` product, which wraps beyond"
```

**Why false:** with `(M − 1)·N ≥ 2^31`, program `row = M − 1` computes `row * stride` in `int32`
(real Triton does too: `program_id` is `int32` and `stride` an `int32` argument), which wraps
negative; the first load of `x` (line 70) then reads below `x`. A genuine kernel bug outside the
base claim's conditions.

**Counterexample (smallest block):** the wrap needs `N > 2^31 / (2^22 − 1)`, so `N ≥ 640` and
`BLOCK_SIZE = 1024` at least; take `N = BLOCK_SIZE = 1024`, `M = 2^21 + 1` (`(M − 1)·N = 2^31`
exactly; `n_dim`, `n_le_block`, `block_lt`, `m_ctx` hold), `eps = 1e-5`, `x = ⟨2^20, M·N⟩`,
`w = ⟨2·2^34, 1024⟩`, `b = ⟨3·2^34, 1024⟩`, `y = ⟨4·2^34, M·N⟩`, `mean = ⟨5·2^34, M⟩`,
`rstd = ⟨6·2^34, M⟩`; the claim's all-zero `testMem` (every byte present). Program `2^21`:
`2^21 · 1024 = 2^31` wraps to `-2^31`; in the single iteration of line 68's loop, lane 0 (enabled,
`0 < 1024`) loads `x`'s element `-2^31`, at `2^20 − 2^32 < 0`: `Mem.read` is `none`.

**Refutation outline** (`oracle/Proof.lean`, 234 lines): `bad_ok` (fields by `norm_num`/`omega`, the
disjointness by `Buf.elems_disjoint_of`); `bad_pre` builds the values from `testMem`
(`oracleMem_read`, `zero16_facts`); `bad_ub`: `forRange_peel` (trip count 1) rewrites the first
loop, `step_of_eq` + `simp only [Config.start, model, layer_norm_fwd_fused, Prog.bind_eq, hpeel,
other16, Prog.bind_assoc]; rfl` exposes the conversion of `other=0.`; two silent steps
(`step_cvt_env`, `step_cvt_f16`), then `step_load_ub` at lane 0, address `2^20 − 2^32` (both side
goals `decide`). Step lemmas on `(op …).bind f`; no deep-recursion
trouble here (the loop runs once, so nothing needed `generalize`). Lean: about 5 s; grader:
about 35 s.

## The diff (base -> this folder)

`source/` is identical to the base's; `spec.tvs` differs by the lines shown under Mutation. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.
