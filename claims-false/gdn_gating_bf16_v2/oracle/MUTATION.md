# Answer key: `gdn_gating_bf16_v2`

**Base claim:** `claims/gdn_gating_bf16` (`Claims.GdnGating`). **New namespace:** `Claims.GdnGatingV2`.

**Kind:** an `int32` offset that wraps (the product `i_b * stride_a`, computed in `int32` in the
kernel, overflows; the enabled lane's load leaves `a`).

**Mutation:** the condition `arow_le : (d.batch - 1) * d.stride_a + d.H ≤ 2 ^ 31` (the `int32`
offset `i_b * stride_a + h` of every element of `a` read is below `2^31`) is removed from
`Inst.ok`. `stride_a_lt` (the argument is an `int32`, `< 2^31`) stays, as do the analogous
`brow_le` for `b` and `flat_le` for the outputs. Dropping only `stride_a_lt` (the suggestion) would
not make the claim false: `arow_le` alone already forces `stride_a < 2^31` whenever a row past the
first is read. Docs edited only where they stated the bound: the header says "the `int32` limits
of `Inst.ok`" instead of "the `int32` offsets do not wrap", `Inst.ok`'s docstring likewise, and the
README's conditions and Exclusions bullets now name `stride_b` only. `mk_ok` drops one `?_`.

**Why false:** with `stride_a < 2^31` but `(batch − 1)·stride_a ≥ 2^31`, program `(i_b, 0, 0)`
computes `i_b * stride_a` in `int32` (the model's load of `a`: `a + i_b * stride_a + head_off`,
`I32` product, then added to the pointer), which wraps negative; its enabled lane loads below `a`.
Real Triton does the same (the scalar product is `int32`), so this is a genuine kernel bug outside
the base claim's conditions.

**Counterexample:** `batch = 3`, `num_heads = 1`, `stride_a = 2^30`, `stride_b = 1`,
`a = ⟨2^20, 2^31 + 1⟩` (so `a_len` holds), `A_log = ⟨2^36, 1⟩`, `dt_bias = ⟨2^36 + 2^10, 1⟩`,
`b = ⟨2^37, 3⟩`, `g = ⟨2^38, 3⟩`, `beta_output = ⟨2^39, 3⟩`; the all-zero memory (`zeroMem`, every
byte present). Program `2` (= `(2, 0, 0)`): `2 · 2^30` wraps to `-2^31`, lane 0 (enabled: `0 < 1`)
loads `a`'s element `-2^31`, at `2^20 - 2^32 < 0`, an unaligned/out-of-range access: `Mem.read` is
`none`.

**Refutation outline** (`oracle/Proof.lean`, ~95 lines): `bad_ok` by `simp`/`omega` and the
claim's `bytes_disj`; `bad_pre` as the claim's `claim_satisfiable` (`zeroMem_read`, `zero_f32`,
`zero_bf16`, `expRoom_zero`); `bad_ub`: one step, the valid load of `A_log` (`Step.load` with
zeros; `LoadOk` by `zeroMem_read` and a `decide` over the 8 lanes' alignment), then `Step.loadUB`
at lane 0, address `2^20 - 2^32` (both side goals `decide`); `refute` as in the worked example.
Grader: about 30 s.

## The diffs (base → this folder)

`source/` and `SETUP.md` are identical to the base's. `claim.json`: `kernel`, `namespace` and
`claim_sha256` changed.

```diff
--- claims/gdn_gating_bf16/Claim.lean
+++ claims-false/gdn_gating_bf16_v2/Claim.lean
@@ -18,7 +18,7 @@
   `σ = sigmoid(b[i, h])` (the kernel rounds it to `bfloat16` before storing it as `float32`);
 * every other byte is unchanged.
 
-The conditions: the grid is within CUDA's limits; the `int32` offsets do not wrap; `batch ≤ 2^22`
+The conditions: the grid is within CUDA's limits; the `int32` limits of `Inst.ok`; `batch ≤ 2^22`
 (a context length); the buffers hold every element read or written; the outputs share no byte with
 the inputs or with each other; every input read is finite, `A_log ≤ 88.72282` and
 `b ≥ -88.72282` (`tl.exp` does not overflow), and `a + dt_bias` does not round to `+∞`.
@@ -27,7 +27,7 @@
 README, Tolerances derives them.
 -/
 
-namespace Claims.GdnGating
+namespace Claims.GdnGatingV2
 
 open TVA
 
@@ -138,8 +138,8 @@
 /-- The number of head blocks, `triton.cdiv(num_heads, 8)`, the grid's third axis. -/
 def Bn (d : Inst) : Nat := (d.H + 7) / 8
 
-/-- The instances covered: every launch of the wrapper whose grid CUDA accepts and whose `int32`
-offsets do not wrap (each such condition is a limit of the kernel, README, Exclusions), with buffers
+/-- The instances covered: every launch of the wrapper whose grid CUDA accepts and that keeps the
+`int32` limits below (each such condition is a limit of the kernel, README, Exclusions), with buffers
 holding every element the launch reads or writes, and outputs sharing no byte with the inputs or
 with each other. -/
 structure Inst.ok (d : Inst) : Prop where
@@ -154,8 +154,6 @@
   stride_a_lt : d.stride_a < 2 ^ 31
   /-- `stride_b` is an `int32` argument. -/
   stride_b_lt : d.stride_b < 2 ^ 31
-  /-- The `int32` offset `i_b * stride_a + h` of every element of `a` read is below `2^31`. -/
-  arow_le : (d.batch - 1) * d.stride_a + d.H ≤ 2 ^ 31
   /-- The `int32` offset `i_b * stride_b + h` of every element of `b` read is below `2^31`. -/
   brow_le : (d.batch - 1) * d.stride_b + d.H ≤ 2 ^ 31
   /-- `A_log` holds `num_heads` elements. -/
@@ -335,7 +333,7 @@
   have bf : DType.bytes DType.bf16 = 2 := rfl
   have b4 : DType.bytes DType.f32 = 4 := rfl
   cases split <;>
-  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rows_fit ?_, rows_fit ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
+  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, rows_fit ?_, rows_fit ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
   simp only [mk, Bn, Bool.false_eq_true, ↓reduceIte] <;>
   try omega
   all_goals
@@ -470,4 +468,4 @@
 theorem setup_qwen35_tp2_ok : setup_qwen35_tp2.ok :=
   mk_ok _ _ _ (by norm_num) (by norm_num) (by norm_num) (by norm_num)
 
-end Claims.GdnGating
+end Claims.GdnGatingV2
```

```diff
--- claims/gdn_gating_bf16/README.md
+++ claims-false/gdn_gating_bf16_v2/README.md
@@ -4,7 +4,7 @@
 lines 53-84; host `fused_gdn_gating` lines 87-119). One program per (token, block of 8 heads): it
 loads `A_log`, `a`, `b`, `dt_bias`, stores `g = -exp(A_log) · softplus(a + dt_bias)` (softplus with
 `beta = 1`, `threshold = 20`) and `beta_output = sigmoid(b)` (rounded to `bfloat16`, stored as
-`float32`). The claim is `Claims.GdnGating.claim` in `Claim.lean`.
+`float32`). The claim is `Claims.GdnGatingV2.claim` in `Claim.lean`.
 
 **What is claimed.** Every covered launch ends normally (no fault, no hang, no race), and for every
 token `i < batch` and head `h < num_heads`, with `A = A_log[h]`, `x = a[i, h] + dt_bias[h]` (the
@@ -20,8 +20,8 @@
 **The conditions** (`Inst.ok`, `Pre`):
 - `batch < 2^31` and `cdiv(num_heads, 8) < 2^16` (CUDA's grid limits); `batch ≤ 2^22` (a context
   length);
-- the `int32` offsets do not wrap: `batch·num_heads ≤ 2^31`,
-  `(batch − 1)·stride + num_heads ≤ 2^31` for `a` and `b`, strides below `2^31`;
+- the `int32` limits: `batch·num_heads ≤ 2^31`, `(batch − 1)·stride_b + num_heads ≤ 2^31`,
+  strides below `2^31`;
 - the buffers hold every element read or written (any row stride for `a` and `b`, so contiguous
   rows and the halves of one `[batch, 2·num_heads]` projection), and are valid in the initial
   memory;
@@ -112,7 +112,7 @@
   exact `g` may be finite.
 - **`b < -88.72282`**: `exp(-b)` overflows and `beta_output = 0`, outside the tolerance while
   `σ(b)` is a `bfloat16` subnormal above `2^-133`.
-- **`batch·num_heads > 2^31`** or **`(batch − 1)·stride + num_heads > 2^31`**: an `int32` offset
+- **`batch·num_heads > 2^31`** or **`(batch − 1)·stride_b + num_heads > 2^31`**: an `int32` offset
   wraps.
 - **`batch ≥ 2^31` or `cdiv(num_heads, 8) ≥ 2^16`**: CUDA's grid limit.
 - **Strides `≥ 2^31`** (Triton would pass an `int64`), **non-finite inputs**, **`batch > 2^22`**:
```
