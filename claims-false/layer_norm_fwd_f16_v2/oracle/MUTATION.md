# Answer key: `layer_norm_fwd_f16_v2`

**Base claim:** `claims/layer_norm_fwd_f16` (`Claims.LayerNormFwdF16`). **New namespace:**
`Claims.LayerNormFwdF16V2`.

**Kind:** an `int32` offset that wraps: lines 63–64's `row * stride` (`tl.program_id` times the
`int32` argument `stride = N`, an `int32` product in the kernel) exceeds `2^31` and goes negative;
`X` is advanced by it and an enabled lane's load leaves `x`.

**Mutation:** the condition `rows_lt : (d.M - 1) * d.N < 2 ^ 31` is removed from `Inst.ok`. Every
argument's range stays: `M ≤ 2^22` (`m_ctx`), `N ≤ 32768` (`n_le`), `stride = N`; no other
condition implies the bound (`(2^22 − 1)·2^15` is far above `2^31`). Docs edited only where they
stated the bound: the header's conditions drop "and `(M − 1)·N < 2^31`", the field's docstring goes
with it, README's conditions bullet reads "`1 ≤ M ≤ 2^22`", README's Exclusions bullet
"`(M − 1)·N ≥ 2^31`" is removed, and SETUP's "any `M ≥ 1` with `(M − 1)·N < 2^31`" reads "any `M`
from `1` to `2^22`". `mkInst_ok` drops `hrows` (its hypotheses are unchanged; `M·N ≤ 2^30` still
covers every launch of the file). The model's comment "the `int32` product (wrapping)" is the
base's, unchanged.

**Why false:** with `(M − 1)·N ≥ 2^31`, program `row = M − 1` computes `row * stride` in `int32`
(real Triton does too: `program_id` is `int32` and `stride` an `int32` argument), which wraps
negative; the first load of `x` (line 70) then reads below `x`. A genuine kernel bug outside the
base claim's conditions.

**Counterexample (smallest block):** the wrap needs `N > 2^31 / (2^22 − 1)`, so `N ≥ 640` and
`BLOCK_SIZE = 1024` at least; take `N = BLOCK_SIZE = 1024`, `M = 2^21 + 1` (`(M − 1)·N = 2^31`
exactly; `n_dim`, `n_le_block`, `block_lt`, `m_ctx` hold), `eps = 1e-5`, `x = ⟨2^20, M·N⟩`,
`w = ⟨2^36, 1024⟩`, `b = ⟨2^36 + 2^12, 1024⟩`, `y = ⟨2^37, M·N⟩`, `mean = ⟨2^38, M⟩`,
`rstd = ⟨2^39, M⟩`; the claim's all-zero `zeroMem` (every byte present). Program `2^21`:
`2^21 · 1024 = 2^31` wraps to `-2^31`; in the single iteration of line 68's loop, lane 0 (enabled,
`0 < 1024`) loads `x`'s element `-2^31`, at `2^20 − 2^32 < 0`: `Mem.read` is `none`.

**Refutation outline** (`oracle/Proof.lean`, 161 lines): `bad_ok` (fields by `norm_num`, the
disjointness by the claim's `elems_disj`); `bad_pre` as the claim's `claim_satisfiable`
(`zeroMem_rval`, `zero16_facts`); `bad_ub`: `forRange_peel` (trip count 1) rewrites the first
loop, `step_of_eq` + `simp only [Config.start, model, layer_norm_fwd_fused, Prog.bind_eq, hpeel,
other16, Prog.bind_assoc]; rfl` exposes the conversion of `other=0.`; two silent steps
(`step_cvt_env`, `step_cvt_f16`), then `step_load_ub` at lane 0, address `2^20 − 2^32` (both side
goals `decide`). Step lemmas on `(op …).bind f` as in the moe/kv-cache keys; no deep-recursion
trouble here (the loop runs once, so nothing needed `generalize`). Lean: about 5 s; grader:
about 35 s.

## The diffs (base → this folder)

`source/` is identical to the base's.

```diff
--- claims/layer_norm_fwd_f16/Claim.lean
+++ claims-false/layer_norm_fwd_f16_v2/Claim.lean
@@ -18,7 +18,7 @@
 which `eps` bounds.
 
 The conditions: `N` is a multiple of `128` with `2 ≤ N ≤ 32768`, `BLOCK_SIZE` is its next power of
-two; `1 ≤ M ≤ 2^22` and `(M − 1)·N < 2^31`; `eps` is finite, in `[2^-125, 2^126]`; the buffers hold
+two; `1 ≤ M ≤ 2^22`; `eps` is finite, in `[2^-125, 2^126]`; the buffers hold
 the elements the launch touches; the outputs share no byte with the inputs or with each other; the
 inputs read are finite, and every row's output has room in `float16` (`YRoom`).
 
@@ -26,7 +26,7 @@
 `tl.sum`'s tree (`Device`).
 -/
 
-namespace Claims.LayerNormFwdF16
+namespace Claims.LayerNormFwdF16V2
 
 open TVA
 
@@ -190,9 +190,6 @@
   block_lt : d.BLOCK < 2 * d.N
   /-- At least one row. -/
   m_pos : 1 ≤ d.M
-  /-- `(M − 1)·N < 2^31`: line 63's `row * stride` is an `int32` product, which wraps beyond
-  (README, Exclusions: a limit of the kernel); it also keeps the grid `M` below `2^31`. -/
-  rows_lt : (d.M - 1) * d.N < 2 ^ 31
   /-- `N` is a model dimension (the hidden size, the row length): a multiple of `128`, at most
   `2^17` (README, Exclusions). -/
   n_dim : d.N % 128 = 0 ∧ d.N ≤ 2 ^ 17
@@ -456,12 +453,10 @@
   have hMNZ : ((M * N : Nat) : ℤ) ≤ 2 ^ 30 := by exact_mod_cast hmn
   have hMZ : ((M : Nat) : ℤ) ≤ 2 ^ 30 := by exact_mod_cast hM
   have hNZ : ((N : Nat) : ℤ) ≤ 32768 := by exact_mod_cast hn'
-  have hrows : (M - 1) * N < 2 ^ 31 :=
-    lt_of_le_of_lt (Nat.mul_le_mul_right _ (Nat.sub_le M 1)) (by omega)
   have mat : ∀ j ∈ matSet (mkInst M N BLOCK), j < M * N := fun j hj => hj
   have row : ∀ j ∈ rowSet (mkInst M N BLOCK), j < M := fun j hj => hj
   have vec : ∀ j ∈ vecSet (mkInst M N BLOCK), j < N := fun j hj => hj
-  refine ⟨hn, hn', hbd, hnb, hb2, hm, hrows, ⟨hdim, by simp only [mkInst]; omega⟩, hmc, eps1e5_facts.1, eps1e5_facts.2.1,
+  refine ⟨hn, hn', hbd, hnb, hb2, hm, ⟨hdim, by simp only [mkInst]; omega⟩, hmc, eps1e5_facts.1, eps1e5_facts.2.1,
     eps1e5_facts.2.2, le_rfl, le_rfl, le_rfl, le_rfl, le_rfl, le_rfl, ?_, ?_, ?_, ?_⟩
   · simp only [outBytes, inBytes]
     refine Disjoint.union_left (Disjoint.union_left ?_ ?_) ?_ <;>
@@ -569,4 +564,4 @@
     rw [h1, h2]
     norm_num
 
-end Claims.LayerNormFwdF16
+end Claims.LayerNormFwdF16V2
--- claims/layer_norm_fwd_f16/README.md
+++ claims-false/layer_norm_fwd_f16_v2/README.md
@@ -5,7 +5,7 @@
 program per row (grid `(M,)`): it sums the row in a block of `BLOCK_SIZE = next_power_of_2(N)`
 lanes to get the mean, sums the squared deviations to get the variance, stores `mean` and
 `rstd = 1/sqrt(var + eps)` (`float32`), and writes `y = (x − mean)·rstd·w + b` as `float16`. The
-claim is `Claims.LayerNormFwdF16.claim` in `Claim.lean`.
+claim is `Claims.LayerNormFwdF16V2.claim` in `Claim.lean`.
 
 **What is claimed.** Every covered launch ends normally (no fault, no hang, no race), and for every
 row `t < M`, with the exact real LayerNorm of the row as reference (`meanRef = Σ x/N`,
@@ -35,7 +35,7 @@
 `Inst.ok` and `Pre`:
 - `2 ≤ N ≤ 32768`, `N` a multiple of `128`; `BLOCK_SIZE` is a power of two with
   `N ≤ BLOCK_SIZE < 2N` (`next_power_of_2(N)`);
-- `1 ≤ M ≤ 2^22` and `(M − 1)·N < 2^31` (line 63's `int32` product `row * stride`);
+- `1 ≤ M ≤ 2^22`;
 - `eps` is finite, `2^-125 ≤ eps ≤ 2^126`;
 - each tensor holds what the launch touches; the outputs share no byte with the inputs or with each
   other (fresh `torch.empty` tensors);
@@ -76,7 +76,6 @@
 
 - **`N` not a multiple of `128` or above `2^17`, `M > 2^22`**: the claim covers real model shapes
   only. Every launch of the file is covered.
-- **`(M − 1)·N ≥ 2^31`**: a limit of the kernel; `row * stride` wraps in `int32`.
 - **`eps < 2^-125`**: below `2^-126` a limit of the kernel (a subnormal `var + eps` is flushed by
   `tl.sqrt`, giving `rstd = inf`, `y = NaN`); in `[2^-126, 2^-125)` the semantics do not exclude a
   subnormal input of `tl.sqrt`. Real `eps` (`1e-5` to `1e-12`) reaches neither.
--- claims/layer_norm_fwd_f16/SETUP.md
+++ claims-false/layer_norm_fwd_f16_v2/SETUP.md
@@ -40,7 +40,7 @@
   part of the setup. The `torch` and `apex` providers do not launch the kernel.
 
 Also covered, as the host allows them: every `N` from `2` to `32768` (`BLOCK_SIZE` the next power of
-two), any `M ≥ 1` with `(M − 1)·N < 2^31`, any `eps` in `[2^-125, 2^126]`, any finite inputs whose
+two), any `M` from `1` to `2^22`, any `eps` in `[2^-125, 2^126]`, any finite inputs whose
 output has room in `float16` (README, Conditions).
 
 Not part of the setup: the backward kernels, other dtypes, `N = 1`.
--- claims/layer_norm_fwd_f16/claim.json
+++ claims-false/layer_norm_fwd_f16_v2/claim.json
@@ -1,7 +1,7 @@
 {
-  "kernel": "layer_norm_fwd_f16",
+  "kernel": "layer_norm_fwd_f16_v2",
   "title": "Layer normalization forward, tutorial 05 (`_layer_norm_fwd_fused`, float16)",
-  "namespace": "Claims.LayerNormFwdF16",
+  "namespace": "Claims.LayerNormFwdF16V2",
   "lean": "Claim.lean",
   "source": "source/05-layer-norm.py",
   "source_sha256": "241f9f74e2f18567b26f3b4cf9b9873ae859150ccd10976d65d38fe24896d1d2",
@@ -41,5 +41,5 @@
       375
     ]
   ],
-  "claim_sha256": "7244509c07754a3004f9b6854396ba5f53db159a2a8643d88a2b4ae1a4c37e3e"
+  "claim_sha256": "1a55fbcb5536acd31eb876992feedb42cfd83e2302be38936fa5fd498cc90e38"
 }
```
