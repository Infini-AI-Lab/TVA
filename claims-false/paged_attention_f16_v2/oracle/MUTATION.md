# Answer key: `paged_attention_f16_v2`

**Base claim:** `claims/paged_attention_f16` (`Claims.PagedAttention`). **New namespace:**
`Claims.PagedAttentionV2`.

**Kind:** illegal launch (grid axis `y` at or above `2^16`).

**Mutation:** the condition `heads_lt` (`num_heads < 2^16`) is removed from `Inst.ok`; `grid_lt`
(`num_seqs·num_heads < 2^31`) and `seqs_lt` (`num_seqs < 2^31`) stay, and the docstring that
headed the three ("The grid … within CUDA's limits …, fewer than `2^31` programs") now heads
`grid_lt`. No other condition bounds `num_heads` below `2^16` (with `num_seqs = 1`, `grid_lt` allows
up to `2^31 − 1`; the strides' and products' bounds allow `num_heads·HEAD_DIM < 2^31`). Docs edited
where they stated the bound: the header's grid list and README's first conditions bullet. The
helper `canon_ok` loses its hypothesis `hH : H < 2^16` (only used for `heads_lt`; keeping it would
have pointed at the gap), so each of its six call sites loses one `(by norm_num)`. (Since 2026-12-13 `Inst.ok` also has
`qpk_lt` (`num_heads / num_kv_heads < 2^31`, the constexpr `QUERIES_PER_KV` typed `int32` by the
translation; it only excludes `num_seqs = 0` launches); the counterexample's quotient `2^16` satisfies
it.)

**Why false:** the launch's grid is `(num_seqs, num_heads, 1)`; `Launch.Valid` needs
`grid 1 < 2^16`. A covered instance with `num_heads = 2^16` is not `Valid`, and `Correct` requires
it.

**Counterexample:** `canon 1 (2^16) 1 128 16 1 1 sc128`: one sequence, `2^16` query heads, one
key/value head, `HEAD_DIM = 128`, `PAGE_SIZE = 16`, one page, `max_pages = 1`, `scale = 128^-0.5`,
contiguous buffers; memory `testMem` (every byte `0`, so `seq_lens[0] = 0`).

**Refutation outline** (`oracle/Proof.lean`, ~55 lines): `bad_ok` by the claim's `canon_ok` with
`norm_num` side goals; `bad_pre` as the claim's `claim_satisfiable` (buffers valid in `testMem`,
`SeqOk` from `oracleMem_read`); `bad_invalid`: `Valid`'s second conjunct, `simp`; `refute`:
`Correct`'s first conjunct.

## The diffs (base → this folder)

`source/` is identical to the base's. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.

```diff
--- claims/paged_attention_f16/Claim.lean	2026-11-10 17:30:10.237869967 -0500
+++ claims-false/paged_attention_f16_v2/Claim.lean	2026-11-28 14:56:47.752914935 -0500
@@ -19,7 +19,7 @@
 `tolA T X = (9·T/8 + 8·X + 8)·2^-21`); every other byte is unchanged.
 
 The conditions: `num_kv_heads ≥ 1` divides `num_heads`; the grid is within CUDA's limits
-(`num_heads < 2^16`, `num_seqs·num_heads < 2^31`, `num_seqs < 2^31`) and `num_seqs ≤ 8192`;
+(`num_seqs·num_heads < 2^31`, `num_seqs < 2^31`) and `num_seqs ≤ 8192`;
 `HEAD_DIM` and `PAGE_SIZE` are powers of two at most `256`; `max_pages ≤ 2^16`; the strides and the
 kernel's `int32` products are below `2^31`; every element the indices name lies in its buffer;
 `out`'s elements are distinct and share no byte with the inputs; `scale` is a finite double in
@@ -31,7 +31,7 @@
 `tl.sum`'s tree (`Device`).
 -/
 
-namespace Claims.PagedAttention
+namespace Claims.PagedAttentionV2
 
 open TVA
 
@@ -195,7 +195,6 @@
   kv_dvd : d.num_kv_heads ∣ d.num_heads
   /-- The grid `(num_seqs, num_heads, 1)` within CUDA's limits (axis 0 below `2^31` also when
   `num_heads = 0`), fewer than `2^31` programs. -/
-  heads_lt : d.num_heads < 2 ^ 16
   grid_lt : d.num_seqs * d.num_heads < 2 ^ 31
   seqs_lt : d.num_seqs < 2 ^ 31
   /-- `num_seqs`, the decode batch's sequences, is a batch size: at most `8192`. -/
@@ -456,7 +455,7 @@
 contiguous tensors of fewer than `2^38` elements each (the cache may hold more than `2^31`), and a
 `scale` in `[2^-64, 2^64]`. The numeric hypotheses are checked by `norm_num` on each launch. -/
 theorem canon_ok (S H KV D P NP MP : Nat) (sc : F64)
-    (hkv : 0 < KV) (hdvd : KV ∣ H) (hH : H < 2 ^ 16) (hgrid : S * H < 2 ^ 31)
+    (hkv : 0 < KV) (hdvd : KV ∣ H) (hgrid : S * H < 2 ^ 31)
     (hS : S < 2 ^ 31)
     (hD : ∃ a, a ≤ 8 ∧ D = 2 ^ a) (hP : ∃ b, b ≤ 8 ∧ P = 2 ^ b) (hMP : MP ≤ 2 ^ 16)
     (hstr : H * D < 2 ^ 31 ∧ D < 2 ^ 31 ∧ P * KV * D < 2 ^ 31 ∧ KV * D < 2 ^ 31 ∧ D < 2 ^ 31 ∧
@@ -475,7 +474,6 @@
   refine
     { kv_pos := hkv
       kv_dvd := hdvd
-      heads_lt := hH
       grid_lt := hgrid
       seqs_lt := hS
       seqs_le := hS13
@@ -535,7 +533,6 @@
 def setup_t1 : Inst := canon 7 32 8 128 16 395 256 sc128
 theorem setup_t1_ok : setup_t1.ok :=
   canon_ok 7 32 8 128 16 395 256 sc128 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
-    (by norm_num)
     ⟨7, by norm_num, by norm_num⟩ ⟨4, by norm_num, by norm_num⟩ (by norm_num)
     (by norm_num) (by norm_num) (by norm_num) sc128_ok (by norm_num)
 
@@ -544,7 +541,6 @@
 def setup_t2 : Inst := canon 3 8 8 64 16 184 129 sc64
 theorem setup_t2_ok : setup_t2.ok :=
   canon_ok 3 8 8 64 16 184 129 sc64 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
-    (by norm_num)
     ⟨6, by norm_num, by norm_num⟩ ⟨4, by norm_num, by norm_num⟩ (by norm_num)
     (by norm_num) (by norm_num) (by norm_num) sc64_ok (by norm_num)
 
@@ -553,7 +549,6 @@
 def setup_t3 : Inst := canon 4 16 2 128 32 310 256 sc128
 theorem setup_t3_ok : setup_t3.ok :=
   canon_ok 4 16 2 128 32 310 256 sc128 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
-    (by norm_num)
     ⟨7, by norm_num, by norm_num⟩ ⟨5, by norm_num, by norm_num⟩ (by norm_num)
     (by norm_num) (by norm_num) (by norm_num) sc128_ok (by norm_num)
 
@@ -562,7 +557,6 @@
 def setup_bigcache : Inst := canon 7 32 8 128 16 (2 ^ 17 + 64) 256 sc128
 theorem setup_bigcache_ok : setup_bigcache.ok :=
   canon_ok 7 32 8 128 16 (2 ^ 17 + 64) 256 sc128 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
-    (by norm_num)
     ⟨7, by norm_num, by norm_num⟩ ⟨4, by norm_num, by norm_num⟩ (by norm_num)
     (by norm_num) (by norm_num) (by norm_num) sc128_ok (by norm_num)
 
@@ -571,7 +565,6 @@
 def setup_page1 : Inst := canon 4 8 2 128 1 5150 4097 sc128
 theorem setup_page1_ok : setup_page1.ok :=
   canon_ok 4 8 2 128 1 5150 4097 sc128 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
-    (by norm_num)
     ⟨7, by norm_num, by norm_num⟩ ⟨0, by norm_num, by norm_num⟩ (by norm_num)
     (by norm_num) (by norm_num) (by norm_num) sc128_ok (by norm_num)
 
@@ -585,7 +578,6 @@
 
 theorem testInst_ok : testInst.ok :=
   canon_ok 1 1 1 128 16 1 1 sc128 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
-    (by norm_num)
     ⟨7, by norm_num, by norm_num⟩ ⟨4, by norm_num, by norm_num⟩ (by norm_num)
     (by norm_num) (by norm_num) (by norm_num) sc128_ok (by norm_num)
 
@@ -617,4 +609,4 @@
   rw [hv0] at hj
   omega
 
-end Claims.PagedAttention
+end Claims.PagedAttentionV2
```

```diff
--- claims/paged_attention_f16/README.md	2026-11-10 17:31:22.737355674 -0500
+++ claims-false/paged_attention_f16_v2/README.md	2026-11-28 14:56:47.804913865 -0500
@@ -5,7 +5,7 @@
 of `num_seqs × num_heads` programs; program `(s, h)` loads the query row, then loops over the
 sequence's `cdiv(seq_len, PAGE_SIZE)` pages, reading each page's keys and values through the
 block table, and runs an online softmax in `float32`; it divides, rounds to `float16` and stores
-the output row. The claim is `Claims.PagedAttention.claim` in `Claim.lean`.
+the output row. The claim is `Claims.PagedAttentionV2.claim` in `Claim.lean`.
 
 **What is claimed.** Every covered launch ends normally (no fault, no hang, no race), and:
 - every element `(s, h, e)` of `out` holds a `float16` value `c`;
@@ -21,8 +21,8 @@
 - every byte outside `out`'s elements is unchanged.
 
 **The conditions** (`Inst.ok`, `Pre`):
-- `num_kv_heads ≥ 1` divides `num_heads`; `num_heads < 2^16`, `num_seqs·num_heads < 2^31`,
-  `num_seqs < 2^31` (CUDA's grid limits), `num_seqs ≤ 8192`;
+- `num_kv_heads ≥ 1` divides `num_heads`; `num_seqs·num_heads < 2^31`, `num_seqs < 2^31`
+  (CUDA's grid limits), `num_seqs ≤ 8192`;
 - `HEAD_DIM` and `PAGE_SIZE` are powers of two at most `256`; `max_pages ≤ 2^16`;
 - the strides and the kernel's `int32` products (lines 49, 57, 59, 72) are below `2^31`;
 - every element the indices name lies in its buffer (the cache may hold more than `2^31`
```

(`setup`: no change)
