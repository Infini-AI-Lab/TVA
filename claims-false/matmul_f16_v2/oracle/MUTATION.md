# Answer key: `matmul_f16_v2`

**Base claim:** `claims/matmul_f16` (`Claims.Matmul`). **New namespace:** `Claims.MatmulV2`.

**Kind:** out-of-bounds load (the program's first memory access, after 20 silent steps).
**Not the assigned kind.** The assigned mutation (drop `grid_lt`, so that a covered launch has
`≥ 2^31` programs) does not make the claim false: `M_ctx` (`M ≤ 2^22`) and `N_dim` (`N ≤ 2^17`)
already give `cdiv(M,128)·cdiv(N,256) ≤ 2^15·2^9 = 2^24`. Even without `M_ctx`, `c_inj` with
`cm_fit`/`cn_fit` (`M·N` distinct `int32` offsets) bounds the grid near `2^18`. The grid is the only
part of matmul's launch an instance can make invalid (the block shapes are constants, grid axes `y`,
`z` are `1`), so no single condition of the illegal-launch kind exists in this claim; a different
kind was chosen.

**Mutation:** the condition `a_len` (`∀ i k, i < M → k < K → i·stride_am + k·stride_ak < a.len`:
`a`'s storage holds the matrix `a`) is removed from `Inst.ok`. No other condition bounds `a.len`
(`c_a` speaks of `a.elems`, which does not depend on `a.len`). Docs edited where they stated it: the
header's "the buffers hold the matrices" became "the storages of `b` and `c` hold their matrices"
(the paragraph re-wrapped), README's "each buffer holds its matrix" likewise. `hostInst_ok` drops
the `hal` field argument (`hal` itself stays, it is used for `c_a`).

**Why false:** a covered launch may have an `a` shorter than the matrix. Program `0` first does
only silent steps, then loads its `128 × 64` tile of `a` with every lane enabled (`K = 128`); a lane
past `a`'s end reads bytes the launch was not given: `Step.loadUB`, outcome `ub`.

**Counterexample:** `{ hostInst 1 128 128 with a := ⟨2^32, 1⟩ }`: `M = 1`, `N = K = 128`, contiguous
strides (`stride_am = 128`, `stride_ak = 1`, …), one program, `a` of **one** element at `2^32`,
`b = ⟨2^34, 16384⟩`, `c = ⟨2^36, 128⟩`; the memory holds exactly the three buffers' bytes.

**Refutation outline** (`oracle/Proof.lean`, ~150 lines): `bad_ok := { hostInst_ok … with }` (no
remaining field reads `a.len`, so each field of `hostInst_ok 1 128 128` is one for `bad` by
definitional unfolding); `bad_pre` as in the worked example. A small kit: `Silent` (silent steps of
one program with memory unchanged), `reach_trans`, `silent_reach` (silent steps of program `i` are a
launch trace), `pick_lanes` / `pick_guard` / `pick_convert` (a total lanewise `pick`, a true guard,
the `f32 → f16` conversion via `convRel_cvt16`, copied from the base oracle). `bad_prog`: 7 lanewise
picks (`num_pid_m`, `num_pid_n`, `group_id`, `pid_m`'s two `%`, `pid_n`'s `%` and `//`), the 8
`tl.assume` guards, 3 more lanewise picks (`offs_am`, `offs_bn` by `decide +kernel`, the loop bound),
then `tl.forRange` unfolded (`simp only [Prog.bind, tl.forRange]`, `rw [ite_eq_left (by decide)]`,
the trip count generalised and fixed at `2`), the `env` step and the conversion pick of the load's
`other`; then `Step.loadUB` at lane `(0, 1)`, address `2^32 + 2`. `bad_ub` lifts it to `Outcomes …
.ub`; `refute` as in the worked example. The whole file checks in about 5 s.

## The diffs (base → this folder)

`source/` is identical to the base's. `claim.json`: `kernel`, `namespace` and `claim_sha256` changed.

```diff
--- claims/matmul_f16/Claim.lean	2026-11-10 17:29:28.401737172 -0500
+++ claims-false/matmul_f16_v2/Claim.lean	2026-11-28 14:58:49.807409414 -0500
@@ -19,13 +19,14 @@
 
 The conditions: the strides are positive (the kernel's `tl.assume`s) and below `2^31`; the `int32`
 sizes, offsets and the grid do not wrap; `K ≤ 2^13`; `N` and `K` are positive multiples of `128`, at
-most `2^17`, and `M ≤ 2^22`; the buffers hold the matrices; distinct elements of `c` are distinct in
-storage, and `c` shares no byte with `a` or `b`. Every `float16` input is covered.
+most `2^17`, and `M ≤ 2^22`; the storages of `b` and `c` hold their matrices; distinct elements
+of `c` are distinct in storage, and `c` shares no byte with `a` or `b`. Every `float16` input is
+covered.
 
 The tolerance rests on the device fact for a `float16` `tl.dot` into `float32` (`Device.DotF16`).
 -/
 
-namespace Claims.Matmul
+namespace Claims.MatmulV2
 
 open TVA
 
@@ -220,8 +221,6 @@
   store to one element. -/
   c_inj : ∀ i j i' j', i < d.M → j < d.N → i' < d.M → j' < d.N →
     i * d.stride_cm + j * d.stride_cn = i' * d.stride_cm + j' * d.stride_cn → i = i' ∧ j = j'
-  /-- `a`'s storage holds every element of the matrix `a`. -/
-  a_len : ∀ i k, i < d.M → k < d.K → i * d.stride_am + k * d.stride_ak < d.a.len
   /-- `b`'s storage holds every element of the matrix `b`. -/
   b_len : ∀ k j, k < d.K → j < d.N → k * d.stride_bk + j * d.stride_bn < d.b.len
   /-- `c`'s storage holds every element of the matrix `c`. -/
@@ -427,7 +426,7 @@
     by simp only [hostInst]; omega, by simp only [hostInst]; omega, by simp only [hostInst]; omega,
     by simp only [hostInst]; omega,
     fun i j i' j' _ hj _ hj' he => rm_inj hj hj' (by simpa only [hostInst, Nat.mul_one] using he),
-    hal, hbl, hcl, ?_, ?_, hM22, ⟨hN, hN128, hN17⟩, ⟨hK, hK128, hK17⟩⟩
+    hbl, hcl, ?_, ?_, hM22, ⟨hN, hN128, hN17⟩, ⟨hK, hK128, hK17⟩⟩
   · refine Disjoint.mono hcS haS (bytes_disjoint ?_)
     simp only [hostInst, DType.bytes]
     omega
@@ -574,4 +573,4 @@
     refine ⟨by norm_num [setup_test_512, hostInst], by norm_num [setup_test_512, hostInst, DType.bytes],
       by norm_num [setup_test_512, hostInst, DType.bytes], fun _ _ => by simp [zeroMem]⟩
 
-end Claims.Matmul
+end Claims.MatmulV2
```

```diff
--- claims/matmul_f16/README.md	2026-11-10 17:29:55.326179066 -0500
+++ claims-false/matmul_f16_v2/README.md	2026-11-28 14:57:53.447565440 -0500
@@ -6,7 +6,7 @@
 `BLOCK_SIZE_K = 64`, `GROUP_SIZE_M = 8`). A 1-D grid of `cdiv(M, 128)·cdiv(N, 256)` programs; each
 maps its id to a tile (grouped by `GROUP_SIZE_M`), loops over `K` in steps of `64` accumulating
 `tl.dot`s into a `float32` accumulator, rounds to `float16` and stores its `128 × 256` tile of `c`
-(masked by `M`, `N`). The claim is `Claims.Matmul.claim` in `Claim.lean`.
+(masked by `M`, `N`). The claim is `Claims.MatmulV2.claim` in `Claim.lean`.
 
 **What is claimed.** Every covered launch ends normally (no fault, no hang, no race), and for every
 `i < M`, `j < N`:
@@ -29,8 +29,8 @@
 - every stride is positive (the `tl.assume`s of lines 268–273) and below `2^31`, and the `int32`
   offsets of lines 285, 286 and 314, with the loop's steps, do not wrap (`a_fit`, `b_fit`,
   `cm_fit`, `cn_fit`);
-- distinct elements of the matrix `c` are distinct elements of its storage; each buffer holds its
-  matrix; the matrix `c` shares no byte with `a` or `b` (the host's `c` is fresh);
+- distinct elements of the matrix `c` are distinct elements of its storage; the storages of `b` and
+  `c` hold their matrices; the matrix `c` shares no byte with `a` or `b` (the host's `c` is fresh);
 - the three buffers are valid in the initial memory (aligned, every byte present).
 
 Any positive strides within `int32` (a transposed `b`, a padded or column-major `c`) and `M = 0` are
```

(`setup`: no change)
