import Claim

/-!
# The translation's body

The proof walks one program of this kernel, written out here (each line of the source in order, in
the form Triton's evaluation gives); `body_gen` says that the translation (`Translated`), at each of
the signatures the claim covers, is this program.
-/

namespace Claims.ScaledMmInt8

open TVA

set_option maxHeartbeats 2000000 in
/-- The translation's body at any covered signature is the program written out below. -/
theorem body_gen (od : DType) (a_ptr : Ptr .i8) (b_ptr : Ptr .i8) (scale_a_ptr : Ptr .f32) (scale_b_ptr : Ptr .f32) (c_ptr : Ptr od) (bias_ptr : Option (Ptr od)) (M : I32) (N : I32) (K : I32) (stride_am : I32) (stride_ak : I32) (stride_bk : I32) (stride_bn : I32) (stride_cm : I32) (stride_cn : I32) (BLOCK_SIZE_M : Nat) (BLOCK_SIZE_N : Nat) (BLOCK_SIZE_K : Nat) (BLOCK_SIZE_SCALE_A : Nat) (BLOCK_SIZE_SCALE_B : Nat)
    (ctx : Ctx) : Translated.Claims.ScaledMmInt8.scaled_mm_kernel_ok od a_ptr b_ptr scale_a_ptr scale_b_ptr c_ptr bias_ptr M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K BLOCK_SIZE_SCALE_A BLOCK_SIZE_SCALE_B →
    (Translated.Claims.ScaledMmInt8.scaled_mm_kernel od a_ptr b_ptr scale_a_ptr scale_b_ptr c_ptr bias_ptr M N K stride_am stride_ak stride_bk stride_bn stride_cm stride_cn BLOCK_SIZE_M BLOCK_SIZE_N BLOCK_SIZE_K BLOCK_SIZE_SCALE_A BLOCK_SIZE_SCALE_B).body ctx = (do
      -- The statements follow the source (`source/triton_scaled_mm.py`, lines 81-206) in order, in
      -- the form Triton's evaluation gives: each `.to(tl.int64)` converts the `tl.arange` block, then
      -- the `int32` scalar, then adds; every `tl.convert .i32 .i64` of a scalar is a `Tensor []`
      -- value read with `.item`; broadcasts are `Tensor.bcastRows`/`bcastCols`/`unsqueeze`/`row`,
      -- comparisons `Tensor.lt`; `ACCUMULATOR_DTYPE` is `.i32`; `USE_TD = False` (lines 127-149 and
      -- 152-157 not visited); the loop (line 151) carries `accumulator, offsets_k, a_ptrs, b_ptrs`.
      let pid : I32 := tl.program_id ctx 0
      let _t1 : Tensor [] I32 ← tl.idiv (Tensor.scalar (N + (IntV.ofNat (BLOCK_SIZE_N - 1) : I32))) (Tensor.scalar (IntV.ofNat BLOCK_SIZE_N : I32))
      let num_pid_n : I32 := _t1.item
      let _t2 : Tensor [] I32 ← tl.idiv (Tensor.scalar pid) (Tensor.scalar num_pid_n)
      let pid_m : I32 := _t2.item
      let _t3 : Tensor [] I32 ← tl.irem (Tensor.scalar pid) (Tensor.scalar num_pid_n)
      let pid_n : I32 := _t3.item
      let accumulator : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] I32 := tl.zeros [BLOCK_SIZE_M, BLOCK_SIZE_N] .i32
      let _t4 : Tensor [BLOCK_SIZE_M] I64 ← tl.convert .i32 .i64 (tl.arange 0 BLOCK_SIZE_M)
      let _t5 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (pid_m * (IntV.ofNat BLOCK_SIZE_M : I32)))
      let offsets_am : Tensor [BLOCK_SIZE_M] I64 := (bc _t5.item : Tensor [BLOCK_SIZE_M] I64) + _t4
      let _t6 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar M)
      let masks_am : Tensor [BLOCK_SIZE_M] Bool := Tensor.lt offsets_am (bc _t6.item : Tensor [BLOCK_SIZE_M] I64)
      let _t7 : Tensor [BLOCK_SIZE_N] I64 ← tl.convert .i32 .i64 (tl.arange 0 BLOCK_SIZE_N)
      let _t8 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (pid_n * (IntV.ofNat BLOCK_SIZE_N : I32)))
      let offsets_bn : Tensor [BLOCK_SIZE_N] I64 := (bc _t8.item : Tensor [BLOCK_SIZE_N] I64) + _t7
      let _t9 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar N)
      let masks_bn : Tensor [BLOCK_SIZE_N] Bool := Tensor.lt offsets_bn (bc _t9.item : Tensor [BLOCK_SIZE_N] I64)
      let offsets_k : Tensor [BLOCK_SIZE_K] I64 ← tl.convert .i32 .i64 (tl.arange 0 BLOCK_SIZE_K)
      let _t11 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar stride_am)
      let _t12 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar stride_ak)
      let offsets_a : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_K] I64 := (Tensor.bcastCols ((bc _t11.item : Tensor [BLOCK_SIZE_M, 1] I64) * (Tensor.unsqueeze1 offsets_am)) BLOCK_SIZE_K) + (Tensor.bcastRows ((bc _t12.item : Tensor [1, BLOCK_SIZE_K] I64) * (Tensor.unsqueeze0 offsets_k)) BLOCK_SIZE_M)
      let _t13 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar stride_bk)
      let _t14 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar stride_bn)
      let offsets_b : Tensor [BLOCK_SIZE_K, BLOCK_SIZE_N] I64 := (Tensor.bcastCols ((bc _t13.item : Tensor [BLOCK_SIZE_K, 1] I64) * (Tensor.unsqueeze1 offsets_k)) BLOCK_SIZE_N) + (Tensor.bcastRows ((bc _t14.item : Tensor [1, BLOCK_SIZE_N] I64) * (Tensor.unsqueeze0 offsets_bn)) BLOCK_SIZE_K)
      let offsets_scale_am : Tensor [BLOCK_SIZE_SCALE_A] I32 := (tl.arange 0 BLOCK_SIZE_SCALE_A) + (bc ((((cond (decide (1 < BLOCK_SIZE_SCALE_A)) (IntV.ofInt 1) (IntV.ofInt 0)) : I32) * pid_m) * (IntV.ofNat BLOCK_SIZE_M : I32)) : Tensor [BLOCK_SIZE_SCALE_A] I32)
      let masks_scale_am : Tensor [BLOCK_SIZE_SCALE_A] Bool := Tensor.lt offsets_scale_am (bc M : Tensor [BLOCK_SIZE_SCALE_A] I32)
      let offsets_scale_bn : Tensor [BLOCK_SIZE_SCALE_B] I32 := (tl.arange 0 BLOCK_SIZE_SCALE_B) + (bc ((((cond (decide (1 < BLOCK_SIZE_SCALE_B)) (IntV.ofInt 1) (IntV.ofInt 0)) : I32) * pid_n) * (IntV.ofNat BLOCK_SIZE_N : I32)) : Tensor [BLOCK_SIZE_SCALE_B] I32)
      let masks_scale_bn : Tensor [BLOCK_SIZE_SCALE_B] Bool := Tensor.lt offsets_scale_bn (bc N : Tensor [BLOCK_SIZE_SCALE_B] I32)
      let a_ptrs : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_K] (Ptr .i8) := a_ptr + offsets_a
      let b_ptrs : Tensor [BLOCK_SIZE_K, BLOCK_SIZE_N] (Ptr .i8) := b_ptr + offsets_b
      let scale_a_ptrs : Tensor [BLOCK_SIZE_SCALE_A] (Ptr .f32) := scale_a_ptr + offsets_scale_am
      let scale_b_ptrs : Tensor [BLOCK_SIZE_SCALE_B] (Ptr .f32) := scale_b_ptr + offsets_scale_bn
      let _t15 : Tensor [] I32 ← tl.idiv (Tensor.scalar (K + (IntV.ofNat (BLOCK_SIZE_K - 1) : I32))) (Tensor.scalar (IntV.ofNat BLOCK_SIZE_K : I32))
      let (accumulator, offsets_k, a_ptrs, b_ptrs) : (Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] I32) × (Tensor [BLOCK_SIZE_K] I64) × (Tensor [BLOCK_SIZE_M, BLOCK_SIZE_K] (Ptr .i8)) × (Tensor [BLOCK_SIZE_K, BLOCK_SIZE_N] (Ptr .i8)) ← tl.forRange (IntV.ofInt 0 : I32) _t15.item (IntV.ofInt 1 : I32) (accumulator, offsets_k, a_ptrs, b_ptrs) fun k (accumulator, offsets_k, a_ptrs, b_ptrs) => do
          let _t24 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar K)
          let masks_k : Tensor [BLOCK_SIZE_K] Bool := Tensor.lt offsets_k (bc _t24.item : Tensor [BLOCK_SIZE_K] I64)
          let masks_a : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_K] Bool := Tensor.and (Tensor.bcastCols (Tensor.unsqueeze1 masks_am) BLOCK_SIZE_K) (Tensor.bcastRows (Tensor.unsqueeze0 masks_k) BLOCK_SIZE_M)
          let a : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_K] I8 ← tl.load a_ptrs (some masks_a)
          let masks_b : Tensor [BLOCK_SIZE_K, BLOCK_SIZE_N] Bool := Tensor.and (Tensor.bcastCols (Tensor.unsqueeze1 masks_k) BLOCK_SIZE_N) (Tensor.bcastRows (Tensor.unsqueeze0 masks_bn) BLOCK_SIZE_K)
          let b : Tensor [BLOCK_SIZE_K, BLOCK_SIZE_N] I8 ← tl.load b_ptrs (some masks_b)
          let accumulator : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] I32 ← tl.dot { a := .i8, b := .i8, acc := .i32, precision := .tf32, maxImpreciseAcc := 0 } a b accumulator
          let offsets_k : Tensor [BLOCK_SIZE_K] I64 := offsets_k + (bc (IntV.ofNat BLOCK_SIZE_K : I64) : Tensor [BLOCK_SIZE_K] I64)
          let a_ptrs : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_K] (Ptr .i8) := a_ptrs + (bc ((IntV.ofNat BLOCK_SIZE_K : I32) * stride_ak) : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_K] I32)
          let b_ptrs : Tensor [BLOCK_SIZE_K, BLOCK_SIZE_N] (Ptr .i8) := b_ptrs + (bc ((IntV.ofNat BLOCK_SIZE_K : I32) * stride_bk) : Tensor [BLOCK_SIZE_K, BLOCK_SIZE_N] I32)
          pure (accumulator, offsets_k, a_ptrs, b_ptrs)
      let masks_scale_a : Tensor [BLOCK_SIZE_SCALE_A, 1] Bool := Tensor.and (Tensor.unsqueeze1 masks_scale_am) (Tensor.bcastRows (Tensor.unsqueeze1 (Tensor.lt (tl.arange 0 1) (bc (IntV.ofInt 1 : I32) : Tensor [1] I32))) BLOCK_SIZE_SCALE_A)
      let scale_a : Tensor [BLOCK_SIZE_SCALE_A, 1] F32 ← tl.load (Tensor.unsqueeze1 scale_a_ptrs) (some masks_scale_a)
      let scale_a : Tensor [BLOCK_SIZE_M, 1] F32 ← if h : Shape.bcastOk [BLOCK_SIZE_SCALE_A, 1] [BLOCK_SIZE_M, 1] = true then pure (Tensor.broadcastTo scale_a [BLOCK_SIZE_M, 1] h) else .ub
      let _t30 : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] F32 ← tl.itof accumulator
      let accumulator : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] F32 ← tl.mul (Tensor.bcastCols scale_a BLOCK_SIZE_N) _t30
      let masks_scale_b : Tensor [BLOCK_SIZE_SCALE_B, 1] Bool := Tensor.and (Tensor.unsqueeze1 masks_scale_bn) (Tensor.bcastRows (Tensor.unsqueeze0 (Tensor.lt (tl.arange 0 1) (bc (IntV.ofInt 1 : I32) : Tensor [1] I32))) BLOCK_SIZE_SCALE_B)
      let scale_b : Tensor [BLOCK_SIZE_SCALE_B, 1] F32 ← tl.load (Tensor.unsqueeze1 scale_b_ptrs) (some masks_scale_b)
      let scale_b : Tensor [BLOCK_SIZE_N, 1] F32 ← if h : Shape.bcastOk [BLOCK_SIZE_SCALE_B, 1] [BLOCK_SIZE_N, 1] = true then pure (Tensor.broadcastTo scale_b [BLOCK_SIZE_N, 1] h) else .ub
      let accumulator : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] F32 ← tl.mul (Tensor.bcastRows (Tensor.trans scale_b) BLOCK_SIZE_M) accumulator
      -- line 188: `if bias_ptr:`: with `None` a compile-time condition that is false (lines 189-193
      -- not visited); with a pointer a runtime `if` on `p.addr ≠ 0`. Line 193's `accumulator += bias`
      -- converts `bias` to `float32` (exact), broadcasts it along the rows, and, consuming line 185's
      -- product outside this branch, is the contractible `tl.addc`.
      let accumulator : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] F32 ← (match bias_ptr with
        | none => pure accumulator
        | some bias_ptr =>
          if bias_ptr.addr ≠ 0 then do
            let offsets_bias : Tensor [BLOCK_SIZE_N] I64 := offsets_bn
            let bias_ptrs : Tensor [BLOCK_SIZE_N] (Ptr od) := bias_ptr + offsets_bias
            let _t35 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar N)
            let bias_mask : Tensor [BLOCK_SIZE_N] Bool := Tensor.lt offsets_bias (bc _t35.item : Tensor [BLOCK_SIZE_N] I64)
            let bias : Tensor [BLOCK_SIZE_N] od.Val ← tl.load bias_ptrs (some bias_mask)
            let _t37 : Tensor [BLOCK_SIZE_N] F32 ← tl.convert od .f32 bias
            tl.addc accumulator (Tensor.row _t37 BLOCK_SIZE_M)
          else do
            pure accumulator)
      let c : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] od.Val ← tl.convert .f32 od accumulator
      let _t40 : Tensor [BLOCK_SIZE_M] I64 ← tl.convert .i32 .i64 (tl.arange 0 BLOCK_SIZE_M)
      let _t41 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (pid_m * (IntV.ofNat BLOCK_SIZE_M : I32)))
      let offs_cm : Tensor [BLOCK_SIZE_M] I64 := (bc _t41.item : Tensor [BLOCK_SIZE_M] I64) + _t40
      let _t42 : Tensor [BLOCK_SIZE_N] I64 ← tl.convert .i32 .i64 (tl.arange 0 BLOCK_SIZE_N)
      let _t43 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (pid_n * (IntV.ofNat BLOCK_SIZE_N : I32)))
      let offs_cn : Tensor [BLOCK_SIZE_N] I64 := (bc _t43.item : Tensor [BLOCK_SIZE_N] I64) + _t42
      let offs_cm : Tensor [BLOCK_SIZE_M] I64 := offs_cm
      let offs_cn : Tensor [BLOCK_SIZE_N] I64 := offs_cn
      let _t44 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar stride_cm)
      let _t45 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar stride_cn)
      let c_ptrs : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] (Ptr od) := (Tensor.bcastCols (c_ptr + ((bc _t44.item : Tensor [BLOCK_SIZE_M, 1] I64) * (Tensor.unsqueeze1 offs_cm))) BLOCK_SIZE_N) + (Tensor.bcastRows ((bc _t45.item : Tensor [1, BLOCK_SIZE_N] I64) * (Tensor.unsqueeze0 offs_cn)) BLOCK_SIZE_M)
      let _t46 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar M)
      let _t47 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar N)
      let c_mask : Tensor [BLOCK_SIZE_M, BLOCK_SIZE_N] Bool := Tensor.and (Tensor.bcastCols (Tensor.lt (Tensor.unsqueeze1 offs_cm) (bc _t46.item : Tensor [BLOCK_SIZE_M, 1] I64)) BLOCK_SIZE_N) (Tensor.bcastRows (Tensor.lt (Tensor.unsqueeze0 offs_cn) (bc _t47.item : Tensor [1, BLOCK_SIZE_N] I64)) BLOCK_SIZE_M)
      tl.store c_ptrs c (some c_mask)) := by
  intro hok
  unfold Translated.Claims.ScaledMmInt8.scaled_mm_kernel_ok at hok
  unfold Translated.Claims.ScaledMmInt8.scaled_mm_kernel
  split at hok <;> first | rfl | exact hok.elim

end Claims.ScaledMmInt8
