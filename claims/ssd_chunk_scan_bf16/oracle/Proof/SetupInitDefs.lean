import Proof.Decode

/-!
# The set-up of the variant with initial states, as programs

`tail1I` is lines 261-310 of the kernel (`offs_n`, `dA_cs_m`, `c_idx_n`, the second runtime `if`) and
`tail2I` the scale (lines 337-344) and the core; the walk of the generated text (`Proof.Init`)
reaches them after lines 172-260.
-/

namespace Claims.SsdChunkScan

open TVA

/-- The scale and the core (lines 337–488), given the merged limit and decay boundary. -/
def tail2I (BS : Nat) (d : Inst) (c_off pid_h pid_m pid_n : I32) (prev_ptr : Ptr .f32) (hdimS dstS : I32)
    (cb_ptr : Ptr .f32) (x_ptr : Ptr .bf16) (dt_ptr dA_ptr : Ptr .f32) (C_ptr out_ptr : Ptr .bf16)
    (offs_m : Tensor [BM] I32) (offs_n : Tensor [BN] I32) (dA_cs_m : Tensor [BM] F32)
    (limit : I32) (boundary : F32) : Prog Unit := do
  let scale_m : Tensor [BM] F32 ←
    tl.exp (← tl.sub dA_cs_m (bc boundary))
  core BS d C_ptr prev_ptr hdimS dstS cb_ptr x_ptr dt_ptr dA_ptr out_ptr
    (d.D.ptr 0) pid_h pid_m pid_n c_off offs_m offs_n widenI limit
    ((pid_m + IntV.ofInt 1) * (IntV.ofNat BM : I32))
    (fun offs_k => Translated.Claims.SsdChunkScan.gen_chunk_scan_kernel_bsd16_L397 (IntV.ofNat d.cs)
      (IntV.ofNat d.P) (IntV.ofNat 1) (IntV.ofNat d.xT) (IntV.ofNat 1) (IntV.ofNat 1) BM BN BK offs_m
      offs_n dA_cs_m limit offs_k) scale_m

/-- Lines 261–310: `offs_n`, `dA_cs_m`, `c_idx_n` and the second runtime `if` (the limit and the
decay boundary), then `tail2I`. -/
def tail1I (BS : Nat) (d : Inst) (pid_c : I64) (c_idx c_off pid_h pid_m pid_n : I32) (limit : I32)
    (prev_ptr : Ptr .f32) (hdimS dstS : I32) (cb_ptr : Ptr .f32) (x_ptr : Ptr .bf16) (dt_ptr dA_ptr : Ptr .f32)
    (C_ptr out_ptr : Ptr .bf16) (offs_m : Tensor [BM] I32) : Prog Unit := do
  let offs_n : Tensor [BN] I32 := pid_n * (IntV.ofNat BN : I32) + tl.arange 0 BN
  let dA_cs_m : Tensor [BM] F32 ← tl.load (dA_ptr + offs_m * (IntV.ofNat 1 : I32))
    (some (offs_m.ltS (IntV.ofNat d.cs : I32))) (some (bc zf32))
  let c_idx_n : I32 := (← tl.load
    (Tensor.scalar (d.chunkIdx.ptr 0 + (pid_c + (IntV.ofInt 1 : I64))))
    (some (Tensor.scalar ((IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pid_c) &&
      (IntV.lt (pid_c + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)))))
    (some (Tensor.scalar (IntV.ofInt (-1) : I32)))).item
  let (limit', boundary) : I32 × F32 ←
    (if IntV.eq c_idx c_idx_n || IntV.lt (IntV.ofInt 0) c_off then do
      let c_off_n : I32 := (← tl.load
        (Tensor.scalar (d.chunkOffs.ptr 0 + (pid_c + (IntV.ofInt 1 : I64))))
        (some (Tensor.scalar ((IntV.lt (IntV.cast (IntV.ofInt (-1) : I32) : I64) pid_c) &&
          (IntV.lt (pid_c + (IntV.ofInt 1 : I64)) (IntV.cast (IntV.ofNat d.nmeta : I32) : I64)))))
        (some (Tensor.scalar (IntV.ofNat d.cs : I32)))).item
      let limit' : I32 ←
        (if IntV.eq c_idx c_idx_n then do
          let limit' : I32 := (tl.iminimum (Tensor.scalar c_off_n) (Tensor.scalar limit)).item
          pure limit'
        else do
          pure limit)
      let boundary : F32 := (← tl.load
        (Tensor.scalar (dA_ptr + (c_off - IntV.ofInt 1) * (IntV.ofNat 1 : I32)))
        (some (Tensor.scalar ((IntV.lt (IntV.ofInt (-1) : I32) (c_off - IntV.ofInt 1)) &&
          (IntV.lt c_off (IntV.ofNat d.cs : I32)))))
        (some (Tensor.scalar zf32))).item
      pure (limit', boundary)
    else do
      pure (limit, zf32))
  tail2I BS d c_off pid_h pid_m pid_n prev_ptr hdimS dstS cb_ptr x_ptr dt_ptr dA_ptr C_ptr out_ptr offs_m offs_n
    dA_cs_m limit' boundary

end Claims.SsdChunkScan
