import Proof.Defs

/-!
# The kernel's core, in three phases

The pieces below are proof-local statements of segments of the translation, not a model: the proof
walks the generated bodies (`Proof.Noinit`, `Proof.Init`) and meets these segments by unification, so a
change of the translation breaks the match. The loop's trip is the translation's own `gen_<sig>_L397`.

Both variants of the kernel (`chunk_scan_kernel`, `chunk_scan_kernel_noinit`) end in the same
computation (lines 319–488) once the pointers, the scale of the entering state and the limits are
known. This file states it once, generic in the integer width `w` of the limits (`32` with initial
states, `64` without: the `widen` function turns an `int32` tensor into the width in which the
variant compares it), and cut into three continuation-passing phases:

* `phaseA`: the state term `acc₀ = tl.dot(C, bf16(S)) * scale` (lines 324–361);
* `phaseB`: the loop of lines 383–424 over the chunk's tokens, `acc += tl.dot(cb, x)`;
* `phaseC`: `D·x`, the conversion and the store (lines 426–488).

`core` runs them in order. Each variant's walk of the generated body ends by matching `core` against what
remains of that body.
-/

namespace Claims.SsdChunkScan

open TVA

/-- The width the no-initial-states variant compares `int32` offsets in (`int64`). -/
def widenN {n : Nat} (x : Tensor [n] I32) : Tensor [n] (IntV true 64) := x.castInt

/-- The width the initial-states variant compares `int32` offsets in (`int32`: no cast). -/
def widenI {n : Nat} (x : Tensor [n] I32) : Tensor [n] (IntV true 32) := x

/-- Phase A (lines 324–361): the `[BM, BSD]` tile of `C` and the `[BSD, BN]` tile of the state
(converted to `bfloat16`), their `tl.dot`, and the product with `scale_m[:, None]`. -/
def phaseA {w : Nat} {α : Type} (BS : Nat) (d : Inst) (C_ptr : Ptr .bf16) (prev_ptr : Ptr .f32)
    (hdimS dstS : I32) (offs_m : Tensor [BM] I32) (offs_n : Tensor [BN] I32)
    (offs_mw : Tensor [BM] (IntV true w)) (limit : IntV true w) (scale_m : Tensor [BM] F32)
    (k : Tensor [BM, BN] F32 → Prog α) : Prog α := do
  let offs_k_dstate : Tensor [BS] I32 := tl.arange 0 BS
  let C_ptrs : Tensor [BM, BS] (Ptr .bf16) :=
    C_ptr + ((offs_m.col BS) * (IntV.ofNat d.cT : I32) +
      (offs_k_dstate.row BM) * (IntV.ofNat 1 : I32))
  let prev_states_ptrs : Tensor [BS, BN] (Ptr .f32) :=
    prev_ptr + ((offs_n.row BS) * hdimS + (offs_k_dstate.col BN) * dstS)
  let C : Tensor [BM, BS] BF16 ← tl.load C_ptrs
    (some (((offs_mw.col BS).ltS limit).and
      ((offs_k_dstate.row BM).ltS (IntV.ofNat d.N : I32))))
    (some (← tl.convert .f32 .bf16 (tl.full [BM, BS] zf32)))
  let prev_states : Tensor [BS, BN] F32 ← tl.load prev_states_ptrs
    (some (((offs_k_dstate.col BN).ltS (IntV.ofNat d.N : I32)).and
      ((offs_n.row BS).ltS (IntV.ofNat d.P : I32))))
    (some (bc zf32))
  let prev_states₁ : Tensor [BS, BN] BF16 ← tl.cvt prev_states
  let acc₀ : Tensor [BM, BN] F32 ← tl.mul
    (← tl.dot cfgBF16 C prev_states₁ (tl.zeros [BM, BN] .f32))
    (scale_m.col BN)
  k acc₀

/-- The loop's carried state (line 397): the accumulator and the pointer tiles of `cb`, `x`, `dt`
and `dA_cumsum`. -/
abbrev LoopSt : Type :=
  Tensor [BM, BN] F32 × Tensor [BM, BK] (Ptr .f32) × Tensor [BK, BN] (Ptr .bf16) ×
    Tensor [BK] (Ptr .f32) × Tensor [BK] (Ptr .f32)

/-- Phase B (lines 383–424): the loop over the chunk's tokens `acc += tl.dot(cb, x)`; the trip is
the translation's own loop body (`body`, `gen_<sig>_L397`). -/
def phaseB {w : Nat} {α : Type} (d : Inst) (cb_ptr : Ptr .f32) (x_ptr : Ptr .bf16)
    (dt_ptr dA_ptr : Ptr .f32) (offs_m : Tensor [BM] I32) (offs_n : Tensor [BN] I32) (c_off : I32)
    (limit kmaxarg : IntV true w) (body : Tensor [BK] I32 → IntV true w → LoopSt → Prog LoopSt)
    (acc₀ : Tensor [BM, BN] F32) (k : Tensor [BM, BN] F32 → Prog α) : Prog α := do
  let offs_k : Tensor [BK] I32 := tl.arange 0 BK + c_off
  let cb_ptrs : Tensor [BM, BK] (Ptr .f32) :=
    cb_ptr + ((offs_m.col BK) * (IntV.ofNat d.cs : I32) +
      (offs_k.row BM) * (IntV.ofNat 1 : I32))
  let x_ptrs : Tensor [BK, BN] (Ptr .bf16) :=
    x_ptr + ((offs_k.col BN) * (IntV.ofNat d.xT : I32) +
      (offs_n.row BK) * (IntV.ofNat 1 : I32))
  let dt_ptrs : Tensor [BK] (Ptr .f32) := dt_ptr + offs_k * (IntV.ofNat 1 : I32)
  let dA_cumsum_ptrs : Tensor [BK] (Ptr .f32) := dA_ptr + offs_k * (IntV.ofNat 1 : I32)
  let K_MAX : IntV true w :=
    (tl.iminimum (Tensor.scalar kmaxarg) (Tensor.scalar limit)).item
  let (acc, _cb_ptrs, _x_ptrs, _dt_ptrs, _dA_cumsum_ptrs) ←
    tl.forRange (IntV.ofInt 0 : IntV true w) K_MAX (IntV.ofNat BK : IntV true w)
      (acc₀, cb_ptrs, x_ptrs, dt_ptrs, dA_cumsum_ptrs) (body offs_k)
  k acc

/-- Phase C (lines 426–488): `acc + x·D`, converted to `bfloat16` and stored. -/
def phaseC {w : Nat} (d : Inst) (x_ptr : Ptr .bf16) (out_ptr : Ptr .bf16) (D_ptr : Ptr .bf16)
    (pid_h pid_m pid_n c_off : I32) (offs_m : Tensor [BM] I32) (offs_n : Tensor [BN] I32)
    (widen : {n : Nat} → Tensor [n] I32 → Tensor [n] (IntV true w)) (limit : IntV true w)
    (acc : Tensor [BM, BN] F32) : Prog Unit := do
  let offs_out_m : Tensor [BM] I32 :=
    (pid_m * (IntV.ofNat BM : I32) + c_off) + tl.arange 0 BM
  let offs_out_n : Tensor [BN] I32 := pid_n * (IntV.ofNat BN : I32) + tl.arange 0 BN
  let D₀ : BF16 ← tl.load1 (D_ptr + pid_h * (IntV.ofNat 1 : I32))
  let D : F32 := (← tl.cvt (Tensor.scalar D₀)).item
  let x_residual₀ : Tensor [BM, BN] BF16 ← tl.load
    (x_ptr + ((offs_m.col BN) * (IntV.ofNat d.xT : I32) +
      (offs_n.row BM) * (IntV.ofNat 1 : I32)))
    (some ((((widen offs_m).col BN).ltS limit).and
      ((offs_n.row BM).ltS (IntV.ofNat d.P : I32))))
    (some (← tl.convert .f32 .bf16 (tl.full [BM, BN] zf32)))
  let x_residual : Tensor [BM, BN] F32 ← tl.cvt x_residual₀
  let xD : Tensor [BM, BN] F32 ← tl.mul x_residual (bc D)
  let acc ← tl.addc acc xD
  let out_ptrs : Tensor [BM, BN] (Ptr .bf16) :=
    out_ptr + ((IntV.ofNat (d.H * d.P) : I32) * (offs_out_m.col BN) +
      (offs_out_n.row BM) * (IntV.ofNat 1 : I32))
  let out16 : Tensor [BM, BN] BF16 ← tl.cvt acc
  tl.store out_ptrs out16
    (some ((((widen offs_out_m).col BN).ltS limit).and
      ((offs_out_n.row BM).ltS (IntV.ofNat d.P : I32))))

/-- The whole core: phase A, then B, then C. -/
def core {w : Nat} (BS : Nat) (d : Inst) (C_ptr : Ptr .bf16) (prev_ptr : Ptr .f32) (hdimS dstS : I32)
    (cb_ptr : Ptr .f32) (x_ptr : Ptr .bf16) (dt_ptr dA_ptr : Ptr .f32) (out_ptr : Ptr .bf16)
    (D_ptr : Ptr .bf16) (pid_h pid_m pid_n c_off : I32)
    (offs_m : Tensor [BM] I32) (offs_n : Tensor [BN] I32)
    (widen : {n : Nat} → Tensor [n] I32 → Tensor [n] (IntV true w))
    (limit kmaxarg : IntV true w) (body : Tensor [BK] I32 → IntV true w → LoopSt → Prog LoopSt)
    (scale_m : Tensor [BM] F32) : Prog Unit :=
  phaseA BS d C_ptr prev_ptr hdimS dstS offs_m offs_n (widen offs_m) limit scale_m fun acc₀ =>
    phaseB d cb_ptr x_ptr dt_ptr dA_ptr offs_m offs_n c_off limit kmaxarg body acc₀
      fun acc => phaseC d x_ptr out_ptr D_ptr pid_h pid_m pid_n c_off offs_m offs_n widen limit acc

end Claims.SsdChunkScan
