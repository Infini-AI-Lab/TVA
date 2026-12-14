import Proof.Basic

/-!
# The instantiated program

`model d`'s body at program `i`'s context, with the grid indices of `Proof/Basic` written out.
-/

namespace Claims.RotaryVarlen

open TVA

/-- The kernel body at program `i`, unfolded: the prologue (metadata), the early return on an empty chunk, the offset line, and one of the two tails (non-interleaved or interleaved). -/
theorem body_eq (d : Inst) (hd : d.ok) (i : Nat) :
    (model d).body ((launch d).ctx i) =
      (do
        let i_t0 : I64 := IntV.cast (IntV.ofNat (ax0 d i) : I32)
        let i_b : I64 := IntV.cast (IntV.ofNat (ax1 d i) : I32)
        let i_h : I32 := IntV.ofNat (ax2 d i)
        let st ← (if d.isVarlen then (do
            let v_n ← tl.load1 (d.ci.ptr 0 + (i_t0 * (IntV.ofInt 2 : I64)))
            let i_n : I32 ← toI32 d.idx v_n
            let v_t ← tl.load1 (d.ci.ptr 0 + (i_t0 * (IntV.ofInt 2 : I64)) + (IntV.ofInt 1 : I32))
            let i_t : I64 ← toI64 d.idx v_t
            let v_b ← tl.load1 (d.cu.ptr 0 + i_n)
            let bos : I64 ← toI64 d.idx v_b
            let v_e ← tl.load1 (d.cu.ptr 0 + i_n + (IntV.ofInt 1 : I32))
            let eos : I64 ← toI64 d.idx v_e
            let T_n : I64 := eos - bos
            let x_h : Ptr .bf16 := (d.x.ptr 0 + ((bos * (IntV.ofNat d.H : I64)) * (IntV.ofNat d.D : I64))) + (i_h * (IntV.ofNat d.D : I32))
            let y_h : Ptr .bf16 := (d.y.ptr 0 + ((bos * (IntV.ofNat d.H : I64)) * (IntV.ofNat d.D : I64))) + (i_h * (IntV.ofNat d.D : I32))
            pure (i_t, x_h, y_h, T_n, i_n))
          else (do
            let x_h : Ptr .bf16 := (d.x.ptr 0 + (((i_b * (IntV.cast (IntV.ofNat d.T : I32) : I64)) * (IntV.ofNat d.H : I64)) * (IntV.ofNat d.D : I64))) + (i_h * (IntV.ofNat d.D : I32))
            let y_h : Ptr .bf16 := (d.y.ptr 0 + (((i_b * (IntV.cast (IntV.ofNat d.T : I32) : I64)) * (IntV.ofNat d.H : I64)) * (IntV.ofNat d.D : I64))) + (i_h * (IntV.ofNat d.D : I32))
            pure (i_t0, x_h, y_h, (IntV.cast (IntV.ofNat d.T : I32) : I64), (IntV.ofNat 0 : I32))) :
              Prog (I64 × Ptr .bf16 × Ptr .bf16 × I64 × I32))
        let (i_t, x_h, y_h, T_n, i_n) := st
        if IntV.le T_n (i_t * (IntV.ofNat d.BT : I64)) then
          return ()
        let o_t : Tensor [d.BT] I64 := (bc (i_t * (IntV.ofNat d.BT : I64)) : Tensor [d.BT] I64) + (Tensor.castInt (tl.arange 0 d.BT) : Tensor [d.BT] I64)
        let o_cs : Tensor [d.BT] I64 ← (if !d.offT then
            pure (o_t + (bc (IntV.cast (IntV.ofNat d.off : I32) : I64) : Tensor [d.BT] I64))
          else (do
            let v_o ← tl.load1 (if d.isVarlen then d.offs.ptr 0 + i_n else d.offs.ptr 0 + i_b)
            let off_n : I64 ← offI64 d.offD v_o
            pure (o_t + (bc off_n : Tensor [d.BT] I64))) : Prog (Tensor [d.BT] I64))
        let m_t : Tensor [d.BT] Bool :=
          Tensor.and (Tensor.and (Tensor.and (Tensor.le (bc (IntV.cast (IntV.ofInt 0 : I32) : I64) : Tensor [d.BT] I64) o_t)
            (Tensor.lt o_t (bc T_n : Tensor [d.BT] I64)))
            (Tensor.le (bc (IntV.cast (IntV.ofInt 0 : I32) : I64) : Tensor [d.BT] I64) o_cs))
            (Tensor.lt o_cs (bc (IntV.cast (IntV.ofNat d.TR : I32) : I64) : Tensor [d.BT] I64))
        if !d.interleaved then (do
          let o_r : Tensor [d.BD / 2] I32 := tl.arange 0 (d.BD / 2)
          let p_x : Tensor [d.BT, d.BD / 2] (Ptr .bf16) :=
            (Tensor.bcastCols (x_h + (((Tensor.unsqueeze1 o_t) * (bc (IntV.ofNat d.H : I64) : Tensor [d.BT, 1] I64)) * (bc (IntV.ofNat d.D : I64) : Tensor [d.BT, 1] I64))) (d.BD / 2)) + (Tensor.bcastRows (Tensor.unsqueeze0 o_r) d.BT)
          let p_cos : Tensor [d.BT, d.BD / 2] (Ptr .bf16) :=
            d.cos.ptr 0 + ((Tensor.bcastCols ((Tensor.unsqueeze1 o_cs) * (bc (IntV.ofNat d.R : I64) : Tensor [d.BT, 1] I64)) (d.BD / 2)) + (Tensor.bcastRows (Tensor.castInt (Tensor.unsqueeze0 o_r) : Tensor [1, d.BD / 2] I64) d.BT))
          let p_sin : Tensor [d.BT, d.BD / 2] (Ptr .bf16) :=
            d.sin.ptr 0 + ((Tensor.bcastCols ((Tensor.unsqueeze1 o_cs) * (bc (IntV.ofNat d.R : I64) : Tensor [d.BT, 1] I64)) (d.BD / 2)) + (Tensor.bcastRows (Tensor.castInt (Tensor.unsqueeze0 o_r) : Tensor [1, d.BD / 2] I64) d.BT))
          let mask : Tensor [d.BT, d.BD / 2] Bool :=
            Tensor.and (Tensor.bcastCols (Tensor.unsqueeze1 m_t) (d.BD / 2)) (Tensor.bcastRows (Tensor.unsqueeze0 (Tensor.lt o_r (bc (IntV.ofNat d.R : I32) : Tensor [d.BD / 2] I32))) d.BT)
          let one_bf : Tensor [d.BT, d.BD / 2] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD / 2] (FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000) : F32))
          let l_cos ← tl.load p_cos (some mask) (some one_bf)
          let b_cos : Tensor [d.BT, d.BD / 2] F32 ← tl.cvt l_cos
          let zero_bf1 : Tensor [d.BT, d.BD / 2] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD / 2] (FloatV.litF32 (FloatV.ofPat 0) : F32))
          let l_sin ← tl.load p_sin (some mask) (some zero_bf1)
          let b_sin : Tensor [d.BT, d.BD / 2] F32 ← tl.cvt l_sin
          let zero_bf2 : Tensor [d.BT, d.BD / 2] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD / 2] (FloatV.litF32 (FloatV.ofPat 0) : F32))
          let l_x0 ← tl.load p_x (some mask) (some zero_bf2)
          let b_x0 : Tensor [d.BT, d.BD / 2] F32 ← tl.cvt l_x0
          let zero_bf3 : Tensor [d.BT, d.BD / 2] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD / 2] (FloatV.litF32 (FloatV.ofPat 0) : F32))
          let l_x1 ← tl.load (p_x + (bc (IntV.ofNat d.R : I32) : Tensor [d.BT, d.BD / 2] I32)) (some mask) (some zero_bf3)
          let b_x1 : Tensor [d.BT, d.BD / 2] F32 ← tl.cvt l_x1
          let m_0 : Tensor [d.BT, d.BD / 2] F32 ← tl.mul b_x0 b_cos
          let m_1 : Tensor [d.BT, d.BD / 2] F32 ← tl.mul b_x1 b_sin
          let b_o0 : Tensor [d.BT, d.BD / 2] F32 ← tl.subc m_0 m_1
          let m_2 : Tensor [d.BT, d.BD / 2] F32 ← tl.mul b_x0 b_sin
          let m_3 : Tensor [d.BT, d.BD / 2] F32 ← tl.mul b_x1 b_cos
          let b_o1 : Tensor [d.BT, d.BD / 2] F32 ← tl.addc m_2 m_3
          let p_y : Tensor [d.BT, d.BD / 2] (Ptr .bf16) :=
            y_h + ((Tensor.bcastCols (((Tensor.unsqueeze1 o_t) * (bc (IntV.ofNat d.H : I64) : Tensor [d.BT, 1] I64)) * (bc (IntV.ofNat d.D : I64) : Tensor [d.BT, 1] I64)) (d.BD / 2)) + (Tensor.bcastRows (Tensor.castInt (Tensor.unsqueeze0 o_r) : Tensor [1, d.BD / 2] I64) d.BT))
          let s_o0 : Tensor [d.BT, d.BD / 2] BF16 ← tl.cvt b_o0
          tl.store p_y s_o0 (some mask)
          let s_o1 : Tensor [d.BT, d.BD / 2] BF16 ← tl.cvt b_o1
          tl.store (p_y + (bc (IntV.ofNat d.R : I32) : Tensor [d.BT, d.BD / 2] I32)) s_o1 (some mask))
        else (do
          let o_d : Tensor [d.BD] I32 := tl.arange 0 d.BD
          let r_swap : Tensor [d.BD] I32 ← tl.irem (o_d + (bc (IntV.ofInt 1 : I32) : Tensor [d.BD] I32)) (bc (IntV.ofInt 2 : I32) : Tensor [d.BD] I32)
          let o_d_swap : Tensor [d.BD] I32 := (o_d + (r_swap * (bc (IntV.ofInt 2 : I32) : Tensor [d.BD] I32))) - (bc (IntV.ofInt 1 : I32) : Tensor [d.BD] I32)
          let o_d_repeat : Tensor [d.BD] I32 ← tl.idiv (tl.arange 0 d.BD) (bc (IntV.ofInt 2 : I32) : Tensor [d.BD] I32)
          let p_x0 : Tensor [d.BT, d.BD] (Ptr .bf16) :=
            (Tensor.bcastCols (x_h + (((Tensor.unsqueeze1 o_t) * (bc (IntV.ofNat d.H : I64) : Tensor [d.BT, 1] I64)) * (bc (IntV.ofNat d.D : I64) : Tensor [d.BT, 1] I64))) d.BD) + (Tensor.bcastRows (Tensor.unsqueeze0 o_d) d.BT)
          let p_x1 : Tensor [d.BT, d.BD] (Ptr .bf16) :=
            (Tensor.bcastCols (x_h + (((Tensor.unsqueeze1 o_t) * (bc (IntV.ofNat d.H : I64) : Tensor [d.BT, 1] I64)) * (bc (IntV.ofNat d.D : I64) : Tensor [d.BT, 1] I64))) d.BD) + (Tensor.bcastRows (Tensor.unsqueeze0 o_d_swap) d.BT)
          let p_cos : Tensor [d.BT, d.BD] (Ptr .bf16) :=
            d.cos.ptr 0 + ((Tensor.bcastCols ((Tensor.unsqueeze1 o_cs) * (bc (IntV.ofNat d.R : I64) : Tensor [d.BT, 1] I64)) d.BD) + (Tensor.bcastRows (Tensor.castInt (Tensor.unsqueeze0 o_d_repeat) : Tensor [1, d.BD] I64) d.BT))
          let p_sin : Tensor [d.BT, d.BD] (Ptr .bf16) :=
            d.sin.ptr 0 + ((Tensor.bcastCols ((Tensor.unsqueeze1 o_cs) * (bc (IntV.ofNat d.R : I64) : Tensor [d.BT, 1] I64)) d.BD) + (Tensor.bcastRows (Tensor.castInt (Tensor.unsqueeze0 o_d_repeat) : Tensor [1, d.BD] I64) d.BT))
          let mask : Tensor [d.BT, d.BD] Bool :=
            Tensor.and (Tensor.bcastCols (Tensor.unsqueeze1 m_t) d.BD) (Tensor.bcastRows (Tensor.unsqueeze0 (Tensor.lt o_d_repeat (bc (IntV.ofNat d.R : I32) : Tensor [d.BD] I32))) d.BT)
          let one_bf : Tensor [d.BT, d.BD] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD] (FloatV.litF32 (FloatV.ofPat 0x3FF0000000000000) : F32))
          let l_cos ← tl.load p_cos (some mask) (some one_bf)
          let b_cos : Tensor [d.BT, d.BD] F32 ← tl.cvt l_cos
          let zero_bf1 : Tensor [d.BT, d.BD] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD] (FloatV.litF32 (FloatV.ofPat 0) : F32))
          let l_sin ← tl.load p_sin (some mask) (some zero_bf1)
          let b_sin : Tensor [d.BT, d.BD] F32 ← tl.cvt l_sin
          let zero_bf2 : Tensor [d.BT, d.BD] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD] (FloatV.litF32 (FloatV.ofPat 0) : F32))
          let l_x0 ← tl.load p_x0 (some mask) (some zero_bf2)
          let b_x0 : Tensor [d.BT, d.BD] F32 ← tl.cvt l_x0
          let zero_bf3 : Tensor [d.BT, d.BD] BF16 ←
            tl.convert .f32 .bf16 (tl.full [d.BT, d.BD] (FloatV.litF32 (FloatV.ofPat 0) : F32))
          let l_x1 ← tl.load p_x1 (some mask) (some zero_bf3)
          let b_x1 : Tensor [d.BT, d.BD] F32 ← tl.cvt l_x1
          let b_o0 : Tensor [d.BT, d.BD] F32 ← tl.mul b_x0 b_cos
          let b_o1 : Tensor [d.BT, d.BD] F32 ← tl.mul b_x1 b_sin
          let r_par : Tensor [1, d.BD] I32 ← tl.irem (Tensor.unsqueeze0 o_d) (bc (IntV.ofInt 2 : I32) : Tensor [1, d.BD] I32)
          let b_dif : Tensor [d.BT, d.BD] F32 ← tl.subc b_o0 b_o1
          let b_sum : Tensor [d.BT, d.BD] F32 ← tl.addc b_o0 b_o1
          let b_y : Tensor [d.BT, d.BD] F32 :=
            tl.where (Tensor.bcastRows (Tensor.eq r_par (bc (IntV.ofInt 0 : I32) : Tensor [1, d.BD] I32)) d.BT) b_dif b_sum
          let p_y : Tensor [d.BT, d.BD] (Ptr .bf16) :=
            y_h + ((Tensor.bcastCols (((Tensor.unsqueeze1 o_t) * (bc (IntV.ofNat d.H : I64) : Tensor [d.BT, 1] I64)) * (bc (IntV.ofNat d.D : I64) : Tensor [d.BT, 1] I64)) d.BD) + (Tensor.bcastRows (Tensor.castInt (Tensor.unsqueeze0 o_d) : Tensor [1, d.BD] I64) d.BT))
          let s_y : Tensor [d.BT, d.BD] BF16 ← tl.cvt b_y
          tl.store p_y s_y (some mask))) := by
  have h6 := hd.idx_ok
  have h7 := hd.offs_i32
  have h8 := hd.off_zero
  have h10 := hd.offD_ok
  clear hd
  obtain ⟨idx, B, T, H, D, R, TR, BT, BD, N, NT, off, offT, offD, vl, il, x, cos, sin, y, cu, ci, offs⟩ := d
  dsimp only at *
  have e0 : (IntV.ofNat 0 : I32) = { bits := 0#32 } := rfl
  rcases h6 with rfl | rfl <;> cases offT
  · -- idx i32, offT false
    have h9 := h7 rfl; subst h9; cases vl <;> cases il <;> rfl
  · have h9 := h8 rfl; subst h9
    rcases h10 rfl with rfl | rfl
    · cases vl <;> cases il <;> rfl
    · cases vl <;> cases il <;> rfl
  · have h9 := h7 rfl; subst h9; cases vl <;> cases il <;> rfl
  · have h9 := h8 rfl; subst h9
    rcases h10 rfl with rfl | rfl
    · cases vl <;> cases il <;> rfl
    · cases vl <;> cases il <;> rfl

end Claims.RotaryVarlen
