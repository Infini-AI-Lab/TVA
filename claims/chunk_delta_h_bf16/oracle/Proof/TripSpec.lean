import Proof.Lanes

/-!
# `chunk_delta_h_bf16`: what one loop trip does

`TripVarNonvf`, `TripVarVf`, `TripFixNonvf`, `TripFixVf` say: from the loop invariant after `t` trips,
the generated loop body (`gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_*_L175_2`, `_L175`, `_L175_4`, `_L175_3`: variable or fixed
length, `[K, V]` or `[V, K]` layout) on the program's pointers and lanes is safe, writes inside chunk
`t`'s cells, and ends with the invariant after `t + 1` trips. (The `cu64` bodies are the same text.) The
prologue (`Program`) establishes the hypotheses about the pointers and lanes; the walk of the trip
(`Trip*`) proves the statements.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- The first token of sequence `n` as a flat row-major token index `row·T + start`. -/
def bosOf (d : Inst) (n : Nat) : Nat := rowOf d n * d.T + startOf d n

/-- The lane values the program computes before its loop (source lines 131–140): lane `jj` of
`o_v`, `m_v` is column `32·jv + jj` and whether it exists; lane `a` of `o_k_b`, `m_k_b` is state row
`64·(b−1) + a` and whether it exists. -/
structure Lanes (d : Inst) (jv : Nat) (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (o_k1 o_k2 o_k3 o_k4 : Tensor [64] I32) (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool) : Prop where
  ov : ∀ jj : Fin BV, (o_v.get1 jj).toInt = ((BV * jv + jj : Nat) : Int)
  mv : ∀ jj : Fin BV, m_v.get1 jj = decide (BV * jv + jj < d.V)
  ok1 : ∀ a : Fin 64, (o_k1.get1 a).toInt = ((0 + a : Nat) : Int)
  ok2 : ∀ a : Fin 64, (o_k2.get1 a).toInt = ((64 + a : Nat) : Int)
  ok3 : ∀ a : Fin 64, (o_k3.get1 a).toInt = ((128 + a : Nat) : Int)
  ok4 : ∀ a : Fin 64, (o_k4.get1 a).toInt = ((192 + a : Nat) : Int)
  mk1 : ∀ a : Fin 64, m_k1.get1 a = decide (0 + a < d.K)
  mk2 : ∀ a : Fin 64, m_k2.get1 a = decide (64 + a < d.K)
  mk3 : ∀ a : Fin 64, m_k3.get1 a = decide (128 + a < d.K)
  mk4 : ∀ a : Fin 64, m_k4.get1 a = decide (192 + a < d.K)

/-- The lane values the program computes before its loop that the trip's arguments carry: as
`Lanes`, without the row offsets `o_k1 … o_k4` (the loop state carries those). -/
structure LanesM (d : Inst) (jv : Nat) (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool) : Prop where
  ov : ∀ jj : Fin BV, (o_v.get1 jj).toInt = ((BV * jv + jj : Nat) : Int)
  mv : ∀ jj : Fin BV, m_v.get1 jj = decide (BV * jv + jj < d.V)
  mk1 : ∀ a : Fin 64, m_k1.get1 a = decide (0 + a < d.K)
  mk2 : ∀ a : Fin 64, m_k2.get1 a = decide (64 + a < d.K)
  mk3 : ∀ a : Fin 64, m_k3.get1 a = decide (128 + a < d.K)
  mk4 : ∀ a : Fin 64, m_k4.get1 a = decide (192 + a < d.K)

/-- The lanes of `LanesM` together with the row offsets form `Lanes`. -/
theorem Lanes.of_M {d : Inst} {jv : Nat} {o_v : Tensor [BV] I64} {m_v : Tensor [BV] Bool}
    {o_k1 o_k2 o_k3 o_k4 : Tensor [64] I32} {m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool}
    (hM : LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4) (hO : OkO o_k1 o_k2 o_k3 o_k4) :
    Lanes d jv o_v m_v o_k1 o_k2 o_k3 o_k4 m_k1 m_k2 m_k3 m_k4 :=
  ⟨hM.ov, hM.mv, hO.1, hO.2.1, hO.2.2.1, hO.2.2.2, hM.mk1, hM.mk2, hM.mk3, hM.mk4⟩

open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (variable length, `[K, V]` layout, with the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`some_some_some_i32_some_no_vf_L175`). -/
def TripVarNonvfG (d : Inst) (E : Env) (init : Mem) : Prop :=
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h T : I64)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (lenOf d n : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I64), i_t.toInt = (t : Int) →
  ∀ (st : St BV) (m : Mem), Inv8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => Inv8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_i32_some_no_vf_L175 gp d.H d.HV d.K d.V i_h bos T hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)


open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (variable length, `[K, V]` layout, without the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`none_some_some_i32_some_no_vf_L175`). -/
def TripVarNonvfN (d : Inst) (E : Env) (init : Mem) : Prop :=
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h T : I64)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (lenOf d n : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I64), i_t.toInt = (t : Int) →
  ∀ (st : St BV) (m : Mem), Inv8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => Inv8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_i32_some_no_vf_L175 d.H d.HV d.K d.V T hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)


open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (variable length, `[V, K]` layout, with the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`some_some_some_i32_some_vf_L175`). -/
def TripVarVfG (d : Inst) (E : Env) (init : Mem) : Prop :=
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h T : I64)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (lenOf d n : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I64), i_t.toInt = (t : Int) →
  ∀ (st : StV BV) (m : Mem), InvV8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => InvV8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_i32_some_vf_L175 gp d.H d.HV d.K d.V i_h bos T hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)


open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (variable length, `[V, K]` layout, without the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`none_some_some_i32_some_vf_L175`). -/
def TripVarVfN (d : Inst) (E : Env) (init : Mem) : Prop :=
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h T : I64)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (lenOf d n : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I64), i_t.toInt = (t : Int) →
  ∀ (st : StV BV) (m : Mem), InvV8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => InvV8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_i32_some_vf_L175 d.H d.HV d.K d.V T hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)


open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (fixed length, `[K, V]` layout, with the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`some_some_some_none_no_vf_L175`). -/
def TripFixNonvfG (d : Inst) (E : Env) (init : Mem) : Prop :=
  d.varlen = false →
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h : I64) (T : I32)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (d.T : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I32), i_t.toInt = (t : Int) →
  ∀ (st : St BV) (m : Mem), Inv8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => Inv8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_none_no_vf_L175 gp T d.H d.HV d.K d.V i_h bos hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)


open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (fixed length, `[K, V]` layout, without the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`none_some_some_none_no_vf_L175`). -/
def TripFixNonvfN (d : Inst) (E : Env) (init : Mem) : Prop :=
  d.varlen = false →
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h : I64) (T : I32)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (d.T : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I32), i_t.toInt = (t : Int) →
  ∀ (st : St BV) (m : Mem), Inv8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => Inv8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_none_no_vf_L175 T d.H d.HV d.K d.V hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)


open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (fixed length, `[V, K]` layout, with the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`some_some_some_none_vf_L175`). -/
def TripFixVfG (d : Inst) (E : Env) (init : Mem) : Prop :=
  d.varlen = false →
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h : I64) (T : I32)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (d.T : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I32), i_t.toInt = (t : Int) →
  ∀ (st : StV BV) (m : Mem), InvV8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => InvV8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_some_some_some_none_vf_L175 gp T d.H d.HV d.K d.V i_h bos hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)


open Translated.Claims.ChunkDeltaH in
/-- **One trip of the main loop** (fixed length, `[V, K]` layout, without the gate): for the program of sequence `n`,
value head `hv`, block `jv`, with the pointers of source lines 118–123 (`kp`, `wp`, `vp`, `vnp`, `hp`),
the sequence's `bos`, `i_h` and length `T`, and the lanes; trip `t` (`i_t = t`) takes the
invariant after `t` trips to the invariant after `t + 1`, reading outside the outputs and writing chunk
`t`'s cells. The generated loop body of the signature (`none_some_some_none_vf_L175`). -/
def TripFixVfN (d : Inst) (E : Env) (init : Mem) : Prop :=
  d.varlen = false →
  ∀ (n hv jv : Nat), n < d.N → hv < d.HV → jv < NV d →
  ∀ (kp wp vp vnp hp : Ptr .bf16) (gp : Ptr .f32) (bos i_h : I64) (T : I32)
    (o_v : Tensor [BV] I64) (m_v : Tensor [BV] Bool)
    (m_k1 m_k2 m_k3 m_k4 : Tensor [64] Bool),
  kp = d.k.ptr (((bosOf d n * d.H + kHead d hv) * d.K : Nat) : Int) →
  wp = d.w.ptr (((bosOf d n * d.HV + hv) * d.K : Nat) : Int) →
  vp = d.u.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  vnp = d.vn.ptr (((bosOf d n * d.HV + hv) * d.V : Nat) : Int) →
  hp = d.h.ptr (((cbase d n * d.HV + hv) * d.K * d.V : Nat) : Int) →
  gp = d.g.ptr 0 →
  bos.toInt = (bosOf d n : Int) → i_h.toInt = (hv : Int) → T.toInt = (d.T : Int) →
  LanesM d jv o_v m_v m_k1 m_k2 m_k3 m_k4 →
  ∀ (t : Nat), t < nch d n → ∀ (i_t : I32), i_t.toInt = (t : Int) →
  ∀ (st : StV BV) (m : Mem), InvV8 d init n hv jv t st m →
    Safe E (Rset d) (Wt d n hv jv t) (fun st' m' => InvV8 d init n hv jv (t + 1) st' m') m
      (gen_chunk_gated_delta_rule_fwd_kernel_h_blockdim64_none_some_some_none_vf_L175 T d.H d.HV d.K d.V hp vp kp wp vnp o_v m_v
        m_k1 m_k2 m_k3 m_k4 i_t st)

end Claims.ChunkDeltaH.P
