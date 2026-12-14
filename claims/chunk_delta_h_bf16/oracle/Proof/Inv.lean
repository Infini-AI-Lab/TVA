import Proof.Defs

/-!
# `chunk_delta_h_bf16`: the loop invariant

After `t` trips of the main loop, the four state blocks `st` hold the states `YY jj t` (lane `jj`
of the block of value columns), and for each valid column `ColPre` holds of the memory: the first
`t` chunks' states are stored and the first `t` chunks' new values and steps are as `Post`
says. `FinInv` carries what the next trip needs to apply the device facts: the state entering the
trip is finite, and its padded rows are within `padB`.
-/

set_option maxHeartbeats 800000

namespace Claims.ChunkDeltaH.P

open TVA

/-- The number of blocks of `64` state rows that exist: `cdiv(K, 64)`. -/
def nbOf (d : Inst) : Nat := (d.K + 63) / 64

/-- The four state blocks alone (the loop state of `St`, which also carries the four row-offset
tensors `o_k1 … o_k4`, without them). -/
abbrev St4 (bv : Nat) : Type :=
  Tensor [64, bv] F32 × Tensor [64, bv] F32 × Tensor [64, bv] F32 × Tensor [64, bv] F32

/-- As `St4`, in the `[V, K]` layout. -/
abbrev StV4 (bv : Nat) : Type :=
  Tensor [bv, 64] F32 × Tensor [bv, 64] F32 × Tensor [bv, 64] F32 × Tensor [bv, 64] F32

/-- State block `b` (`b < 4`) of a state in the `[K, V]` layout. -/
def blk (st : St4 BV) : Nat → Tensor [64, BV] F32
  | 0 => st.1
  | 1 => st.2.1
  | 2 => st.2.2.1
  | _ => st.2.2.2

/-- State block `b` of a state in the `[V, K]` layout. -/
def blkV (st : StV4 BV) : Nat → Tensor [BV, 64] F32
  | 0 => st.1
  | 1 => st.2.1
  | 2 => st.2.2.1
  | _ => st.2.2.2

/-- The state blocks hold the states `YY jj t`: row `64·b + a` of lane `jj` is element `(a, jj)`
of block `b`. -/
def StRep (d : Inst) (st : St4 BV) (YY : Nat → Nat → Nat → F32) (t : Nat) : Prop :=
  ∀ b, b < nbOf d → ∀ (a : Fin 64) (jj : Fin BV), (blk st b).get2 a jj = YY jj t (64 * b + a)

/-- As `StRep`, in the `[V, K]` layout: element `(jj, a)` of block `b`. -/
def StRepV (d : Inst) (st : StV4 BV) (YY : Nat → Nat → Nat → F32) (t : Nat) : Prop :=
  ∀ b, b < nbOf d → ∀ (a : Fin 64) (jj : Fin BV), (blkV st b).get2 jj a = YY jj t (64 * b + a)

/-- The state entering chunk `t` is finite, and its padded rows are within `padB t`, when the
inputs are in range and the stored states of the chunks before `t` are. -/
def FinInv (d : Inst) (init m : Mem) (n hv j t : Nat) (Y : Nat → Nat → F32) : Prop :=
  Vals init d → (∀ t', t' < t → StOk m d n hv j t') →
    (∀ c, c < d.K → (Y t c).isFinite = true) ∧
    (∀ c, d.K ≤ c → c < 64 * nbOf d →
      (Y t c).isFinite = true ∧ |(Y t c).toReal| ≤ padB init d n hv t)

/-- The invariant of every lane (valid column) of the block. -/
def LaneInv (d : Inst) (init m : Mem) (n hv jv t : Nat) (YY : Nat → Nat → Nat → F32) : Prop :=
  ∀ jj, jj < BV → inBlk d jv (BV * jv + jj) →
    ColPre d init m n hv (BV * jv + jj) t (YY jj) ∧ FinInv d init m n hv (BV * jv + jj) t (YY jj)

/-- **The loop invariant** after `t` trips (`[K, V]` layout). -/
def Inv (d : Inst) (init : Mem) (n hv jv t : Nat) (st : St4 BV) (m : Mem) : Prop :=
  MemOk d init m ∧ ∃ YY, StRep d st YY t ∧ LaneInv d init m n hv jv t YY

/-- **The loop invariant** after `t` trips (`[V, K]` layout). -/
def InvV (d : Inst) (init : Mem) (n hv jv t : Nat) (st : StV4 BV) (m : Mem) : Prop :=
  MemOk d init m ∧ ∃ YY, StRepV d st YY t ∧ LaneInv d init m n hv jv t YY

/-- The row offsets `o_k1 … o_k4` of the state blocks: lane `a` of `o_k_b` is `64(b-1) + a`. -/
def OkO (o_k1 o_k2 o_k3 o_k4 : Tensor [64] I32) : Prop :=
  (∀ a : Fin 64, (o_k1.get1 a).toInt = ((0 + a : Nat) : Int)) ∧
  (∀ a : Fin 64, (o_k2.get1 a).toInt = ((64 + a : Nat) : Int)) ∧
  (∀ a : Fin 64, (o_k3.get1 a).toInt = ((128 + a : Nat) : Int)) ∧
  (∀ a : Fin 64, (o_k4.get1 a).toInt = ((192 + a : Nat) : Int))

/-- The four blocks of a loop state (`[K, V]` layout). -/
def stB (st : St BV) : St4 BV := (st.1, st.2.1, st.2.2.1, st.2.2.2.1)

/-- The four blocks of a loop state (`[V, K]` layout). -/
def stBV (st : StV BV) : StV4 BV := (st.1, st.2.1, st.2.2.1, st.2.2.2.1)

/-- **The loop invariant of the loop state** `St` (`[K, V]` layout): `Inv` of the blocks, and the
row offsets the state carries (a loop-carried name of the translation, unchanged by the trips). -/
def Inv8 (d : Inst) (init : Mem) (n hv jv t : Nat) (st : St BV) (m : Mem) : Prop :=
  Inv d init n hv jv t (stB st) m ∧ OkO st.2.2.2.2.1 st.2.2.2.2.2.1 st.2.2.2.2.2.2.1 st.2.2.2.2.2.2.2

/-- **The loop invariant of the loop state** `StV` (`[V, K]` layout). -/
def InvV8 (d : Inst) (init : Mem) (n hv jv t : Nat) (st : StV BV) (m : Mem) : Prop :=
  InvV d init n hv jv t (stBV st) m ∧ OkO st.2.2.2.2.1 st.2.2.2.2.2.1 st.2.2.2.2.2.2.1 st.2.2.2.2.2.2.2

end Claims.ChunkDeltaH.P
