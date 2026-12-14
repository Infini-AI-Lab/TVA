import Claim
import TVA.Proof

/-!
# The model's body, unfolded, the launch, and the program's geometry

`body_eq` writes the model's body as its prologue followed by `tail`, the loop over the blocks
whose trip is `tripBody`. Program `i` of the grid handles sequence `seqOf d i = i / H` and head
`headOf d i = i % H`; trip `t` of its loop handles block `bt d i t` (`t`, or `nBlk − 1 − t`
reversed), whose lane `l` is position `lo + bt·BT + l`.
-/

namespace Claims.ChunkGlobalCumsum

open TVA

/-- The scale's `float32` value, as the kernel receives it. -/
abbrev sigma32 (d : Inst) : F32 := FloatV.hostF32 d.scale

/-! ## The body -/

/-- One trip of the loop (source lines 85–101), with the loop's scalars as arguments. -/
def tripBody (d : Inst) (NT T bos i_h : I64) (i_c : I64) (b_z : F32) : Prog F32 := do
  let i_t := if d.reverse then NT - IntV.ofInt 1 - i_c else i_c
  let o_t := bc (i_t * (IntV.ofNat d.BT : I64)) + (← tl.convert .i32 .i64 (tl.arange 0 d.BT))
  let m_t := Tensor.lt o_t (bc T)
  let p_s := d.s.ptr 0 + bos * (IntV.ofNat d.H : I64) + i_h + o_t * (IntV.ofNat d.H : I64)
  let p_o := d.o.ptr 0 + bos * (IntV.ofNat d.H : I64) + i_h + o_t * (IntV.ofNat d.H : I64)
  let b_s ← tl.convert .f32 .f32
    (← tl.load p_s (some m_t) (some (bc (FloatV.litF32 (FloatV.ofPat 0)))))
  let b_o ← tl.cumsum b_s 0 d.reverse
  let b_ss ← tl.sum b_s
  let b_o ← tl.add b_o (bc b_z)
  let b_z ← if IntV.le (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofInt 0 : I32))).item i_c then do
      pure (← tl.add (Tensor.scalar b_z) (Tensor.scalar b_ss)).item
    else pure b_z
  let b_o ← if d.hasScale then tl.mul b_o (bc (sigma32 d)) else pure b_o
  tl.store p_o (← tl.convert .f32 .f32 b_o) (some m_t)
  pure b_z

/-- The body after the sequence's bounds (source lines 80–101). -/
def tail (d : Inst) (bos eos i_h : I64) : Prog Unit := do
  let T := eos - bos
  let b_z : F32 := (tl.zeros [] .f32).item
  let NT := (← tl.idiv (Tensor.scalar (T + (IntV.ofNat (d.BT - 1) : I64)))
    (Tensor.scalar (IntV.ofNat d.BT : I64))).item
  let _b_z ← tl.forRange (IntV.ofInt 0 : I64) NT (IntV.ofInt 1 : I64) b_z (tripBody d NT T bos i_h)
  pure ()

set_option maxHeartbeats 16000000 in
/-- The body of the translation at any covered signature, unfolded: `dt` is the table's dtype, `cu` its
pointer, `rv`, `hs`, `vl` the flags `REVERSE`, `HAS_SCALE`, `IS_VARLEN`; each translated signature
is this program. -/
theorem body_gen (d : Inst) (dt : DType) (cu : Ptr dt) (rv hs vl : Bool)
    (h1 : rv = d.reverse) (h2 : hs = d.hasScale)
    (hok : Translated.Claims.ChunkGlobalCumsum.chunk_global_cumsum_scalar_kernel_ok (d.s.ptr 0)
      (d.o.ptr 0) (FloatV.hostF32 d.scale) (if vl then some cu else none) (IntV.ofNat d.T) d.B d.H
      d.BT rv hs vl (dt_idx_t := dt)) (c : Ctx) :
    (Translated.Claims.ChunkGlobalCumsum.chunk_global_cumsum_scalar_kernel (d.s.ptr 0) (d.o.ptr 0)
        (FloatV.hostF32 d.scale) (if vl then some cu else none) (IntV.ofNat d.T) d.B d.H d.BT
        rv hs vl (dt_idx_t := dt)).body c =
      (do
        let i_nh := (← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id c 0))).item
        let i_n := (← tl.idiv (Tensor.scalar i_nh) (Tensor.scalar (IntV.ofNat d.H : I64))).item
        let i_h := (← tl.irem (Tensor.scalar i_nh) (Tensor.scalar (IntV.ofNat d.H : I64))).item
        let (bos, eos) ← if vl then do
            let bos := (← tl.convert dt .i64 (Tensor.scalar (← tl.load1 (cu + i_n)))).item
            let eos := (← tl.convert dt .i64
              (Tensor.scalar (← tl.load1 (cu + i_n + (IntV.ofNat 1 : I32))))).item
            pure (bos, eos)
          else do
            let bos := i_n * (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
            let eos := i_n * (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
              + (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
            pure (bos, eos)
        tail d bos eos i_h) := by
  unfold Translated.Claims.ChunkGlobalCumsum.chunk_global_cumsum_scalar_kernel_ok at hok
  unfold Translated.Claims.ChunkGlobalCumsum.chunk_global_cumsum_scalar_kernel
  unfold tail tripBody
  rw [← h1, ← h2]
  cases vl <;> cases dt <;> cases rv <;> cases hs <;> first | exact hok.elim | rfl

/-- The model's body, unfolded. -/
theorem body_eq {d : Inst} (hd : d.ok) (c : Ctx) :
    (model d).body c =
      (do
        let i_nh := (← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id c 0))).item
        let i_n := (← tl.idiv (Tensor.scalar i_nh) (Tensor.scalar (IntV.ofNat d.H : I64))).item
        let i_h := (← tl.irem (Tensor.scalar i_nh) (Tensor.scalar (IntV.ofNat d.H : I64))).item
        let (bos, eos) ← if d.varlen then do
            let bos := (← tl.convert d.idx_t .i64
              (Tensor.scalar (← tl.load1 (d.cu_seqlens.ptr 0 + i_n)))).item
            let eos := (← tl.convert d.idx_t .i64
              (Tensor.scalar (← tl.load1 (d.cu_seqlens.ptr 0 + i_n + (IntV.ofNat 1 : I32))))).item
            pure (bos, eos)
          else do
            let bos := i_n * (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
            let eos := i_n * (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
              + (← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.T : I32))).item
            pure (bos, eos)
        tail d bos eos i_h) :=
  body_gen d d.idx_t (d.cu_seqlens.ptr 0) d.reverse d.hasScale d.varlen rfl rfl hd.translated c

/-! ## The launch -/

/-- The number of programs of the grid. -/
abbrev gridSize (d : Inst) : Nat := nseq d * d.H

/-- The grid has `gridSize d` programs. -/
theorem launch_size (d : Inst) : (launch d).size = gridSize d := Launch.size_grid1 _ _ _

/-- Program number `i`'s first grid coordinate. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < gridSize d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The generated `blocks` condition at the one block shape: `BT` is a power of two at most `2^20`. -/
theorem blocks_facts {d : Inst} (hd : d.ok) : (∃ e, d.BT = 2 ^ e) ∧ d.BT ≤ 2 ^ 20 := by
  have hb := hd.blocks [d.BT] (by simp [blockShapes])
  simpa [Shape.TritonOk] using hb

/-- `BT` is positive. -/
theorem bt_pos {d : Inst} (hd : d.ok) : 0 < d.BT := by
  obtain ⟨e, he⟩ := (blocks_facts hd).1
  rw [he]
  exact Nat.two_pow_pos e

theorem bt_le {d : Inst} (hd : d.ok) : d.BT ≤ 2 ^ 20 := (blocks_facts hd).2

/-- A storage that holds every element of a `k × H` tensor has at least `k·H` elements. -/
theorem len_of_fits {k H len : Nat} (hH : 0 < H) (idx : Nat → Nat → Nat)
    (hid : ∀ i j, idx i j = i * H + j) (h : ∀ i j, i < k → j < H → idx i j < len) :
    k * H ≤ len := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp
  · have := h (k - 1) (H - 1) (by omega) (by omega)
    rw [hid] at this
    obtain ⟨m, rfl⟩ : ∃ m, k = m + 1 := ⟨k - 1, by omega⟩
    simp only [Nat.add_sub_cancel] at this
    have e : (m + 1) * H = m * H + H := by ring
    omega

theorem s_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H ≤ d.s.len :=
  len_of_fits hd.H_pos (sIdx d) (fun _ _ => rfl) hd.s_fits

theorem o_len {d : Inst} (hd : d.ok) : d.B * d.T * d.H ≤ d.o.len :=
  len_of_fits hd.H_pos (oIdx d) (fun _ _ => rfl) hd.o_fits

/-- The number of sequences is at most `8192`. -/
theorem nSeq_le {d : Inst} (hd : d.ok) : nseq d ≤ 8192 := by
  unfold nseq
  split
  · rename_i h; exact hd.N_le h
  · exact hd.B_le

/-- The grid has fewer than `2^31` programs. -/
theorem grid_lt {d : Inst} (hd : d.ok) : gridSize d < 2 ^ 31 := hd.grid_x

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-! ## The values the walk talks about -/

/-- The initial values of `s` and of `cu_seqlens`, as functions: what the walk of a program
reads them as. -/
structure Vals (d : Inst) where
  s : Nat → Nat → F32
  cu : Nat → d.idx_t.Val

/-! ## The geometry -/

/-- Program `i`'s sequence and head. -/
def seqOf (d : Inst) (i : Nat) : Nat := i / d.H
def headOf (d : Inst) (i : Nat) : Nat := i % d.H

/-- Program `i`'s sequence bounds and length. -/
def loOf (d : Inst) (V : Vals d) (i : Nat) : Nat := lo d V.cu (seqOf d i)
def hiOf (d : Inst) (V : Vals d) (i : Nat) : Nat := hi d V.cu (seqOf d i)
def lenOf (d : Inst) (V : Vals d) (i : Nat) : Nat := hiOf d V i - loOf d V i

/-- The number of blocks of program `i`'s sequence. -/
def nbOf (d : Inst) (V : Vals d) (i : Nat) : Nat := nblk d V.cu (seqOf d i)

/-- The block trip `t` handles. -/
def bt (d : Inst) (V : Vals d) (i t : Nat) : Nat := if d.reverse then nbOf d V i - 1 - t else t

/-- The leaf values of program `i`: position `q`'s gate inside the sequence, `+0` outside. -/
def X (d : Inst) (V : Vals d) (i : Nat) (q : Nat) : F32 :=
  if loOf d V i ≤ q ∧ q < hiOf d V i then V.s q (headOf d i) else FloatV.ofPat 0

/-- The positions whose blocks trips `0, …, t − 1` have done (all their lanes, also past the
sequence's end). -/
def Pset (d : Inst) (V : Vals d) (i t : Nat) : Finset Nat :=
  if d.reverse then Finset.Ico (loOf d V i + (nbOf d V i - t) * d.BT) (loOf d V i + nbOf d V i * d.BT)
  else Finset.Ico (loOf d V i) (loOf d V i + t * d.BT)

/-- The depth bound of the running sum after `t` trips. -/
def zD (d : Inst) (t : Nat) : Nat := if t = 0 then 0 else Nat.clog 2 d.BT + t

/-- The output elements of block `b` of program `i`. -/
def blkElems (d : Inst) (V : Vals d) (i b : Nat) : Set Nat :=
  {e | ∃ l, l < d.BT ∧ b * d.BT + l < lenOf d V i ∧
    e = (loOf d V i + b * d.BT + l) * d.H + headOf d i}

/-- Program `i`'s output elements: the positions of its sequence, at its head. -/
def seqElems (d : Inst) (V : Vals d) (i : Nat) : Set Nat :=
  {e | ∃ p, loOf d V i ≤ p ∧ p < hiOf d V i ∧ e = p * d.H + headOf d i}

/-- The read footprint: the elements of `s`, and on a variable-length launch those of `cu_seqlens`. -/
def R (d : Inst) : Set Int :=
  d.s.elems (sElems d) ∪ (if d.varlen = true then d.cu_seqlens.elems (cu_seqlensElems d) else ∅)

/-- Program `i`'s write footprint. -/
def W (d : Inst) (V : Vals d) (i : Nat) : Set Int := d.o.elems (seqElems d V i)

/-- Trip `t`'s write footprint. -/
def Wt (d : Inst) (V : Vals d) (i t : Nat) : Set Int := d.o.elems (blkElems d V i (bt d V i t))

/-- An output value is good: the `scan` guarantee of one element. -/
def Good (d : Inst) (V : Vals d) (n p h : Nat) (v : F32) : Prop :=
  inrange d V.s V.cu n p h → (v.isFinite = true) ∧
    (v.isFinite = true ∧ sig_ok d ∧ refsum_ok d V.s V.cu n p h ∧ tol_ok d V.s V.cu n p h ∧
      |v.toReal - sig d * refsum d V.s V.cu n p h| ≤ tol d V.s V.cu n p h)

/-- The initial memory holds the values `V.s` at the elements of `s`. -/
def SRead (d : Inst) (V : Vals d) (init : Mem) : Prop :=
  ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
    init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (V.s i0 i1)

/-- What program `i` leaves: every position of its sequence holds a good value at its head. -/
def Q (d : Inst) (V : Vals d) (i : Nat) (m : Mem) : Prop :=
  ∀ p, loOf d V i ≤ p → p < hiOf d V i → ∃ v : F32,
    m.read .f32 (d.o.ptr (p * d.H + headOf d i : Nat)).addr = some v ∧
      Good d V (seqOf d i) p (headOf d i) v

end Claims.ChunkGlobalCumsum
