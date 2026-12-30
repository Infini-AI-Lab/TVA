import Proof.Qi

/-!
# The grid, the footprints and the post-condition of one program

Program `i` of the grid `(batch, num_heads, cdiv(max_len_extend, BLOCK_M))` is the triple
`(b, h, m) = (i % batch, i / batch % H, i / (batch * H))`: request `b`, query head `h`, block `m`
of `BLOCK_M` new tokens. It reads the inputs and writes the tile of `o_extend` of its block, cut at
the request's number of new tokens (`tile`); `Q` says each of its output elements is within the
claim's tolerance of the exact attention.
-/

namespace Claims.ExtendAttn

open TVA

/-! ## The grid -/

/-- The request of program `i`. -/
def bOf (d : Inst) (i : Nat) : Nat := i % d.batch
/-- The query head of program `i`. -/
def hOf (d : Inst) (i : Nat) : Nat := i / d.batch % d.H
/-- The query block of program `i`. -/
def mOf (d : Inst) (i : Nat) : Nat := i / (d.batch * d.H)

/-- The launch has `batch * H * nBlocks` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.batch * d.H * nBlocks d := rfl

/-- Program axis 0 of program `i` is its batch index. -/
theorem launch_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = bOf d i := Launch.ctx_pid0 _ _
/-- Program axis 1 of program `i` is its head index. -/
theorem launch_pid1 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 1 = hOf d i := Launch.ctx_pid1 _ _
/-- Program axis 2 of program `i` is its query-block index. -/
theorem launch_pid2 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 2 = mOf d i := Launch.ctx_pid2 _ _

/-- `BLOCK_M` is `128` or `64`, a power of two. -/
theorem bm_pow2 {d : Inst} (hd : d.ok) : ∃ e, d.BM = 2 ^ e := by
  rw [hd.bm]; split_ifs
  exacts [⟨7, by norm_num⟩, ⟨6, by norm_num⟩]

/-- The shapes of the launch are valid Triton block shapes, and the grid is within CUDA's limits. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  ⟨hd.grid_x, hd.grid_y, hd.grid_z, hd.grid_size, rfl, rfl, rfl, hd.blocks⟩

/-- A program of the grid has a request, a head and a block in range. -/
theorem prog_range {d : Inst} {i : Nat} (hi : i < (launch d).size) :
    bOf d i < d.batch ∧ hOf d i < d.H ∧ mOf d i < nBlocks d := by
  have hsize : i < d.batch * d.H * nBlocks d := hi
  have hbatch : 0 < d.batch := by
    rcases Nat.eq_zero_or_pos d.batch with h | h
    · rw [h] at hsize; simp at hsize
    · exact h
  have hH : 0 < d.H := by
    rcases Nat.eq_zero_or_pos d.H with h | h
    · rw [h] at hsize; simp at hsize
    · exact h
  refine ⟨Nat.mod_lt _ hbatch, Nat.mod_lt _ hH, ?_⟩
  unfold mOf
  rw [Nat.div_lt_iff_lt_mul (Nat.mul_pos hbatch hH)]
  rw [Nat.mul_comm (nBlocks d)]; exact hsize

/-! ## Footprints -/

/-- Every program reads (parts of) the inputs' elements: the tensors, the indices, and with the custom mask
its data and offsets. -/
def Rf (d : Inst) : Set Int :=
  d.q.elems (qElems d) ∪ d.k.elems (kElems d) ∪ d.v.elems (vElems d) ∪ d.kb.elems (kbElems d) ∪
    d.vb.elems (vbElems d) ∪ d.qo.elems (qoElems d) ∪ d.kvp.elems (kvpElems d) ∪
    d.kvi.elems (kviElems d) ∪
    (if d.cm = true then d.cmask.elems (cmaskElems d) ∪ d.mip.elems (mipElems d) ∪ d.wko.elems (wkoElems d)
      else ∅)

theorem rf_q (d : Inst) : d.q.elems (qElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_k (d : Inst) : d.k.elems (kElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_v (d : Inst) : d.v.elems (vElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_kb (d : Inst) : d.kb.elems (kbElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_vb (d : Inst) : d.vb.elems (vbElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_qo (d : Inst) : d.qo.elems (qoElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_kvp (d : Inst) : d.kvp.elems (kvpElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_kvi (d : Inst) : d.kvi.elems (kviElems d) ⊆ Rf d := by intro x hx; simp [Rf, hx]
theorem rf_cmask {d : Inst} (h : d.cm = true) : d.cmask.elems (cmaskElems d) ⊆ Rf d := by
  intro x hx; simp [Rf, h, hx]
theorem rf_mip {d : Inst} (h : d.cm = true) : d.mip.elems (mipElems d) ⊆ Rf d := by
  intro x hx; simp [Rf, h, hx]
theorem rf_wko {d : Inst} (h : d.cm = true) : d.wko.elems (wkoElems d) ⊆ Rf d := by
  intro x hx; simp [Rf, h, hx]

/-- The elements of `o_extend` of the rows `m * BM + r` (`r < BM`, below the request's new tokens)
of request `b`, head `h`, all `D` components. -/
def tile {d : Inst} {init : Mem} (pu : PreU d init) (b h m : Nat) : Set Nat :=
  {x | ∃ r e, r < d.BM ∧ e < d.D ∧ m * d.BM + r < pu.ext b ∧
    x = oIdx d (pu.qs b + (m * d.BM + r)) h e}

/-- Program `i` writes its tile of `o_extend`. -/
def Wf {d : Inst} {init : Mem} (pu : PreU d init) (i : Nat) : Set Int :=
  d.o.elems (tile pu (bOf d i) (hOf d i) (mOf d i))

/-- **What a program leaves**: each element of its tile of `o_extend` holds a finite `bfloat16`
within the claim's tolerance of the exact attention (the generated `attnref`, `tolrel`, ... at the initial
values). -/
def Q {d : Inst} {init : Mem} (pu : PreU d init) (i : Nat) (m : Mem) : Prop :=
  ∀ r e, r < d.BM → e < d.D → mOf d i * d.BM + r < pu.ext (bOf d i) →
    ∃ c : BF16, m.read .bf16 (d.o.ptr (oIdx d (pu.qs (bOf d i) + (mOf d i * d.BM + r)) (hOf d i) e)).addr =
        some c ∧ c.isFinite = true ∧
      |c.toReal - pu.attnref (bOf d i) (hOf d i) (mOf d i * d.BM + r) e| ≤
        tolrel d (pu.tpre (bOf d i)) (pu.text (bOf d i) (mOf d i * d.BM + r))
            (pu.xrow (bOf d i) (hOf d i) (mOf d i * d.BM + r)) *
          pu.attnabs (bOf d i) (hOf d i) (mOf d i * d.BM + r) e +
        tolabs d (pu.vsum (bOf d i) (hOf d i) (mOf d i * d.BM + r) e)

end Claims.ExtendAttn
