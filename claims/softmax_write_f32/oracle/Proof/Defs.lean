import Proof.Final

/-!
# The grid, the footprints, and what each program leaves

Program `p` of the grid `(R, NB)` (`NB = cdiv(V, BLOCK)`) handles row `pn p = p % R` and block
`pi p = p / R % NB`. It reads the block's columns of `logits`, with temperatures the row's
temperature, and the row's `row_max` and `row_sum` (`Rf`); it writes the block's columns of row
`r` of `out` (`Wf`), and leaves there values that satisfy the claim's clause (`Qf`, `ElemPost`, with
the inputs `xsOf`, `tOf`, `mOf`, `sOf` read from the initial memory).
-/

namespace Claims.SoftmaxWrite

open TVA

/-! ## The grid -/

/-- The grid's second axis, `cdiv(V, BLOCK)`. -/
def NB (d : Inst) : Nat := (d.V + d.BLOCK - 1) / d.BLOCK

/-- The launch has `R · NB` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.R * NB d := by
  simp [Launch.size, launch, NB]

/-- The row of program `p`. -/
def pn (d : Inst) (p : Nat) : Nat := p % d.R

/-- The block of program `p`. -/
def pi (d : Inst) (p : Nat) : Nat := p / d.R % NB d

theorem launch_pid0 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 0 = pn d p := by
  simp [Launch.ctx, launch, pn]

theorem launch_pid1 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 1 = pi d p := by
  simp [Launch.ctx, launch, pi, NB]

theorem pn_lt {d : Inst} {p : Nat} (hp : p < d.R * NB d) : pn d p < d.R := by
  have hN : 0 < d.R := by
    rcases Nat.eq_zero_or_pos d.R with h | h
    · rw [h, Nat.zero_mul] at hp; omega
    · exact h
  exact Nat.mod_lt _ hN

theorem pi_lt {d : Inst} {p : Nat} (hp : p < d.R * NB d) : pi d p < NB d := by
  have hN : 0 < NB d := by
    rcases Nat.eq_zero_or_pos (NB d) with h | h
    · rw [h, Nat.mul_zero] at hp; omega
    · exact h
  exact Nat.mod_lt _ hN

/-- A program is determined by its row and block. -/
theorem pid_inj {d : Inst} {p q : Nat} (hp : p < d.R * NB d) (hq : q < d.R * NB d)
    (h1 : pn d p = pn d q) (h2 : pi d p = pi d q) : p = q := by
  have hN : 0 < d.R := by
    rcases Nat.eq_zero_or_pos d.R with h | h
    · rw [h, Nat.zero_mul] at hp; omega
    · exact h
  have hpd : p / d.R < NB d := by rw [Nat.div_lt_iff_lt_mul hN, Nat.mul_comm]; exact hp
  have hqd : q / d.R < NB d := by rw [Nat.div_lt_iff_lt_mul hN, Nat.mul_comm]; exact hq
  simp only [pi, Nat.mod_eq_of_lt hpd, Nat.mod_eq_of_lt hqd] at h2
  simp only [pn] at h1
  calc p = d.R * (p / d.R) + p % d.R := (Nat.div_add_mod _ _).symm
    _ = d.R * (q / d.R) + q % d.R := by rw [h2, h1]
    _ = q := Nat.div_add_mod _ _

/-- The program of row `r`, block `b` is `r + R·b`. -/
theorem pid_of {d : Inst} {r b : Nat} (hr : r < d.R) (hb : b < NB d) :
    r + d.R * b < d.R * NB d ∧ pn d (r + d.R * b) = r ∧ pi d (r + d.R * b) = b := by
  have hN : 0 < d.R := by omega
  refine ⟨?_, ?_, ?_⟩
  · have : d.R * b + d.R ≤ d.R * NB d := by
      rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hb
    omega
  · simp only [pn]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hr]
  · simp only [pi]
    rw [show (r + d.R * b) / d.R = b by
      rw [Nat.add_mul_div_left _ _ hN, Nat.div_eq_of_lt hr, Nat.zero_add]]
    exact Nat.mod_eq_of_lt hb

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  refine ⟨by simpa [launch] using hd.grid_x, by simpa [launch] using hd.grid_y, by simp [launch],
    by rw [launch_size]; simpa [NB] using hd.grid_size, rfl, rfl, rfl, ?_⟩
  exact hd.blocks

/-- `BLOCK` is positive. -/
theorem blk_pos {d : Inst} (hd : d.ok) : 0 < d.BLOCK := by
  obtain ⟨e, he⟩ := hd.blk_pow2
  rw [he]; exact Nat.two_pow_pos e

/-- `BLOCK` is at most `2^20` (Triton's block limit, `Inst.ok`'s `blocks`). -/
theorem blk_le {d : Inst} (hd : d.ok) : d.BLOCK ≤ 2 ^ 20 := by
  have := (hd.blocks [d.BLOCK] (by simp [blockShapes])).2
  simpa using this

/-- Block `b < NB` starts below `V`, and its `int32` column offsets stay below `2^31`. -/
theorem blk_room {d : Inst} (hd : d.ok) {b : Nat} (hb : b < NB d) :
    b * d.BLOCK < d.V ∧ b * d.BLOCK + d.BLOCK ≤ 2 ^ 31 := by
  have hB := blk_pos hd
  have hV := hd.V_int32
  have h1 : b * d.BLOCK < d.V := by
    by_contra h
    push Not at h
    have : (d.V + d.BLOCK - 1) / d.BLOCK < b + 1 :=
      (Nat.div_lt_iff_lt_mul hB).mpr (by rw [Nat.succ_mul]; omega)
    simp only [NB] at hb
    omega
  refine ⟨h1, ?_⟩
  have hBle : d.BLOCK ≤ 2 ^ 20 := by
    have := (hd.blocks [d.BLOCK] (by simp [blockShapes])).2
    simpa using this
  obtain ⟨e, he⟩ := hd.blk_pow2
  have he20 : e ≤ 20 := by
    rw [he] at hBle; exact (Nat.pow_le_pow_iff_right (by norm_num)).mp hBle
  have h31 : (2 : Nat) ^ 31 = 2 ^ e * 2 ^ (31 - e) := by
    rw [← Nat.pow_add]; congr 1; omega
  rw [he] at h1 ⊢
  have h2 : b * 2 ^ e < 2 ^ (31 - e) * 2 ^ e := by
    have : d.V < 2 ^ 31 := hV
    rw [h31] at this; linarith [Nat.mul_comm (2 ^ e) (2 ^ (31 - e))]
  have h3 : b < 2 ^ (31 - e) := Nat.lt_of_mul_lt_mul_right h2
  have h4 : (b + 1) * 2 ^ e ≤ 2 ^ (31 - e) * 2 ^ e := Nat.mul_le_mul_right _ h3
  rw [Nat.succ_mul] at h4
  rw [h31, Nat.mul_comm (2 ^ e)]
  exact h4

/-! ## Footprints -/

/-- The columns of block `b`. -/
def InBlk (d : Inst) (b j : Nat) : Prop := b * d.BLOCK ≤ j ∧ j < d.V ∧ j < b * d.BLOCK + d.BLOCK

/-- The elements of `logits` that row `r`, block `b` reads. -/
def xBlk (d : Inst) (r b : Nat) : Set Nat := {k | ∃ j, InBlk d b j ∧ k = logitsIdx d r j}

/-- The elements of `out` that row `r`, block `b` writes. -/
def oBlk (d : Inst) (r b : Nat) : Set Nat := {k | ∃ j, InBlk d b j ∧ k = outIdx d r j}

/-- The read footprint of row `r`, block `b`. -/
def Rf (d : Inst) (r b : Nat) : Set Int :=
  (d.logits.elems (xBlk d r b) ∪ (if d.hasTemps = true then d.temps.elems {tempsIdx d r} else ∅)) ∪
    (d.row_max.elems {row_maxIdx d r} ∪ d.row_sum.elems {row_sumIdx d r})

/-- The write footprint of row `r`, block `b`. -/
def Wf (d : Inst) (r b : Nat) : Set Int := d.out.elems (oBlk d r b)

/-- The logits as read in the initial memory. -/
def xsOf (d : Inst) (init : Mem) (r j : Nat) : F32 :=
  (init.read .f32 (d.logits.ptr (logitsIdx d r j)).addr).getD default

/-- The temperatures as read in the initial memory. -/
def tOf (d : Inst) (init : Mem) (r : Nat) : F32 :=
  (init.read .f32 (d.temps.ptr (tempsIdx d r)).addr).getD default

/-- The row maxima as read in the initial memory. -/
def mOf (d : Inst) (init : Mem) (r : Nat) : F32 :=
  (init.read .f32 (d.row_max.ptr (row_maxIdx d r)).addr).getD default

/-- The row sums as read in the initial memory. -/
def sOf (d : Inst) (init : Mem) (r : Nat) : F32 :=
  (init.read .f32 (d.row_sum.ptr (row_sumIdx d r)).addr).getD default

/-- What row `r`, block `b` leaves: each of its columns of `out` holds a value that satisfies the
claim's clause. -/
def Qf (d : Inst) (init : Mem) (r b : Nat) (m : Mem) : Prop :=
  ∀ j, InBlk d b j → ∃ o : F32, m.read .f32 (d.out.ptr (outIdx d r j)).addr = some o ∧
    ElemPost d (xsOf d init) (tOf d init) (mOf d init) (sOf d init) r j o

end Claims.SoftmaxWrite
