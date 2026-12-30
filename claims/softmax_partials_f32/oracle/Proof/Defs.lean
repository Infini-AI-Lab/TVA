import Proof.Final

/-!
# The grid, the footprints, and what each program leaves

Program `p` of the grid `(R, NB)` handles row `pn p = p % R` and block `pi p = p / R % NB`. It reads
the block's columns `j ∈ [lo b, hi b)` of `logits` and, with temperatures, the row's temperature
(`Rf`), writes one element of `partial_max` and one of `partial_sum` (`Wf`), and leaves there the
values `Post` asks for (`Qf`, `BlockPost`: the claim's three clauses at one block, with the row's
inputs `xsOf`, `tOf` read from the initial memory).
-/

namespace Claims.SoftmaxPartials

open TVA

/-! ## The grid -/

/-- The launch has `R · NB` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.R * d.NB := by
  simp [Launch.size, launch]

/-- The row of program `p`. -/
def pn (d : Inst) (p : Nat) : Nat := p % d.R

/-- The block of program `p`. -/
def pi (d : Inst) (p : Nat) : Nat := p / d.R % d.NB

theorem launch_pid0 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 0 = pn d p := by
  simp [Launch.ctx, launch, pn]

theorem launch_pid1 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 1 = pi d p := by
  simp [Launch.ctx, launch, pi]

theorem pn_lt {d : Inst} {p : Nat} (hp : p < d.R * d.NB) : pn d p < d.R := by
  have hN : 0 < d.R := by
    rcases Nat.eq_zero_or_pos d.R with h | h
    · rw [h, Nat.zero_mul] at hp; omega
    · exact h
  exact Nat.mod_lt _ hN

theorem pi_lt {d : Inst} {p : Nat} (hp : p < d.R * d.NB) : pi d p < d.NB := by
  have hN : 0 < d.NB := by
    rcases Nat.eq_zero_or_pos d.NB with h | h
    · rw [h, Nat.mul_zero] at hp; omega
    · exact h
  exact Nat.mod_lt _ hN

/-- A program is determined by its row and block. -/
theorem pid_inj {d : Inst} {p q : Nat} (hp : p < d.R * d.NB) (hq : q < d.R * d.NB)
    (h1 : pn d p = pn d q) (h2 : pi d p = pi d q) : p = q := by
  have hN : 0 < d.R := by
    rcases Nat.eq_zero_or_pos d.R with h | h
    · rw [h, Nat.zero_mul] at hp; omega
    · exact h
  have hpd : p / d.R < d.NB := by rw [Nat.div_lt_iff_lt_mul hN, Nat.mul_comm]; exact hp
  have hqd : q / d.R < d.NB := by rw [Nat.div_lt_iff_lt_mul hN, Nat.mul_comm]; exact hq
  simp only [pi, Nat.mod_eq_of_lt hpd, Nat.mod_eq_of_lt hqd] at h2
  simp only [pn] at h1
  calc p = d.R * (p / d.R) + p % d.R := (Nat.div_add_mod _ _).symm
    _ = d.R * (q / d.R) + q % d.R := by rw [h2, h1]
    _ = q := Nat.div_add_mod _ _

/-- The program of row `r`, block `b` is `r + R·b`. -/
theorem pid_of {d : Inst} {r b : Nat} (hr : r < d.R) (hb : b < d.NB) :
    r + d.R * b < d.R * d.NB ∧ pn d (r + d.R * b) = r ∧ pi d (r + d.R * b) = b := by
  have hN : 0 < d.R := by omega
  refine ⟨?_, ?_, ?_⟩
  · have : d.R * b + d.R ≤ d.R * d.NB := by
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
    by rw [launch_size]; simpa using hd.grid_size, rfl, rfl, rfl, ?_⟩
  exact hd.blocks

/-- `BLOCK` is positive. -/
theorem blk_pos {d : Inst} (hd : d.ok) : 0 < d.BLOCK := by
  obtain ⟨e, he⟩ := hd.blk_pow2
  rw [he]; exact Nat.two_pow_pos e

/-- The number of valid lanes of block `b`. -/
def nb (d : Inst) (b : Nat) : Nat := min d.V ((b + 1) * d.BLOCK) - b * d.BLOCK

/-- Block `b < NB` has at least one valid lane, at most `BLOCK`. -/
theorem nb_pos {d : Inst} (hd : d.ok) {b : Nat} (hb : b < d.NB) : 0 < nb d b ∧ nb d b ≤ d.BLOCK := by
  have hB := blk_pos hd
  have h1 : b * d.BLOCK < d.V := by
    have hb' : b < (d.V + d.BLOCK - 1) / d.BLOCK := hd.nb_eq ▸ hb
    by_contra h
    push Not at h
    have : (d.V + d.BLOCK - 1) / d.BLOCK < b + 1 :=
      (Nat.div_lt_iff_lt_mul hB).mpr (by rw [Nat.succ_mul]; omega)
    omega
  have h2 : (b + 1) * d.BLOCK = b * d.BLOCK + d.BLOCK := Nat.succ_mul _ _
  unfold nb
  constructor <;> omega

/-- A lane is valid exactly when its column is below `V`. -/
theorem lt_nb_iff {d : Inst} {b l : Nat} (hl : l < d.BLOCK) : l < nb d b ↔ b * d.BLOCK + l < d.V := by
  have h2 : (b + 1) * d.BLOCK = b * d.BLOCK + d.BLOCK := Nat.succ_mul _ _
  unfold nb; omega

/-- `hi b = lo b + nb b`. -/
theorem hi_eq {d : Inst} (b : Nat) (h : b * d.BLOCK ≤ d.V) : hi d b = lo d b + nb d b := by
  have h2 : (b + 1) * d.BLOCK = b * d.BLOCK + d.BLOCK := Nat.succ_mul _ _
  unfold hi lo nb; omega

/-! ## Footprints -/

/-- The elements of `logits` that row `r`, block `b` reads. -/
def xBlk (d : Inst) (r b : Nat) : Set Nat := {k | ∃ j, lo d b ≤ j ∧ j < hi d b ∧ k = logitsIdx d r j}

/-- The read footprint of row `r`, block `b`. -/
def Rf (d : Inst) (r b : Nat) : Set Int :=
  d.logits.elems (xBlk d r b) ∪ (if d.hasTemps = true then d.temps.elems {tempsIdx d r} else ∅)

/-- The write footprint of row `r`, block `b`: its elements of `partial_max` and `partial_sum`. -/
def Wf (d : Inst) (r b : Nat) : Set Int :=
  d.partial_max.elems {partial_maxIdx d r b} ∪ d.partial_sum.elems {partial_sumIdx d r b}

/-- The row's logits as read in the initial memory. -/
def xsOf (d : Inst) (init : Mem) (r j : Nat) : F32 :=
  (init.read .f32 (d.logits.ptr (logitsIdx d r j)).addr).getD default

/-- The row's temperature as read in the initial memory. -/
def tOf (d : Inst) (init : Mem) (r : Nat) : F32 :=
  (init.read .f32 (d.temps.ptr (tempsIdx d r)).addr).getD default

/-- **The claim's three clauses at block `b` of row `r`**, about value functions that are read
only at `(r, b)`. -/
def BlockPost (d : Inst) (logits : Nat → Nat → F32) (temps : Nat → F32)
    (partial_max partial_sum : Nat → Nat → F32) (r b : Nat) : Prop :=
  ((¬(d.hasTemps = true)) → (∀ j, (lo d b) ≤ j → j < (hi d b) →
      ((logits r j).isFinite = true) ∨ (logits r j = FloatV.negInf)) →
    ((∃ j, (lo d b) ≤ j ∧ j < (hi d b) ∧ (FloatV.NaNEq (partial_max r b) (logits r j))) ∧
      (∀ j, (lo d b) ≤ j → j < (hi d b) → FloatV.le (logits r j) (partial_max r b) = true))) ∧
  ((d.hasTemps = true) → (BlockOk d logits temps r b) →
    ((((partial_max r b).isFinite = true) ∧ ((partial_max r b).isFinite = true ∧
      (∀ j, (lo d b) ≤ j → j < (hi d b) → (((logits r j).isFinite = true) →
        (y_ok d logits temps r j ∧ divTol_ok d logits temps r j))) ∧
      ((partial_max r b).toReal ≤ (⨆ j_ : {j : Nat // (lo d b) ≤ j ∧ j < (hi d b) ∧
        ((logits r j).isFinite = true)}, (fun j : Nat => ((y d logits temps r j) +
          (divTol d logits temps r j))) j_.val)))) ∧
    (∀ j, (lo d b) ≤ j → j < (hi d b) → ((logits r j).isFinite = true) →
      (y_ok d logits temps r j ∧ (partial_max r b).isFinite = true ∧ divTol_ok d logits temps r j ∧
        y d logits temps r j ≤ ((partial_max r b).toReal) + (divTol d logits temps r j))))) ∧
  ((BlockOk d logits temps r b) → (((partial_sum r b).isFinite = true) ∧
    ((partial_sum r b).isFinite = true ∧ ref_ok d logits temps partial_max r b ∧
      wt_ok d logits temps partial_max r b ∧
      |((partial_sum r b).toReal) - (ref d logits temps partial_max r b)| ≤
        ((tolW d) * (wt d logits temps partial_max r b)) + (tol0 d))))

/-- `BlockPost` reads the outputs only at `(r, b)`. -/
theorem BlockPost_congr {d : Inst} {logits : Nat → Nat → F32} {temps : Nat → F32}
    {pm ps pm' ps' : Nat → Nat → F32} {r b : Nat} (h1 : pm r b = pm' r b) (h2 : ps r b = ps' r b)
    (h : BlockPost d logits temps pm ps r b) : BlockPost d logits temps pm' ps' r b := by
  unfold BlockPost ref wt ref_ok wt_ok at *
  rw [← h1, ← h2]
  exact h

/-- What row `r`, block `b` leaves: its two outputs, which satisfy `BlockPost`. -/
def Qf (d : Inst) (init : Mem) (r b : Nat) (m : Mem) : Prop :=
  ∃ cm cs : F32, m.read .f32 (d.partial_max.ptr (partial_maxIdx d r b)).addr = some cm ∧
    m.read .f32 (d.partial_sum.ptr (partial_sumIdx d r b)).addr = some cs ∧
    BlockPost d (xsOf d init) (tOf d init) (fun _ _ => cm) (fun _ _ => cs) r b

end Claims.SoftmaxPartials
