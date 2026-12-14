import Proof.Final

/-!
# The grid, the footprints, and what each program leaves

Program `p` of the grid `(N, ND)` handles row `pn p = p % N` and block `pi p = p / N % ND`. It reads
the elements `n·D + j`, `j ∈ blk i`, of `x` (`Rf`), writes element `n·ND + i` of `z` (`Wf`), and
leaves there the value `Post` asks for (`Qf`, with the row's inputs `xsOf` read from the initial
memory).
-/

namespace Claims.LogsumexpFwd

open TVA

/-- `ND = triton.cdiv(D, BD)`, the blocks of a row (the grid's axis 1): the claim writes it out. -/
abbrev ND (d : Inst) : Nat := (d.D + d.BD - 1) / d.BD

/-- The columns of block `i`: `[i·BD, min(D, (i+1)·BD))`. -/
def blk (d : Inst) (i : Nat) : Finset Nat := Finset.Ico (lo d i) (hi d i)

/-- The exact log-sum-exp of block `i` of a row `xs`, as the claim's `lse` states it. -/
noncomputable def lseRef (d : Inst) (xs : Nat → F32) (i : Nat) : ℝ :=
  Real.log (∑ j ∈ blk d i, Real.exp ((xs j).toReal * sig d))

/-- The claim's `BlockOk` on a row, in the shape the walk uses. -/
def BlockOkR (d : Inst) (xs : Nat → F32) (i : Nat) : Prop :=
  ∀ j ∈ blk d i, (xs j).isFinite = true ∧ |(xs j).toReal * sig d| ≤ yMax d

/-- Fewer than `2^16` blocks (the claim's `grid_y`). -/
theorem Inst.ok.nd_lt {d : Inst} (hd : d.ok) : ND d < 2 ^ 16 := hd.grid_y

/-- Fewer than `2^31` programs (the claim's `grid_size`). -/
theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : d.N * ND d < 2 ^ 31 := by
  have := hd.grid_size
  simpa [ND] using this

/-- `ND ≥ 1`. -/
theorem nd_pos {d : Inst} (hd : d.ok) : 1 ≤ ND d := by
  have hbd : 0 < d.BD := by
    obtain ⟨e, he⟩ := hd.bd_pow2
    rw [he]; exact Nat.two_pow_pos e
  unfold ND
  rw [Nat.le_div_iff_mul_le hbd]
  have := hd.d_pos
  omega

/-- `(a - 1) * b + (b - 1) + 1 = a * b` for positive `a`, `b`. -/
theorem last_idx {a b : Nat} (ha : 0 < a) (hb : 0 < b) : (a - 1) * b + (b - 1) + 1 = a * b := by
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  simp only [Nat.add_sub_cancel]
  ring

/-- `x` holds `N·D` elements (the claim gives every element's index `< len`; the last one). -/
theorem Inst.ok.x_len {d : Inst} (hd : d.ok) : d.N * d.D ≤ d.x.len := by
  rcases Nat.eq_zero_or_pos d.N with h | h
  · simp [h]
  · have hD := hd.d_pos
    have := hd.x_fits (d.N - 1) (d.D - 1) (by omega) (by omega)
    simp only [xIdx] at this
    have h1 := last_idx h hD
    omega

/-- `z` holds `N·ND` elements. -/
theorem Inst.ok.z_len {d : Inst} (hd : d.ok) : d.N * ND d ≤ d.z.len := by
  have hnd := nd_pos hd
  rcases Nat.eq_zero_or_pos d.N with h | h
  · simp [h]
  · have := hd.z_fits (d.N - 1) (ND d - 1) (by omega) (by have := nd_pos hd; show ND d - 1 < ND d; omega)
    simp only [zIdx] at this
    have h1 := last_idx h hnd
    have e : (d.D + d.BD - 1) / d.BD = ND d := rfl
    rw [e] at this
    omega

/-- `BD` is positive. -/
theorem bd_pos {d : Inst} (hd : d.ok) : 0 < d.BD := by
  obtain ⟨e, he⟩ := hd.bd_pow2
  rw [he]; exact Nat.two_pow_pos e

/-- The launch has `N · ND` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.N * ND d := by
  simp [Launch.size, launch]

/-- The row of program `p`. -/
def pn (d : Inst) (p : Nat) : Nat := p % d.N

/-- The block of program `p`. -/
def pi (d : Inst) (p : Nat) : Nat := p / d.N % ND d

/-- Program `p`'s coordinates. -/
theorem launch_pid0 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 0 = pn d p := by
  simp [Launch.ctx, launch, pn]

theorem launch_pid1 (d : Inst) (p : Nat) : ((launch d).ctx p).pid 1 = pi d p := by
  simp [Launch.ctx, launch, pi]

/-- A program's row and block are in range. -/
theorem pn_lt {d : Inst} {p : Nat} (hp : p < d.N * ND d) : pn d p < d.N := by
  have hN : 0 < d.N := by
    rcases Nat.eq_zero_or_pos d.N with h | h
    · rw [h, Nat.zero_mul] at hp; omega
    · exact h
  exact Nat.mod_lt _ hN

theorem pi_lt {d : Inst} {p : Nat} (hp : p < d.N * ND d) : pi d p < ND d := by
  have hN : 0 < ND d := by
    rcases Nat.eq_zero_or_pos (ND d) with h | h
    · rw [h, Nat.mul_zero] at hp; omega
    · exact h
  exact Nat.mod_lt _ hN

/-- A program is determined by its row and block. -/
theorem pid_inj {d : Inst} {p q : Nat} (hp : p < d.N * ND d) (hq : q < d.N * ND d)
    (h1 : pn d p = pn d q) (h2 : pi d p = pi d q) : p = q := by
  have hN : 0 < d.N := by
    rcases Nat.eq_zero_or_pos d.N with h | h
    · rw [h, Nat.zero_mul] at hp; omega
    · exact h
  have hpd : p / d.N < ND d := by rw [Nat.div_lt_iff_lt_mul hN, Nat.mul_comm]; exact hp
  have hqd : q / d.N < ND d := by rw [Nat.div_lt_iff_lt_mul hN, Nat.mul_comm]; exact hq
  simp only [pi, Nat.mod_eq_of_lt hpd, Nat.mod_eq_of_lt hqd] at h2
  simp only [pn] at h1
  calc p = d.N * (p / d.N) + p % d.N := (Nat.div_add_mod _ _).symm
    _ = d.N * (q / d.N) + q % d.N := by rw [h2, h1]
    _ = q := Nat.div_add_mod _ _

/-- The program of row `n`, block `i` is `n + N·i`. -/
theorem pid_of {d : Inst} {n i : Nat} (hn : n < d.N) (hi : i < ND d) :
    n + d.N * i < d.N * ND d ∧ pn d (n + d.N * i) = n ∧ pi d (n + d.N * i) = i := by
  have hN : 0 < d.N := by omega
  refine ⟨?_, ?_, ?_⟩
  · have : d.N * i + d.N ≤ d.N * ND d := by
      rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ hi
    omega
  · simp only [pn]; rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hn]
  · simp only [pi]
    rw [show (n + d.N * i) / d.N = i by
      rw [Nat.add_mul_div_left _ _ hN, Nat.div_eq_of_lt hn, Nat.zero_add]]
    exact Nat.mod_eq_of_lt hi

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  have hN : d.N < 2 ^ 31 := hd.grid_x
  refine ⟨by simpa [launch] using hN, by simpa [launch] using hd.nd_lt, by simp [launch],
    by rw [launch_size]; exact hd.grid_lt, rfl, rfl, rfl, ?_⟩
  exact hd.blocks

/-! ## Footprints -/

/-- The elements of `x` that row `n`, block `i` reads. -/
def xBlk (d : Inst) (n i : Nat) : Set Nat := {k | ∃ j ∈ blk d i, k = xIdx d n j}

/-- The read footprint of row `n`, block `i`. -/
def Rf (d : Inst) (n i : Nat) : Set Int := d.x.elems (xBlk d n i)

/-- The write footprint of row `n`, block `i`: its element of `z`. -/
def Wf (d : Inst) (n i : Nat) : Set Int := d.z.elems {zIdx d n i}

/-- The row's inputs as read in the initial memory (any value where nothing is read). -/
def xsOf (d : Inst) (init : Mem) (n j : Nat) : F32 :=
  (init.read .f32 (d.x.ptr (xIdx d n j)).addr).getD default

/-- What row `n`, block `i` leaves in `z`: the value `Post` asks for. -/
def Qf (d : Inst) (init : Mem) (n i : Nat) (m : Mem) : Prop :=
  ∃ c : F32, m.read .f32 (d.z.ptr (zIdx d n i)).addr = some c ∧
    (BlockOkR d (xsOf d init n) i → c.isFinite = true ∧
      ∀ M : ℝ, (∀ j ∈ blk d i, |(xsOf d init n j).toReal * sig d| ≤ M) →
        |c.toReal - lseRef d (xsOf d init n) i| ≤ (zTolM : ℝ) * M + (zTol0 : ℝ))

/-- The block's columns are below `D`. -/
theorem blk_lt {d : Inst} {i j : Nat} (hj : j ∈ blk d i) : j < d.D := by
  simp only [blk, Finset.mem_Ico, lo, hi] at hj
  omega

/-- `x`'s elements read are among the first `N·D` (kept for the walk). -/
theorem xIdx_lt {d : Inst} {n j : Nat} (hn : n < d.N) (hj : j < d.D) : xIdx d n j < d.N * d.D := by
  unfold xIdx
  have : (n + 1) * d.D ≤ d.N * d.D := Nat.mul_le_mul_right _ hn
  rw [Nat.succ_mul] at this
  omega

/-- `z`'s elements written are among the first `N·ND`. -/
theorem zIdx_lt {d : Inst} {n i : Nat} (hn : n < d.N) (hi : i < ND d) : zIdx d n i < d.N * ND d := by
  have e : zIdx d n i = n * ND d + i := rfl
  rw [e]
  have : (n + 1) * ND d ≤ d.N * ND d := Nat.mul_le_mul_right _ hn
  rw [Nat.succ_mul] at this
  omega

/-- The read elements are among `xSet`. -/
theorem xBlk_sub {d : Inst} {n i : Nat} (hn : n < d.N) : xBlk d n i ⊆ xElems d := by
  rintro k ⟨j, hj, rfl⟩
  exact ⟨n, j, hn, blk_lt hj, rfl⟩

/-- The written element is in `zSet`. -/
theorem zBlk_sub {d : Inst} {n i : Nat} (hn : n < d.N) (hi : i < ND d) :
    ({zIdx d n i} : Set Nat) ⊆ zElems d := by
  rintro k rfl
  exact ⟨n, i, hn, hi, rfl⟩

/-- `zIdx` is injective on the grid. -/
theorem zIdx_inj {d : Inst} {n i n' i' : Nat} (hi : i < ND d) (hi' : i' < ND d)
    (h : zIdx d n i = zIdx d n' i') : n = n' ∧ i = i' := by
  unfold zIdx at h
  have h1 : (n * ND d + i) / ND d = n := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi, Nat.zero_add]
  have h2 : (n' * ND d + i') / ND d = n' := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hi', Nat.zero_add]
  have hn : n = n' := by rw [← h1, ← h2, h]
  subst hn
  exact ⟨rfl, by omega⟩

end Claims.LogsumexpFwd
