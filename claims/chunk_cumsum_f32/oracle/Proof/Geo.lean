import Claim
import TVA.Proof
import Proof.Util
import Proof.Facts

/-!
# The geometry of one program

Program `i` of the grid handles the (chunk, batch row, head) triple `(chkOf, nOf, headOf)`:
`row i` is its row of the grid, `nOf i` its sequence, `chkOf i` its chunk in that sequence and
`headOf i` its head. Its lane `l` reads and writes element `elem i l = pos i l * H + headOf i` of
the flat `[B, T, H]` tensor, where `pos i l` is the flat time index, and the lane is enabled when
its offset `chkOf i * BT + l` is inside the sequence (`en i l`).

The footprints `R` (read) and `W` (write) and the postcondition `Q` are stated with these.
-/

namespace Claims.ChunkCumsum

open TVA

/-- The (batch row, head) pairs of the grid's first axis. -/
def BH (d : Inst) : Nat := d.B * d.H

/-- Program `i`'s row of the grid's first axis. -/
def row (d : Inst) (i : Nat) : Nat := i / BH d

/-- Program `i`'s offset within its row (the (batch row, head) pair). -/
def lin (d : Inst) (i : Nat) : Nat := i % BH d

/-- Program `i`'s batch row (fixed length). -/
def batchOf (d : Inst) (i : Nat) : Nat := lin d i / d.H

/-- Program `i`'s head. -/
def headOf (d : Inst) (i : Nat) : Nat := lin d i % d.H

/-- Program `i`'s sequence. -/
def nOf (d : Inst) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Nat :=
  if d.varlen then (seqat d cif (row d i)).toNat else batchOf d i

/-- Program `i`'s chunk within its sequence. -/
def chkOf (d : Inst) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Nat :=
  if d.varlen then (chkat d cif (row d i)).toNat else row d i

/-- The first flat time index of program `i`'s sequence. -/
def baseOf (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Nat :=
  lo d cuf (nOf d cif i)

/-- The length of program `i`'s sequence. -/
def lenOf (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Nat :=
  hi d cuf (nOf d cif i) - lo d cuf (nOf d cif i)

/-- The flat time index of program `i`'s lane `l`. -/
def pos (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i l : Nat) : Nat :=
  baseOf d cuf cif i + chkOf d cif i * d.BT + l

/-- Lane `l` of program `i` is enabled: its offset in the sequence is inside it. -/
def en (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i l : Nat) : Bool :=
  decide (chkOf d cif i * d.BT + l < lenOf d cuf cif i)

/-- Element of the flat `[B, T, H]` tensor that lane `l` of program `i` touches. -/
def elem (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i l : Nat) : Nat :=
  pos d cuf cif i l * d.H + headOf d i

/-- The lanes a scan at lane `l` combines: `l + 1` forward, `BT - l` reverse. -/
def leavesOf (rev : Bool) (BT l : Nat) : List Nat :=
  if rev then List.range' l (BT - l) else List.range (l + 1)

/-- The bytes program `i` reads from the int tables (only on a variable-length launch). -/
def extraReads (d : Inst) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Set Int :=
  if d.varlen then
    Mem.span d.idx_t (d.chunk_indices.ptr (chunk_indicesIdx d (row d i) 0 : Nat)).addr ∪
      Mem.span d.idx_t (d.chunk_indices.ptr (chunk_indicesIdx d (row d i) 1 : Nat)).addr ∪
        Mem.span d.idx_t (d.cu_seqlens.ptr (cu_seqlensIdx d (seqat d cif (row d i)).toNat : Nat)).addr ∪
          Mem.span d.idx_t (d.cu_seqlens.ptr (cu_seqlensIdx d ((seqat d cif (row d i)).toNat + 1) : Nat)).addr
  else ∅

/-- The element each lane of program `i` touches, as a function of the lane index. -/
def elemF (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Idx [d.BT] → Nat :=
  fun j => elem d cuf cif i j.1.val

/-- The mask of program `i`, as a function of the lane index. -/
def enF (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Idx [d.BT] → Bool :=
  fun j => en d cuf cif i j.1.val

/-- Program `i`'s read footprint. -/
def R (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Set Int :=
  d.s.elems (Buf.img (elemF d cuf cif i) (enF d cuf cif i)) ∪ extraReads d cif i

/-- Program `i`'s write footprint. -/
def W (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (i : Nat) : Set Int :=
  d.o.elems (Buf.img (elemF d cuf cif i) (enF d cuf cif i))

/-- What program `i` leaves: every enabled lane of `o` holds a value that, when the element is in
range, is the generated `scan` conclusion for its position (`s` the initial values of the gates). -/
def Q (d : Inst) (s : Nat → Nat → F32) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val)
    (i : Nat) (m : Mem) : Prop :=
  ∀ l, l < d.BT → en d cuf cif i l = true → ∃ v : F32,
    m.read .f32 (d.o.ptr (elem d cuf cif i l)).addr = some v ∧
      (inrange d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i) →
        v.isFinite = true ∧ (v.isFinite = true ∧ sig_ok d ∧
          refsum_ok d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i) ∧
          tol_ok d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i) ∧
          |v.toReal - sig d * refsum d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i)| ≤
            tol d s cuf (nOf d cif i) (pos d cuf cif i l) (headOf d i)))

/-- The positions a scan sums at `p`: the generated `rlo`/`rhi` range. -/
abbrev rng (d : Inst) (cuf : Nat → d.idx_t.Val) (n p : Nat) : Finset Nat :=
  Finset.Ico (rlo d cuf n p) (rhi d cuf n p)

/-! ## The generated conditions on the tables, as facts about `cuf` and `cif` -/

section Tables

variable {d : Inst} {cuf : Nat → d.idx_t.Val} {cif : Nat → Nat → d.idx_t.Val}

theorem Assumes.cu0 (hA : Assumes d cuf cif) (hv : d.varlen = true) : 0 ≤ cu d cuf 0 :=
  (hA.tables hv).1.1.1.1.1

theorem Assumes.step (hA : Assumes d cuf cif) (hv : d.varlen = true) {n : Nat} (hn : n < d.N) :
    cu d cuf n ≤ cu d cuf (n + 1) :=
  (hA.tables hv).1.1.1.1.2 n hn

theorem Assumes.cuN (hA : Assumes d cuf cif) (hv : d.varlen = true) : cu d cuf d.N ≤ (d.T : ℤ) :=
  (hA.tables hv).1.1.1.2

theorem Assumes.rows (hA : Assumes d cuf cif) (hv : d.varlen = true) {r : Nat} (hr : r < d.NT) :
    0 ≤ seqat d cif r ∧ seqat d cif r < (d.N : ℤ) ∧ 0 ≤ chkat d cif r ∧
      chkat d cif r * (d.BT : ℤ) < cu d cuf ((seqat d cif r).toNat + 1) - cu d cuf (seqat d cif r).toNat := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := (hA.tables hv).1.1.2 r hr
  exact ⟨h1.1, h1.2, h2, h3⟩

theorem Assumes.distinct (hA : Assumes d cuf cif) (hv : d.varlen = true) {r r2 : Nat}
    (hr : r < d.NT) (hr2 : r2 < d.NT) (hne : r ≠ r2) :
    ¬(seqat d cif r = seqat d cif r2 ∧ chkat d cif r = chkat d cif r2) :=
  (hA.tables hv).1.2 r hr r2 hr2 hne

theorem Assumes.cover (hA : Assumes d cuf cif) (hv : d.varlen = true) {n c : Nat} (hn : n < d.N)
    (hc : c < d.T) (h : ((c * d.BT : ℕ) : ℤ) < cu d cuf (n + 1) - cu d cuf n) :
    ∃ r, r < d.NT ∧ seqat d cif r = (n : ℤ) ∧ chkat d cif r = (c : ℤ) :=
  (hA.tables hv).2 n hn c hc h

/-- `cu_seqlens` is nonnegative through `N`. -/
theorem cu_nonneg (hA : Assumes d cuf cif) (hv : d.varlen = true) {n : Nat} (hn : n ≤ d.N) :
    0 ≤ cu d cuf n := by
  induction n with
  | zero => exact hA.cu0 hv
  | succ k ih => exact le_trans (ih (by omega)) (hA.step hv (by omega))

/-- `cu_seqlens` is nondecreasing up to `N`. -/
theorem cu_mono_le (hA : Assumes d cuf cif) (hv : d.varlen = true) {a b : Nat} (hab : a ≤ b)
    (hb : b ≤ d.N) : cu d cuf a ≤ cu d cuf b := by
  induction b with
  | zero => simp_all
  | succ k ih =>
    rcases Nat.eq_or_lt_of_le hab with h | h
    · subst h; exact le_rfl
    · have hk : k ≤ d.N := by omega
      exact le_trans (ih (by omega) hk) (hA.step hv (by omega))

end Tables

/-! ## What `inrange` gives about the scale -/

/-- In range, the host's double is finite. -/
theorem inrange_sig_ok {d : Inst} {s : Nat → Nat → F32} {cuf : Nat → d.idx_t.Val} {n p h : Nat}
    (hin : inrange d s cuf n p h) : sig_ok d :=
  fun hs => (hin.2 hs).1.1 hs

/-- In range, the `float32` the kernel receives for the scale is finite. -/
theorem inrange_sig32_ok {d : Inst} {s : Nat → Nat → F32} {cuf : Nat → d.idx_t.Val} {n p h : Nat}
    (hin : inrange d s cuf n p h) : sig32_ok d :=
  fun hs => (hin.2 hs).2.1 hs

/-- In range, the finiteness `tol` needs. -/
theorem inrange_tol_ok {d : Inst} {s : Nat → Nat → F32} {cuf : Nat → d.idx_t.Val} {n p h : Nat}
    (hin : inrange d s cuf n p h) : tol_ok d s cuf n p h :=
  ⟨inrange_sig32_ok hin, hin.1.2.1, inrange_sig_ok hin⟩

/-! ## The two branches of the layout definitions -/

/-- On a variable-length launch, sequence `n` starts at `cu_seqlens[n]`. -/
theorem lo_true {d : Inst} (cuf : Nat → d.idx_t.Val) (h : d.varlen = true) (n : Nat) :
    lo d cuf n = (cu d cuf n).toNat := by
  simp [lo, h]

/-- On a fixed-length launch, sequence (row) `n` starts at `n·T`. -/
theorem lo_false {d : Inst} (cuf : Nat → d.idx_t.Val) (h : d.varlen = false) (n : Nat) :
    lo d cuf n = n * d.T := by
  simp [lo, h]

/-- On a variable-length launch, sequence `n` ends at `cu_seqlens[n+1]`. -/
theorem hi_true {d : Inst} (cuf : Nat → d.idx_t.Val) (h : d.varlen = true) (n : Nat) :
    hi d cuf n = (cu d cuf (n + 1)).toNat := by
  simp [hi, h]

/-- On a fixed-length launch, sequence (row) `n` ends at `n·T + T`. -/
theorem hi_false {d : Inst} (cuf : Nat → d.idx_t.Val) (h : d.varlen = false) (n : Nat) :
    hi d cuf n = n * d.T + d.T := by
  simp [hi, h]

/-- A variable-length launch has `N` sequences. -/
theorem nSeq_true {d : Inst} (h : d.varlen = true) : nseq d = d.N := by
  simp [nseq, h]

/-- A fixed-length launch has `B` sequences. -/
theorem nSeq_false {d : Inst} (h : d.varlen = false) : nseq d = d.B := by
  simp [nseq, h]

/-- On a variable-length launch, the base of program `i` is the start of its sequence. -/
theorem baseOf_true {d : Inst} (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val)
    (h : d.varlen = true) (i : Nat) : baseOf d cuf cif i = (cu d cuf (nOf d cif i)).toNat := by
  simp [baseOf, lo_true cuf h]

/-- On a fixed-length launch, the base of program `i` is `n·T` for its row `n`. -/
theorem baseOf_false {d : Inst} (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val)
    (h : d.varlen = false) (i : Nat) : baseOf d cuf cif i = nOf d cif i * d.T := by
  simp [baseOf, lo_false cuf h]

/-- On a variable-length launch, program `i`'s sequence is read from `chunk_indices`. -/
theorem nOf_true {d : Inst} (cif : Nat → Nat → d.idx_t.Val) (h : d.varlen = true) (i : Nat) :
    nOf d cif i = (seqat d cif (row d i)).toNat := by
  simp [nOf, h]

/-- On a fixed-length launch, program `i`'s sequence is its batch row. -/
theorem nOf_false {d : Inst} (cif : Nat → Nat → d.idx_t.Val) (h : d.varlen = false) (i : Nat) :
    nOf d cif i = batchOf d i := by
  simp [nOf, h]

/-- On a variable-length launch, program `i`'s chunk is read from `chunk_indices`. -/
theorem chkOf_true {d : Inst} (cif : Nat → Nat → d.idx_t.Val) (h : d.varlen = true) (i : Nat) :
    chkOf d cif i = (chkat d cif (row d i)).toNat := by
  simp [chkOf, h]

/-- On a fixed-length launch, program `i`'s chunk is its row of the grid. -/
theorem chkOf_false {d : Inst} (cif : Nat → Nat → d.idx_t.Val) (h : d.varlen = false) (i : Nat) :
    chkOf d cif i = row d i := by
  simp [chkOf, h]

/-! ## Bounds of the sequence layout -/

section Layout

variable {d : Inst} {cuf : Nat → d.idx_t.Val} {cif : Nat → Nat → d.idx_t.Val}

/-- `lo n ≤ hi n` on the covered sequences. -/
theorem lo_le_hi (hA : Assumes d cuf cif) {n : Nat} (hn : n < nseq d) : lo d cuf n ≤ hi d cuf n := by
  cases hvv : d.varlen
  · rw [lo_false cuf hvv, hi_false cuf hvv]
    omega
  · rw [lo_true cuf hvv, hi_true cuf hvv, nSeq_true hvv] at *
    exact Int.toNat_le_toNat (hA.step hvv hn)

/-- The length of a sequence adds back to `hi`. -/
theorem baseOf_add_len (hA : Assumes d cuf cif) (i : Nat) (hn : nOf d cif i < nseq d) :
    baseOf d cuf cif i + lenOf d cuf cif i = hi d cuf (nOf d cif i) := by
  unfold baseOf lenOf
  have := lo_le_hi hA hn
  omega

/-- A sequence is at most `T` long. -/
theorem hi_sub_lo_le_T (hA : Assumes d cuf cif) {n : Nat} (hn : n < nseq d) :
    hi d cuf n - lo d cuf n ≤ d.T := by
  cases hvv : d.varlen
  · rw [lo_false cuf hvv, hi_false cuf hvv]
    omega
  · rw [lo_true cuf hvv, hi_true cuf hvv]
    rw [nSeq_true hvv] at hn
    have h1 := cu_nonneg hA hvv (le_of_lt hn)
    have h2 := cu_mono_le hA hvv (show n + 1 ≤ d.N by omega) le_rfl
    have h3 := hA.cuN hvv
    omega

end Layout

end Claims.ChunkCumsum
