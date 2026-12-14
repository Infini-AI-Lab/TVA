import Proof.Consts
import TVA.Proof
import Proof.Util

/-!
# The geometry of one program

Program `(r, bh)` of the grid (`program_id(0) = r`, `program_id(1) = bh`) handles the chunk
`chkOf` of the sequence `nOf` for the value head `hvOf`: on a fixed-length launch the sequence is
the batch row `bh // HV` and the chunk is `r`; on a variable-length launch both are read from row
`r` of `chunk_indices`. Its lane `l` is the token `pos r bh l` of the flat token axis, enabled
when its offset `chkOf * BT + l` is inside the sequence (`en`). It writes the elements
`(pos, hv, e)` of `dv`, `e < V`, of its enabled lanes.

The footprints `R` (read) and `W` (write) and the post-condition `Q` are stated with these.
-/

namespace Claims.ChunkBwdDvLocal

open TVA

/-- The tables of a variable-length launch as the generated `Assumes.tables` gives them (the same
facts, with the conjunction nested to the right): `cu_seqlens` nonnegative, nondecreasing and at most
`T`; each row of `chunk_indices` names a sequence `n < N` and a chunk `c ≥ 0` that starts inside it;
no two rows are the same; and every chunk of every sequence has a row. -/
def TablesOk (d : Inst) (V : Vv d) : Prop :=
  0 ≤ cu d V.cu 0 ∧ (∀ i, i < d.N → cu d V.cu i ≤ cu d V.cu (i + 1)) ∧ cu d V.cu d.N ≤ d.T ∧
  (∀ r, r < d.NT → 0 ≤ seqat d V.ci r ∧ seqat d V.ci r < d.N ∧ 0 ≤ chkat d V.ci r ∧
    chkat d V.ci r * d.BT < cu d V.cu ((seqat d V.ci r).toNat + 1) - cu d V.cu (seqat d V.ci r).toNat) ∧
  (∀ r r', r < d.NT → r' < d.NT → r ≠ r' →
    ¬ (seqat d V.ci r = seqat d V.ci r' ∧ chkat d V.ci r = chkat d V.ci r')) ∧
  (∀ n c : Nat, n < d.N → c < d.T → (c * d.BT : Int) < cu d V.cu (n + 1) - cu d V.cu n →
    ∃ r, r < d.NT ∧ seqat d V.ci r = n ∧ chkat d V.ci r = c)

/-- **The tables of a variable-length launch, from `Assumes`.** -/
theorem Vv.tab {d : Inst} (V : Vv d) : d.varlen = true → TablesOk d V := by
  intro hv
  obtain ⟨⟨⟨⟨⟨h0, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩ := V.A.tables hv
  refine ⟨h0, h1, h2, fun r hr => ?_, ?_, ?_⟩
  · obtain ⟨⟨⟨a, b⟩, c⟩, e⟩ := h3 r hr
    exact ⟨a, b, c, e⟩
  · intro r r' hr hr' hne
    exact h4 r hr r' hr' hne
  · intro n c hn hc hlt
    exact h5 n hn c hc (by exact_mod_cast hlt)

/-- Program `(r, bh)`'s value head, `i_bh % HV`. -/
def hvOf (d : Inst) (bh : Nat) : Nat := bh % d.HV

/-- Program `(r, bh)`'s batch row (fixed length), `i_bh // HV`. -/
def bOf (d : Inst) (bh : Nat) : Nat := bh / d.HV

/-- Program `(r, bh)`'s sequence. -/
def nOf (d : Inst) (V : Vv d) (r bh : Nat) : Nat :=
  if d.varlen then (seqat d V.ci r).toNat else bOf d bh

/-- Program `(r, bh)`'s chunk within its sequence. -/
def chkOf (d : Inst) (V : Vv d) (r _bh : Nat) : Nat :=
  if d.varlen then (chkat d V.ci r).toNat else r

/-- The first flat token of program `(r, bh)`'s sequence. -/
def baseOf (d : Inst) (V : Vv d) (r bh : Nat) : Nat := lo d V.cu (nOf d V r bh)

/-- The length of program `(r, bh)`'s sequence. -/
def lenOf (d : Inst) (V : Vv d) (r bh : Nat) : Nat :=
  hi d V.cu (nOf d V r bh) - lo d V.cu (nOf d V r bh)

/-- The flat token of program `(r, bh)`'s lane `l`. -/
def pos (d : Inst) (V : Vv d) (r bh l : Nat) : Nat :=
  baseOf d V r bh + chkOf d V r bh * d.BT + l

/-- Lane `l` of program `(r, bh)` is enabled: its offset in the sequence is inside it. -/
def en (d : Inst) (V : Vv d) (r bh l : Nat) : Bool :=
  decide (chkOf d V r bh * d.BT + l < lenOf d V r bh)

/-- Element `(tok, hv, e)` of a `[B·T, HV, V]` tensor, as the walk writes it (`(tok·HV + hv)·V + e`). -/
def oIdx (d : Inst) (tok hv e : Nat) : Nat := (tok * d.HV + hv) * d.V + e

/-- Element `(tok, h, c)` of a `[B·T, H, K]` tensor, as the walk writes it. -/
def qkIdx (d : Inst) (tok h c : Nat) : Nat := (tok * d.H + h) * d.K + c

theorem qIdx_eq (d : Inst) (t h c : Nat) : qIdx d t h c = qkIdx d t h c := by
  unfold qIdx qkIdx; ring
theorem kIdx_eq (d : Inst) (t h c : Nat) : kIdx d t h c = qkIdx d t h c := by
  unfold kIdx qkIdx; ring
theorem dOIdx_eq (d : Inst) (t h c : Nat) : dOIdx d t h c = oIdx d t h c := by
  unfold dOIdx oIdx; ring
theorem dvIdx_eq (d : Inst) (t h c : Nat) : dvIdx d t h c = oIdx d t h c := by
  unfold dvIdx oIdx; ring

/-- The element of `dv` that lane `l`, column `e` of program `(r, bh)` writes. -/
def wEl (d : Inst) (V : Vv d) (r bh l e : Nat) : Nat := oIdx d (pos d V r bh l) (hvOf d bh) e

/-- The elements program `(r, bh)` writes: those of its enabled lanes. -/
def wSet (d : Inst) (V : Vv d) (r bh : Nat) : Set Nat :=
  {x | ∃ l e, l < d.BT ∧ en d V r bh l = true ∧ e < d.V ∧ x = wEl d V r bh l e}

/-- The bytes program `(r, bh)` reads: the elements of the input tensors (and of the tables on a
variable-length launch). -/
def R (d : Inst) (_r _bh : Nat) : Set Int :=
  d.q.elems (qElems d) ∪ d.k.elems (kElems d) ∪ d.dO.elems (dOElems d) ∪
    (if d.useG then d.g.elems (gElems d) else ∅) ∪
    (if d.varlen then d.cu_seqlens.elems (cu_seqlensElems d) ∪
      d.chunk_indices.elems (chunk_indicesElems d) else ∅)

theorem R_q (d : Inst) (r bh : Nat) : d.q.elems (qElems d) ⊆ R d r bh := fun _ h => by
  unfold R; simp only [Set.mem_union]; exact Or.inl (Or.inl (Or.inl (Or.inl h)))

theorem R_k (d : Inst) (r bh : Nat) : d.k.elems (kElems d) ⊆ R d r bh := fun _ h => by
  unfold R; simp only [Set.mem_union]; exact Or.inl (Or.inl (Or.inl (Or.inr h)))

theorem R_dO (d : Inst) (r bh : Nat) : d.dO.elems (dOElems d) ⊆ R d r bh := fun _ h => by
  unfold R; simp only [Set.mem_union]; exact Or.inl (Or.inl (Or.inr h))

theorem R_g (d : Inst) (r bh : Nat) (hG : d.useG = true) : d.g.elems (gElems d) ⊆ R d r bh :=
  fun _ h => by
    unfold R; simp only [hG, ite_true, Set.mem_union]; exact Or.inl (Or.inr h)

/-- The bytes program `(r, bh)` writes: its elements of `dv`. -/
def W (d : Inst) (V : Vv d) (r bh : Nat) : Set Int := d.dv.elems (wSet d V r bh)

/-- The element read of a `bfloat16` buffer: the value at element `i`, if present. -/
def rdB (m : Mem) (b : Buf .bf16) (i : Nat) : Option BF16 := m.read .bf16 (b.ptr (i : Int)).addr

/-- What program `(r, bh)` leaves: every enabled lane and column of `dv` holds a finite
`bfloat16` within the tolerance of the exact value gradient. -/
def Q (d : Inst) (V : Vv d) (r bh : Nat) (m : Mem) : Prop :=
  ∀ l, l < d.BT → en d V r bh l = true → ∀ e, e < d.V →
    ∃ c : BF16, rdB m d.dv (wEl d V r bh l e) = some c ∧ c.isFinite = true ∧
      |c.toReal - ref d V.q V.k V.g V.dO V.cu (nOf d V r bh) (pos d V r bh l) (hvOf d bh) e| ≤
        tol d V.q V.k V.g V.dO V.cu (nOf d V r bh) (pos d V r bh l) (hvOf d bh) e

/-! ## The two branches of the layout definitions -/

theorem lo_true {d : Inst} {V : Vv d} (h : d.varlen = true) (n : Nat) : lo d V.cu n = (cu d V.cu n).toNat := by
  simp [lo, h]

/-- On a fixed-length launch, sequence (row) `n` starts at `n·T`. -/
theorem lo_false {d : Inst} {V : Vv d} (h : d.varlen = false) (n : Nat) : lo d V.cu n = n * d.T := by
  simp [lo, h]

/-- On a variable-length launch, sequence `n` ends at `cu_seqlens[n+1]`. -/
theorem hi_true {d : Inst} {V : Vv d} (h : d.varlen = true) (n : Nat) : hi d V.cu n = (cu d V.cu (n + 1)).toNat := by
  simp [hi, h]

/-- On a fixed-length launch, sequence (row) `n` ends at `n·T + T`. -/
theorem hi_false {d : Inst} {V : Vv d} (h : d.varlen = false) (n : Nat) : hi d V.cu n = n * d.T + d.T := by
  simp [hi, h]

/-- A variable-length launch has `N` sequences. -/
theorem nSeq_true {d : Inst} (h : d.varlen = true) : nseq d = d.N := by
  simp [nseq, h]

/-- A fixed-length launch has `B` sequences. -/
theorem nSeq_false {d : Inst} (h : d.varlen = false) : nseq d = d.B := by
  simp [nseq, h]

/-- On a variable-length launch, program `(r, bh)`'s sequence is named by row `r` of `chunk_indices`. -/
theorem nOf_true {d : Inst} {V : Vv d} (h : d.varlen = true) (r bh : Nat) :
    nOf d V r bh = (seqat d V.ci r).toNat := by simp [nOf, h]

/-- On a fixed-length launch, program `(r, bh)`'s sequence is its batch row. -/
theorem nOf_false {d : Inst} {V : Vv d} (h : d.varlen = false) (r bh : Nat) : nOf d V r bh = bOf d bh := by
  simp [nOf, h]

/-- On a variable-length launch, the chunk is named by row `r` of `chunk_indices`. -/
theorem chkOf_true {d : Inst} {V : Vv d} (h : d.varlen = true) (r bh : Nat) :
    chkOf d V r bh = (chkat d V.ci r).toNat := by simp [chkOf, h]

/-- On a fixed-length launch, the chunk is the grid's first coordinate `r`. -/
theorem chkOf_false {d : Inst} {V : Vv d} (h : d.varlen = false) (r bh : Nat) : chkOf d V r bh = r := by
  simp [chkOf, h]

/-! ## Bounds of the sequence layout -/

/-- `cu_seqlens` is nonnegative through `N`. -/
theorem cuAt_nonneg {d : Inst} {V : Vv d} (hT : TablesOk d V) {n : Nat} (hn : n ≤ d.N) : 0 ≤ cu d V.cu n := by
  obtain ⟨h0, hmono, -, -, -⟩ := hT
  induction n with
  | zero => exact h0
  | succ k ih => exact le_trans (ih (by omega)) (hmono k (by omega))

/-- `cu_seqlens` is nondecreasing step by step. -/
theorem cuAt_step {d : Inst} {V : Vv d} (hT : TablesOk d V) {n : Nat} (hn : n < d.N) :
    cu d V.cu n ≤ cu d V.cu (n + 1) :=
  hT.2.1 n hn

/-- `cu_seqlens` is nondecreasing up to `N`. -/
theorem cuAt_mono_le {d : Inst} {V : Vv d} (hT : TablesOk d V) {a b : Nat} (hab : a ≤ b) (hb : b ≤ d.N) :
    cu d V.cu a ≤ cu d V.cu b := by
  induction b with
  | zero => simp_all
  | succ k ih =>
    rcases Nat.eq_or_lt_of_le hab with h | h
    · subst h; exact le_rfl
    · have hk : k ≤ d.N := by omega
      exact le_trans (ih (by omega) hk) (cuAt_step hT (by omega))

/-- `lo n ≤ hi n` on the covered sequences. -/
theorem lo_le_hi {d : Inst} (V : Vv d) {n : Nat} (hn : n < nseq d) :
    lo d V.cu n ≤ hi d V.cu n := by
  cases hvv : d.varlen
  · rw [lo_false hvv, hi_false hvv]
    omega
  · rw [lo_true hvv, hi_true hvv, nSeq_true hvv] at *
    exact Int.toNat_le_toNat (cuAt_step (V.tab hvv) hn)

/-- The length of a sequence adds back to `hi`. -/
theorem baseOf_add_len {d : Inst} (V : Vv d) (r bh : Nat)
    (hn : nOf d V r bh < nseq d) : baseOf d V r bh + lenOf d V r bh = hi d V.cu (nOf d V r bh) := by
  unfold baseOf lenOf
  have := lo_le_hi V hn
  omega

end Claims.ChunkBwdDvLocal
