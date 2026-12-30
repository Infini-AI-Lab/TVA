import Proof.Cfg
import TVA.Proof
import Proof.Reads

/-!
# Programs, footprints and the post-condition

Program `i` of the grid `(g0, B·HV, 1)` is the chunk `it` of a sequence (first flat token `s0`,
`len` tokens) and the value head `h`: it reads the input buffers, and writes the elements of `u`
and `w` of the tokens `s0 + it·64 + r` (`r < 64`, inside the sequence) of head `h`. `Qf` says
every such token's cells hold what the generated `Ensures` asks.
-/

namespace Claims.RecomputeWU

open TVA

/-! ## The programs -/

/-- Program `i`'s axis-0 coordinate: the chunk of the padded grid, the row of `chunk_indices` of
the packed one. -/
def p0Of (d : Inst) (i : Nat) : Nat := i % g0 d

/-- Program `i`'s axis-1 coordinate `b·HV + h`. -/
def bhOf (d : Inst) (i : Nat) : Nat := i / g0 d % (d.B * d.HV)

/-- The value head of program `i`. -/
def hOf (d : Inst) (i : Nat) : Nat := bhOf d i % d.HV

/-- The batch row of program `i` (`0` when packed). -/
def bOf (d : Inst) (i : Nat) : Nat := bhOf d i / d.HV

/-- The chunk of program `i` within its sequence. -/
def itOf (d : Inst) (init : Mem) (i : Nat) : Nat :=
  if d.isVarlen then chChunk d init (p0Of d i) else p0Of d i

/-- The first flat token of program `i`'s sequence. -/
def s0Of (d : Inst) (init : Mem) (i : Nat) : Nat :=
  if d.isVarlen then cuN d init (chSeq d init (p0Of d i)) else bOf d i * d.T

/-- The length of program `i`'s sequence. -/
def lenOf (d : Inst) (init : Mem) (i : Nat) : Nat :=
  if d.isVarlen then seqLen d init (chSeq d init (p0Of d i)) else d.T

/-- Whether row `r` of chunk `it` is a token of the sequence (of length `len`). -/
def rowEn (it len r : Nat) : Bool := decide (it * 64 + r < len)

/-- Whether column `c` of block `t` (of width `64`) is below `n`. -/
def colEn (t n c : Nat) : Bool := decide (t * 64 + c < n)

/-- The sequence (row of the padded batch, or sequence of the packed one) of program `i`. -/
def nOf (d : Inst) (init : Mem) (i : Nat) : Nat :=
  if d.isVarlen then chSeq d init (p0Of d i) else bOf d i

/-- Sequence `n` starts at flat token `s0` and has `len` tokens (the spec's `lo`, `hi`). -/
def Chunk (d : Inst) (init : Mem) (n s0 len : Nat) : Prop :=
  lo d (cuF d init) n = s0 ∧ hi d (cuF d init) n = s0 + len

/-! ## Footprints -/

/-- Every program reads (within) the elements of the input tensors (and of the tables when
packed). -/
def Rall (d : Inst) : Set Int :=
  d.k.elems (kElems d) ∪ d.v.elems (vElems d) ∪ d.beta.elems (betaElems d) ∪
    d.A.elems (AElems d) ∪ d.g.elems (gElems d) ∪
    (if d.isVarlen = true then d.cu.elems (cuElems d) ∪ d.ci.elems (ciElems d) else ∅)

theorem R_k (d : Inst) : d.k.elems (kElems d) ⊆ Rall d := fun _ h => by
  unfold Rall; simp only [Set.mem_union]; exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inl h))))

theorem R_v (d : Inst) : d.v.elems (vElems d) ⊆ Rall d := fun _ h => by
  unfold Rall; simp only [Set.mem_union]; exact Or.inl (Or.inl (Or.inl (Or.inl (Or.inr h))))

theorem R_beta (d : Inst) : d.beta.elems (betaElems d) ⊆ Rall d := fun _ h => by
  unfold Rall; simp only [Set.mem_union]; exact Or.inl (Or.inl (Or.inl (Or.inr h)))

theorem R_A (d : Inst) : d.A.elems (AElems d) ⊆ Rall d := fun _ h => by
  unfold Rall; simp only [Set.mem_union]; exact Or.inl (Or.inl (Or.inr h))

theorem R_g (d : Inst) : d.g.elems (gElems d) ⊆ Rall d := fun _ h => by
  unfold Rall; simp only [Set.mem_union]; exact Or.inl (Or.inr h)

theorem R_cu (d : Inst) (hv : d.isVarlen = true) : d.cu.elems (cuElems d) ⊆ Rall d := fun _ h => by
  unfold Rall; simp only [hv, ite_true, Set.mem_union]; exact Or.inr (Or.inl h)

theorem R_ci (d : Inst) (hv : d.isVarlen = true) : d.ci.elems (ciElems d) ⊆ Rall d := fun _ h => by
  unfold Rall; simp only [hv, ite_true, Set.mem_union]; exact Or.inr (Or.inr h)

/-- `beta` as a `float32` buffer: the same elements. -/
theorem R_betaf {d : Inst} (hbt : d.beta_t = .f32) : (betaf d).elems (betaElems d) ⊆ Rall d := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  exact R_beta _

/-- `beta` as a `bfloat16` buffer: the same elements. -/
theorem R_betab {d : Inst} (hbt : d.beta_t = .bf16) : (betab d).elems (betaElems d) ⊆ Rall d := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  exact R_beta _

theorem betaf_valid {d : Inst} {init : Mem} (hbt : d.beta_t = .f32) (h : d.beta.Valid init) :
    (betaf d).Valid init := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  exact h

theorem betab_valid {d : Inst} {init : Mem} (hbt : d.beta_t = .bf16) (h : d.beta.Valid init) :
    (betab d).Valid init := by
  obtain ⟨isV, bt, idx, B, T, H, HV, K, V, N, NT, k, v, beta, A, g, w, u, cu, ci⟩ := d
  simp only at hbt
  subst hbt
  exact h

/-- The elements of `u` that the chunk `it` of the sequence at `s0` of length `len` writes, head
`h`. -/
def UE (d : Inst) (s0 len it h : Nat) : Set Nat :=
  {x | ∃ r c, r < 64 ∧ it * 64 + r < len ∧ c < d.V ∧ x = uIdx d (s0 + it * 64 + r) h c}

/-- The elements of `w` that the chunk writes. -/
def WE (d : Inst) (s0 len it h : Nat) : Set Nat :=
  {x | ∃ r c, r < 64 ∧ it * 64 + r < len ∧ c < d.K ∧ x = wIdx d (s0 + it * 64 + r) h c}

/-- The bytes program `i` writes. -/
def Wf (d : Inst) (init : Mem) (i : Nat) : Set Int :=
  d.u.elems (UE d (s0Of d init i) (lenOf d init i) (itOf d init i) (hOf d i)) ∪
    d.w.elems (WE d (s0Of d init i) (lenOf d init i) (itOf d init i) (hOf d i))

/-- The memory agrees with `init` on the inputs, and every byte `init` has is present. -/
def Ag (d : Inst) (init m : Mem) : Prop :=
  (∀ x ∈ Rall d, m x = init x) ∧ ∀ x, init x ≠ none → m x ≠ none

/-- The output buffers are present in `m`. -/
def Pres (d : Inst) (m : Mem) : Prop := d.u.Valid m ∧ d.w.Valid m

/-- The cell `(p, h, c)` of `u`, in the sequence `n`, holds a finite `bfloat16` within the
generated tolerance `tolU` of the generated reference `uRef` (of the initial memory's values). -/
def UCell (d : Inst) (init m : Mem) (n p h c : Nat) : Prop :=
  ∃ o : BF16, bfAt d.u m (uIdx d p h c) = some o ∧ o.isFinite = true ∧
    |o.toReal - uRef d (vF d init) (betaF d init) (AF d init) (cuF d init) n p h c| ≤
      tolU d (vF d init) (betaF d init) (AF d init) (cuF d init) n p h c

/-- The cell `(p, h, c)` of `w`: within `tolW` of `wRef`. -/
def WCell (d : Inst) (init m : Mem) (n p h c : Nat) : Prop :=
  ∃ o : BF16, bfAt d.w m (wIdx d p h c) = some o ∧ o.isFinite = true ∧
    |o.toReal - wRef d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n p h c| ≤
      tolW d (kF d init) (betaF d init) (AF d init) (gF d init) (cuF d init) n p h c

/-- What program `i` leaves: the output buffers are present, and every token of its chunk has its
cells. -/
def Qf (d : Inst) (init : Mem) (i : Nat) (m : Mem) : Prop :=
  d.u.Valid m ∧ d.w.Valid m ∧ ∀ r, r < 64 → itOf d init i * 64 + r < lenOf d init i →
    (∀ c, c < d.V → UCell d init m (nOf d init i)
      (s0Of d init i + (itOf d init i * 64 + r)) (hOf d i) c) ∧
    (∀ c, c < d.K → WCell d init m (nOf d init i)
      (s0Of d init i + (itOf d init i * 64 + r)) (hOf d i) c)

/-! ## The generated element indices, as the walk writes them -/

theorem kIdx_eq (d : Inst) (f h c : Nat) : kIdx d f h c = (f * d.H + h) * d.K + c := by
  unfold kIdx; ring

theorem vIdx_eq (d : Inst) (f h c : Nat) : vIdx d f h c = (f * d.HV + h) * d.V + c := by
  unfold vIdx; ring

theorem uIdx_eq (d : Inst) (f h c : Nat) : uIdx d f h c = (f * d.HV + h) * d.V + c := by
  unfold uIdx; ring

theorem wIdx_eq (d : Inst) (f h c : Nat) : wIdx d f h c = (f * d.HV + h) * d.K + c := by
  unfold wIdx; ring

theorem AIdx_eq (d : Inst) (f h c : Nat) : AIdx d f h c = (f * d.HV + h) * 64 + c := by
  unfold AIdx; ring

/-! ## Element indices -/

/-- `(f·X + h)·Y + c` is below `n·X·Y` when `f < n`, `h < X`, `c < Y`. -/
theorem idx_lt {f X h Y c n : Nat} (hf : f < n) (hh : h < X) (hc : c < Y) :
    (f * X + h) * Y + c < n * X * Y := by
  have h1 : f * X + h < n * X := by
    have : (f + 1) * X ≤ n * X := Nat.mul_le_mul_right X hf
    nlinarith
  have h2 : (f * X + h + 1) * Y ≤ n * X * Y := Nat.mul_le_mul_right Y h1
  nlinarith

/-- `(f·X + h)·Y + c` determines `f`, `h`, `c` for `h < X`, `c < Y`. -/
theorem idx_inj {f f' X h h' Y c c' : Nat} (hh : h < X) (hh' : h' < X) (hc : c < Y) (hc' : c' < Y)
    (e : (f * X + h) * Y + c = (f' * X + h') * Y + c') : f = f' ∧ h = h' ∧ c = c' := by
  have hY : 0 < Y := by omega
  have hX : 0 < X := by omega
  have e1 : ((f * X + h) * Y + c) / Y = f * X + h := by
    rw [Nat.mul_comm (f * X + h) Y, Nat.mul_add_div hY, Nat.div_eq_of_lt hc]; simp
  have e2 : ((f' * X + h') * Y + c') / Y = f' * X + h' := by
    rw [Nat.mul_comm (f' * X + h') Y, Nat.mul_add_div hY, Nat.div_eq_of_lt hc']; simp
  have e3 : ((f * X + h) * Y + c) % Y = c := by
    rw [Nat.mul_comm (f * X + h) Y, Nat.mul_add_mod]; exact Nat.mod_eq_of_lt hc
  have e4 : ((f' * X + h') * Y + c') % Y = c' := by
    rw [Nat.mul_comm (f' * X + h') Y, Nat.mul_add_mod]; exact Nat.mod_eq_of_lt hc'
  rw [e] at e1 e3
  have hc2 : c = c' := by rw [← e3, e4]
  have hfh : f * X + h = f' * X + h' := by rw [← e1, e2]
  have e5 : (f * X + h) / X = f := by
    rw [Nat.mul_comm f X, Nat.mul_add_div hX, Nat.div_eq_of_lt hh]; simp
  have e6 : (f' * X + h') / X = f' := by
    rw [Nat.mul_comm f' X, Nat.mul_add_div hX, Nat.div_eq_of_lt hh']; simp
  have e7 : (f * X + h) % X = h := by
    rw [Nat.mul_comm f X, Nat.mul_add_mod]; exact Nat.mod_eq_of_lt hh
  have e8 : (f' * X + h') % X = h' := by
    rw [Nat.mul_comm f' X, Nat.mul_add_mod]; exact Nat.mod_eq_of_lt hh'
  rw [hfh] at e5 e7
  exact ⟨by rw [← e5, e6], by rw [← e7, e8], hc2⟩


/-! ## The trips' tiles -/

/-- The element of `u` at the base of the sequence and head: `(s0·HV + h)·V`. -/
def eU (d : Inst) (s0 h : Nat) : Nat := (s0 * d.HV + h) * d.V

/-- The element of `w` at the base of the sequence and head: `(s0·HV + h)·K`. -/
def eW (d : Inst) (s0 h : Nat) : Nat := (s0 * d.HV + h) * d.K

/-- The bytes of `u` that trip `t` of the `u` loop writes. -/
def tileU (d : Inst) (s0 len it h t : Nat) : Set Int :=
  d.u.tileAt (eU d s0 h) (d.HV * d.V) 1 (fun i : Fin 64 => it * 64 + i.val)
    (fun j : Fin 64 => t * 64 + j.val) len d.V

/-- The bytes of `w` that trip `t` of the `w` loop writes. -/
def tileW (d : Inst) (s0 len it h t : Nat) : Set Int :=
  d.w.tileAt (eW d s0 h) (d.HV * d.K) 1 (fun i : Fin 64 => it * 64 + i.val)
    (fun j : Fin 64 => t * 64 + j.val) len d.K

/-- What trip `t` of the `u` loop leaves: the cells of its columns. -/
def UNew (d : Inst) (init : Mem) (n s0 len it h t : Nat) (m : Mem) : Prop :=
  ∀ i j : Fin 64, rowEn it len i = true → colEn t d.V j = true →
    UCell d init m n (s0 + (it * 64 + i)) h (t * 64 + j)

/-- What trip `t` of the `w` loop leaves. -/
def WNew (d : Inst) (init : Mem) (n s0 len it h t : Nat) (m : Mem) : Prop :=
  ∀ i j : Fin 64, rowEn it len i = true → colEn t d.K j = true →
    WCell d init m n (s0 + (it * 64 + i)) h (t * 64 + j)

end Claims.RecomputeWU
