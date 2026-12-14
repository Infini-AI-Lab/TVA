import Claim
import TVA.Proof

/-!
# Footprints and definitions for the `rotary_varlen_bf16` proof

Program `i` of the launch is `(ax0, ax1, ax2)` (`i` splits fastest along the grid's axis 0).
Its metadata (`chunkI`, `seqI`, `bosI`, `lenI`, `offI`) comes from `init`, and its lanes are the
`l < BT` of its chunk; a lane is on when its token and position are in range (`laneOn`).

`R` is every input byte the launch can read, `W` the rotated channels of the program's head of
its on lanes, and `Q` what the program leaves there.
-/

namespace Claims.RotaryVarlen

open TVA

/-- A natural number below `2^(w-1)` (stated in `Int`) is the value of its signed constant. -/
theorem ofNat_toInt {w n : Nat} (h : (n : Int) < 2 ^ (w - 1)) :
    (IntV.ofNat n : IntV true w).toInt = n :=
  IntV.toInt_ofNat (by exact_mod_cast h)

/-! ## Helper definitions: readers of the initial memory, and shorthand for generated quantities -/

/-- `varlen`, as the proof's `isVarlen`. -/
abbrev Inst.isVarlen (d : Inst) : Bool := d.varlen

/-- The dtype of `cu_seqlens` and `chunk_indices`. -/
abbrev Inst.idx (d : Inst) : DType := d.idxD

/-- The grid's axis 0: `len(chunk_indices)` packed, `cdiv(T, BT)` padded (the generated `nt`). -/
def g0 (d : Inst) : Nat := if d.isVarlen then d.NT else (d.T + d.BT - 1) / d.BT

theorem g0_eq (d : Inst) : g0 d = nt d := rfl

/-- The sequences: `B` padded, `N` packed (the generated `nseq`). -/
def nSeq (d : Inst) : Nat := if d.isVarlen then d.N else d.B

theorem nSeq_eq (d : Inst) : nSeq d = nseq d := rfl

/-- The tokens of `x` (`B · T`; `T` when packed, with `B = 1`). -/
def nTok (d : Inst) : Nat := if d.isVarlen then d.T else d.B * d.T

/-- Element `(t, h, c)` of a contiguous `[·, H, D]` tensor, `t` the flat token. -/
def tokIdx (d : Inst) (t h c : Nat) : Nat := (t * d.H + h) * d.D + c

/-- The integer an index element holds (`int32` or `int64`). -/
def idxVal : (d : DType) → d.Val → Int
  | .i32, v => v.toInt
  | .i64, v => v.toInt
  | _, _ => 0

/-- Element `j` of an index buffer, as an integer, when present. -/
def idxAt {dt : DType} (b : Buf dt) (m : Mem) (j : Nat) : Option Int :=
  (m.read dt (b.ptr (j : Int)).addr).map (idxVal dt)

/-- Element `j` of a `bfloat16` buffer. -/
def bfAt (b : Buf .bf16) (m : Mem) (j : Nat) : Option BF16 := m.read .bf16 (b.ptr (j : Int)).addr

/-- `cu_seqlens[n]` (as a natural number). -/
def cuN (d : Inst) (m : Mem) (n : Nat) : Nat := ((idxAt d.cu m n).getD 0).toNat

/-- The length of sequence `n`, `cu_seqlens[n + 1] - cu_seqlens[n]`. -/
def seqLen (d : Inst) (m : Mem) (n : Nat) : Nat := cuN d m (n + 1) - cuN d m n

/-- `chunk_indices[i, 0]`, the sequence of program `i`. -/
def chSeq (d : Inst) (m : Mem) (i : Nat) : Nat := ((idxAt d.ci m (2 * i)).getD 0).toNat

/-- `chunk_indices[i, 1]`, the chunk of program `i` in its sequence. -/
def chChunk (d : Inst) (m : Mem) (i : Nat) : Nat := ((idxAt d.ci m (2 * i + 1)).getD 0).toNat

/-- Sequence `n`'s offset: `seqlen_offsets[n]` from the tensor (`offT`), else the one `int`. -/
def offAt (d : Inst) (m : Mem) (n : Nat) : Int :=
  if d.offT then (idxAt d.offs m n).getD 0 else (d.off : Int)

/-- Sequence `n`'s length: `cu_seqlens[n + 1] - cu_seqlens[n]` packed, `T` padded. -/
def lenAt (d : Inst) (m : Mem) (n : Nat) : Nat := if d.isVarlen then seqLen d m n else d.T

/-- Sequence `n`'s first flat token: `cu_seqlens[n]` packed, `n · T` padded. -/
def bosAt (d : Inst) (m : Mem) (n : Nat) : Nat := if d.isVarlen then cuN d m n else n * d.T

/-- An activation value read: finite, `|v| ≤ 2^125`. -/
def XOk (v : BF16) : Prop := v.isFinite = true ∧ |v.toRat| ≤ 2 ^ 125

/-- A table value read: finite, `|v| ≤ 1`. -/
def TabOk (v : BF16) : Prop := v.isFinite = true ∧ |v.toRat| ≤ 1

/-- A `have x := v` in the program: the rest is safe for `x` equal to `v`. -/
theorem safe_have {E : Env} {R W : Set Int} {α β : Type} {Q : β → Mem → Prop} {m : Mem} (v : α)
    {f : α → Prog β} (h : ∀ x, x = v → Safe E R W Q m (f x)) : Safe E R W Q m (have x := v; f x) :=
  h v rfl

open Lean Meta Elab Tactic in
/-- `peel x hx`: the goal is `Safe … (have y := v; b)`; introduce `x := v` and `hx : x = v`. (The
unifier would zeta-reduce the `have`, so the step is made by hand.) -/
elab "peel " x:ident hx:ident : tactic => withMainContext do
  let g ← getMainGoal
  let ty := (← instantiateMVars (← g.getType)).consumeMData
  let prog := ty.appArg!.consumeMData
  match prog with
  | .letE _ t v b _ =>
    let tyNew ← withLocalDeclD x.getId t fun xv => do
      withLocalDeclD hx.getId (← mkEq xv v) fun hxv => do
        mkForallFVars #[xv, hxv] (mkApp ty.appFn! (b.instantiate1 xv))
    let gNew ← mkFreshExprMVar tyNew .syntheticOpaque
    g.assign (mkApp2 gNew v (← mkEqRefl v))
    let (_, g') ← gNew.mvarId!.introN 2 [x.getId, hx.getId]
    replaceMainGoal [g']
  | _ => throwError "peel: the program is not a `have`: {prog} (goal {ty})"

open Lean Meta Elab Tactic in
/-- `refold_inst`: the instance `X` of the hypothesis `hd : Inst.ok X` becomes a local `d`
(`set d := X`), so that the stage macros can speak of `d`. -/
elab "refold_inst" : tactic => withMainContext do
  let some h := (← getLCtx).findFromUserName? `hd | throwError "refold_inst: no `hd`"
  let X := (← instantiateMVars h.type).consumeMData.appArg!
  evalTactic (← `(tactic| set $(mkIdent `d):ident : Inst := $(← Term.exprToSyntax X) with $(mkIdent `hdd):ident))

/-! ## Facts from the generated `Inst.ok` -/

theorem Inst.ok.idx_ok {d : Inst} (hd : d.ok) : d.idx = .i32 ∨ d.idx = .i64 := hd.idxD_dtype

theorem Inst.ok.offD_ok {d : Inst} (hd : d.ok) :
    d.offT = true → d.offD = .i32 ∨ d.offD = .i64 := fun _ => hd.offD_dtype

theorem Inst.ok.t_lt {d : Inst} (hd : d.ok) : d.T < 2 ^ 31 := hd.T_int32

theorem Inst.ok.off_lt {d : Inst} (hd : d.ok) : d.off < 2 ^ 31 := hd.off_int32

theorem Inst.ok.grid_t {d : Inst} (hd : d.ok) : g0 d < 2 ^ 31 := hd.grid_x

theorem Inst.ok.grid_b {d : Inst} (hd : d.ok) : d.B < 2 ^ 16 := hd.grid_y

theorem Inst.ok.grid_h {d : Inst} (hd : d.ok) : d.H < 2 ^ 16 := hd.grid_z

/-- A `[a, b, c, e]` storage that fits every element holds `a·b·c·e` elements. -/
theorem len_of_fits4 {n a b c e : Nat}
    (h : ∀ i0 i1 i2 i3, i0 < a → i1 < b → i2 < c → i3 < e →
      i0 * ((b * c) * e) + i1 * (c * e) + i2 * e + i3 < n) : a * b * c * e ≤ n := by
  rcases Nat.eq_zero_or_pos a with h0 | ha
  · simp [h0]
  rcases Nat.eq_zero_or_pos b with h1 | hb
  · simp [h1]
  rcases Nat.eq_zero_or_pos c with h2 | hc
  · simp [h2]
  rcases Nat.eq_zero_or_pos e with h3 | he
  · simp [h3]
  have := h (a - 1) (b - 1) (c - 1) (e - 1) (by omega) (by omega) (by omega) (by omega)
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  obtain ⟨c', rfl⟩ : ∃ c', c = c' + 1 := ⟨c - 1, by omega⟩
  obtain ⟨e', rfl⟩ : ∃ e', e = e' + 1 := ⟨e - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at this
  have key : (a' + 1) * (b' + 1) * (c' + 1) * (e' + 1) =
      a' * ((b' + 1) * (c' + 1) * (e' + 1)) + b' * ((c' + 1) * (e' + 1)) + c' * (e' + 1) + e' + 1 := by
    ring
  rw [key]
  omega

theorem nTok_mul {d : Inst} (hd : d.ok) : nTok d * d.H * d.D = d.B * d.T * d.H * d.D := by
  by_cases hv : d.isVarlen = true
  · have hb := hd.varlen_b hv
    simp [nTok, hv, hb]
  · simp [nTok, hv]

theorem Inst.ok.x_len {d : Inst} (hd : d.ok) : nTok d * d.H * d.D ≤ d.x.len := by
  rw [nTok_mul hd]; exact len_of_fits4 hd.x_fits

theorem Inst.ok.y_len {d : Inst} (hd : d.ok) : nTok d * d.H * d.D ≤ d.y.len := by
  rw [nTok_mul hd]; exact len_of_fits4 hd.y_fits

theorem len_of_fits2 {n a b : Nat} (h : ∀ i0 i1, i0 < a → i1 < b → i0 * b + i1 < n) :
    a * b ≤ n := by
  rcases Nat.eq_zero_or_pos a with h0 | ha
  · simp [h0]
  rcases Nat.eq_zero_or_pos b with h1 | hb
  · simp [h1]
  have := h (a - 1) (b - 1) (by omega) (by omega)
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at this
  have key : (a' + 1) * (b' + 1) = a' * (b' + 1) + b' + 1 := by ring
  rw [key]; omega

theorem Inst.ok.cos_len {d : Inst} (hd : d.ok) : d.TR * d.R ≤ d.cos.len :=
  len_of_fits2 hd.cos_fits

theorem Inst.ok.sin_len {d : Inst} (hd : d.ok) : d.TR * d.R ≤ d.sin.len :=
  len_of_fits2 hd.sin_fits

theorem Inst.ok.cu_len {d : Inst} (hd : d.ok) (hv : d.isVarlen = true) : d.N + 1 ≤ d.cu.len := by
  have := hd.cu_fits hv d.N (by omega)
  simpa only [cuIdx] using Nat.succ_le_of_lt this

theorem Inst.ok.ci_len {d : Inst} (hd : d.ok) (hv : d.isVarlen = true) : 2 * d.NT ≤ d.ci.len := by
  rcases Nat.eq_zero_or_pos d.NT with h0 | h0
  · omega
  · have := hd.ci_fits hv (d.NT - 1) 1 (by omega) (by omega)
    simp only [ciIdx] at this
    omega

theorem Inst.ok.offs_len {d : Inst} (hd : d.ok) (ho : d.offT = true) : nSeq d ≤ d.offs.len := by
  have hf := hd.offs_fits ho
  rcases Nat.eq_zero_or_pos (nSeq d) with h0 | h0
  · omega
  · have := hf (nSeq d - 1) (by have e : nSeq d = (if d.varlen = true then d.N else d.B) := rfl; omega)
    simp only [offsIdx] at this
    omega

theorem xIdx_eq_tokIdx (d : Inst) (t h c : Nat) : xIdx d (t / d.T) (t % d.T) h c = tokIdx d t h c := by
  have h1 := Nat.div_add_mod t d.T
  simp only [xIdx, tokIdx]
  calc _ = (d.T * (t / d.T) + t % d.T) * (d.H * d.D) + h * d.D + c := by ring
    _ = _ := by rw [h1]; ring

theorem yIdx_eq_tokIdx (d : Inst) (t h c : Nat) : yIdx d (t / d.T) (t % d.T) h c = tokIdx d t h c :=
  xIdx_eq_tokIdx d t h c

/-- The flat token `t < nTok` splits into a batch entry and a position in `[0, T)`. -/
theorem tok_split {d : Inst} (hd : d.ok) {t : Nat} (ht : t < nTok d) :
    t / d.T < d.B ∧ t % d.T < d.T := by
  have hT : 0 < d.T := by
    by_cases hv : d.isVarlen = true
    · simp [nTok, hv] at ht; omega
    · simp [nTok, hv] at ht
      exact Nat.pos_of_ne_zero (fun h0 => by rw [h0] at ht; simp at ht)
  refine ⟨?_, Nat.mod_lt _ hT⟩
  by_cases hv : d.isVarlen = true
  · simp [nTok, hv] at ht
    have hb := hd.varlen_b hv
    rw [hb, Nat.div_lt_iff_lt_mul hT]; omega
  · simp [nTok, hv] at ht
    rw [Nat.div_lt_iff_lt_mul hT]; exact ht

theorem tok_mem_xElems {d : Inst} (hd : d.ok) {t h c : Nat} (ht : t < nTok d) (hh : h < d.H)
    (hc : c < d.D) : tokIdx d t h c ∈ xElems d :=
  ⟨t / d.T, t % d.T, h, c, (tok_split hd ht).1, (tok_split hd ht).2, hh, hc,
    (xIdx_eq_tokIdx d t h c).symm⟩

theorem tok_mem_yElems {d : Inst} (hd : d.ok) {t h c : Nat} (ht : t < nTok d) (hh : h < d.H)
    (hc : c < d.D) : tokIdx d t h c ∈ yElems d :=
  ⟨t / d.T, t % d.T, h, c, (tok_split hd ht).1, (tok_split hd ht).2, hh, hc,
    (yIdx_eq_tokIdx d t h c).symm⟩

/-- Whether channel `c` is the first of its pair (`a·cs − b·sn`): the proof's Boolean form of the
generated `first`. -/
def isFirst (d : Inst) (c : Nat) : Bool :=
  if d.interleaved then c % 2 = 0 else c < d.R

/-! ## The launch -/

/-- The number of programs is the product of the three grid axes. -/
theorem launch_size (d : Inst) : (launch d).size = g0 d * d.B * d.H := by
  simp [Launch.size, launch, g0_eq]

/-- Program `i`'s grid axis 0. -/
def ax0 (d : Inst) (i : Nat) : Nat := i % g0 d

/-- Program `i`'s grid axis 1. -/
def ax1 (d : Inst) (i : Nat) : Nat := i / g0 d % d.B

/-- Program `i`'s grid axis 2. -/
def ax2 (d : Inst) (i : Nat) : Nat := i / (g0 d * d.B)

/-- Program `i`'s `tl.program_id(0)` is `ax0`. -/
theorem ctx_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = ax0 d i := by
  simp [Launch.ctx, launch, ax0, g0_eq]

/-- Program `i`'s `tl.program_id(1)` is `ax1`. -/
theorem ctx_pid1 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 1 = ax1 d i := by
  simp [Launch.ctx, launch, ax1, g0_eq]

/-- Program `i`'s `tl.program_id(2)` is `ax2`. -/
theorem ctx_pid2 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 2 = ax2 d i := by
  simp [Launch.ctx, launch, ax2, g0_eq]

/-! ## The program's metadata -/

/-- The sequence (or, padded, the batch entry) program `i` works on. -/
def seqI (d : Inst) (init : Mem) (i : Nat) : Nat :=
  if d.isVarlen then chSeq d init (ax0 d i) else ax1 d i

/-- The chunk of `BT` tokens program `i` works on. -/
def chunkI (d : Inst) (init : Mem) (i : Nat) : Nat :=
  if d.isVarlen then chChunk d init (ax0 d i) else ax0 d i

/-- In a packed launch, program `i`'s sequence is the one `chunk_indices` names for its chunk. -/
theorem seqI_true {d : Inst} (h : d.isVarlen = true) (init : Mem) (i : Nat) :
    seqI d init i = chSeq d init (ax0 d i) := by simp [seqI, h]

/-- In a padded launch, program `i`'s sequence is its batch index `ax1`. -/
theorem seqI_false {d : Inst} (h : d.isVarlen = false) (init : Mem) (i : Nat) :
    seqI d init i = ax1 d i := by simp [seqI, h]

/-- In a packed launch, program `i`'s chunk is the one `chunk_indices` names. -/
theorem chunkI_true {d : Inst} (h : d.isVarlen = true) (init : Mem) (i : Nat) :
    chunkI d init i = chChunk d init (ax0 d i) := by simp [chunkI, h]

/-- In a padded launch, program `i`'s chunk is its grid axis 0. -/
theorem chunkI_false {d : Inst} (h : d.isVarlen = false) (init : Mem) (i : Nat) :
    chunkI d init i = ax0 d i := by simp [chunkI, h]

/-- The program's sequence's first flat token (`cu_seqlens[n]`, padded `n · T`). -/
def bosI (d : Inst) (init : Mem) (i : Nat) : Nat := bosAt d init (seqI d init i)

/-- The program's sequence's length. -/
def lenI (d : Inst) (init : Mem) (i : Nat) : Nat := lenAt d init (seqI d init i)

/-- The program's sequence's offset. -/
def offI (d : Inst) (init : Mem) (i : Nat) : Int := offAt d init (seqI d init i)

/-- Lane `l`'s token index inside the program's sequence. -/
def locI (d : Inst) (init : Mem) (i : Nat) (l : Nat) : Nat := chunkI d init i * d.BT + l

/-- Lane `l`'s flat token. -/
def tokI (d : Inst) (init : Mem) (i : Nat) (l : Nat) : Nat := bosI d init i + locI d init i l

/-- Lane `l`'s table position. -/
def posI (d : Inst) (init : Mem) (i : Nat) (l : Nat) : Int := (locI d init i l : Int) + offI d init i

/-- Lane `l` is enabled: its token is in its sequence, its position is not negative and is in the
tables. -/
def laneOn (d : Inst) (init : Mem) (i : Nat) (l : Nat) : Prop :=
  (locI d init i l : Int) < (lenI d init i : Int) ∧
    0 ≤ posI d init i l ∧ posI d init i l < (d.TR : Int)

/-! ## Footprints -/

/-- What a program may read: the element sets of the launch's inputs. -/
def R (d : Inst) (_init : Mem) (_i : Nat) : Set Int :=
  d.x.elems (xElems d) ∪ d.cos.elems (cosElems d) ∪ d.sin.elems (sinElems d) ∪
    (if d.isVarlen then d.cu.elems (cuElems d) ∪ d.ci.elems (ciElems d) else ∅) ∪
    (if d.offT then d.offs.elems (offsElems d) else ∅)

/-- What a program may write: the rotated channels `c < 2 R` of its head of its on lanes. -/
def W (d : Inst) (init : Mem) (i : Nat) : Set Int :=
  d.y.elems {k | ∃ l c, l < d.BT ∧ c < 2 * d.R ∧ laneOn d init i l ∧
    k = tokIdx d (tokI d init i l) (ax2 d i) c}

/-- The `bfloat16` element `i` of a buffer in memory `m` (`0` where absent; the launch reads only
present elements). -/
def rval (m : Mem) (p : Buf .bf16) (i : Nat) : BF16 :=
  match m.read .bf16 (p.ptr (i : Int)).addr with
  | some v => v
  | none => FloatV.ofPat 0

/-- `x[b, l, h, c]`, `cos[p, k]`, `sin[p, k]` of the initial memory. -/
def xF (d : Inst) (init : Mem) (b l h c : Nat) : BF16 := rval init d.x (xIdx d b l h c)
def cosF (d : Inst) (init : Mem) (p k : Nat) : BF16 := rval init d.cos (cosIdx d p k)
def sinF (d : Inst) (init : Mem) (p k : Nat) : BF16 := rval init d.sin (sinIdx d p k)

/-- Rotated channel `c` of flat token `t`, head `h`, at table position `pos`: the final `y` holds
a finite `bfloat16` within the generated `tol` of the generated `ref` of the initial values. -/
def CellDone (d : Inst) (init fin : Mem) (t h c pos : Nat) : Prop :=
  ∃ v : BF16, fin.read .bf16 (d.y.ptr (tokIdx d t h c)).addr = some v ∧ v.isFinite = true ∧
    |v.toReal - ref d (xF d init) (cosF d init) (sinF d init) t h c pos| ≤
      tol d (xF d init) (cosF d init) (sinF d init) t h c pos

/-- What a program leaves: each rotated channel of its head of its on lanes is `CellDone`
at the lane's position. -/
def Q (d : Inst) (init : Mem) (i : Nat) (m : Mem) : Prop :=
  ∀ l c, l < d.BT → c < 2 * d.R → laneOn d init i l →
    CellDone d init m (tokI d init i l) (ax2 d i) c (posI d init i l).toNat

end Claims.RotaryVarlen
