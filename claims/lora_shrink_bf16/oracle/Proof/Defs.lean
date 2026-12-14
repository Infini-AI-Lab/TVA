import Claim
import Proof.Row
import TVA.Proof

/-!
# `lora_shrink_bf16`: the definitions of the proof

* the program of the launch: its adapter group, slice, part of `K` and tile of the output, from
  the program number (`pidSk`, `pidM`, `pidN`, `Active`, `Tgt`);
* the shared cells (the output elements) and the footprints of the programs;
* what one program leaves in the log of its atomic additions (`Q`);
* the facts about one program's operand (`PartOk`).
-/

namespace Claims.LoraShrink.Row

open TVA

/-- The configuration of the model's `tl.dot` (source lines 152, 166, 177): `bfloat16` operands
into a `float32` accumulator, no `input_precision` (Triton's default `tf32`, which it ignores for
16-bit operands) and no `max_num_imprecise_acc` (`0`). -/
abbrev dotCfg : DotCfg :=
  { a := .bf16, b := .bf16, acc := .f32, precision := .tf32, maxImpreciseAcc := 0 }

open TVA


/-- The weights' buffer of slice `s`: the single weight tensor with one slice, member `s` of the
family with several. -/
def wbuf (d : Inst) (s : Nat) : Buf .bf16 := if d.S = 1 then d.lora1 else d.lora s

/-- The elements of the weights of slice `s` (the tensor's view). -/
def wElems (d : Inst) (s : Nat) : Set Nat := if d.S = 1 then lora1Elems d else loraElems d s

/-- The element of the output for slice `s`, token `t`, rank column `j`. -/
abbrev outAt (d : Inst) (s t j : Nat) : Nat := outIdx d s t j

/-! ## The conditions, in the form the walk uses

Facts derived from the generated `Inst.ok` (the same names the walk reads; each is a statement
about the claim's own fields). -/

theorem _root_.Claims.LoraShrink.Inst.ok.inp_len {d : Inst} (hd : d.ok) {t k : Nat} (ht : t < d.M)
    (hk : k < d.K) : t * d.K + k < d.inp.len := hd.inp_fits t k ht hk

/-- Slice `s`'s weights hold `[maxL, R, K]`. -/
theorem _root_.Claims.LoraShrink.Inst.ok.lora_len {d : Inst} (hd : d.ok) {s l j k : Nat}
    (hs : s < d.S) (hl : l < d.maxL) (hj : j < d.R) (hk : k < d.K) :
    l * (d.R * d.K) + j * d.K + k < (wbuf d s).len := by
  unfold wbuf
  split_ifs with h1
  · exact hd.lora1_fits h1 l j k hl hj hk
  · exact hd.lora_fits s l j k hs (by have := hd.S_pos; omega) hl hj hk

theorem _root_.Claims.LoraShrink.Inst.ok.tab_len {d : Inst} (hd : d.ok) (h : 1 < d.S) {s : Nat}
    (hs : s < d.S) : s < d.tab.len := hd.tab_fits (by omega) s hs

theorem _root_.Claims.LoraShrink.Inst.ok.out_len {d : Inst} (hd : d.ok) {s t j : Nat}
    (hs : s < d.S) (ht : t < d.M) (hj : j < d.R) : outAt d s t j < d.out.len :=
  hd.out_fits s t j hs ht hj

theorem _root_.Claims.LoraShrink.Inst.ok.tid_len {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.M) :
    p < d.tIdxBuf.len := hd.tIdxBuf_fits p hp

theorem _root_.Claims.LoraShrink.Inst.ok.cnt_len {d : Inst} (hd : d.ok) {g : Nat} (hg : g < d.G) :
    g < d.cntBuf.len := hd.cntBuf_fits g hg

theorem _root_.Claims.LoraShrink.Inst.ok.start_len {d : Inst} (hd : d.ok) {g : Nat} (hg : g < d.G) :
    g < d.startBuf.len := hd.startBuf_fits g hg

theorem _root_.Claims.LoraShrink.Inst.ok.id_len {d : Inst} (hd : d.ok) {g : Nat} (hg : g < d.G) :
    g < d.idBuf.len := hd.idBuf_fits g hg

/-- The configuration of a covered instance: `BLOCK_K` and `SPLIT_K` are the host's. -/
theorem _root_.Claims.LoraShrink.Inst.ok.bk_eq {d : Inst} (hd : d.ok) : d.BLOCK_K = bk d := by
  unfold bk
  by_cases h : d.M < 128
  · rw [if_pos h]; exact (hd.cfg.1 h).1
  · rw [if_neg h]; exact (hd.cfg.2 (by omega)).1

theorem _root_.Claims.LoraShrink.Inst.ok.sk_eq {d : Inst} (hd : d.ok) : d.SPLIT_K = sk d := by
  unfold sk
  by_cases h : d.M < 128
  · rw [if_pos h]; exact (hd.cfg.1 h).2
  · rw [if_neg h]; exact (hd.cfg.2 (by omega)).2

theorem _root_.Claims.LoraShrink.Inst.ok.even_eq {d : Inst} (hd : d.ok) : d.EVEN_K = evenK d := by
  unfold evenK
  rw [← hd.bk_eq, ← hd.sk_eq]
  by_cases h : d.K % (d.BLOCK_K * d.SPLIT_K) = 0
  · simp only [h, decide_true]; exact hd.even.2 h
  · simp only [h, decide_false]
    cases e : d.EVEN_K
    · rfl
    · exact absurd (hd.even.1 e) h


theorem _root_.Claims.LoraShrink.Inst.ok.grid_eq {d : Inst} (hd : d.ok) :
    (d.SPLIT_K * ((d.M + d.BLOCK_M - 1) / d.BLOCK_M)) * ((d.R + d.BLOCK_N - 1) / d.BLOCK_N) = grid0 d := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := hd.tile
  rw [h1, h2, hd.sk_eq]; rfl

/-- The grid's axis 0 is below `2^31`. -/
theorem _root_.Claims.LoraShrink.Inst.ok.grid0_lt {d : Inst} (hd : d.ok) : grid0 d < 2 ^ 31 := by
  have := hd.grid_x; rwa [hd.grid_eq] at this

theorem _root_.Claims.LoraShrink.Inst.ok.S_lt {d : Inst} (hd : d.ok) : d.S < 2 ^ 16 := hd.grid_y

theorem _root_.Claims.LoraShrink.Inst.ok.G_lt {d : Inst} (hd : d.ok) : d.G < 2 ^ 16 := hd.grid_z

/-- Fewer than `2^31` programs. -/
theorem _root_.Claims.LoraShrink.Inst.ok.grid_size0 {d : Inst} (hd : d.ok) :
    grid0 d * d.S * d.G < 2 ^ 31 := by
  have := hd.grid_size; rwa [hd.grid_eq] at this


theorem _root_.Claims.LoraShrink.Inst.ok.tid_range0 {d : Inst} (hd : d.ok) {g : Nat} (hg : g < d.n)
    {p : Nat} (h1 : d.groupStart g ≤ p) (h2 : p < d.groupStart g + d.groupCnt g) :
    p < d.M ∧ d.tIdx p < d.M ∧ d.adapter (d.tIdx p) = d.groupId g := by
  obtain ⟨⟨a, b⟩, c⟩ := hd.tid_range g hg p h1 h2
  exact ⟨a, b, c⟩

theorem _root_.Claims.LoraShrink.Inst.ok.cnt_def0 {d : Inst} (hd : d.ok) {g : Nat} (hg : g < d.n) :
    d.groupCnt g = ((Finset.range d.M).filter (fun t => d.adapter t = d.groupId g)).card := by
  rw [hd.cnt_def g hg]; simp


theorem _root_.Claims.LoraShrink.Inst.ok.sc_fin0 {d : Inst} (hd : d.ok) :
    d.scaling.isFinite = true ∧ (scaling32 d).isFinite = true :=
  ⟨hd.sc_fin.1.1, hd.sc_fin.1.2.1⟩

theorem _root_.Claims.LoraShrink.Inst.ok.out_wrap0 {d : Inst} (hd : d.ok) :
    (d.M - 1) * d.R < 2 ^ 31 := by
  have h := hd.out_wrap
  rcases Nat.eq_zero_or_pos d.M with h0 | h0
  · simp [h0]
  · have h0' : 1 ≤ d.M := h0
    zify [h0']
    simpa using h

theorem _root_.Claims.LoraShrink.Inst.ok.slice_wrap0 {d : Inst} (hd : d.ok) (h1 : 1 < d.S) :
    (d.S - 1) * (d.M * d.R) < 2 ^ 31 := by
  have h := hd.slice_wrap h1
  have h1' : 1 ≤ d.S := by omega
  zify [h1']
  simpa using h

theorem _root_.Claims.LoraShrink.Inst.ok.lora_wrap0 {d : Inst} (hd : d.ok) {t : Nat} (ht : t < d.M)
    (h0 : 0 ≤ d.adapter t) : d.adapter t * ((d.R * d.K : Nat) : Int) < 2 ^ 31 := by
  simpa using hd.lora_wrap t ht h0


theorem _root_.Claims.LoraShrink.Inst.ok.grp_inj0 {d : Inst} (hd : d.ok) {g h : Nat} (hg : g < d.n)
    (hh : h < d.n) (he : d.groupId g = d.groupId h) : g = h := hd.grp_inj g hg h hh he

theorem _root_.Claims.LoraShrink.Inst.ok.grp_incr0 {d : Inst} (hd : d.ok) {g h : Nat} (hhg : h < g)
    (hg : g < d.n) : d.groupId h < d.groupId g := hd.grp_incr g hg h (by omega) hhg

theorem _root_.Claims.LoraShrink.Inst.ok.tid_inj0 {d : Inst} (hd : d.ok) {p q : Nat} (hp : p < d.M)
    (hq : q < d.M) (h : d.tIdx p = d.tIdx q) : p = q := hd.tid_inj p hp q hq h


/-! ## The inputs, in the form the walk uses -/

theorem I32_ext {v w : I32} (h : v.toInt = w.toInt) : v = w := by
  obtain ⟨a⟩ := v
  obtain ⟨b⟩ := w
  simp only [IntV.toInt, if_true] at h
  congr
  exact BitVec.toInt_inj.mp h

theorem I32_eq_ofNat {v : I32} {n : Nat} (hn : n < 2 ^ 31) (h : v.toInt = (n : Int)) :
    v = IntV.ofNat n := I32_ext (by rw [h, IntV.I32.toInt_ofNat hn])

theorem _root_.Claims.LoraShrink.Pre.inpV {d : Inst} {init : Mem} (h : Pre d init) :
    d.inp.Valid init := h.1

theorem _root_.Claims.LoraShrink.Pre.wV {d : Inst} {init : Mem} (h : Pre d init) :
    ∀ s, s < d.S → (wbuf d s).Valid init := by
  intro s hs
  unfold wbuf
  split_ifs with h1
  · exact h.2.1 h1
  · exact h.2.2.2.2.2.2.2.2.1 s hs (by omega)

theorem _root_.Claims.LoraShrink.Pre.outV {d : Inst} {init : Mem} (h : Pre d init) :
    d.out.Valid init := h.2.2.2.1

theorem _root_.Claims.LoraShrink.Pre.tidV {d : Inst} {init : Mem} (h : Pre d init) :
    d.tIdxBuf.Valid init := h.2.2.2.2.1

theorem _root_.Claims.LoraShrink.Pre.cntV {d : Inst} {init : Mem} (h : Pre d init) :
    d.cntBuf.Valid init := h.2.2.2.2.2.1

theorem _root_.Claims.LoraShrink.Pre.startV {d : Inst} {init : Mem} (h : Pre d init) :
    d.startBuf.Valid init := h.2.2.2.2.2.2.1

theorem _root_.Claims.LoraShrink.Pre.idV {d : Inst} {init : Mem} (h : Pre d init) :
    d.idBuf.Valid init := h.2.2.2.2.2.2.2.1

/-- With several slices, the table is valid and holds each slice's weight address. -/
theorem _root_.Claims.LoraShrink.Pre.tab {d : Inst} {init : Mem} (h : Pre d init) (h1 : 1 < d.S) :
    d.tab.Valid init ∧ ∀ s, s < d.S →
      init.read .u64 (d.tab.ptr s).addr = some (IntV.ofInt (d.lora s).base) :=
  ⟨h.2.2.1 (by omega), fun s hs => h.2.2.2.2.2.2.2.2.2.1 s hs (by omega) (by omega)⟩

/-- **The model of a covered instance** is the model with the configuration written out. -/
theorem model_eq {d : Inst} (hd : d.ok) : Claims.LoraShrink.model d = modelN d := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := hd.tile
  unfold Claims.LoraShrink.model modelN
  rw [h1, h2, h3, hd.bk_eq, hd.sk_eq, hd.even_eq]
  rfl

/-- **The launch of a covered instance** is the launch with the configuration written out. -/
theorem launch_eq {d : Inst} (hd : d.ok) : Claims.LoraShrink.launch d = launchN d := by
  obtain ⟨⟨h1, h2⟩, h3⟩ := hd.tile
  unfold Claims.LoraShrink.launch launchN Claims.LoraShrink.blockShapes
  rw [h1, h2, hd.bk_eq, hd.sk_eq]
  rfl

/-! ## The program number -/

/-- The number of rank tiles, `cdiv(R, 16)` (line 347). -/
def cn (d : Inst) : Nat := (d.R + 15) / 16

/-- The number of row tiles, `cdiv(M, 32)` (line 348). -/
def cm (d : Inst) : Nat := (d.M + 31) / 32

/-- The part of `K` of axis-0 program `x` (line 351). -/
def pidSk (d : Inst) (x : Nat) : Nat := x % sk d

/-- `pid_sk_m_n // SPLIT_K` (line 353). -/
def pidMN (d : Inst) (x : Nat) : Nat := x / sk d

/-- `group_id` of the grouped ordering (line 355). -/
def grp8 (d : Inst) (x : Nat) : Nat := pidMN d x / (8 * cn d)

/-- `first_pid_m` (line 356). -/
def fpm (d : Inst) (x : Nat) : Nat := grp8 d x * 8

/-- `group_size_m` (line 357). -/
def gsm (d : Inst) (x : Nat) : Nat := min (cm d - fpm d x) 8

/-- The row tile `pid_m` of axis-0 program `x` (line 360). -/
def pidM (d : Inst) (x : Nat) : Nat := fpm d x + (pidMN d x % (8 * cn d)) % gsm d x

/-- The rank tile `pid_n` of axis-0 program `x` (line 361). -/
def pidN (d : Inst) (x : Nat) : Nat := (pidMN d x % (8 * cn d)) / gsm d x

/-- Axis 0 of program number `i`. -/
def ax0 (d : Inst) (i : Nat) : Nat := i % grid0 d

/-- The slice of program number `i` (axis 1). -/
def slice (d : Inst) (i : Nat) : Nat := i / grid0 d % d.S

/-- The adapter group of program number `i` (axis 2). -/
def grpOf (d : Inst) (i : Nat) : Nat := i / (grid0 d * d.S)

/-- The part of `K` program `i` accumulates. -/
def part (d : Inst) (i : Nat) : Nat := pidSk d (ax0 d i)

/-- The row tile of program `i`. -/
def tileM (d : Inst) (i : Nat) : Nat := pidM d (ax0 d i)

/-- The rank tile of program `i`. -/
def tileN (d : Inst) (i : Nat) : Nat := pidN d (ax0 d i)

/-- `cta_m_len` of program `i`: its rows in the group, at most 32 (line 379). -/
def mlen (d : Inst) (i : Nat) : Nat := min 32 (cntAt d (grpOf d i) - tileM d i * 32)

/-- Program `i` does work: its group has an adapter (`lora_id ≠ -1`, line 367) and its row tile
starts inside the group (line 374). -/
def Active (d : Inst) (i : Nat) : Prop :=
  idAt d (grpOf d i) ≠ -1 ∧ tileM d i * 32 < cntAt d (grpOf d i)

/-- The token of row `m` of program `i`'s tile: entry `start + pid_m·32 + m` of the sorted token
indices. -/
def tokOf (d : Inst) (i m : Nat) : Nat := d.tIdx (startAt d (grpOf d i) + tileM d i * 32 + m)

/-- Program `i` adds into the output element `(s, t, j)`: it is active, `s` is its slice, `t` the
token of one of its rows and `j` one of its 16 columns. -/
def Tgt (d : Inst) (i s t j : Nat) : Prop :=
  Active d i ∧ s = slice d i ∧ (∃ m, m < mlen d i ∧ t = tokOf d i m) ∧
    16 * tileN d i ≤ j ∧ j < 16 * tileN d i + 16

/-! ## The shared cells and the footprints -/

/-- The byte address of output element `(s, t, j)`. -/
def cellAddr (d : Inst) (s t j : Nat) : Int := (d.out.ptr (outAt d s t j)).addr

/-- The shared cells: the elements of the output. -/
def Cells (d : Inst) : Set (DType × Int) :=
  {c | ∃ s t j, s < d.S ∧ t < d.M ∧ j < d.R ∧ c = (DType.f32, cellAddr d s t j)}

/-- The bytes every program reads: the elements of the tensors it loads from (the address table
only with several slices). -/
def Rall (d : Inst) : Set Int :=
  d.inp.elems (inpElems d) ∪ (⋃ s ∈ {s | s < d.S}, (wbuf d s).elems (wElems d s)) ∪
    {x | 2 ≤ d.S ∧ x ∈ d.tab.elems (tabElems d)} ∪
    d.tIdxBuf.elems (tIdxBufElems d) ∪ d.cntBuf.elems (cntBufElems d) ∪
    d.startBuf.elems (startBufElems d) ∪ d.idBuf.elems (idBufElems d)

/-! ## What one operand satisfies -/

/-- The kernel's `float32` `scaling`, as a rational. -/
def s32 (d : Inst) : ℚ := (scaling32 d).toRat

/-- The error of rounding one scaled part (`float32` multiplication by `scaling`): at most
`u·|s32|·(|partSum p| + errPart p) + η`. -/
def mulErr (d : Inst) (va vb : Nat → BF16) (p : Nat) : ℚ :=
  Format.binary32.u * |s32 d| * (|partSum d va vb p| + errPart d va vb p) + Format.binary32.eta

/-- The operand a program adds for part `p`: a finite `float32` within `|s32|·errPart + mulErr` of
`s32 · partSum p`, of magnitude at most `|s32|·(|partSum p| + errPart p) + mulErr`. -/
def PartOk (d : Inst) (va vb : Nat → BF16) (p : Nat) (v : F32) : Prop :=
  v.isFinite = true ∧
    |v.toRat - s32 d * partSum d va vb p| ≤ |s32 d| * errPart d va vb p + mulErr d va vb p ∧
    |v.toRat| ≤ |s32 d| * (|partSum d va vb p| + errPart d va vb p) + mulErr d va vb p

/-- The row-level hypotheses of the bound on output element `(s, t, j)`: token `t` has an adapter, the
`K` values of its row of `inputs` are `va` and of row `j` of its adapter's weights are `vb`, all
finite, and `dotMag` and the room hold. -/
def Dat (d : Inst) (init : Mem) (s t j : Nat) (va vb : Nat → BF16) : Prop :=
  0 ≤ d.adapter t ∧
  (∀ k, k < d.K → init.read .bf16 (d.inp.ptr (t * d.K + k)).addr = some (va k) ∧
    (va k).isFinite = true) ∧
  (∀ k, k < d.K → init.read .bf16
      ((wbuf d s).ptr ((d.adapter t).toNat * (d.R * d.K) + j * d.K + k)).addr = some (vb k) ∧
    (vb k).isFinite = true) ∧
  dotMag d va vb ≤ 2 ^ 120 ∧
  vMag d va vb + atomTol d va vb ≤ Format.binary32.maxVal

/-- The relation each logged atomic step on output element `(s, t, j)` satisfies, with its
operand: a `float32` addition of the operand, within `2^-23·|x + w| + 2^-124`. -/
abbrev AccE (d : Inst) (s t j : Nat) : AtomicStep → Option ℚ → Prop :=
  AccStep .f32 (cellAddr d s t j) FloatV.toRat (fun x : F32 => x.isFinite = true)
    (2 ^ (-23 : ℤ)) (2 ^ (-124 : ℤ)) Format.binary32.maxVal

/-- **What program `i` leaves.** Each step of its log is on an element it targets; and there are
operands `ops s t j` (the multiset of the operands it added to element `(s, t, j)`): none for an
element it does not target; for one it targets, the single value of a `float32` that is `PartOk`
for the program's part, whenever the data are `Dat`; and, whenever the data are `Dat`, its log is
paired with them by `AccE`. -/
def Q (d : Inst) (init : Mem) (i : Nat) (log : List AtomicStep) (_ : Mem) : Prop :=
  (∀ st ∈ log, ∃ s t j, Tgt d i s t j ∧ st.d = DType.f32 ∧ st.a = cellAddr d s t j) ∧
  ∃ ops : Nat → Nat → Nat → Multiset ℚ,
    (∀ s t j, s < d.S → t < d.M → j < d.R → ∀ va vb, Dat d init s t j va vb →
      Paired (AccE d s t j) log (ops s t j)) ∧
    (∀ s t j, ¬ Tgt d i s t j → ops s t j = 0) ∧
    (∀ s t j, Tgt d i s t j → ∃ v : F32, ops s t j = {v.toRat} ∧
      ∀ va vb, Dat d init s t j va vb → PartOk d va vb (part d i) v)

/-! ## The accumulator of one lane after some trips -/

/-- The lifted magnitude of the first `cpb · t` chunks of part `p`: what `t` trips of the loop
have accumulated (`partLift p` is the value at `t = stepsOf p`). -/
def pLift (d : Inst) (va vb : Nat → BF16) (p t : Nat) : ℚ :=
  ∑ q ∈ Finset.range (cpb d * t), ∑ k ∈ chunkK d p q,
    Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat

/-- **The loop invariant of one accumulator lane** after `t` trips (`t ≤ stepsOf p`): the lane is a
finite `float32` within `accErr` (the chunk-by-chunk bound) and within `DotLoop.bound` of the
step-by-step bound, of the exact sum of the first `cpb · t` chunks of part `p`. -/
def LaneInv (d : Inst) (va vb : Nat → BF16) (p t : Nat) (c : F32) : Prop :=
  c.isFinite = true ∧
    |c.toRat - pSum d va vb p (cpb d * t)| ≤ accErr d va vb p t ∧
    |c.toRat - pSum d va vb p (cpb d * t)| ≤ DotLoop.bound (rho d) (alpha d) t (pLift d va vb p t)

end Claims.LoraShrink.Row
