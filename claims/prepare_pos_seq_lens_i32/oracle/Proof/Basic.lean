import Claim
import TVA.Proof

/-!
# `prepare_pos_seq_lens_i32`: shared definitions

The launch, the footprints of each program, its postcondition, and small integer and pointer
facts. Program `r < N` serves request `r`; program `N` (the last) zeroes `seq_lens[N .. M)`.
-/

namespace Claims.PreparePosSeqLens

open TVA

/-! ## The launch -/

/-- The grid has `N + 1` programs. -/
theorem launch_size (d : Inst) : (launch d).size = d.N + 1 := Launch.size_grid1 _ _ _

/-- Program `i` of the grid has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) :
    ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < d.N + 1 := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- Every program sees `num_programs(0) = N + 1`. -/
theorem launch_grid (d : Inst) (i : Fin (launch d).size) :
    ((launch d).ctx i).grid 0 = d.N + 1 := by
  simp [Launch.ctx, launch, Launch.grid1]

/-- The launch is valid: fewer than `2^31` programs, block shape `[1024]`. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid := by
  exact Launch.valid_grid1 hd.grid_x hd.blocks

/-! ## Pointers and constants -/

/-- `b.ptr 0 + k` for an `int32` `k` of natural value is `b.ptr k`. -/
theorem ptr_zero_add {d : DType} (b : Buf d) (k : Nat) (hk : k < 2 ^ 31) :
    (b.ptr 0 + (IntV.ofNat k : I32)).addr = (b.ptr (k : Int)).addr := by
  simp [Buf.ptr, Ptr.offset, IntV.I32.toInt_ofNat hk]

/-- `b.ptr 0 + k` for a scalar integer `k` is `b.ptr k.toInt`. -/
theorem ptr_zero_addI {d : DType} {sg : Bool} {w : Nat} (b : Buf d) (k : IntV sg w) :
    b.ptr 0 + k = b.ptr k.toInt := by
  simp only [Ptr.add_int, Buf.ptr_offset, zero_add]

theorem toInt_0 : (IntV.ofInt 0 : I32).toInt = 0 :=
  IntV.toInt_ofInt (w := 32) (by norm_num) (IntV.I32.sfits (by norm_num) (by norm_num))

theorem toInt_1 : (1 : I32).toInt = 1 := by decide

theorem toInt_1024 : (IntV.ofNat 1024 : I32).toInt = 1024 := IntV.I32.toInt_ofNat (by norm_num)

theorem maxInt32 : IntV.maxInt true 32 = 2 ^ 31 - 1 := by norm_num [IntV.maxInt]

/-- `num_programs(0) - 1` is `N`. -/
theorem toInt_numReqs {N : Nat} (h : N + 1 < 2 ^ 31) :
    ((IntV.ofNat (N + 1) : I32) - (1 : I32)).toInt = (N : Int) := by
  have := IntV.I32.sub_nat (x := N + 1) (y := 1) (IntV.I32.toInt_ofNat h) toInt_1
    (by omega) (by norm_num; omega)
  simpa using this

/-! ## What the proof reads from the initial memory

The claim states its inputs through value functions; the proof works with the values read from
`init`. `PreF` is `Pre` unpacked into those terms. -/

/-- The `int32` value memory `m` holds at element `i` of `b`, as an `Int` (`0` when absent). -/
def rd32 (b : Buf .i32) (m : Mem) (i : Int) : Int :=
  match m.read .i32 (b.ptr i).addr with | some v => v.toInt | none => 0

/-- The `int64` value memory `m` holds at element `i` of `b`, as an `Int` (`0` when absent). -/
def rd64 (b : Buf .i64) (m : Mem) (i : Int) : Int :=
  match m.read .i64 (b.ptr i).addr with | some v => v.toInt | none => 0

/-- The value read at element `i` of an `int32` buffer is `rd32`. -/
theorem rd32_of_read {b : Buf .i32} {m : Mem} {i : Int} {v : I32}
    (h : m.read .i32 (b.ptr i).addr = some v) : rd32 b m i = v.toInt := by
  simp only [rd32, h]

/-- The value read at element `i` of an `int64` buffer is `rd64`. -/
theorem rd64_of_read {b : Buf .i64} {m : Mem} {i : Int} {v : I64}
    (h : m.read .i64 (b.ptr i).addr = some v) : rd64 b m i = v.toInt := by
  simp only [rd64, h]

/-- Request `r`'s state slot in `m`. -/
def slotM (d : Inst) (m : Mem) (r : Nat) : Int := rd64 d.idx_mapping m r

/-- Request `r`'s computed tokens in `m`. -/
def computedM (d : Inst) (m : Mem) (r : Nat) : Int := rd32 d.num_computed_tokens m (slotM d m r)

/-- Entry `r` of `query_start_loc` in `m`. -/
def qslM (d : Inst) (m : Mem) (r : Nat) : Int := rd32 d.query_start_loc m r

/-- Request `r`'s query length in `m`. -/
def qlenM (d : Inst) (m : Mem) (r : Nat) : Int := qslM d m (r + 1) - qslM d m r

/-- `Pre`, as facts about the values read from `init`. -/
structure PreF (d : Inst) (init : Mem) : Prop where
  Vp : d.pos.Valid init
  Vs : d.seq_lens.Valid init
  Vi : d.idx_mapping.Valid init
  Vq : d.query_start_loc.Valid init
  Vc : d.num_computed_tokens.Valid init
  q0 : 0 ≤ qslM d init 0
  mono : ∀ r, r < d.N → qslM d init r ≤ qslM d init (r + 1)
  qN : qslM d init d.N ≤ d.pos.len
  qT : qslM d init d.N ≤ d.T
  q22 : qslM d init d.N ≤ 2 ^ 22
  slot : ∀ r, r < d.N → 0 ≤ slotM d init r ∧ slotM d init r < d.num_computed_tokens.len
  slotC : ∀ r, r < d.N → slotM d init r < d.C
  ctx : ∀ r, r < d.N → 0 ≤ computedM d init r ∧ computedM d init r ≤ 2 ^ 22

/-- A storage that holds the elements below `n` is at least `n` long. -/
theorem le_len_of_fits {n len : Nat} (h : ∀ i, i < n → i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); omega

theorem idx_len {d : Inst} (hd : d.ok) : d.N ≤ d.idx_mapping.len :=
  le_len_of_fits hd.idx_mapping_fits
theorem qsl_len {d : Inst} (hd : d.ok) : d.N + 1 ≤ d.query_start_loc.len :=
  le_len_of_fits hd.query_start_loc_fits
theorem sl_len {d : Inst} (hd : d.ok) : max d.N d.M ≤ d.seq_lens.len :=
  le_len_of_fits hd.seq_lens_fits
theorem sl_N {d : Inst} (hd : d.ok) : d.N ≤ d.seq_lens.len := le_trans (le_max_left _ _) (sl_len hd)
theorem sl_M {d : Inst} (hd : d.ok) : d.M ≤ d.seq_lens.len := le_trans (le_max_right _ _) (sl_len hd)
theorem pos_len {d : Inst} (hd : d.ok) : d.T ≤ d.pos.len := le_len_of_fits hd.pos_fits
theorem nct_len {d : Inst} (hd : d.ok) : d.C ≤ d.num_computed_tokens.len :=
  le_len_of_fits hd.num_computed_tokens_fits

/-- The proof's facts follow from `Pre`. -/
theorem preF_of {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) : PreF d init := by
  obtain ⟨hVp, hVs, hVi, hVq, hVc, qf, idx, nct, hq, hi, hc, ha⟩ := hpre
  have hqs : ∀ r, r < d.N + 1 → qslM d init r = (qf r).toInt :=
    fun r hr => rd32_of_read (hq r hr)
  have hss : ∀ r, r < d.N → slotM d init r = (idx r).toInt :=
    fun r hr => rd64_of_read (hi r hr)
  have hsl : ∀ r, r < d.N → 0 ≤ slotM d init r ∧ slotM d init r < d.C := by
    intro r hr
    have := ha.slots r hr
    rw [hss r hr]; exact this
  have hcs : ∀ r, r < d.N → computedM d init r = (nct (Int.toNat (slotM d init r))).toInt := by
    intro r hr
    obtain ⟨hs0, hsC⟩ := hsl r hr
    have hsC' : Int.toNat (slotM d init r) < d.C := by omega
    have e : ((Int.toNat (slotM d init r) : Nat) : Int) = slotM d init r := Int.toNat_of_nonneg hs0
    have := rd32_of_read (hc _ hsC')
    simp only [computedM]
    rw [← e]
    exact this
  have hC := nct_len hd
  have hT := pos_len hd
  refine ⟨hVp, hVs, hVi, hVq, hVc, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hqs 0 (by omega)]; exact ha.qsl_start
  · intro r hr
    rw [hqs r (by omega), hqs (r + 1) (by omega)]; exact ha.qsl_mono r hr
  · rw [hqs d.N (by omega)]; have := ha.qsl_end.1; simp only [qsl] at this; omega
  · rw [hqs d.N (by omega)]; exact ha.qsl_end.1
  · rw [hqs d.N (by omega)]; have := ha.qsl_end.2; simp only [qsl] at this; push_cast at this; omega
  · intro r hr; have := hsl r hr; omega
  · intro r hr; exact (hsl r hr).2
  · intro r hr
    have := ha.computed_ok r hr
    simp only [computed, slot] at this
    rw [← hss r hr] at this
    rw [hcs r hr]; push_cast at this ⊢; exact this

/-- `query_start_loc` is nondecreasing on `[0, N]`. -/
theorem qsl_le {d : Inst} {init : Mem} (hpre : PreF d init) :
    ∀ a b, a ≤ b → b ≤ d.N → qslM d init a ≤ qslM d init b := by
  intro a b hab hb
  induction b with
  | zero => obtain rfl : a = 0 := by omega
            exact le_refl _
  | succ b ih =>
    rcases Nat.eq_or_lt_of_le hab with h | h
    · rw [h]
    · exact le_trans (ih (by omega) (by omega)) (hpre.mono b (by omega))

/-- A present read means present bytes. -/
theorem present_of_read {m : Mem} {d : DType} {a : Int} {v : d.Val} (h : m.read d a = some v) :
    ∀ x ∈ Mem.span d a, m x ≠ none := by
  have key : ∀ (n : Nat) (a : Int) (bs : _), m.readBytes a n = some bs →
      ∀ k : Nat, k < n → m (a + k) ≠ none := by
    intro n
    induction n with
    | zero => intro a bs _ k hk; omega
    | succ n ih =>
      intro a bs hbs k hk
      have hbs : (match m a, Mem.readBytes m (a + 1) n with
          | some b, some bs => some (b :: bs) | _, _ => none) = some bs := hbs
      cases hma : m a with
      | none => rw [hma] at hbs; simp at hbs
      | some b0 =>
        cases hrb : m.readBytes (a + 1) n with
        | none => rw [hma, hrb] at hbs; simp at hbs
        | some bs' =>
          rcases Nat.eq_zero_or_pos k with rfl | hk0
          · simp [hma]
          · have := ih (a + 1) bs' hrb (k - 1) (by omega)
            have e : a + 1 + ((k - 1 : Nat) : Int) = a + k := by
              have : ((k - 1 : Nat) : Int) = (k : Int) - 1 := by omega
              rw [this]; ring
            rwa [e] at this
  intro x hx
  simp only [Mem.read] at h
  split_ifs at h with hal
  · cases hrb : m.readBytes a d.bytes with
    | none => rw [hrb] at h; simp at h
    | some bs =>
      obtain ⟨hx1, hx2⟩ := hx
      have := key d.bytes a bs hrb (Int.toNat (x - a)) (by omega)
      have e : a + ((Int.toNat (x - a) : Nat) : Int) = x := by omega
      rwa [e] at this

/-! ## The footprints -/

/-- The elements of `pos` request `r` writes: its tokens. -/
def tokElems (d : Inst) (init : Mem) (r : Nat) : Set Nat :=
  {k | qslM d init r ≤ (k : Int) ∧ (k : Int) < qslM d init (r + 1)}

/-- The elements of `seq_lens` the last program writes: `N ≤ j < M`. -/
def padElems (d : Inst) : Set Nat := {j | d.N ≤ j ∧ j < d.M}

/-- The read footprint of program `i`: for a request, its entry of `idx_mapping`, its two entries
of `query_start_loc` and its slot of `num_computed_tokens`; nothing for the last program. -/
def R (d : Inst) (init : Mem) (i : Nat) : Set Int :=
  if i < d.N then
    d.idx_mapping.elems {i} ∪ d.query_start_loc.elems {i, i + 1} ∪
      d.num_computed_tokens.elems {j | (j : Int) = slotM d init i}
  else ∅

/-- The write footprint of program `i`: for a request, its entry of `seq_lens` and its tokens of
`pos`; for the last program, `seq_lens[N .. M)`. -/
def W (d : Inst) (init : Mem) (i : Nat) : Set Int :=
  if i < d.N then d.seq_lens.elems {i} ∪ d.pos.elems (tokElems d init i)
  else d.seq_lens.elems (padElems d)

/-- What request `r`'s program leaves: `seq_lens[r]` and its tokens of `pos`. -/
def QReq (d : Inst) (init : Mem) (r : Nat) (m : Mem) : Prop :=
  (∃ v : I32, m.read .i32 (d.seq_lens.ptr (r : Int)).addr = some v ∧
      v.toInt = computedM d init r + qlenM d init r) ∧
    ∀ j : Nat, (j : Int) < qlenM d init r → ∃ v : I64,
      m.read .i64 (d.pos.ptr (qslM d init r + (j : Int))).addr = some v ∧
      v.toInt = computedM d init r + (j : Int)

/-- What the last program leaves: `seq_lens[N .. M)` hold `0`. -/
def QPad (d : Inst) (m : Mem) : Prop :=
  ∀ r : Nat, d.N ≤ r → r < d.M → ∃ v : I32,
    m.read .i32 (d.seq_lens.ptr (r : Int)).addr = some v ∧ v.toInt = 0

/-- The postcondition of program `i`. -/
def Q (d : Inst) (init : Mem) (i : Nat) (m : Mem) : Prop :=
  if i < d.N then QReq d init i m else QPad d m

end Claims.PreparePosSeqLens
