import Claim
import TVA.Proof

/-!
# `kv_indices_i32`: shared definitions

The launch, the footprints of one program of the grid, and the postcondition of one program.
-/

namespace Claims.KvIndices

open TVA

/-! ## The launch -/

/-- The grid has one program per request. -/
theorem launch_size (d : Inst) : (launch d).size = d.bs := Launch.size_grid1 _ _ _

/-- Program `i` of the grid has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch is valid: fewer than `2^31` programs, block shape `[512]`. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-! ## The values the proof reads from memory

The claim's `Pre` hands out values by an existential; the proof reads them from `init`
(`pickL` ...), which are the same values on every element a program touches. -/

/-- The integer value of an `int64` or `int32` element (`0` for any other dtype). -/
def ivOf {dt : DType} (x : dt.Val) : Int :=
  match dt, x with
  | .i64, y => y.toInt
  | .i32, y => y.toInt
  | _, _ => 0

/-- `ivOf` is the generated reader of each dtype parameter. -/
theorem dPInt_eq {dt : DType} (x : dt.Val) : dPInt x = ivOf x := by
  cases dt <;> rfl
theorem dLInt_eq {dt : DType} (x : dt.Val) : dLInt x = ivOf x := by
  cases dt <;> rfl
theorem dSInt_eq {dt : DType} (x : dt.Val) : dSInt x = ivOf x := by
  cases dt <;> rfl

/-- `req_pool_indices[i]` as memory holds it. -/
def pickP (d : Inst) (init : Mem) (i : Nat) : d.dP.Val :=
  (init.read d.dP (d.req_pool_indices.ptr (i : Int)).addr).getD (d.dP.ofBits 0)
/-- `seq_lens[i]` as memory holds it. -/
def pickL (d : Inst) (init : Mem) (i : Nat) : d.dL.Val :=
  (init.read d.dL (d.seq_lens.ptr (i : Int)).addr).getD (d.dL.ofBits 0)
/-- `kv_start_idx[i]` as memory holds it. -/
def pickS (d : Inst) (init : Mem) (i : Nat) : d.dS.Val :=
  (init.read d.dS (d.kv_start_idx.ptr (i : Int)).addr).getD (d.dS.ofBits 0)
/-- `kv_indptr[i]` as memory holds it. -/
def pickK (d : Inst) (init : Mem) (i : Nat) : I32 :=
  (init.read .i32 (d.kv_indptr.ptr (i : Int)).addr).getD 0

/-- Request `b`'s row of the table, from `init`. -/
def rpiI (d : Inst) (init : Mem) (b : Nat) : Int := rpi d (pickP d init) b
/-- Request `b`'s length, from `init`. -/
def slenI (d : Inst) (init : Mem) (b : Nat) : Int := slen d (pickL d init) b
/-- Request `b`'s output offset, from `init`. -/
def indI (d : Inst) (init : Mem) (b : Nat) : Int := ind d (pickK d init) b
/-- Request `b`'s first position, from `init`. -/
def sidxI (d : Inst) (init : Mem) (b : Nat) : Int := sidx d (pickS d init) b

/-! ## What `Pre` gives -/

theorem pre_rt {d : Inst} {init : Mem} (h : Pre d init) : d.req_to_token.Valid init := h.1
theorem pre_rp {d : Inst} {init : Mem} (h : Pre d init) : d.req_pool_indices.Valid init := h.2.1
theorem pre_sl {d : Inst} {init : Mem} (h : Pre d init) : d.seq_lens.Valid init := h.2.2.1
theorem pre_kp {d : Inst} {init : Mem} (h : Pre d init) : d.kv_indptr.Valid init := h.2.2.2.1
theorem pre_st {d : Inst} {init : Mem} (h : Pre d init) :
    d.hasStart = true → d.kv_start_idx.Valid init := h.2.2.2.2.1
theorem pre_ko {d : Inst} {init : Mem} (h : Pre d init) : d.kv_indices.Valid init :=
  h.2.2.2.2.2.1

/-- The picks are the values `Pre` reads. -/
theorem pre_picks {d : Inst} {init : Mem} (h : Pre d init) :
    Assumes d (pickL d init) (pickS d init) (pickP d init) (pickK d init) := by
  obtain ⟨-, -, -, -, -, -, sl, ks, rp, kp, hsl, hks, hrp, hkp, ha⟩ := h
  have e1 : ∀ b, b < d.bs → pickL d init b = sl b := fun b hb => by
    have h := hsl b hb
    simp only [pickL, seq_lensIdx] at h ⊢
    rw [h, Option.getD_some]
  have e3 : ∀ b, b < d.bs → pickP d init b = rp b := fun b hb => by
    have h := hrp b hb
    simp only [pickP, req_pool_indicesIdx] at h ⊢
    rw [h, Option.getD_some]
  have e4 : ∀ b, b < d.bs + 1 → pickK d init b = kp b := fun b hb => by
    have h := hkp b hb
    simp only [pickK, kv_indptrIdx] at h ⊢
    rw [h, Option.getD_some]
  have e2 : ∀ b, b < d.bs → d.hasStart = true → pickS d init b = ks b := fun b hb hs => by
    have h := hks hs b hb
    simp only [pickS, kv_start_idxIdx] at h ⊢
    rw [h, Option.getD_some]
  refine ⟨fun b hb => ?_, fun b hb => ?_, fun b hb => ?_, fun b hb => ?_⟩
  · have := ha.req_ok b hb
    simp only [slen, rpi, sidx, e1 b hb, e3 b hb] at this ⊢
    by_cases hs : d.hasStart = true
    · simp only [e2 b hb hs] at this ⊢; exact this
    · simp only [hs, if_false] at this ⊢; exact this
  · have := ha.ctx_ok b hb
    simp only [slen, sidx, e1 b hb] at this ⊢
    by_cases hs : d.hasStart = true
    · simp only [e2 b hb hs] at this ⊢; exact this
    · simp only [hs, if_false] at this ⊢; exact this
  · have := ha.indptr b hb
    simp only [ind, slen, e1 b hb, e4 b (by omega), e4 (b + 1) (by omega)] at this ⊢
    exact this
  · have := ha.ind_range b hb
    simp only [ind, e4 b hb] at this ⊢
    exact this

theorem rplen {d : Inst} (hd : d.ok) : d.bs ≤ d.req_pool_indices.len := by
  rcases Nat.eq_zero_or_pos d.bs with h | h
  · omega
  · have := hd.req_pool_indices_fits (d.bs - 1) (by omega)
    simp only [req_pool_indicesIdx] at this; omega
theorem llen {d : Inst} (hd : d.ok) : d.bs ≤ d.seq_lens.len := by
  rcases Nat.eq_zero_or_pos d.bs with h | h
  · omega
  · have := hd.seq_lens_fits (d.bs - 1) (by omega)
    simp only [seq_lensIdx] at this; omega
theorem plen {d : Inst} (hd : d.ok) : d.bs + 1 ≤ d.kv_indptr.len := by
  have := hd.kv_indptr_fits d.bs (by omega)
  simp only [kv_indptrIdx] at this; omega
theorem stlen {d : Inst} (hd : d.ok) (hs : d.hasStart = true) : d.bs ≤ d.kv_start_idx.len := by
  rcases Nat.eq_zero_or_pos d.bs with h | h
  · omega
  · have := hd.kv_start_idx_fits hs (d.bs - 1) (by omega)
    simp only [kv_start_idxIdx] at this; omega

/-- Request `b`'s facts: nonnegative length and start, the table window inside the table's view. -/
theorem req_tab {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    (0 ≤ slenI d init b ∧ slenI d init b + 511 < 2 ^ 31 ∧ 0 ≤ sidxI d init b ∧
      sidxI d init b < 2 ^ 31) ∧
    ∀ j : Nat, (j : Int) < slenI d init b →
      0 ≤ rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int) ∧
      rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int) < (d.table_len : Int) := by
  have h := (pre_picks hpre).req_ok b hb
  simp only [slenI, rpiI, sidxI]
  obtain ⟨⟨⟨⟨a1, a2⟩, a3⟩, a4⟩, a5⟩ := h
  refine ⟨⟨a1, ?_, a3, ?_⟩, fun j hj => ?_⟩
  · have : ((2 ^ 31 : ℕ) : ℤ) = 2 ^ 31 := by norm_num
    rw [this] at a2; exact a2
  · have : ((2 ^ 31 : ℕ) : ℤ) = 2 ^ 31 := by norm_num
    rw [this] at a4; exact a4
  · have := a5 j (by omega)
    exact this

/-- Request `b`'s window, as the old shape: inside the table's storage. -/
theorem req_ok {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    0 ≤ slenI d init b ∧ slenI d init b + 511 < 2 ^ 31 ∧ 0 ≤ sidxI d init b ∧
      sidxI d init b < 2 ^ 31 ∧
    ∀ j : Nat, (j : Int) < slenI d init b →
      0 ≤ rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int) ∧
      rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int) < (d.req_to_token.len : Int) := by
  obtain ⟨⟨a1, a2, a3, a4⟩, a5⟩ := req_tab hd hpre hb
  refine ⟨a1, a2, a3, a4, fun j hj => ?_⟩
  obtain ⟨h1, h2⟩ := a5 j hj
  refine ⟨h1, ?_⟩
  have hfit := hd.req_to_token_fits (Int.toNat (rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int))) (by omega)
  simp only [req_to_tokenIdx] at hfit
  have : ((Int.toNat (rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int)) : Nat) : Int)
      = rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int) := Int.toNat_of_nonneg h1
  omega

/-- A request's length and start are context lengths. -/
theorem ctx_ok {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    slenI d init b ≤ 2 ^ 22 ∧ sidxI d init b ≤ 2 ^ 22 := by
  have h := (pre_picks hpre).ctx_ok b hb
  simp only [slenI, sidxI]
  have e : ((2 ^ 22 : ℕ) : ℤ) = 2 ^ 22 := by norm_num
  rw [e] at h
  refine ⟨le_trans h.1 ?_, h.2⟩
  have := hd.maxLen_le
  exact_mod_cast this

/-- `kv_indptr` holds the running sums. -/
theorem ind_step {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    indI d init (b + 1) = indI d init b + slenI d init b := (pre_picks hpre).indptr b hb

/-- `kv_indptr` is nonnegative and within the output's `kv_total` elements. -/
theorem ind_tot {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b ≤ d.bs) :
    0 ≤ indI d init b ∧ indI d init b ≤ (d.kv_total : Int) := (pre_picks hpre).ind_range b (by omega)

/-- `kv_indptr` is nonnegative and within the output's storage. -/
theorem ind_rng {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b ≤ d.bs) :
    0 ≤ indI d init b ∧ indI d init b ≤ (d.kv_indices.len : Int) := by
  obtain ⟨h0, h1⟩ := ind_tot hd hpre hb
  refine ⟨h0, ?_⟩
  rcases Nat.eq_zero_or_pos d.kv_total with h | h
  · have : (d.kv_total : Int) = 0 := by exact_mod_cast h
    omega
  · have := hd.kv_indices_fits (d.kv_total - 1) (by omega)
    simp only [kv_indicesIdx] at this
    omega

/-- Two views of different buffers, inside bigger views that are disjoint, are disjoint. -/
theorem elems_disjoint_view {d' d'' : DType} (b : Buf d') (c : Buf d'') {S' T' : Set Nat}
    (h : Disjoint (b.elems S') (c.elems T')) {S T : Set Nat} (hS : ∀ k ∈ S, k ∈ S')
    (hT : ∀ k ∈ T, k ∈ T') : Disjoint (b.elems S) (c.elems T) :=
  h.mono (b.elems_mono hS) (c.elems_mono hT)

/-! ## The footprints -/

/-- The elements of `kv_indices` program `b` writes: its request's positions. -/
def outElems (d : Inst) (init : Mem) (b : Nat) : Set Nat :=
  {j | ∃ p : Nat, (p : Int) < slenI d init b ∧ (j : Int) = indI d init b + (p : Int)}

/-- The elements of `req_to_token` program `b` reads: its request's window. -/
def tabElems (d : Inst) (init : Mem) (b : Nat) : Set Nat :=
  {j | ∃ p : Nat, (p : Int) < slenI d init b ∧
    (j : Int) = rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (p : Int)}

/-- The read footprint of program `b`. -/
def R (d : Inst) (init : Mem) (b : Nat) : Set Int :=
  d.req_pool_indices.elems {b} ∪ d.kv_indptr.elems {b} ∪ d.seq_lens.elems {b} ∪
    (if d.hasStart = true then d.kv_start_idx.elems {b} else ∅) ∪
    d.req_to_token.elems (tabElems d init b)

/-- The write footprint of program `b`. -/
def W (d : Inst) (init : Mem) (b : Nat) : Set Int :=
  d.kv_indices.elems (outElems d init b)

/-- What program `b` leaves: each of its elements of `kv_indices` holds the value the table had. -/
def Q (d : Inst) (init : Mem) (b : Nat) (m : Mem) : Prop :=
  ∀ j : Nat, (j : Int) < slenI d init b →
    m.read .i32 (d.kv_indices.ptr (indI d init b + (j : Int))).addr =
      init.read .i32
        (d.req_to_token.ptr
          (rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int))).addr

/-- The part of `Q` covered by the first `t` trips of the loop. -/
def Qpart (d : Inst) (init : Mem) (b : Nat) (t : Nat) (m : Mem) : Prop :=
  ∀ j : Nat, (j : Int) < slenI d init b → (j : Int) < (t : Int) * 512 →
    m.read .i32 (d.kv_indices.ptr (indI d init b + (j : Int))).addr =
      init.read .i32
        (d.req_to_token.ptr
          (rpiI d init b * (d.max_context_len : Int) + sidxI d init b + (j : Int))).addr

/-- The elements of `kv_indices` trip `t` writes. -/
def tripElems (d : Inst) (init : Mem) (b : Nat) (t : Nat) : Set Nat :=
  {j | ∃ l : Nat, l < 512 ∧ (t : Int) * 512 + (l : Int) < slenI d init b ∧
    (j : Int) = indI d init b + (t : Int) * 512 + (l : Int)}

end Claims.KvIndices
