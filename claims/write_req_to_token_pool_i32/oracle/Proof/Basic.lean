import Claim
import TVA.Proof

/-!
# `write_req_to_token_pool_i32`: shared definitions

The launch, windows of elements, the footprints of one program of the grid and its
post-condition, and the generated conditions turned into the facts the walk uses.
-/

namespace Claims.WriteReqToTokenPool

open TVA

/-! ## The launch -/

/-- The grid has one program per request. -/
theorem launch_size (d : Inst) : (launch d).size = d.bs := Launch.size_grid1 _ _ _

/-- Program `i` of the grid has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) :
    ((launch d).ctx i).pid 0 = (i : Nat) := by
  have hi : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch is valid: the generated `grid_x` and `blocks`. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-! ## Windows -/

/-- The window of `L` elements from element `a`: `a, …, a + L - 1`. -/
def win (a L : Int) : Set Nat := {e | ∃ o : Nat, (o : Int) < L ∧ (e : Int) = a + o}

/-- The elements of the window that trip `t` of a copy loop covers: offsets `t·512 … t·512 + 511`
below `L`. -/
def tripWin (a L : Int) (t : Nat) : Set Nat :=
  {e | ∃ l : Nat, l < 512 ∧ (t : Int) * 512 + l < L ∧ (e : Int) = a + ((t : Int) * 512 + l)}

theorem tripWin_sub (a L : Int) (t : Nat) : tripWin a L t ⊆ win a L := by
  rintro e ⟨l, -, hl, he⟩
  exact ⟨t * 512 + l, by push_cast; exact hl, by push_cast; exact he⟩

/-- Distinct trips cover disjoint elements. -/
theorem tripWin_disjoint {a L : Int} {t u : Nat} (htu : t ≠ u) :
    Disjoint (tripWin a L t) (tripWin a L u) := by
  rw [Set.disjoint_left]
  rintro e ⟨l, hl, -, he⟩ ⟨l', hl', -, he'⟩
  have h : (t : Int) * 512 + l = (u : Int) * 512 + l' := by linarith
  have hl1 : (l : Int) < 512 := by exact_mod_cast hl
  have hl2 : (l' : Int) < 512 := by exact_mod_cast hl'
  have hl3 : (0 : Int) ≤ l := by positivity
  have hl4 : (0 : Int) ≤ l' := by positivity
  rcases Nat.lt_or_gt_of_ne htu with h1 | h1
  · have : (t : Int) + 1 ≤ u := by exact_mod_cast h1
    nlinarith
  · have : (u : Int) + 1 ≤ t := by exact_mod_cast h1
    nlinarith

/-- A window of no elements is empty. -/
theorem win_empty {a L : Int} (h : L ≤ 0) : win a L = ∅ := by
  ext e
  simp only [win, Set.mem_ofPred_eq, Set.mem_empty_iff_false, iff_false]
  rintro ⟨o, ho, -⟩
  have : (0 : Int) ≤ o := by positivity
  linarith

/-- Two windows one after the other do not meet. -/
theorem win_disjoint_next (a p L : Int) : Disjoint (win a p) (win (a + p) L) := by
  rw [Set.disjoint_left]
  rintro e ⟨o, ho, he⟩ ⟨o', -, he'⟩
  have : (0 : Int) ≤ o' := by positivity
  linarith

/-- Two windows one after the other make the window of their total length. -/
theorem win_union_sub (a p L : Int) (hp : 0 ≤ p) (hL : 0 ≤ L) :
    win a p ∪ win (a + p) L ⊆ win a (p + L) := by
  rintro e (⟨o, ho, he⟩ | ⟨o', ho', he'⟩)
  · exact ⟨o, by linarith, he⟩
  · refine ⟨(p + o').toNat, ?_, ?_⟩
    · rw [Int.toNat_of_nonneg (by positivity)]; linarith
    · rw [Int.toNat_of_nonneg (by positivity)]; linarith

/-! ## Values read from the initial memory -/

/-- The signed value element `i` of an `int64` buffer holds in `m` (`0` when absent). -/
def valOf (m : Mem) (b : Buf .i64) (i : Nat) : Int :=
  match m.read .i64 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- The unsigned value element `i` of a `uint64` buffer holds in `m` (`0` when absent). -/
def uvalOf (m : Mem) (b : Buf .u64) (i : Nat) : Int :=
  match m.read .u64 (b.ptr (i : Int)).addr with
  | some x => x.toInt
  | none => 0

/-- Request `b`'s row of the table, `req_pool_indices[b]`. -/
def rpi (d : Inst) (m : Mem) (b : Nat) : Int := valOf m d.req_pool_indices b

/-- Request `b`'s prefix length, `prefix_lens[b]`. -/
def pre (d : Inst) (m : Mem) (b : Nat) : Int := valOf m d.prefix_lens b

/-- Request `b`'s length, `seq_lens[b]`. -/
def seq (d : Inst) (m : Mem) (b : Nat) : Int := valOf m d.seq_lens b

/-- Request `b`'s count of new locations, `extend_lens[b]`. -/
def elen (d : Inst) (m : Mem) (b : Nat) : Int := valOf m d.extend_lens b

/-- The sum of the first `b` entries of `extend_lens` as read from `m`. -/
def cumM (d : Inst) (m : Mem) (b : Nat) : Int := ∑ i ∈ Finset.range b, elen d m i

/-- The value of an `int64` element read from memory. -/
theorem valOf_of_read {m : Mem} {b : Buf .i64} {i : Nat} {v : I64}
    (h : m.read .i64 (b.ptr (i : Int)).addr = some v) : valOf m b i = v.toInt := by
  simp only [valOf, h]

/-- The value of a `uint64` element read from memory. -/
theorem uvalOf_of_read {m : Mem} {b : Buf .u64} {i : Nat} {v : U64}
    (h : m.read .u64 (b.ptr (i : Int)).addr = some v) : uvalOf m b i = v.toInt := by
  simp only [uvalOf, h]

/-! ## The footprints and the result of one program -/

/-- The table elements of the tensor `req_to_token`. -/
def tbl (d : Inst) : Set Int := d.req_to_token.elems (req_to_tokenElems d)

/-- The table elements program `b` writes: its row's positions `0 … seq_lens[b] - 1`. -/
def rowElems (d : Inst) (init : Mem) (b : Nat) : Set Nat :=
  win (rpi d init b * (d.max_context_len : Int)) (seq d init b)

/-- The read footprint of program `b`: its entries of the index buffers and of the prefix
pointers, `extend_lens[0 … b - 1]`, its prefix and its window of `out_cache_loc`. -/
def R (d : Inst) (init : Mem) (b : Nat) : Set Int :=
  d.req_pool_indices.elems {b} ∪ d.prefix_pointers.elems {b} ∪ d.prefix_lens.elems {b} ∪
    d.seq_lens.elems {b} ∪ d.extend_lens.elems {i | i < b} ∪
    (d.prefixT b).elems (win 0 (pre d init b)) ∪
    d.out_cache_loc.elems (win (cumM d init b) (seq d init b - pre d init b))

/-- The write footprint of program `b`. -/
def W (d : Inst) (init : Mem) (b : Nat) : Set Int := d.req_to_token.elems (rowElems d init b)

/-- `j` of a window copied from `S` at `s0` to the table at `t0`: the table element holds the
cast of the source element's initial value. -/
def Copied (d : Inst) (init m : Mem) (S : Buf .i64) (s0 t0 : Int) (o : Nat) : Prop :=
  ∃ v : I64, init.read .i64 (S.ptr (s0 + o)).addr = some v ∧
    m.read .i32 (d.req_to_token.ptr (t0 + o)).addr = some (IntV.cast v)

/-- What program `b` leaves: its row's prefix positions hold its prefix, the others its new
locations. -/
def Q (d : Inst) (init : Mem) (b : Nat) (m : Mem) : Prop :=
  (∀ o : Nat, (o : Int) < pre d init b →
      Copied d init m (d.prefixT b) 0 (rpi d init b * (d.max_context_len : Int)) o) ∧
    ∀ o : Nat, (o : Int) < seq d init b - pre d init b →
      Copied d init m d.out_cache_loc (cumM d init b)
        (rpi d init b * (d.max_context_len : Int) + pre d init b) o

/-! ## The generated conditions as facts -/

/-- The value functions of the generated `Pre`, read back through `valOf`. -/
theorem unpack {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∃ pl sl rp el : Nat → I64,
      (∀ i, i < d.bs → pre d init i = (pl i).toInt) ∧ (∀ i, i < d.bs → seq d init i = (sl i).toInt) ∧
      (∀ i, i < d.bs → rpi d init i = (rp i).toInt) ∧ (∀ i, i < d.bs → elen d init i = (el i).toInt) ∧
      Assumes d pl sl rp el := by
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, -, -, pl, sl, rp, el, h1, h2, h3, h4, hA⟩ := hpre
  exact ⟨pl, sl, rp, el, fun i hi => valOf_of_read (h1 i hi), fun i hi => valOf_of_read (h2 i hi),
    fun i hi => valOf_of_read (h3 i hi), fun i hi => valOf_of_read (h4 i hi), hA⟩

theorem pre_table_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.req_to_token.Valid init := by
  unfold Pre at hpre; exact hpre.1
theorem pre_rpi_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.req_pool_indices.Valid init := by
  unfold Pre at hpre; exact hpre.2.1
theorem pre_pp_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.prefix_pointers.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.1
theorem pre_pre_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.prefix_lens.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.1
theorem pre_seq_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.seq_lens.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.1
theorem pre_ext_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.extend_lens.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.1
theorem pre_out_valid {d : Inst} {init : Mem} (hpre : Pre d init) : d.out_cache_loc.Valid init := by
  unfold Pre at hpre; exact hpre.2.2.2.2.2.2.1

/-- Every request's lengths are in range, and a request that writes has a row of the table. -/
theorem req_facts {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    0 ≤ pre d init b ∧ pre d init b ≤ seq d init b ∧ seq d init b ≤ d.max_context_len ∧
      (0 < seq d init b → 0 ≤ rpi d init b ∧ rpi d init b < d.rows) := by
  obtain ⟨pl, sl, rp, el, h1, h2, h3, h4, hA⟩ := unpack hpre
  obtain ⟨⟨⟨a1, a2⟩, a3⟩, a4⟩ := hA.req_ok b hb
  rw [h1 b hb, h2 b hb, h3 b hb]
  exact ⟨a1, a2, a3, a4⟩

theorem ext_facts {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    0 ≤ elen d init b ∧ elen d init b ≤ 2 ^ 22 := by
  obtain ⟨pl, sl, rp, el, h1, h2, h3, h4, hA⟩ := unpack hpre
  rw [h4 b hb]
  have := hA.ext_ok b hb
  simpa using this

/-- The running sum of `extend_lens` is the generated `cum`. -/
theorem cum_eq {d : Inst} {init : Mem} {el : Nat → I64}
    (h4 : ∀ i, i < d.bs → elen d init i = (el i).toInt) {b : Nat} (hb : b ≤ d.bs) :
    cumM d init b = cum d el b := by
  unfold cumM cum
  exact Finset.sum_congr rfl fun i hi => h4 i (by simp at hi; omega)

/-- Each request's window of `out_cache_loc` lies inside it. -/
theorem window_facts {d : Inst} {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs) :
    cumM d init b + (seq d init b - pre d init b) ≤ d.nout := by
  obtain ⟨pl, sl, rp, el, h1, h2, h3, h4, hA⟩ := unpack hpre
  have := hA.window b hb
  rw [cum_eq h4 hb.le, h1 b hb, h2 b hb]
  exact this

/-- The requests that write have distinct rows. -/
theorem rows_facts {d : Inst} {init : Mem} (hpre : Pre d init) {b c : Nat} (hb : b < d.bs)
    (hc : c < d.bs) (hbc : b ≠ c) (h1 : 0 < seq d init b) (h2 : 0 < seq d init c) :
    rpi d init b ≠ rpi d init c := by
  obtain ⟨pl, sl, rp, el, e1, e2, e3, e4, hA⟩ := unpack hpre
  rw [e2 b hb] at h1
  rw [e2 c hc] at h2
  have := hA.rows_distinct b hb c hc hbc h1 h2
  rw [e3 b hb, e3 c hc]
  exact fun h => this (IntV.toInt_inj.mp h)

/-- The running sums of `extend_lens` are in `[0, t·2^22]`. -/
theorem cum_bounds {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∀ t, t ≤ d.bs → 0 ≤ cumM d init t ∧ cumM d init t ≤ (t : Int) * 2 ^ 22 := by
  intro t
  induction t with
  | zero => intro _; simp [cumM]
  | succ t ih =>
    intro ht
    obtain ⟨h0, h1⟩ := ih (by omega)
    obtain ⟨e0, e1⟩ := ext_facts hpre (show t < d.bs by omega)
    have hs : cumM d init (t + 1) = cumM d init t + elen d init t := Finset.sum_range_succ _ _
    rw [hs]
    push_cast
    constructor <;> linarith

/-- A request with a prefix has its pointer at its prefix tensor, which is valid and holds at least
`prefix_lens[b]` elements; `prefix_lens[b]` is the host's `plen b`. -/
theorem prefix_facts {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat} (hb : b < d.bs)
    (hpos : 0 < pre d init b) :
    (pre d init b = (d.plen b : Int)) ∧ uvalOf init d.prefix_pointers b = (d.prefixT b).base ∧
      (d.prefixT b).Valid init := by
  obtain ⟨pl, sl, rp, el, h1, h2, h3, h4, hA⟩ := unpack hpre
  have hpl : pre d init b = (d.plen b : Int) := by rw [h1 b hb]; exact hA.prefix_host b hb
  have hplen : d.plen b > 0 := by omega
  unfold Pre at hpre
  obtain ⟨-, -, -, -, -, -, -, hpv, hpp, -⟩ := hpre
  have hV := hpv b hb hplen
  refine ⟨hpl, ?_, hV⟩
  have hr := hpp b hb hplen
  have hr' : init.read .u64 (d.prefix_pointers.ptr (b : Int)).addr = some (IntV.ofInt (d.prefixT b).base) := hr
  rw [uvalOf_of_read hr']
  obtain ⟨hb0, hb1, -, -⟩ := hV
  have hbytes : (DType.bytes .i64 : Int) = 8 := by simp [DType.bytes]
  rw [hbytes] at hb1
  have hl1 : 0 < (d.prefixT b).len := by
    have := hd.prefixT_fits b 0 hb hplen (by omega)
    simpa [prefixTIdx] using this
  have hlt : (d.prefixT b).base < 2 ^ 64 := by
    have : (1 : Int) ≤ ((d.prefixT b).len : Int) := by exact_mod_cast hl1
    linarith
  obtain ⟨n, hn⟩ : ∃ n : Nat, (d.prefixT b).base = n := ⟨_, (Int.toNat_of_nonneg hb0).symm⟩
  rw [hn] at hlt ⊢
  rw [IntV.ofInt_natCast]
  exact IntV.toInt_ofNat_unsigned (by exact_mod_cast hlt)

end Claims.WriteReqToTokenPool
