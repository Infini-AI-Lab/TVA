import Claim
import TVA.Proof

/-!
# `mla_kv_gather_nope_bf16`: definitions and facts

Program `p` of the grid `(n_loc,)` reads the slot `loc[p]` (`rowv`, read from the initial memory
with `pick`), the `nope_dim` elements of that row of the pool (`kvSet`), and writes row `p` of
`cache_k_nope` (`outSet`). `Q` says that each element of that output row holds the pool's element.
-/

namespace Claims.MlaKvGatherNope

open TVA

/-- The element `j` of a buffer in memory `m` (a default where it cannot be read). -/
def pick {dt : DType} (m : Mem) (b : Buf dt) (j : Nat) : dt.Val :=
  (m.read dt (b.ptr j).addr).getD default

/-- The slot of program `p`, read from `m`. -/
def rowv (d : Inst) (m : Mem) (p : Nat) : ℤ := idx_tInt (pick m d.loc p)

/-- The pool elements of row `r`. -/
def kvSet (d : Inst) (r : ℤ) : Set Nat :=
  {e | ∃ c, c < d.nope_dim ∧ e = kv_bufferIdx d r.toNat c}

/-- The output elements of row `p`. -/
def outSet (d : Inst) (p : Nat) : Set Nat :=
  {e | ∃ c, c < d.nope_dim ∧ e = cache_k_nopeIdx d p c}

/-- Program `p` reads its slot and the pool row it names. -/
def R (d : Inst) (m : Mem) (p : Nat) : Set Int :=
  d.loc.elems {p} ∪ d.kv_buffer.elems (kvSet d (rowv d m p))

/-- Program `p` writes its row of `cache_k_nope`. -/
def W (d : Inst) (p : Nat) : Set Int := d.cache_k_nope.elems (outSet d p)

/-- After program `p`, each element of its output row holds the element of the pool row. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ c, c < d.nope_dim → ∃ v,
    init.read .bf16 (d.kv_buffer.ptr (kv_bufferIdx d (rowv d init p).toNat c)).addr = some v ∧
    m.read .bf16 (d.cache_k_nope.ptr (cache_k_nopeIdx d p c)).addr = some v

/-! ## Facts -/

theorem pick_eq {dt : DType} {m : Mem} {b : Buf dt} {j : Nat} {v : dt.Val}
    (h : m.read dt (b.ptr j).addr = some v) : pick m b j = v := by
  simp only [pick, h, Option.getD_some]

/-- The translation's range assumptions, at either signature. -/
theorem tr {d : Inst} (hd : d.ok) :
    1 ≤ d.nope_dim ∧ d.buffer_stride < 2 ^ 63 ∧ d.nope_stride < 2 ^ 31 := by
  have h := hd.translated
  have hdt := hd.idx_t_dtype
  obtain ⟨idx_t, n, kr, bs, ns, nd, kv, out, loc⟩ := d
  simp only at hdt
  rcases hdt with rfl | rfl <;> exact h

/-- The slot of a program of the grid names a row of the pool (`Pre`'s `slots`). -/
theorem row_ok {d : Inst} {init : Mem} (hpre : Pre d init) {p : Nat} (hp : p < d.n_loc) :
    0 ≤ rowv d init p ∧ rowv d init p < d.kv_rows := by
  obtain ⟨-, -, -, locf, hlr, hA⟩ := hpre
  have e : pick init d.loc p = locf p := pick_eq (hlr p hp)
  simp only [rowv, e]
  exact hA.slots p hp

/-- The pool row of a slot lies in the pool's storage. -/
theorem kvSet_lt {d : Inst} (hd : d.ok) {r : ℤ} (hr : 0 ≤ r ∧ r < d.kv_rows) :
    ∀ e ∈ kvSet d r, e < d.kv_buffer.len := by
  rintro _ ⟨c, hc, rfl⟩
  exact hd.kv_buffer_fits _ _ (by omega) hc

/-- The output row of a program lies in the output's storage. -/
theorem outSet_lt {d : Inst} (hd : d.ok) {p : Nat} (hp : p < d.n_loc) :
    ∀ e ∈ outSet d p, e < d.cache_k_nope.len := by
  rintro _ ⟨c, hc, rfl⟩
  exact hd.cache_k_nope_fits _ _ hp hc

/-- The output row of a program lies among the output's elements. -/
theorem outSet_sub {d : Inst} {p : Nat} (hp : p < d.n_loc) : outSet d p ⊆ cache_k_nopeElems d := by
  rintro _ ⟨c, hc, rfl⟩
  exact ⟨p, c, hp, hc, rfl⟩

/-- The pool row of a slot lies among the pool's elements. -/
theorem kvSet_sub {d : Inst} {r : ℤ} (hr : 0 ≤ r ∧ r < d.kv_rows) : kvSet d r ⊆ kv_bufferElems d := by
  rintro _ ⟨c, hc, rfl⟩
  exact ⟨r.toNat, c, by omega, hc, rfl⟩

/-- Rows of distinct programs are distinct output elements (`cache_k_nope_inj`). -/
theorem outSet_disj {d : Inst} (hd : d.ok) {p q : Nat} (hp : p < d.n_loc) (hq : q < d.n_loc)
    (hpq : p ≠ q) : Disjoint (outSet d p) (outSet d q) := by
  rw [Set.disjoint_left]
  rintro _ ⟨c, hc, rfl⟩ ⟨c', hc', he⟩
  exact hpq (hd.cache_k_nope_inj p c q c' hp hc hq hc' he).1

end Claims.MlaKvGatherNope
