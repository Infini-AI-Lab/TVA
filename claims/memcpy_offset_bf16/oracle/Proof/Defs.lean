import Claim
import TVA.Proof

/-!
# `memcpy_offset_bf16`: definitions and facts

The launch copies `N = sz · chunk_size` elements (`sz`, `offset` read from the initial memory). Program
`p` of the grid `cdiv(min(src_rows, dst_rows) · chunk_size, 8192)` copies the flat elements
`j` of its block (`Block.Tile p 8192 N j`): source element `so + j` into destination element
`dso + j`, where the one offset `O = offset · chunk_size` applies to the source (`offset_src`) or to
the destination. It reads `offset[0]`, `sz[0]` and its source elements and writes its destination
elements.
-/

namespace Claims.MemcpyOffset

open TVA Block

/-- The number of programs. -/
def G (d : Inst) : Nat := (min (d.src_rows * d.chunk_size) (d.dst_rows * d.chunk_size) + 8192 - 1) / 8192

/-- The element `j` of a buffer in memory `m` (a default where it cannot be read). -/
def pick {dt : DType} (m : Mem) (b : Buf dt) (j : Nat) : dt.Val :=
  (m.read dt (b.ptr j).addr).getD default

/-- The row count `sz[0]`, read from `m`. -/
def szV (d : Inst) (m : Mem) : ℤ := sdtInt (pick m d.sz 0)

/-- The row offset `offset[0]`, read from `m`. -/
def offV (d : Inst) (m : Mem) : ℤ := odtInt (pick m d.offset 0)

/-- The number of elements copied. -/
def N (d : Inst) (m : Mem) : Nat := (szV d m).toNat * d.chunk_size

/-- The element offset `offset · chunk_size`. -/
def O (d : Inst) (m : Mem) : Nat := (offV d m).toNat * d.chunk_size

/-- The element offset of the source. -/
def so (d : Inst) (m : Mem) : Nat := if d.offset_src then O d m else 0

/-- The element offset of the destination. -/
def dso (d : Inst) (m : Mem) : Nat := if d.offset_src then 0 else O d m

/-- The source elements program `p` reads. -/
def srcSet (d : Inst) (m : Mem) (p : Nat) : Set Nat := {k | ∃ j, Tile p 8192 (N d m) j ∧ k = so d m + j}

/-- The destination elements program `p` writes. -/
def dstSet (d : Inst) (m : Mem) (p : Nat) : Set Nat := {k | ∃ j, Tile p 8192 (N d m) j ∧ k = dso d m + j}

/-- Program `p` reads `offset[0]`, `sz[0]` and its source elements. -/
def R (d : Inst) (m : Mem) (p : Nat) : Set Int :=
  d.offset.elems {0} ∪ d.sz.elems {0} ∪ d.src.elems (srcSet d m p)

/-- Program `p` writes its destination elements. -/
def W (d : Inst) (m : Mem) (p : Nat) : Set Int := d.dst.elems (dstSet d m p)

/-- After program `p`: each of its destination elements holds the source element, and every byte
present initially is still present. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  (∀ j, Tile p 8192 (N d init) j → ∃ v, init.read .bf16 (d.src.ptr (so d init + j : Nat)).addr = some v ∧
    m.read .bf16 (d.dst.ptr (dso d init + j : Nat)).addr = some v) ∧
  (∀ x, init x ≠ none → m x ≠ none)

/-! ## Facts -/

theorem pick_eq {dt : DType} {m : Mem} {b : Buf dt} {j : Nat} {v : dt.Val}
    (h : m.read dt (b.ptr j).addr = some v) : pick m b j = v := by
  simp only [pick, h, Option.getD_some]

theorem read_pick {dt : DType} {m : Mem} {b : Buf dt} {j : Nat} {v : dt.Val}
    (h : m.read dt (b.ptr j).addr = some v) : m.read dt (b.ptr j).addr = some (pick m b j) := by
  rw [pick_eq h]; exact h

/-- An element below `rows · cs` is an element `(i0, i1)` of a row-major `rows × cs` view. -/
theorem rowcol {rows cs k : Nat} (h : k < rows * cs) :
    ∃ i0 i1, i0 < rows ∧ i1 < cs ∧ k = i0 * cs + i1 := by
  have hcs : 0 < cs := by
    rcases Nat.eq_zero_or_pos cs with h0 | h0
    · subst h0; simp at h
    · exact h0
  refine ⟨k / cs, k % cs, ?_, Nat.mod_lt _ hcs, ?_⟩
  · rw [Nat.div_lt_iff_lt_mul hcs]; exact h
  · rw [Nat.mul_comm]; exact (Nat.div_add_mod k cs).symm

/-- A storage that holds every element of a row-major `rows × cs` view has at least `rows · cs` elements. -/
theorem len_of_fits2 {rows cs len : Nat} (h : ∀ i0 i1, i0 < rows → i1 < cs → i0 * cs + i1 < len) :
    rows * cs ≤ len := by
  rcases Nat.eq_zero_or_pos rows with h0 | h0
  · subst h0; simp
  rcases Nat.eq_zero_or_pos cs with h1 | h1
  · subst h1; simp
  have := h (rows - 1) (cs - 1) (by omega) (by omega)
  have e : (rows - 1) * cs + (cs - 1) + 1 = rows * cs := by
    obtain ⟨r, rfl⟩ : ∃ r, rows = r + 1 := ⟨rows - 1, by omega⟩
    obtain ⟨c, rfl⟩ : ∃ c, cs = c + 1 := ⟨cs - 1, by omega⟩
    simp only [Nat.add_sub_cancel]; ring
  omega

theorem src_len {d : Inst} (hd : d.ok) : d.src_rows * d.chunk_size ≤ d.src.len :=
  len_of_fits2 hd.src_fits
theorem dst_len {d : Inst} (hd : d.ok) : d.dst_rows * d.chunk_size ≤ d.dst.len :=
  len_of_fits2 hd.dst_fits

/-- The values `Pre` pins: the size is nonnegative, and a nonempty copy's offset is nonnegative and
its rows lie in both buffers. -/
structure Vals (d : Inst) (init : Mem) : Prop where
  sz_nonneg : 0 ≤ szV d init
  off_nonneg : 0 < szV d init → 0 ≤ offV d init
  fit_src : 0 < szV d init → d.offset_src = true →
    offV d init + szV d init ≤ d.src_rows ∧ szV d init ≤ d.dst_rows
  fit_dst : 0 < szV d init → d.offset_src = false →
    offV d init + szV d init ≤ d.dst_rows ∧ szV d init ≤ d.src_rows

theorem vals {d : Inst} {init : Mem} (hpre : Pre d init) : Vals d init := by
  obtain ⟨-, -, -, -, szf, offf, hsz, hoff, hA⟩ := hpre
  have e1 : szV d init = sdtInt (szf 0) := by
    simp only [szV]; rw [show pick init d.sz 0 = szf 0 from pick_eq (hsz 0 (by norm_num))]
  have e2 : offV d init = odtInt (offf 0) := by
    simp only [offV]; rw [show pick init d.offset 0 = offf 0 from pick_eq (hoff 0 (by norm_num))]
  obtain ⟨⟨h1, h2⟩, h3⟩ := hA
  refine ⟨by rw [e1]; exact h1, fun h => by rw [e2]; exact h2 (by rw [← e1]; exact h), ?_, ?_⟩
  · intro h hs
    have := (h3 (by rw [← e1]; exact h)).1 hs
    rw [e1, e2]; exact this
  · intro h hs
    have := (h3 (by rw [← e1]; exact h)).2 (by simp [hs])
    rw [e1, e2]; exact this

/-- The program's elements lie in both buffers' views: `so + j < src_rows · cs` and
`dso + j < dst_rows · cs` for `j < N`. -/
theorem bounds {d : Inst} {init : Mem} (hv : Vals d init) {j : Nat} (hj : j < N d init) :
    so d init + j < d.src_rows * d.chunk_size ∧ dso d init + j < d.dst_rows * d.chunk_size ∧
      (offV d init : ℤ) = (offV d init).toNat := by
  have hs0 : 0 < szV d init := by
    by_contra h
    have : (szV d init).toNat = 0 := by omega
    simp only [N, this, Nat.zero_mul] at hj
    omega
  have ho := hv.off_nonneg hs0
  have hs := hv.sz_nonneg
  set s := (szV d init).toNat with hsdef
  set o := (offV d init).toNat with hodef
  have es : szV d init = s := by omega
  have eo : offV d init = o := by omega
  have hjs : j < s * d.chunk_size := hj
  simp only [so, dso, O]
  rw [← hodef]
  cases hsrc : d.offset_src
  · obtain ⟨h1, h2⟩ := hv.fit_dst hs0 hsrc
    rw [es, eo] at h1; rw [es] at h2
    have a1 : s * d.chunk_size ≤ d.src_rows * d.chunk_size := Nat.mul_le_mul_right _ (by omega)
    have a2 : (o + s) * d.chunk_size ≤ d.dst_rows * d.chunk_size := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.add_mul] at a2
    simp only [Bool.false_eq_true, ↓reduceIte]
    refine ⟨by omega, by omega, eo⟩
  · obtain ⟨h1, h2⟩ := hv.fit_src hs0 hsrc
    rw [es, eo] at h1; rw [es] at h2
    have a1 : s * d.chunk_size ≤ d.dst_rows * d.chunk_size := Nat.mul_le_mul_right _ (by omega)
    have a2 : (o + s) * d.chunk_size ≤ d.src_rows * d.chunk_size := Nat.mul_le_mul_right _ (by omega)
    rw [Nat.add_mul] at a2
    simp only [↓reduceIte]
    refine ⟨by omega, by omega, eo⟩

/-- The copy fits the grid's elements: `N ≤ min(src_rows, dst_rows) · cs`. -/
theorem N_le {d : Inst} {init : Mem} (hv : Vals d init) :
    N d init ≤ min (d.src_rows * d.chunk_size) (d.dst_rows * d.chunk_size) := by
  rcases Nat.eq_zero_or_pos (N d init) with h | h
  · rw [h]; exact Nat.zero_le _
  · have := bounds hv (Nat.sub_lt h Nat.one_pos)
    omega

/-- The views have at most `2^40` elements. -/
theorem views_le {d : Inst} (hd : d.ok) :
    d.src_rows * d.chunk_size ≤ 2 ^ 40 ∧ d.dst_rows * d.chunk_size ≤ 2 ^ 40 := by
  obtain ⟨h1, h2⟩ := hd.rows_le
  have h3 := hd.row_le
  constructor
  · calc d.src_rows * d.chunk_size ≤ 2 ^ 22 * 2 ^ 18 := Nat.mul_le_mul h1 h3
      _ = 2 ^ 40 := by norm_num
  · calc d.dst_rows * d.chunk_size ≤ 2 ^ 22 * 2 ^ 18 := Nat.mul_le_mul h2 h3
      _ = 2 ^ 40 := by norm_num

/-- A program of the grid starts below `2^40`. -/
theorem start_le {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) : p * 8192 < 2 ^ 40 := by
  have hv := views_le hd
  simp only [G] at hp
  have := (Nat.lt_div_iff_mul_lt (by norm_num : 0 < 8192)).mp hp
  omega

/-- Element `j < N` is in the block of a program of the grid. -/
theorem tile_of {d : Inst} {init : Mem} (hv : Vals d init) {j : Nat} (hj : j < N d init) :
    Tile (j / 8192) 8192 (N d init) j ∧ j / 8192 < G d := by
  refine ⟨tile_div (by norm_num) hj, ?_⟩
  have := N_le hv
  simp only [G]
  rw [Nat.div_lt_iff_lt_mul (by norm_num)]
  have h1 := Nat.div_add_mod (min (d.src_rows * d.chunk_size) (d.dst_rows * d.chunk_size) + 8192 - 1) 8192
  have h2 := Nat.mod_lt (min (d.src_rows * d.chunk_size) (d.dst_rows * d.chunk_size) + 8192 - 1)
    (show 0 < 8192 by norm_num)
  have h3 := Nat.div_mul_le_self j 8192
  omega

/-- A nonempty copy's element offset is below `2^40`, and the row offset is nonnegative. -/
theorem O_lt {d : Inst} (hd : d.ok) {init : Mem} (hv : Vals d init) (hN : 0 < N d init) :
    O d init < 2 ^ 40 ∧ (offV d init : ℤ) = (offV d init).toNat := by
  obtain ⟨h1, h2, h3⟩ := bounds hv hN
  have := views_le hd
  refine ⟨?_, h3⟩
  cases hm : d.offset_src
  · simp only [dso, hm, Bool.false_eq_true, ↓reduceIte] at h2; omega
  · simp only [so, hm, ↓reduceIte] at h1; omega

/-- The copy has at most `2^40` elements. -/
theorem N_lt {d : Inst} (hd : d.ok) {init : Mem} (hv : Vals d init) : N d init ≤ 2 ^ 40 := by
  have := N_le hv
  have := views_le hd
  omega

/-- `a * b` in `int64` of a nonnegative `x` and a natural `c`, with `x · c ≤ 2^40`, has value `x · c`. -/
theorem mul_val {a b : I64} {x : ℤ} {c : Nat} (ha : a.toInt = x) (hb : b.toInt = c) (hx : 0 ≤ x)
    (hle : x.toNat * c ≤ 2 ^ 40) : (a * b).toInt = ((x.toNat * c : Nat) : ℤ) := by
  have ex : x = (x.toNat : ℤ) := by omega
  rw [ex] at ha
  exact IntV.I64.mul_nat ha hb (by omega)

/-- A program of the grid has an `int32` program id. -/
theorem p_lt {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) : p < 2 ^ 31 := by
  have := start_le hd hp
  omega

end Claims.MemcpyOffset
