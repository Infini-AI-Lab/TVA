import TVA.Proof.Compose
import TVA.Proof.Int.Basic

/-!
# The endpoint: `Correct` from per-program `Safe`

`correct_of_safe` is the theorem a claim's proof ends with. A claim's `Claim.Holds` asks, for each
covered instance and initial memory, for `Correct ((c.launch d).env P) (c.kernel d) (c.launch d)
init (c.Post d init)`: the launch is valid and well behaved, and every way it ends is a normal end
whose memory satisfies the specification. `correct_of_safe` reduces that to

1. `L.Valid` (for a one-dimensional grid: `Launch.valid_grid1`);
2. each program `Safe` alone from `init`, with read footprint `R i`, write footprint `W i` and
   post-condition `Q i` (proved with the rules of `TVA.Proof.Rules`);
3. the footprint conditions: no program writes what another reads or writes, and no program reads
   what it writes;
4. the programs' post-conditions together give the specification.

Glue for the generated claim: program ids of the claim's own `launch d` (`Launch.ctx_pid0_of_eq
(launch d) rfl`, `Launch.ctx_pid0_of_grid (launch d) rfl`, unit axes, `tl.toInt_program_id`), and
storage lengths from the generated `*_fits` (`Nat.le_of_fits1`, `Nat.mul_le_of_fits2` … `fits5`,
the nested index forms `Nat.mul_le_of_fits3_nested`/`fits4_nested`, the strided
`Nat.le_of_fits2_strided`, `Nat.le_of_fits3_strided`, `Nat.le_of_fits3_outer_strided`).

How this fits: model → `Safe` per program → `correct_of_safe`. The work is in step 2; steps 3 and 4
are usually a few lines about tiles of buffers (`Buf.elems_disjoint`, `Buf.elems_disjoint_of`).
-/
namespace TVA

/-- A one-dimensional grid of `n` programs has `n` programs. -/
@[simp] theorem Launch.size_grid1 (n : Nat) (blocks : List Shape) (fusion : Bool) :
    (Launch.grid1 n blocks fusion).size = n := by
  simp [Launch.size, Launch.grid1]

/-- **A one-dimensional launch is valid** when it has fewer than `2^31` programs and Triton
accepts its block shapes (`grid1` keeps the defaults `num_ctas = 1`, no programmatic dependent
launch and no `debug`). -/
theorem Launch.valid_grid1 {n : Nat} {blocks : List Shape} {fusion : Bool} (hn : n < 2 ^ 31)
    (hb : ∀ s ∈ blocks, s.TritonOk) : (Launch.grid1 n blocks fusion).Valid :=
  ⟨by simpa [Launch.grid1] using hn, by simp [Launch.grid1], by simp [Launch.grid1],
    by rw [Launch.size_grid1]; exact hn, rfl, rfl, rfl, hb⟩

/-! ## Glue: program ids, block shapes, storage lengths -/

/-- `tl.program_id(0)` of program `i` is `i % x` for the grid `(x, y, z)`. -/
theorem Launch.ctx_pid0 (L : Launch) (i : Nat) : (L.ctx i).pid 0 = i % L.grid 0 := by
  simp [Launch.ctx]

/-- `tl.program_id(1)` of program `i` is `i / x % y` for the grid `(x, y, z)`. -/
theorem Launch.ctx_pid1 (L : Launch) (i : Nat) : (L.ctx i).pid 1 = i / L.grid 0 % L.grid 1 := by
  simp [Launch.ctx]

/-- `tl.program_id(2)` of program `i` is `i / (x * y)` for the grid `(x, y, z)`. -/
theorem Launch.ctx_pid2 (L : Launch) (i : Nat) : (L.ctx i).pid 2 = i / (L.grid 0 * L.grid 1) := by
  simp [Launch.ctx]

/-- `tl.num_programs` of every program is the launch's grid. -/
theorem Launch.ctx_grid (L : Launch) (i : Nat) : (L.ctx i).grid = L.grid := rfl

/-- Every program id of a program of the launch is below the grid's size on that axis. -/
theorem Launch.ctx_pid_lt (L : Launch) (i : Fin L.size) (k : Fin 3) : (L.ctx i).pid k < L.grid k := by
  have hi : (i : Nat) < L.grid 0 * L.grid 1 * L.grid 2 := i.isLt
  have h0 : 0 < L.grid 0 := Nat.pos_of_ne_zero fun h => by simp [h] at hi
  have h1 : 0 < L.grid 1 := Nat.pos_of_ne_zero fun h => by simp [h] at hi
  fin_cases k
  · simp only [Fin.zero_eta, Launch.ctx_pid0]; exact Nat.mod_lt _ h0
  · simp only [Fin.mk_one, Launch.ctx_pid1]; exact Nat.mod_lt _ h1
  · show (L.ctx i).pid 2 < L.grid 2
    rw [Launch.ctx_pid2, Nat.div_lt_iff_lt_mul (Nat.mul_pos h0 h1)]
    simpa [Nat.mul_comm] using hi

/-- On a one-dimensional grid of `n` programs, program `i < n` has `tl.program_id(0) = i`. -/
theorem Launch.ctx_grid1_pid0 {n i : Nat} {bl : List Shape} {fu : Bool} (hi : i < n) :
    ((Launch.grid1 n bl fu).ctx i).pid 0 = i := by
  simp [Launch.ctx, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- On a one-dimensional grid, every program has `tl.program_id(1) = 0`. -/
theorem Launch.ctx_grid1_pid1 {n i : Nat} {bl : List Shape} {fu : Bool} :
    ((Launch.grid1 n bl fu).ctx i).pid 1 = 0 := by
  simp [Launch.ctx, Launch.grid1, Nat.mod_one]

/-- On a one-dimensional grid of `n` programs, program `i < n` has `tl.program_id(2) = 0`. -/
theorem Launch.ctx_grid1_pid2 {n i : Nat} {bl : List Shape} {fu : Bool} (hi : i < n) :
    ((Launch.grid1 n bl fu).ctx i).pid 2 = 0 := by
  simp [Launch.ctx, Launch.grid1, Nat.div_eq_of_lt hi]

/-- **Program `i` of a one-dimensional launch has `tl.program_id(0) = i`** (for `launch d` defined
as `Launch.grid1 …`, use it as `Launch.ctx_grid1_pid0_fin i`). -/
theorem Launch.ctx_grid1_pid0_fin {n : Nat} {bl : List Shape} {fu : Bool}
    (i : Fin (Launch.grid1 n bl fu).size) : ((Launch.grid1 n bl fu).ctx i).pid 0 = i :=
  Launch.ctx_grid1_pid0 (lt_of_lt_of_eq i.isLt (Launch.size_grid1 n bl fu))

/-- Triton accepts the one-dimensional block shape `[B]` when `B` is a power of two at most
`2^20`. -/
theorem Shape.tritonOk_single {B : Nat} : Shape.TritonOk [B] ↔ (∃ e, B = 2 ^ e) ∧ B ≤ 2 ^ 20 := by
  simp [Shape.TritonOk]

/-- Triton accepts the two-dimensional block shape `[A, B]` when `A` and `B` are powers of two
with `A * B ≤ 2^20`. -/
theorem Shape.tritonOk_pair {A B : Nat} :
    Shape.TritonOk [A, B] ↔ (∃ e, A = 2 ^ e) ∧ (∃ e, B = 2 ^ e) ∧ A * B ≤ 2 ^ 20 := by
  simp [Shape.TritonOk, and_assoc]

/-- A storage that holds every element `i < n` of a one-dimensional view (the generated
`*_fits` with the index `i`) has at least `n` elements. -/
theorem Nat.le_of_fits1 {n len : Nat} (h : ∀ i, i < n → i < len) : n ≤ len :=
  le_of_forall_lt h

/-- A storage that holds every element of a row-major `a × b` view (the generated `*_fits` with
the index `i * b + j`) has at least `a * b` elements. -/
theorem Nat.mul_le_of_fits2 {a b len : Nat} (h : ∀ i j, i < a → j < b → i * b + j < len) :
    a * b ≤ len := by
  rcases Nat.eq_zero_or_pos a with rfl | ha
  · simp
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · simp
  have := h (a - 1) (b - 1) (by omega) (by omega)
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at this
  have e : (a' + 1) * (b' + 1) = a' * (b' + 1) + b' + 1 := by ring
  omega

/-- A storage that holds every element of a row-major `a × b × c` view (the generated `*_fits`
with the index `i * (b * c) + j * c + k`) has at least `a * b * c` elements. -/
theorem Nat.mul_le_of_fits3 {a b c len : Nat}
    (h : ∀ i j k, i < a → j < b → k < c → i * (b * c) + j * c + k < len) : a * b * c ≤ len := by
  rcases Nat.eq_zero_or_pos a with rfl | ha
  · simp
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · simp
  rcases Nat.eq_zero_or_pos c with rfl | hc
  · simp
  have := h (a - 1) (b - 1) (c - 1) (by omega) (by omega) (by omega)
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  obtain ⟨c', rfl⟩ : ∃ c', c = c' + 1 := ⟨c - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at this
  have e : (a' + 1) * (b' + 1) * (c' + 1) = a' * ((b' + 1) * (c' + 1)) + b' * (c' + 1) + c' + 1 := by
    ring
  omega

/-! ## Glue: program ids of the claim's own launch

`rw` and `simp` do not unfold a claim's `launch d`, so a lemma stated on `Launch.grid1 …` does not
rewrite `((launch d).ctx i).pid 0`. The lemmas below take the shape of the launch as a hypothesis
that `rfl` proves once `L` is given: `Launch.ctx_pid0_of_eq (launch d) rfl` is a lemma about
`((launch d).ctx i).pid 0` for every `i`, ready for `rw [...]` or `simp only [...]`;
`Launch.ctx_pid0_of_grid (launch d) rfl i` gives `i % x` for the grid `![x, y, z]` the claim
writes. -/

/-- **Program `i` of a launch that is a one-dimensional grid has `tl.program_id(0) = i`**:
`rw [Launch.ctx_pid0_of_eq (launch d) rfl]` for a claim's `launch d := Launch.grid1 …`. -/
theorem Launch.ctx_pid0_of_eq (L : Launch) {n : Nat} {bl : List Shape} {fu : Bool}
    (h : L = Launch.grid1 n bl fu) (i : Fin L.size) : (L.ctx i).pid 0 = i := by
  subst h; exact Launch.ctx_grid1_pid0_fin i

/-- A launch that is a one-dimensional grid has `tl.program_id(1) = 0` (use with `rfl`, as
`Launch.ctx_pid0_of_eq`). -/
theorem Launch.ctx_pid1_of_eq (L : Launch) {n : Nat} {bl : List Shape} {fu : Bool}
    (h : L = Launch.grid1 n bl fu) (i : Nat) : (L.ctx i).pid 1 = 0 := by
  subst h; exact Launch.ctx_grid1_pid1

/-- Program `i` of a launch that is a one-dimensional grid has `tl.program_id(2) = 0` (use with
`rfl`, as `Launch.ctx_pid0_of_eq`). -/
theorem Launch.ctx_pid2_of_eq (L : Launch) {n : Nat} {bl : List Shape} {fu : Bool}
    (h : L = Launch.grid1 n bl fu) (i : Fin L.size) : (L.ctx i).pid 2 = 0 := by
  subst h; exact Launch.ctx_grid1_pid2 (lt_of_lt_of_eq i.isLt (Launch.size_grid1 n bl fu))

/-- `tl.program_id(0)` of program `i` is `i % x` for a launch whose grid is `![x, y, z]`
(`Launch.ctx_pid0_of_grid (launch d) rfl i`). -/
theorem Launch.ctx_pid0_of_grid (L : Launch) {x y z : Nat} (h : L.grid = ![x, y, z]) (i : Nat) :
    (L.ctx i).pid 0 = i % x := by
  rw [Launch.ctx_pid0, h]; rfl

/-- `tl.program_id(1)` of program `i` is `i / x % y` for a launch whose grid is `![x, y, z]`. -/
theorem Launch.ctx_pid1_of_grid (L : Launch) {x y z : Nat} (h : L.grid = ![x, y, z]) (i : Nat) :
    (L.ctx i).pid 1 = i / x % y := by
  rw [Launch.ctx_pid1, h]; rfl

/-- `tl.program_id(2)` of program `i` is `i / (x * y)` for a launch whose grid is `![x, y, z]`. -/
theorem Launch.ctx_pid2_of_grid (L : Launch) {x y z : Nat} (h : L.grid = ![x, y, z]) (i : Nat) :
    (L.ctx i).pid 2 = i / (x * y) := by
  rw [Launch.ctx_pid2, h]; rfl

/-- On a grid `![x, 1, z]` (a unit axis `1`), `tl.program_id(1) = 0`. -/
theorem Launch.ctx_pid1_of_grid_unit (L : Launch) {x z : Nat} (h : L.grid = ![x, 1, z])
    (i : Nat) : (L.ctx i).pid 1 = 0 := by
  rw [Launch.ctx_pid1_of_grid L h, Nat.mod_one]

/-- On a grid `![x, 1, z]` (a unit axis `1`), `tl.program_id(2) = i / x`. -/
theorem Launch.ctx_pid2_of_grid_unit (L : Launch) {x z : Nat} (h : L.grid = ![x, 1, z])
    (i : Nat) : (L.ctx i).pid 2 = i / x := by
  rw [Launch.ctx_pid2_of_grid L h, Nat.mul_one]

/-- On a grid `![n, 1, 1]`, program `i` of the launch has `tl.program_id(0) = i`. -/
theorem Launch.ctx_pid0_of_grid1 (L : Launch) {n : Nat} (h : L.grid = ![n, 1, 1])
    (i : Fin L.size) : (L.ctx i).pid 0 = i := by
  have hs : L.size = n := by simp [Launch.size, h]
  rw [Launch.ctx_pid0_of_grid L h, Nat.mod_eq_of_lt (lt_of_lt_of_eq i.isLt hs)]

/-- `tl.program_id(0)` of any program `i : Nat` is below the grid's `x` when `x > 0`. -/
theorem Launch.ctx_pid0_lt (L : Launch) (h : 0 < L.grid 0) (i : Nat) : (L.ctx i).pid 0 < L.grid 0 := by
  rw [Launch.ctx_pid0]; exact Nat.mod_lt _ h

/-- `tl.program_id(1)` of any program `i : Nat` is below the grid's `y` when `y > 0`. -/
theorem Launch.ctx_pid1_lt (L : Launch) (h : 0 < L.grid 1) (i : Nat) : (L.ctx i).pid 1 < L.grid 1 := by
  rw [Launch.ctx_pid1]; exact Nat.mod_lt _ h

/-- **The value of `tl.program_id(axis)`**: a program id `n < 2^31` is its own `int32` value. -/
theorem tl.toInt_program_id {c : Ctx} {a : Fin 3} {n : Nat} (hc : c.pid a = n) (hn : n < 2 ^ 31) :
    (tl.program_id c a).toInt = (n : Int) := by
  unfold tl.program_id
  rw [hc]
  exact IntV.toInt_ofNat (w := 32) hn

/-! ## Glue: lengths from higher-rank and strided `*_fits` -/

/-- A storage that holds every element of a row-major `a × b × c × e` view (the generated `*_fits`
with the index `i * (b * c * e) + j * (c * e) + k * e + l`) has at least `a * b * c * e`
elements. -/
theorem Nat.mul_le_of_fits4 {a b c e len : Nat}
    (h : ∀ i j k l, i < a → j < b → k < c → l < e → i * (b * c * e) + j * (c * e) + k * e + l < len) :
    a * b * c * e ≤ len := by
  rcases Nat.eq_zero_or_pos a with rfl | ha
  · simp
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · simp
  rcases Nat.eq_zero_or_pos c with rfl | hc
  · simp
  rcases Nat.eq_zero_or_pos e with rfl | he
  · simp
  have := h (a - 1) (b - 1) (c - 1) (e - 1) (by omega) (by omega) (by omega) (by omega)
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  obtain ⟨c', rfl⟩ : ∃ c', c = c' + 1 := ⟨c - 1, by omega⟩
  obtain ⟨e', rfl⟩ : ∃ e', e = e' + 1 := ⟨e - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at this
  have key : (a' + 1) * (b' + 1) * (c' + 1) * (e' + 1) =
      a' * ((b' + 1) * (c' + 1) * (e' + 1)) + b' * ((c' + 1) * (e' + 1)) + c' * (e' + 1) + e' + 1 := by
    ring
  omega

/-- A storage that holds every element of a row-major five-dimensional view (the generated
`*_fits` with the index `i * (b * c * e * f) + j * (c * e * f) + k * (e * f) + l * f + o`) has at
least `a * b * c * e * f` elements. -/
theorem Nat.mul_le_of_fits5 {a b c e f len : Nat}
    (h : ∀ i j k l o, i < a → j < b → k < c → l < e → o < f →
      i * (b * c * e * f) + j * (c * e * f) + k * (e * f) + l * f + o < len) :
    a * b * c * e * f ≤ len := by
  rcases Nat.eq_zero_or_pos a with rfl | ha
  · simp
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · simp
  rcases Nat.eq_zero_or_pos c with rfl | hc
  · simp
  rcases Nat.eq_zero_or_pos e with rfl | he
  · simp
  rcases Nat.eq_zero_or_pos f with rfl | hf
  · simp
  have := h (a - 1) (b - 1) (c - 1) (e - 1) (f - 1) (by omega) (by omega) (by omega) (by omega)
    (by omega)
  obtain ⟨a', rfl⟩ : ∃ a', a = a' + 1 := ⟨a - 1, by omega⟩
  obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
  obtain ⟨c', rfl⟩ : ∃ c', c = c' + 1 := ⟨c - 1, by omega⟩
  obtain ⟨e', rfl⟩ : ∃ e', e = e' + 1 := ⟨e - 1, by omega⟩
  obtain ⟨f', rfl⟩ : ∃ f', f = f' + 1 := ⟨f - 1, by omega⟩
  simp only [Nat.add_sub_cancel] at this
  have key : (a' + 1) * (b' + 1) * (c' + 1) * (e' + 1) * (f' + 1) =
      a' * ((b' + 1) * (c' + 1) * (e' + 1) * (f' + 1)) + b' * ((c' + 1) * (e' + 1) * (f' + 1)) +
        c' * ((e' + 1) * (f' + 1)) + e' * (f' + 1) + f' + 1 := by
    ring
  omega

/-- The nested (Horner) form of a three-dimensional index: a storage that holds every element
`(i * b + j) * c + k` of an `a × b × c` view has at least `a * b * c` elements. -/
theorem Nat.mul_le_of_fits3_nested {a b c len : Nat}
    (h : ∀ i j k, i < a → j < b → k < c → (i * b + j) * c + k < len) : a * b * c ≤ len :=
  Nat.mul_le_of_fits3 fun i j k hi hj hk => by
    have := h i j k hi hj hk
    have e : (i * b + j) * c + k = i * (b * c) + j * c + k := by ring
    omega

/-- The nested (Horner) form of a four-dimensional index: a storage that holds every element
`((i * b + j) * c + k) * e + l` of an `a × b × c × e` view has at least `a * b * c * e`
elements. -/
theorem Nat.mul_le_of_fits4_nested {a b c e len : Nat}
    (h : ∀ i j k l, i < a → j < b → k < c → l < e → ((i * b + j) * c + k) * e + l < len) :
    a * b * c * e ≤ len :=
  Nat.mul_le_of_fits4 fun i j k l hi hj hk hl => by
    have := h i j k l hi hj hk hl
    have e' : ((i * b + j) * c + k) * e + l = i * (b * c * e) + j * (c * e) + k * e + l := by ring
    omega

/-- A storage that holds every element `i * s + j` (`i < a`, `j < b`) of a two-dimensional view
with row stride `s` reaches `(a - 1) * s + b`, when the view is not empty. -/
theorem Nat.le_of_fits2_strided {a b s len : Nat} (ha : 0 < a) (hb : 0 < b)
    (h : ∀ i j, i < a → j < b → i * s + j < len) : (a - 1) * s + b ≤ len := by
  have := h (a - 1) (b - 1) (by omega) (by omega)
  omega

/-- **A strided three-dimensional view**: a storage that holds every element
`i * s0 + j * s1 + k` (`i < a`, `j < b`, `k < c`) reaches `(a - 1) * s0 + (b - 1) * s1 + c`, when
the view is not empty. -/
theorem Nat.le_of_fits3_strided {a b c s0 s1 len : Nat} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (h : ∀ i j k, i < a → j < b → k < c → i * s0 + j * s1 + k < len) :
    (a - 1) * s0 + (b - 1) * s1 + c ≤ len := by
  have := h (a - 1) (b - 1) (c - 1) (by omega) (by omega) (by omega)
  omega

/-- A three-dimensional view with an outer stride `s` and packed inner rows (`i * s + j * c + k`)
reaches `(a - 1) * s + b * c`, when the view is not empty. -/
theorem Nat.le_of_fits3_outer_strided {a b c s len : Nat} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c)
    (h : ∀ i j k, i < a → j < b → k < c → i * s + j * c + k < len) : (a - 1) * s + b * c ≤ len := by
  have := Nat.le_of_fits3_strided ha hb hc h
  have e : (b - 1) * c + c = b * c := by
    obtain ⟨b', rfl⟩ : ∃ b', b = b' + 1 := ⟨b - 1, by omega⟩
    simp only [Nat.add_sub_cancel]; ring
  omega

/-- **The endpoint of a claim's proof.** The launch `L` of `k` from `init` is `Correct` for the
specification `Post` when it is valid, each program `i` is `Safe` alone from `init` with footprints
`R i`, `W i` and post-condition `Q i`, no program writes into another's footprint, no program reads
what it writes, and any final memory that agrees with some `Q i`-memory on each program's footprint
and with `init` where no program writes satisfies `Post`.

Use it as the last step of `theorem main : claim.Holds`:
```
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  refine correct_of_safe (R d) (W d) (Q d init) (launch_valid hd) (fun i => ?_) ?_ ?_ ?_
  · -- program `i`: rewrite the body (`k.body (L.ctx i)`) and walk it with the rules
    exact safe_program hd hpre i
  · -- `∀ i j, i ≠ j → Disjoint (W d i) (R d j ∪ W d j)`
    …
  · -- `∀ i, Disjoint (R d i) (W d i)`
    …
  · -- `∀ fin, (∀ i, ∃ m, Q d init i m ∧ ∀ x ∈ R d i ∪ W d i, fin x = m x) →`
    -- `  (∀ x, (∀ i, x ∉ W d i) → fin x = init x) → claim.Post d init fin`
    intro fin hloc hfr
    …
```
To read a value back in the last goal, take the program `i` that wrote it, get its memory `m`
from `hloc i`, and move the read with `Mem.read_congr` (the element lies in `W i`). -/
theorem correct_of_safe {E : Env} {k : Kernel} {L : Launch} {init : Mem} {Post : Mem → Prop}
    (R W : Fin L.size → Set Int) (Q : Fin L.size → Mem → Prop) (hvalid : L.Valid)
    (hsafe : ∀ i, Safe E (R i) (W i) (fun _ m => Q i m) init (k.body (L.ctx i)))
    (hdisj : ∀ i j, i ≠ j → Disjoint (W i) (R j ∪ W j))
    (hRW : ∀ i, Disjoint (R i) (W i))
    (hpost : ∀ fin, (∀ i, ∃ m, Q i m ∧ ∀ x ∈ R i ∪ W i, fin x = m x) →
      (∀ x, (∀ i, x ∉ W i) → fin x = init x) → Post fin) :
    Correct E k L init Post := by
  obtain ⟨hwb, hout⟩ := independent hsafe hdisj hRW
  refine ⟨hvalid, hwb, fun o ho => ?_⟩
  obtain ⟨fin, rfl, hloc, hfr⟩ := hout o ho
  exact ⟨fin, rfl, hpost fin hloc hfr⟩

end TVA
