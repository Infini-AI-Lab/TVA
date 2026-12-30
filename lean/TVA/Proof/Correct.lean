import TVA.Proof.Compose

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
