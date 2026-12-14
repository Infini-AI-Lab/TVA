import Proof.Lanes
import Proof.Ubounds

/-!
# `seeded_dropout_f32`

Program `p` owns the elements of its tile (`Buf.tile`, `BLOCK_SIZE` elements cut at `n`). It reads
them in `x` and writes them in `output`, so the footprints of distinct programs are disjoint and
`correct_of_safe` composes the programs. The kernel drops element `j` (writes `+0`) when its random
number is not above `p`, and otherwise writes the platform's quotient `x[j] / (1 - p)`.

0. `Proof.Defs`: the kernel's own quantities (`one32`, `p32`, the Philox pieces of `randF32`, `divisor`, `PRange`);
1. `Proof.Consts`, `Proof.Bounds`, `Proof.Ubounds`: the constants `1` and `scale32`; each random
   number `randF32` is finite and below `1`; the divisor `divisor = 1 - p` is finite, and nonzero when
   `p < 1`, so a kept element has `p < 1`;
2. `Proof.Keys`, `Proof.Lanes`: for every seed type, lane `l` of `tl.rand` is the claim's `randF32`
   of its element, and the lane's comparison with `p` is `FloatV.lt` of `p` and `randF32`;
3. `safe_program`: one program walked line by line (`safe_load_block`, `safe_rand`, `safe_sub`,
   `safe_div`, `safe_store_block`); a dropped lane stores `+0`, a kept lane the quotient, which the
   device's division rule (`hP.divFull`) bounds;
4. `main`: the launch is valid, the three seed types each give a safe program, the tiles are
   disjoint and cover `[0, n)`.
-/

namespace Claims.SeededDropout

open TVA
open TVA.Format
open Block

/-- The number of programs, `cdiv(n, BLOCK_SIZE)`. -/
abbrev grid (d : Inst) : Nat := (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE

/-- `BLOCK_SIZE` is a power of two, at most `2^20` (the generated `blocks` at the shape `[BLOCK_SIZE]`). -/
theorem blocks_facts {d : Inst} (hd : d.ok) :
    (∃ e, d.BLOCK_SIZE = 2 ^ e) ∧ d.BLOCK_SIZE ≤ 2 ^ 20 := by
  have hb := hd.blocks [d.BLOCK_SIZE] (by simp [blockShapes])
  simpa [Shape.TritonOk] using hb

/-- A storage that holds every element `i < n` (`*_fits`, `idx` the identity) has at least `n` elements. -/
theorem len_of_fits {n len : Nat} (idx : Nat → Nat) (hid : ∀ i, idx i = i)
    (h : ∀ i, i < n → idx i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); rw [hid] at this; omega

theorem x_len {d : Inst} (hd : d.ok) : d.n ≤ d.x.len :=
  len_of_fits (xIdx d) (fun _ => rfl) hd.x_fits

theorem output_len {d : Inst} (hd : d.ok) : d.output.len ≥ d.n :=
  len_of_fits (outputIdx d) (fun _ => rfl) hd.output_fits

/-- Program `p`'s body (the generated kernel at each seed type), with the block pattern of `TVA.Proof.Pattern.Block`. -/
theorem body_eq_i32 (d : Inst) (seed : I32) (c : Ctx) :
    (Translated.Claims.SeededDropout.gen__seeded_dropout_i32 (d.x.ptr 0) (d.output.ptr 0)
        (IntV.ofNat d.n) (p32 d) seed d.BLOCK_SIZE).body c =
      (do
        let x ← tl.load (d.x.ptr 0 + offs (c.pid 0) d.BLOCK_SIZE)
          (some (mask (c.pid 0) d.BLOCK_SIZE d.n))
        let random ← tl.rand seed (offs (c.pid 0) d.BLOCK_SIZE)
        let one_minus_p ← tl.sub (Tensor.scalar one32) (Tensor.scalar (p32 d))
        let q ← tl.div x (bc one_minus_p.item)
        tl.store (d.output.ptr 0 + offs (c.pid 0) d.BLOCK_SIZE)
          (tl.where (Tensor.flt (bc (p32 d)) random) q (bc (FloatV.litF32 (FloatV.ofPat 0))))
          (some (mask (c.pid 0) d.BLOCK_SIZE d.n))) := rfl

theorem body_eq_i64 (d : Inst) (seed : I64) (c : Ctx) :
    (Translated.Claims.SeededDropout.gen__seeded_dropout_i64 (d.x.ptr 0) (d.output.ptr 0)
        (IntV.ofNat d.n) (p32 d) seed d.BLOCK_SIZE).body c =
      (do
        let x ← tl.load (d.x.ptr 0 + offs (c.pid 0) d.BLOCK_SIZE)
          (some (mask (c.pid 0) d.BLOCK_SIZE d.n))
        let random ← tl.rand seed (offs (c.pid 0) d.BLOCK_SIZE)
        let one_minus_p ← tl.sub (Tensor.scalar one32) (Tensor.scalar (p32 d))
        let q ← tl.div x (bc one_minus_p.item)
        tl.store (d.output.ptr 0 + offs (c.pid 0) d.BLOCK_SIZE)
          (tl.where (Tensor.flt (bc (p32 d)) random) q (bc (FloatV.litF32 (FloatV.ofPat 0))))
          (some (mask (c.pid 0) d.BLOCK_SIZE d.n))) := rfl

/-- The grid has `cdiv(n, BLOCK_SIZE)` programs. -/
theorem launch_size (d : Inst) : (launch d).size = grid d := Launch.size_grid1 _ _ _

/-- Program `i` of the grid has `program_id(0) = i`. -/
theorem launch_pid (d : Inst) (i : Fin (launch d).size) : ((launch d).ctx i).pid 0 = i := by
  have hi : (i : Nat) < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  simp [Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- `BLOCK_SIZE` is positive (a power of two). -/
theorem block_pos {d : Inst} (hd : d.ok) : 0 < d.BLOCK_SIZE := by
  obtain ⟨e, he⟩ := (blocks_facts hd).1
  rw [he]; exact Nat.two_pow_pos e

/-- The grid has fewer than `2^31` programs: `cdiv(n, BLOCK_SIZE) ≤ n` for `BLOCK_SIZE ≥ 1`. -/
theorem grid_lt {d : Inst} (hd : d.ok) : grid d < 2 ^ 31 := by
  have hB := block_pos hd
  have hn := hd.n_int32
  show (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE < 2 ^ 31
  rw [Nat.div_lt_iff_lt_mul hB]
  have : 2 ^ 31 * 1 ≤ 2 ^ 31 * d.BLOCK_SIZE := Nat.mul_le_mul_left _ hB
  omega

/-- The launch is valid: fewer than `2^31` programs, and block shapes Triton accepts. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- Every program of the grid has `int32` offsets that do not wrap. -/
theorem fits {d : Inst} (hd : d.ok) {p : Nat} (hp : p < grid d) : Fits p d.BLOCK_SIZE := by
  obtain ⟨e, he⟩ := (blocks_facts hd).1
  have he20 : e ≤ 20 := by
    have h := (blocks_facts hd).2
    rw [he] at h
    exact (Nat.pow_le_pow_iff_right (by norm_num)).mp h
  exact fits_of_grid_pow2 he (by omega) hd.n_int32 hp

/-- Every element below `n` is in the tile of a program of the grid. -/
theorem div_lt_grid {d : Inst} (hd : d.ok) {j : Nat} (hj : j < d.n) : j / d.BLOCK_SIZE < grid d := by
  have hB := block_pos hd
  show j / d.BLOCK_SIZE < (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE
  rw [Nat.div_lt_iff_lt_mul hB]
  have h1 := Nat.div_add_mod (d.n + d.BLOCK_SIZE - 1) d.BLOCK_SIZE
  have h2 := Nat.mod_lt (d.n + d.BLOCK_SIZE - 1) hB
  rw [Nat.mul_comm] at h1
  omega

/-- `tl.where` on a lane of a rank-1 block. -/
theorem get_where_block {n : Nat} (cnd : Tensor [n] Bool) (x y : Tensor [n] F32) (l : Fin n) :
    (tl.where cnd x y).get1 l =
      if cnd.get1 l then x.get1 l else y.get1 l := rfl

/-- A broadcast scalar's value at a lane of a rank-1 block. -/
theorem get_bc {α : Type} {n : Nat} (a : α) (l : Fin n) : (bc a : Tensor [n] α).get1 l = a :=
  rfl

/-- An element of a tile is a lane of its block. -/
theorem tile_lane {p B n j : Nat} (h : Tile p B n j) :
    ∃ l : Fin (B - 0), j = p * B + l := by
  obtain ⟨h1, h2, -⟩ := h
  exact ⟨⟨j - p * B, by omega⟩, by show j = p * B + (j - p * B); omega⟩

/-- The read footprint of program `p`: its tile of `x`. -/
def R (d : Inst) (p : Nat) : Set Int := d.x.tile p d.BLOCK_SIZE d.n

/-- The write footprint of program `p`: its tile of `output`. -/
def W (d : Inst) (p : Nat) : Set Int := d.output.tile p d.BLOCK_SIZE d.n

/-- What element `j` ends as, given its initial `a` and final `c`, for a launch whose `p` is in range:
`c` is `+0` if the lane is dropped, and within the division rule's error of `a / (1 - p)` if it is kept. -/
def Qe (d : Inst) (j : Nat) (a c : F32) : Prop :=
  PRange d →
    (FloatV.lt (p32 d) (randF32 d.seed j) = false → c = FloatV.ofPat 0) ∧
    (FloatV.lt (p32 d) (randF32 d.seed j) = true → a.isFinite = true →
      |a.toRat / (divisor d).toRat| ≤ 2 ^ 126 →
      c.isFinite = true ∧
      |c.toRat - a.toRat / (divisor d).toRat| ≤
        2 ^ (-22 : ℤ) * |a.toRat / (divisor d).toRat| + 2 ^ (-148 : ℤ))

/-- What program `p` leaves in its own memory `m`: every element of its tile of `output` is read
from `m`, and ends as `Qe` says. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ j, Tile p d.BLOCK_SIZE d.n j → ∃ a c : F32,
    init.read .f32 (d.x.ptr j).addr = some a ∧
    m.read .f32 (d.output.ptr j).addr = some c ∧ Qe d j a c

/-- **One program.** Program `p` of the grid, run alone from `init`, is safe, reads its tile of
`x`, writes its tile of `output`, and leaves there either `0` or the quotient. -/
theorem safe_program {sg : Bool} {w : Nat} {d : Inst} (hd : d.ok) (seed : IntV sg w)
    (hk0 : (seed.cast : U64).bits.setWidth 32 = key0 d.seed)
    (hk1 : ((seed.cast : U64).bits >>> 32).setWidth 32 = key1 d.seed)
    {init : Mem} (hpre : Pre d init) (E : Env) {p : Nat} (hp : p < grid d)
    (hdivt : ∀ x y : F32, ∃ r, E.P.div .binary32 x y r)
    (hdivfull : ∀ (x y r : F32), E.P.div .binary32 x y r → x.isFinite = true →
      y.isFinite = true → y.toRat ≠ 0 → |x.toRat / y.toRat| ≤ 2 ^ 126 →
      r.isFinite = true ∧
      |r.toRat - x.toRat / y.toRat| ≤ 2 ^ (-22 : ℤ) * |x.toRat / y.toRat| + 2 ^ (-148 : ℤ)) :
    Safe E (R d p) (W d p) (fun _ m => Q d init p m) init
      (do
        let x ← tl.load (d.x.ptr 0 + offs p d.BLOCK_SIZE) (some (mask p d.BLOCK_SIZE d.n))
        let random ← tl.rand seed (offs p d.BLOCK_SIZE)
        let one_minus_p ← tl.sub (Tensor.scalar one32) (Tensor.scalar (p32 d))
        let q ← tl.div x (bc one_minus_p.item)
        tl.store (d.output.ptr 0 + offs p d.BLOCK_SIZE)
          (tl.where (Tensor.flt (bc (p32 d)) random) q (bc (FloatV.litF32 (FloatV.ofPat 0))))
          (some (mask p d.BLOCK_SIZE d.n))) := by
  obtain ⟨hvx, hvo⟩ := hpre
  have hfit : Fits p d.BLOCK_SIZE := fits hd hp
  refine safe_load_block d.x hfit hd.n_int32 (x_len hd) hvx subset_rfl fun vx hx _ => ?_
  refine safe_rand (seed := seed) fun r hr => ?_
  refine safe_sub fun dsub hsub => ?_
  refine safe_div (fun i => hdivt (vx.get i) dsub.item) fun q hq => ?_
  refine safe_last (safe_store_block d.output hfit hd.n_int32 (output_len hd) hvo subset_rfl
    fun m' hm' _ _ => safe_ret ?_)
  intro j hj
  obtain ⟨l, rfl⟩ := tile_lane hj
  have hl : p * d.BLOCK_SIZE + l < d.n := hj.2.2
  have hrand : r.get1 l = randF32 d.seed (p * d.BLOCK_SIZE + l) := by
    obtain ⟨v, hv, hvv⟩ := hr (l, ())
    exact lane_rand (d := d) (p := p) seed hk0 hk1 hfit l hv hvv
  have hkeep : (Tensor.flt (bc (p32 d)) r).get1 l =
      FloatV.lt (p32 d) (randF32 d.seed (p * d.BLOCK_SIZE + l)) := by
    show FloatV.lt (p32 d) (r.get1 l) =
      FloatV.lt (p32 d) (randF32 d.seed (p * d.BLOCK_SIZE + l))
    rw [hrand]
  refine ⟨vx.get1 l, _, hx l hl, hm' l hl, fun hpr => ⟨?_, ?_⟩⟩
  · intro hk
    have hval : (tl.where (Tensor.flt (bc (p32 d)) r) q
        (bc (FloatV.litF32 (FloatV.ofPat 0)))).get1 l = FloatV.ofPat 0 := by
      rw [get_where_block, hkeep, hk]
      simp [get_bc]
    exact hval
  · intro hk hafin hqmax
    have hval : (tl.where (Tensor.flt (bc (p32 d)) r) q
        (bc (FloatV.litF32 (FloatV.ofPat 0)))).get1 l = q.get1 l := by
      rw [get_where_block, hkeep, hk]
      simp
    rw [hval]
    have hsub' : FloatV.NaNEq (FloatV.sub one32 (p32 d)) dsub.item := hsub ()
    have hnan : (FloatV.sub one32 (p32 d)).isNaN = false :=
      (FloatV.isFinite_iff.mp (divisor_isFinite hpr)).1
    have hy : dsub.item = divisor d := by
      have h := FloatV.NaNEq.eq hsub' hnan
      rw [h, divisor_eq]
    have hlt : FloatV.lt (p32 d) (randF32 d.seed (p * d.BLOCK_SIZE + l)) = true := hk
    have hpNaN : (p32 d).isNaN = false := (FloatV.isFinite_iff.mp hpr.fin).1
    have hp1 : (p32 d).toRat < 1 :=
      lt_trans ((FloatV.lt_iff hpNaN (randF32_isFinite d.seed _).1).mp hlt) (randF32_toRat_lt_one d.seed _)
    have hyfin : dsub.item.isFinite = true := by rw [hy]; exact divisor_isFinite hpr
    have hyne : dsub.item.toRat ≠ 0 := by rw [hy]; exact divisor_toRat_ne_zero hpr hp1
    have hqmax' : |(vx.get1 l).toRat / dsub.item.toRat| ≤ 2 ^ 126 := by
      rw [hy]; exact hqmax
    have hres := hdivfull (vx.get1 l) dsub.item (q.get1 l) (hq (l, ()))
      hafin hyfin hyne hqmax'
    rw [hy] at hres
    exact hres

/-- A tile of `output` and a tile of `x`, of any two programs, share no byte (`output_x_disj`: the
tiles lie in the elements of the tensors). -/
theorem tile_disjoint_in {d : Inst} (hd : d.ok) (p q : Nat) :
    Disjoint (d.output.tile p d.BLOCK_SIZE d.n) (d.x.tile q d.BLOCK_SIZE d.n) :=
  by
  have ho : d.output.tile p d.BLOCK_SIZE d.n ≤ d.output.elems (outputElems d) :=
    d.output.elems_mono fun j hj => ⟨j, hj.2.2, rfl⟩
  have hx : d.x.tile q d.BLOCK_SIZE d.n ≤ d.x.elems (xElems d) :=
    d.x.elems_mono fun j hj => ⟨j, hj.2.2, rfl⟩
  exact hd.output_x_disj.mono ho hx

/-- **The claim.** Each program is safe on its own tile (`safe_program`, for the seed's type); the
tiles' footprints are disjoint, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hdivt : ∀ x y : F32, ∃ r, P.div .binary32 x y r := hP.divTotal .binary32
  have hdivfull := hP.divFull
  have hprog : ∀ i : Fin (launch d).size, Safe ((launch d).env P) (R d i) (W d i)
      (fun _ m => Q d init i m) init ((model d).body ((launch d).ctx i)) := by
    intro i
    have hp : (i : Nat) < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
    by_cases h1 : -2 ^ 31 ≤ d.seed ∧ d.seed < 2 ^ 31
    · have hb : ((IntV.ofInt d.seed : I32).cast : U64).bits = BitVec.ofInt 64 d.seed :=
        cast_u64_of_i32 d.seed h1.1 h1.2
      have hm : model d = Translated.Claims.SeededDropout.gen__seeded_dropout_i32 (d.x.ptr 0) (d.output.ptr 0) (IntV.ofNat d.n) (p32 d) (IntV.ofInt d.seed : I32) d.BLOCK_SIZE := by
        unfold model
        rw [ite_eq_left h1]; rfl
      rw [hm, body_eq_i32 d (IntV.ofInt d.seed : I32) ((launch d).ctx i), launch_pid d i]
      exact safe_program hd (IntV.ofInt d.seed : I32) (by rw [hb]; exact ofInt64_setWidth d.seed)
        (by rw [hb]; exact ofInt64_hi d.seed) hpre _ hp hdivt hdivfull
    · have h2 : d.seed < 2 ^ 63 := hd.seed_pyint.2
      have hb : ((IntV.ofInt d.seed : I64).cast : U64).bits = BitVec.ofInt 64 d.seed :=
        cast_u64_of_i64 d.seed
      have hm : model d = Translated.Claims.SeededDropout.gen__seeded_dropout_i64 (d.x.ptr 0) (d.output.ptr 0) (IntV.ofNat d.n) (p32 d) (IntV.ofInt d.seed : I64) d.BLOCK_SIZE := by
        unfold model
        rw [ite_eq_right h1]; rfl
      rw [hm, body_eq_i64 d (IntV.ofInt d.seed : I64) ((launch d).ctx i), launch_pid d i]
      exact safe_program hd (IntV.ofInt d.seed : I64) (by rw [hb]; exact ofInt64_setWidth d.seed)
        (by rw [hb]; exact ofInt64_hi d.seed) hpre _ hp hdivt hdivfull
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d init i m)
    (launch_valid hd) hprog ?_ ?_ ?_
  · intro i j hij
    have hij' : (i : Nat) ≠ j := fun h => hij (Fin.ext h)
    simp only [R, W]
    exact Disjoint.union_right (tile_disjoint_in hd _ _) (d.output.tile_disjoint hij')
  · intro i
    simp only [R, W]
    exact (tile_disjoint_in hd _ _).symm
  · intro fin hloc hfr
    have hB := block_pos hd
    have key : ∀ j, j < d.n → ∃ a c : F32, init.read .f32 (d.x.ptr j).addr = some a ∧
        fin.read .f32 (d.output.ptr j).addr = some c ∧ Qe d j a c := by
      intro j hj
      have hp : j / d.BLOCK_SIZE < (launch d).size :=
        lt_of_lt_of_eq (div_lt_grid hd hj) (launch_size d).symm
      have ht : Tile (j / d.BLOCK_SIZE) d.BLOCK_SIZE d.n j := tile_div hB hj
      obtain ⟨m, hQ, hagree⟩ := hloc ⟨j / d.BLOCK_SIZE, hp⟩
      obtain ⟨a, c, ha, hc, hq⟩ := hQ j ht
      refine ⟨a, c, ha, ?_, hq⟩
      rw [← hc]
      exact Mem.read_congr fun x hx => hagree x (Or.inr (d.output.span_sub_tile ht hx))
    let pick : Mem → Buf .f32 → Nat → F32 := fun m b j => (m.read .f32 (b.ptr j).addr).getD default
    have hx : ∀ j, j < d.n → ∀ a, init.read .f32 (d.x.ptr j).addr = some a → pick init d.x j = a := by
      intro j _ a ha; simp only [pick, ha, Option.getD_some]
    have ho : ∀ j, j < d.n → ∀ c, fin.read .f32 (d.output.ptr j).addr = some c →
        pick fin d.output j = c := by
      intro j _ c hc; simp only [pick, hc, Option.getD_some]
    refine ⟨pick init d.x, pick fin d.output, ?_, ?_, ⟨?_, ?_⟩, fun z hz => hfr z fun i hzi => hz ?_⟩
    · intro i0 hi0
      obtain ⟨a, c, ha, -, -⟩ := key i0 hi0
      simp only [xIdx]; rw [ha, hx i0 hi0 a ha]
    · intro i0 hi0
      obtain ⟨a, c, -, hc, -⟩ := key i0 hi0
      simp only [outputIdx]; rw [hc, ho i0 hi0 c hc]
    · -- dropped
      intro hprem j hj hnot
      have hpr := pRange_of hprem
      obtain ⟨a, c, ha, hc, hq⟩ := key j hj
      rw [ho j hj c hc]
      have hnlt : FloatV.lt (p32 d) (randF32 d.seed j) = false := by
        by_contra hne
        have hlt : FloatV.lt (p32 d) (randF32 d.seed j) = true := by simpa using hne
        have hlt' := (FloatV.lt_iff (FloatV.isFinite_iff.mp hpr.fin).1
          (randF32_isFinite d.seed j).1).mp hlt
        refine hnot ⟨hpr.fin, (randF32_isFinite d.seed j).2, ?_⟩
        simp only [FloatV.toReal]; exact_mod_cast hlt'
      left
      rw [(hq hpr).1 hnlt]
      decide +kernel
    · -- kept
      intro hprem
      have hpr := pRange_of hprem
      refine ⟨p32 d, ⟨hpr.fin, hpr.fin, rfl⟩, ?_⟩
      intro j hj hlt hxfin hmax
      obtain ⟨a, c, ha, hc, hq⟩ := key j hj
      rw [ho j hj c hc]
      rw [hx j hj a ha] at hxfin hmax ⊢
      have hlt' : FloatV.lt (p32 d) (randF32 d.seed j) = true := by
        refine (FloatV.lt_iff (FloatV.isFinite_iff.mp hpr.fin).1
          (randF32_isFinite d.seed j).1).mpr ?_
        have := hlt.2.2
        simp only [FloatV.toReal] at this; exact_mod_cast this
      have h1 : (FloatV.ofRat (1 : ℚ) : F32) = one32 := by decide +kernel
      have hdiv : FloatV.sub (FloatV.ofRat (1 : ℚ) : F32) (p32 d) = divisor d := by rw [h1]; rfl
      rw [hdiv] at hmax ⊢
      have hdfin := divisor_isFinite hpr
      have hmax' : |a.toRat / (divisor d).toRat| ≤ 2 ^ 126 := by
        have := hmax.2.2
        simp only [FloatV.toReal] at this; exact_mod_cast this
      obtain ⟨hcf, hcb⟩ := (hq hpr).2 hlt' hxfin hmax'
      refine ⟨hcf, hcf, hxfin, hdfin, ?_⟩
      have h := (Rat.cast_le (K := ℝ)).mpr hcb
      push_cast at h
      simp only [FloatV.toReal]
      exact h
    · exact (d.output.elems_mono (T := outputElems d) (fun j hj => ⟨j, hj.2.2, rfl⟩)) hzi

end Claims.SeededDropout
