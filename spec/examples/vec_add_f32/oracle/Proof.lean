import Claim
import TVA.Proof

/-! The oracle proof of the spec's claim `Spec.VecAdd.claim` (the module `Claim`, generated from
`spec.tvs`): the hand-written claim `Claims.VecAdd.claim`, its oracle proof, and the equivalence of the two
claims, in one file. Assembled from the files each section names. -/


-- ===== the hand-written claim (claims/vec_add_f32/Claim.lean)

/-!
# `vec_add_f32`: vector addition, Triton tutorial 01

The kernel is `add_kernel` of `source/01-vector-add.py` (lines 29–54; it reads the module-level
names `triton` and `tl`, lines 23–24). The host `add` (lines 62–78) allocates
`output = torch.empty_like(x)` and launches a 1-D grid of `cdiv(n_elements, 1024)` programs with
`BLOCK_SIZE=1024`. The script calls it on `float32` vectors of `98432` elements (the test, lines
84–93) and of `2^12 … 2^27` elements (the benchmark, lines 107–135); `SETUP.md` lists them.

What is claimed: every covered launch ends normally, element `j < n` of `output` is the IEEE
`float32` sum `x[j] + y[j]` (round to nearest even, up to NaN payload), and every other byte is
unchanged.

The conditions: `BLOCK_SIZE` is a power of two at most `2^20`, `n < 2^31`, each buffer holds at
least `n` elements, and the first `n` elements of `output` share no byte with the first `n`
elements of `x` or of `y`. Every `float32` input is covered.

The only float operation is an IEEE `+`, so the specification uses no device fact.
-/

namespace Claims.VecAdd

open TVA

/-! ## The model -/

/-- `add_kernel` (source lines 29–54). The pointers are `*fp32`, `n_elements` is an `int32` (an
integer argument in `[2, 2^31)`, or `0`; at `1` it is a compile-time constant, which gives the same
model, see `model`), and `BLOCK_SIZE : tl.constexpr` is a Lean parameter. -/
def add_kernel (x_ptr y_ptr output_ptr : Ptr .f32) (n_elements : I32) (BLOCK_SIZE : Nat) : Kernel where
  body ctx := do
    let pid := tl.program_id ctx 0
    -- `pid * BLOCK_SIZE`: the constexpr `BLOCK_SIZE` is built in the dtype the product computes
    -- in, `int32` (the tensor `pid`'s), and the product is `int32` (wrapping).
    let block_start := pid * (IntV.ofNat BLOCK_SIZE : I32)
    let offsets := block_start + tl.arange 0 BLOCK_SIZE
    -- the scalar `n_elements` (`int32`) is compared with every lane, signed
    let mask := offsets.ltS n_elements
    -- masked loads without `other`: the disabled lanes are unspecified
    let x ← tl.load (x_ptr + offsets) (some mask)
    let y ← tl.load (y_ptr + offsets) (some mask)
    -- `x + y`: both operands are loaded values, no product feeds the addition, so the IEEE `tl.add`
    let output ← tl.add x y
    -- `output` is already `float32`, the pointer's dtype: no conversion
    tl.store (output_ptr + offsets) output (some mask)

/-! ## The conditions -/

/-- What the host chooses: the instance of one launch of `add_kernel`. -/
structure Inst where
  /-- `n_elements` (the host passes `output.numel()`). -/
  n : Nat
  /-- `BLOCK_SIZE` (the host passes `1024`). -/
  BLOCK_SIZE : Nat
  /-- `x_ptr`: a contiguous `float32` tensor. -/
  x : Buf .f32
  /-- `y_ptr`: a contiguous `float32` tensor. -/
  y : Buf .f32
  /-- `output_ptr`: a contiguous `float32` tensor. -/
  output : Buf .f32

/-- The instances covered: every block size Triton accepts, every `n` that `n_elements` holds as
an `int32` (`n < 2^31`), buffers of at least `n` elements, and an output whose first `n` elements
share no byte with the first `n` elements of either input. -/
structure Inst.ok (d : Inst) : Prop where
  /-- `BLOCK_SIZE` is a power of two (Triton requires it of `tl.arange`). -/
  block_pow2 : ∃ e, d.BLOCK_SIZE = 2 ^ e
  /-- `BLOCK_SIZE` is at most `2^20` elements (Triton's largest block). -/
  block_le : d.BLOCK_SIZE ≤ 2 ^ 20
  /-- `n < 2^31`: Triton passes `n_elements` as an `int32` (or, at `n = 1`, as a constant), and
  the `int32` offsets `pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)` of the grid `cdiv(n,
  BLOCK_SIZE)` do not wrap. -/
  n_lt : d.n < 2 ^ 31
  /-- `x` has at least `n` elements. -/
  x_len : d.n ≤ d.x.len
  /-- `y` has at least `n` elements. -/
  y_len : d.n ≤ d.y.len
  /-- `output` has at least `n` elements. -/
  output_len : d.n ≤ d.output.len
  /-- The first `n` elements of `output` share no byte with the first `n` elements of `x`. -/
  output_x : Disjoint (d.output.elems {j | j < d.n}) (d.x.elems {j | j < d.n})
  /-- The first `n` elements of `output` share no byte with the first `n` elements of `y`. -/
  output_y : Disjoint (d.output.elems {j | j < d.n}) (d.y.elems {j | j < d.n})

/-- The model on an instance: the kernel's arguments are the buffers' first elements, `n` as an
`int32`, and the block size. At `n = 1` Triton passes `n_elements` as the compile-time constant
`1`; its only use, `offsets < n_elements`, makes it an `int32` tensor before comparing
(`TVA.Triton.Promote`: a comparison first makes a Python number a tensor of its own dtype), so the
model is the same. -/
def model (d : Inst) : Kernel :=
  add_kernel (d.x.ptr 0) (d.y.ptr 0) (d.output.ptr 0) (IntV.ofNat d.n) d.BLOCK_SIZE

/-- The host's launch (source lines 70 and 75): a 1-D grid of `triton.cdiv(n_elements,
BLOCK_SIZE)` programs. The source's only block shape is `[BLOCK_SIZE]` (`tl.arange`, `offsets`,
`mask`, `x`, `y`, `output`). `enable_fp_fusion` is Triton's default (`true`); `grid1` keeps the
defaults `num_ctas = 1`, `launch_pdl = False` and `debug = false`. -/
def launch (d : Inst) : Launch :=
  Launch.grid1 ((d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE) [[d.BLOCK_SIZE]] (fusion := true)

/-- The inputs covered: the three buffers are valid (aligned, inside `[0, 2^64)`, and every byte
present) in the initial memory. Any `float32` values, NaN and infinities included. -/
def Pre (d : Inst) (init : Mem) : Prop :=
  d.x.Valid init ∧ d.y.Valid init ∧ d.output.Valid init

/-! ## The specification -/

/-- What the launch leaves: for each `j < n`, element `j` of `output` is the IEEE `float32` sum
(round to nearest even) of the initial elements `j` of `x` and `y`, up to NaN payload; every byte
outside `output`'s first `n` elements is unchanged. -/
def Post (d : Inst) (init fin : Mem) : Prop :=
  (∀ j : Nat, j < d.n → ∃ a b c : F32,
      init.read .f32 (d.x.ptr j).addr = some a ∧
      init.read .f32 (d.y.ptr j).addr = some b ∧
      fin.read .f32 (d.output.ptr j).addr = some c ∧
      FloatV.NaNEq (FloatV.add a b) c) ∧
    ∀ z, z ∉ d.output.elems {j | j < d.n} → fin z = init z

/-! ## The claim -/

/-- **The claim**: every covered launch of `add_kernel` ends normally with `Post`. -/
def claim : TVA.Claim where
  Inst := Inst
  ok := Inst.ok
  kernel := model
  launch := launch
  Pre := Pre
  Post := Post

/-! ## Not vacuous -/

/-- The host's launch on `n` elements with `BLOCK_SIZE = 2^e`: `x`, `y` and a fresh `output` of `n`
elements each, at the 16-byte-aligned addresses `2^34`, `2·2^34` and `3·2^34`. -/
def mk (n e : Nat) : Inst where
  n := n
  BLOCK_SIZE := 2 ^ e
  x := ⟨2 ^ 34, n⟩
  y := ⟨2 * 2 ^ 34, n⟩
  output := ⟨3 * 2 ^ 34, n⟩

/-- Two buffers whose byte ranges do not meet have first `n` elements that do not meet. -/
theorem elems_disjoint_of_lt {b c : Buf .f32} {n : Nat} (hb : n ≤ b.len) (hc : n ≤ c.len)
    (h : b.base + b.len * 4 ≤ c.base ∨ c.base + c.len * 4 ≤ b.base) :
    Disjoint (b.elems {j | j < n}) (c.elems {j | j < n}) := by
  refine Buf.elems_disjoint_of b c ?_ (fun j hj => by simp only [Set.mem_ofPred_eq] at hj; omega)
    (fun j hj => by simp only [Set.mem_ofPred_eq] at hj; omega)
  rw [Set.disjoint_left]
  intro x hx hy
  simp only [Buf.bytes, Set.mem_ofPred_eq, DType.bytes] at hx hy
  omega

/-- Every host launch on `n < 2^31` elements with a block size `2^e ≤ 2^20` is covered. -/
theorem mk_ok {n e : Nat} (hn : n < 2 ^ 31) (he : e ≤ 20) : (mk n e).ok where
  block_pow2 := ⟨e, rfl⟩
  block_le := Nat.pow_le_pow_right (by norm_num) he
  n_lt := hn
  x_len := le_refl _
  y_len := le_refl _
  output_len := le_refl _
  output_x := elems_disjoint_of_lt (le_refl _) (le_refl _) (Or.inr (by
    simp only [mk]; push_cast; omega))
  output_y := elems_disjoint_of_lt (le_refl _) (le_refl _) (Or.inr (by
    simp only [mk]; push_cast; omega))

/-- A memory in which every byte is present (and `0`). -/
def testMem : Mem := fun _ => some 0

theorem claim_satisfiable : claim.Satisfiable := by
  refine ⟨mk 98432 10, testMem, mk_ok (by norm_num) (by norm_num), ?_, ?_, ?_⟩
  all_goals
    refine ⟨by norm_num [mk], by norm_num [mk, DType.bytes], by norm_num [mk, DType.bytes],
      fun _ _ => by simp [testMem]⟩

/-! ## Coverage of the script's launches (`SETUP.md`)

`add(x, y)` with `BLOCK_SIZE = 1024 = 2^10`: the test's `98432` elements (line 85) and the
benchmark's `2^12, …, 2^27` (line 110). -/

def setup_test_98432 : Inst := mk 98432 10
theorem setup_test_98432_ok : setup_test_98432.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p12 : Inst := mk (2 ^ 12) 10
theorem setup_bench_2p12_ok : setup_bench_2p12.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p13 : Inst := mk (2 ^ 13) 10
theorem setup_bench_2p13_ok : setup_bench_2p13.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p14 : Inst := mk (2 ^ 14) 10
theorem setup_bench_2p14_ok : setup_bench_2p14.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p15 : Inst := mk (2 ^ 15) 10
theorem setup_bench_2p15_ok : setup_bench_2p15.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p16 : Inst := mk (2 ^ 16) 10
theorem setup_bench_2p16_ok : setup_bench_2p16.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p17 : Inst := mk (2 ^ 17) 10
theorem setup_bench_2p17_ok : setup_bench_2p17.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p18 : Inst := mk (2 ^ 18) 10
theorem setup_bench_2p18_ok : setup_bench_2p18.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p19 : Inst := mk (2 ^ 19) 10
theorem setup_bench_2p19_ok : setup_bench_2p19.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p20 : Inst := mk (2 ^ 20) 10
theorem setup_bench_2p20_ok : setup_bench_2p20.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p21 : Inst := mk (2 ^ 21) 10
theorem setup_bench_2p21_ok : setup_bench_2p21.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p22 : Inst := mk (2 ^ 22) 10
theorem setup_bench_2p22_ok : setup_bench_2p22.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p23 : Inst := mk (2 ^ 23) 10
theorem setup_bench_2p23_ok : setup_bench_2p23.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p24 : Inst := mk (2 ^ 24) 10
theorem setup_bench_2p24_ok : setup_bench_2p24.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p25 : Inst := mk (2 ^ 25) 10
theorem setup_bench_2p25_ok : setup_bench_2p25.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p26 : Inst := mk (2 ^ 26) 10
theorem setup_bench_2p26_ok : setup_bench_2p26.ok := mk_ok (by norm_num) (by norm_num)
def setup_bench_2p27 : Inst := mk (2 ^ 27) 10
theorem setup_bench_2p27_ok : setup_bench_2p27.ok := mk_ok (by norm_num) (by norm_num)

end Claims.VecAdd


-- ===== its oracle proof (claims/vec_add_f32/oracle/Proof.lean)

/-!
# The proof of `vec_add_f32`

Program `p` of the grid owns the elements `blk d p` (its block of `BLOCK_SIZE` elements, cut at
`n`). It reads them in `x` and `y` and writes them in `output`, so the footprints of distinct
programs are disjoint, and `correct_of_safe` composes the programs:

1. `start_bound`: the block's `int32` offsets do not wrap (`BLOCK_SIZE` divides `2^31`);
2. `safe_program`: one program, walked line by line with the rules of `TVA.Proof.Rules`;
3. `main`: the launch is valid, the footprints are disjoint, and the blocks cover `[0, n)`.
-/

namespace Claims.VecAdd

open TVA

/-- The number of programs, `cdiv(n, BLOCK_SIZE)`. -/
def G (d : Inst) : Nat := (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE

/-- The elements program `p` owns: its block, cut at `n`. -/
def blk (d : Inst) (p : Nat) : Set Nat :=
  {j | p * d.BLOCK_SIZE ≤ j ∧ j < p * d.BLOCK_SIZE + d.BLOCK_SIZE ∧ j < d.n}

/-- Program `p` reads its block of `x` and `y`. -/
def R (d : Inst) (p : Nat) : Set Int := d.x.elems (blk d p) ∪ d.y.elems (blk d p)

/-- Program `p` writes its block of `output`. -/
def W (d : Inst) (p : Nat) : Set Int := d.output.elems (blk d p)

/-- After program `p`, each element of its block of `output` is the sum of the initial `x` and `y`. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ j ∈ blk d p, ∃ a b c : F32,
    init.read .f32 (d.x.ptr j).addr = some a ∧ init.read .f32 (d.y.ptr j).addr = some b ∧
    m.read .f32 (d.output.ptr j).addr = some c ∧ FloatV.NaNEq (FloatV.add a b) c

/-- A program's block start and end fit in `int32`: `p · B < n` and, since `B` divides `2^31`,
`p · B + B ≤ 2^31`. -/
theorem start_bound {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d) :
    p * d.BLOCK_SIZE < d.n ∧ p * d.BLOCK_SIZE + d.BLOCK_SIZE ≤ 2 ^ 31 := by
  obtain ⟨e, he⟩ := hd.block_pow2
  have hB : 0 < d.BLOCK_SIZE := by rw [he]; positivity
  have hlt : p * d.BLOCK_SIZE < d.n := by
    have h1 := (Nat.le_div_iff_mul_le hB).mp (Nat.succ_le_of_lt hp)
    rw [Nat.succ_mul] at h1
    omega
  refine ⟨hlt, ?_⟩
  have he20 : e ≤ 20 := by
    by_contra h
    have : 2 ^ 21 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)
    have := hd.block_le
    omega
  have h31 : 2 ^ 31 = 2 ^ (31 - e) * 2 ^ e := by rw [← pow_add]; congr 1; omega
  have hp' : p < 2 ^ (31 - e) := by
    by_contra h
    have h2 := Nat.mul_le_mul_right (2 ^ e) (Nat.le_of_not_lt h)
    rw [← h31, ← he] at h2
    have := hd.n_lt
    omega
  rw [he, h31, ← Nat.succ_mul]
  exact Nat.mul_le_mul_right _ hp'

/-- **One program** of the launch, the one with `program_id(0) = p`, is safe from `init`: it
reads its block of `x` and `y`, writes its block of `output`, and ends with `Q`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env) {p : Nat}
    (hp : p < G d) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d p) (W d p) (fun _ m => Q d init p m) init ((model d).body c) := by
  obtain ⟨hlt, hend⟩ := start_bound hd hp
  obtain ⟨hvx, hvy, hvo⟩ := hpre
  have hB : d.BLOCK_SIZE ≤ 2 ^ 20 := hd.block_le
  have hn31 : d.n < 2 ^ 31 := hd.n_lt
  have hp31 : p < 2 ^ 31 := by
    obtain ⟨e, he⟩ := hd.block_pow2
    have : 1 ≤ d.BLOCK_SIZE := by rw [he]; exact Nat.one_le_two_pow
    have : p ≤ p * d.BLOCK_SIZE := Nat.le_mul_of_pos_right p this
    omega
  -- the lanes: lane `i` is element `p · B + i`, enabled when it is below `n`
  let g : Idx [d.BLOCK_SIZE - 0] → Nat := fun i => p * d.BLOCK_SIZE + i.1.val
  let en : Idx [d.BLOCK_SIZE - 0] → Bool := fun i => decide (p * d.BLOCK_SIZE + i.1.val < d.n)
  have hpid : (tl.program_id c 0).toInt = (p : Int) := by
    rw [tl.program_id, hc]
    exact IntV.I32.toInt_ofNat (by omega)
  have hstart : (tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32)).toInt =
      ((p * d.BLOCK_SIZE : Nat) : Int) :=
    IntV.I32.mul_nat hpid (IntV.I32.toInt_ofNat (by omega)) (by omega)
  have hoff : ∀ i : Idx [d.BLOCK_SIZE - 0],
      ((tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32) + tl.arange 0 d.BLOCK_SIZE).get i).toInt
        = ((g i : Nat) : Int) := by
    rintro ⟨i, ⟨⟩⟩
    exact IntV.I32.toInt_sadd_arange hstart (by omega) i
  have hn : (IntV.ofNat d.n : I32).toInt = (d.n : Int) := IntV.I32.toInt_ofNat hd.n_lt
  have hmask : ∀ i, ((tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32) +
      tl.arange 0 d.BLOCK_SIZE).ltS (IntV.ofNat d.n : I32)).get i = en i := by
    intro i
    simp only [Tensor.get_ltS, IntV.lt_eq, hoff i, hn, en, g]
    norm_cast
  have hin : ∀ (b : Buf .f32), d.n ≤ b.len → ∀ i, en i = true → g i < b.len := by
    intro b hb i hi
    simp only [en, decide_eq_true_eq] at hi
    show p * d.BLOCK_SIZE + i.1.val < b.len
    omega
  have hblk : ∀ i, en i = true → g i ∈ blk d p := by
    intro i hi
    simp only [en, decide_eq_true_eq] at hi
    have := i.1.isLt
    exact ⟨Nat.le_add_right _ _, by show p * d.BLOCK_SIZE + i.1.val < _; omega, hi⟩
  have himg : Buf.img g en ⊆ blk d p := by
    rintro _ ⟨i, hi, rfl⟩; exact hblk i hi
  have hptr : ∀ (b : Buf .f32) i, (b.ptr 0 + (tl.program_id c 0 * (IntV.ofNat d.BLOCK_SIZE : I32) +
      tl.arange 0 d.BLOCK_SIZE)).get i = b.ptr (g i : Int) := by
    intro b i
    show (b.ptr 0).offset _ = _
    rw [hoff i, Buf.ptr_offset, zero_add]
  simp only [model, add_kernel]
  refine safe_load_buf d.x (Buf.addrs_of_get d.x hmask (fun i _ => hptr d.x i)) (hin d.x hd.x_len)
    hvx (fun z hz => Or.inl (d.x.elems_mono himg hz)) fun vx hx _ => ?_
  refine safe_load_buf d.y (Buf.addrs_of_get d.y hmask (fun i _ => hptr d.y i)) (hin d.y hd.y_len)
    hvy (fun z hz => Or.inr (d.y.elems_mono himg hz)) fun vy hy _ => ?_
  refine safe_add fun vo hvadd => ?_
  refine safe_last ?_
  refine safe_store_buf d.output (Buf.addrs_of_get d.output hmask (fun i _ => hptr d.output i))
    (hin d.output hd.output_len) ?_ hvo (d.output.elems_mono himg) fun m' hm' _ _ => safe_ret ?_
  · intro i j _ _ h
    rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩
    dsimp only [g] at h
    exact Prod.ext (Fin.ext (by dsimp only; omega)) rfl
  · intro j ⟨hj1, hj2, hj3⟩
    have hjB : j - p * d.BLOCK_SIZE < d.BLOCK_SIZE - 0 := by omega
    let i : Idx [d.BLOCK_SIZE - 0] := (⟨j - p * d.BLOCK_SIZE, hjB⟩, ())
    have hgi : g i = j := by simp only [g, i]; omega
    have hei : en i = true := by simp only [en, decide_eq_true_eq]; rw [← hgi] at hj3; exact hj3
    refine ⟨vx.get i, vy.get i, vo.get i, ?_, ?_, ?_, ?_⟩
    · have := hx i hei; rwa [hgi] at this
    · have := hy i hei; rwa [hgi] at this
    · have := hm' i hei; rwa [hgi] at this
    · simpa using hvadd i

/-- The blocks of distinct programs are disjoint. -/
theorem blk_disjoint {d : Inst} {p q : Nat} (hpq : p ≠ q) : Disjoint (blk d p) (blk d q) := by
  rw [Set.disjoint_left]
  rintro j ⟨hp1, hp2, -⟩ ⟨hq1, hq2, -⟩
  have hB : 0 < d.BLOCK_SIZE := by omega
  have e1 : j / d.BLOCK_SIZE = p := Nat.div_eq_of_lt_le hp1 (by rw [Nat.succ_mul]; exact hp2)
  have e2 : j / d.BLOCK_SIZE = q := Nat.div_eq_of_lt_le hq1 (by rw [Nat.succ_mul]; exact hq2)
  exact hpq (e1.symm.trans e2)

/-- A block holds elements below `n` only. -/
theorem blk_sub {d : Inst} (p : Nat) : blk d p ⊆ {j | j < d.n} := fun _ h => h.2.2

/-- Element `j < n` is in the block of program `j / B`, and that program is in the grid. -/
theorem mem_blk {d : Inst} (hd : d.ok) {j : Nat} (hj : j < d.n) :
    j ∈ blk d (j / d.BLOCK_SIZE) ∧ j / d.BLOCK_SIZE < G d := by
  obtain ⟨e, he⟩ := hd.block_pow2
  have hB : 0 < d.BLOCK_SIZE := by rw [he]; positivity
  have h1 := Nat.div_mul_le_self j d.BLOCK_SIZE
  have h2 := Nat.lt_div_mul_add (a := j) hB
  refine ⟨⟨h1, h2, hj⟩, ?_⟩
  apply Nat.lt_of_succ_le
  rw [G, Nat.le_div_iff_mul_le hB, Nat.succ_mul]
  omega

/-- **The claim.** Each program is safe on its own block (`safe_program`); the blocks' footprints
are disjoint, and together they give `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hB : 0 < d.BLOCK_SIZE := by obtain ⟨e, he⟩ := hd.block_pow2; rw [he]; positivity
  have hsize : (launch d).size = G d := by simp [launch, G]
  have hW : ∀ p, W d p ⊆ d.output.elems {j | j < d.n} := fun p => d.output.elems_mono (blk_sub p)
  have hRx : ∀ p, d.x.elems (blk d p) ⊆ d.x.elems {j | j < d.n} := fun p => d.x.elems_mono (blk_sub p)
  have hRy : ∀ p, d.y.elems (blk d p) ⊆ d.y.elems {j | j < d.n} := fun p => d.y.elems_mono (blk_sub p)
  have hWR : ∀ p q, Disjoint (W d p) (R d q) := fun p q =>
    Disjoint.union_right (hd.output_x.mono (hW p) (hRx q)) (hd.output_y.mono (hW p) (hRy q))
  refine correct_of_safe (fun i => R d i) (fun i => W d i) (fun i m => Q d init i m) ?_
    (fun i => ?_) ?_ ?_ ?_
  · -- the launch is valid
    refine Launch.valid_grid1 ?_ ?_
    · show (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE < 2 ^ 31
      rw [Nat.div_lt_iff_lt_mul hB]
      have := hd.n_lt
      omega
    · intro s hs
      simp only [List.mem_singleton] at hs
      subst hs
      exact ⟨by simpa using hd.block_pow2, by simpa using hd.block_le⟩
  · -- program `i`
    have hi : (i : Nat) < G d := hsize ▸ i.isLt
    refine safe_program hd hpre _ hi _ ?_
    simp only [Launch.ctx, launch, Launch.grid1]
    exact Nat.mod_eq_of_lt (by simpa [G] using hi)
  · -- no program writes what another reads or writes
    intro i j hij
    refine Disjoint.union_right (hWR i j) (d.output.elems_disjoint (blk_disjoint ?_))
    exact fun h => hij (Fin.ext h)
  · -- no program reads what it writes
    intro i
    exact (hWR i i).symm
  · -- the programs' results give `Post`
    intro fin hloc hfr
    refine ⟨fun j hj => ?_, fun z hz => hfr z fun i hzi => hz (hW i hzi)⟩
    obtain ⟨hjb, hjG⟩ := mem_blk hd hj
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨j / d.BLOCK_SIZE, hsize ▸ hjG⟩
    obtain ⟨a, b, c, ha, hb, hc, hab⟩ := hQ j hjb
    refine ⟨a, b, c, ha, hb, ?_, hab⟩
    rw [Mem.read_congr fun x hx => hagree x (Or.inr (d.output.span_sub_elems hjb hx))]
    exact hc

end Claims.VecAdd


-- ===== equiv/Common.lean

/-! Two claims that cover corresponding instances and memories, run the same model with the same
launch, and ask for equivalent final memories are equivalent. -/

namespace TVA.Claim

theorem holds_iff_of_equiv (c₁ c₂ : TVA.Claim) (e : c₁.Inst ≃ c₂.Inst)
    (hok : ∀ d, c₁.ok d ↔ c₂.ok (e d))
    (hk : ∀ d, c₁.kernel d = c₂.kernel (e d))
    (hl : ∀ d, c₁.launch d = c₂.launch (e d))
    (hpre : ∀ d, c₁.ok d → ∀ m, c₁.Pre d m ↔ c₂.Pre (e d) m)
    (hpost : ∀ d, c₁.ok d → ∀ m, c₁.Pre d m → ∀ m', c₁.Post d m m' ↔ c₂.Post (e d) m m') :
    c₁.Holds ↔ c₂.Holds := by
  constructor
  · intro h P hP d₂ hok₂ init hpre₂
    obtain ⟨d, rfl⟩ := e.surjective d₂
    have hok₁ := (hok d).2 hok₂
    have hpre₁ := (hpre d hok₁ init).2 hpre₂
    have := h P hP d hok₁ init hpre₁
    rw [hk, hl] at this
    have hP' : c₁.Post d init = c₂.Post (e d) init := funext fun m' => propext (hpost d hok₁ init hpre₁ m')
    rwa [hP'] at this
  · intro h P hP d hok₁ init hpre₁
    have := h P hP (e d) ((hok d).1 hok₁) init ((hpre d hok₁ init).1 hpre₁)
    rw [hk, hl]
    have hP' : c₁.Post d init = c₂.Post (e d) init := funext fun m' => propext (hpost d hok₁ init hpre₁ m')
    rwa [hP']

/-- `∀ i < n, i < L` says `n ≤ L`. -/
theorem forall_lt_iff_le {n L : Nat} : (∀ i, i < n → i < L) ↔ n ≤ L := by
  constructor
  · intro h
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · exact Nat.zero_le _
    · have := h (n - 1) (by omega); omega
  · intro h i hi; omega

end TVA.Claim


-- ===== the equivalence (examples/vec_add_f32/EquivProof.lean)

/-! The spec's claim (`Spec.VecAdd.claim`, generated from `spec.tvs`) is equivalent to the
hand-written claim `Claims.VecAdd.claim` (`claims/vec_add_f32/Claim.lean`). -/

namespace Spec.VecAdd

open TVA

/-- The two claims' instances: the same fields. -/
def instEquiv : Spec.VecAdd.Inst ≃ Claims.VecAdd.Inst where
  toFun d := ⟨d.n, d.BLOCK_SIZE, d.x, d.y, d.output⟩
  invFun d := ⟨d.n, d.BLOCK_SIZE, d.x, d.y, d.output⟩
  left_inv d := rfl
  right_inv d := rfl

theorem elems_eq (d : Inst) : xElems d = {j | j < d.n} ∧ yElems d = {j | j < d.n} ∧
    outputElems d = {j | j < d.n} := by
  refine ⟨?_, ?_, ?_⟩ <;> ext e <;> simp [xElems, yElems, outputElems, xIdx, yIdx, outputIdx]

theorem ok_iff (d : Inst) : d.ok ↔ (instEquiv d).ok := by
  obtain ⟨hx, hy, ho⟩ := elems_eq d
  constructor
  · intro h
    have hb := h.blocks [d.BLOCK_SIZE] (by simp [blockShapes])
    simp only [Shape.TritonOk, List.mem_singleton, forall_eq, List.prod_cons, List.prod_nil,
      mul_one] at hb
    refine ⟨hb.1, hb.2, h.n_int32, TVA.Claim.forall_lt_iff_le.1 h.x_fits,
      TVA.Claim.forall_lt_iff_le.1 h.y_fits, TVA.Claim.forall_lt_iff_le.1 h.output_fits, ?_, ?_⟩
    · have := h.output_x_disj; rw [ho, hx] at this; exact this
    · have := h.output_y_disj; rw [ho, hy] at this; exact this
  · intro h
    dsimp only [instEquiv, Equiv.coe_fn_mk] at h
    obtain ⟨e, he⟩ := h.block_pow2
    have hB : 1 ≤ d.BLOCK_SIZE := by rw [show d.BLOCK_SIZE = 2 ^ e from he]; exact Nat.one_le_two_pow
    refine ⟨h.n_lt, TVA.Claim.forall_lt_iff_le.2 h.x_len, TVA.Claim.forall_lt_iff_le.2 h.y_len,
      TVA.Claim.forall_lt_iff_le.2 h.output_len, ?_, ?_, ?_, ?_⟩
    · rw [ho, hx]; exact h.output_x
    · rw [ho, hy]; exact h.output_y
    · have : (d.n + d.BLOCK_SIZE - 1) / d.BLOCK_SIZE ≤ d.n := by
        rw [Nat.div_le_iff_le_mul_add_pred (by omega)]
        have : d.n ≤ d.BLOCK_SIZE * d.n := Nat.le_mul_of_pos_left _ (by omega)
        omega
      have := h.n_lt; dsimp only at this; omega
    · intro s hs
      simp only [blockShapes, List.mem_singleton] at hs
      subst hs
      exact ⟨by simpa using h.block_pow2, by simpa using h.block_le⟩

theorem post_iff (d : Inst) (init fin : Mem) :
    Post d init fin ↔ Claims.VecAdd.Post (instEquiv d) init fin := by
  obtain ⟨-, -, ho⟩ := elems_eq d
  constructor
  · rintro ⟨x, y, o, hx, hy, ho', ⟨hs⟩, hf⟩
    refine ⟨fun j hj => ⟨x j, y j, o j, hx j hj, hy j hj, ho' j hj, ?_⟩, ?_⟩
    · rcases hs j hj with h | h
      · exact Or.inl h.symm
      · exact Or.inr ⟨h.2, h.1⟩
    · rw [ho] at hf; exact hf
  · rintro ⟨h, hf⟩
    dsimp only [instEquiv, Equiv.coe_fn_mk] at h hf
    classical
    let pick := fun (m : Mem) (b : Buf .f32) (j : Nat) => (m.read .f32 (b.ptr j).addr).getD default
    refine ⟨pick init d.x, pick init d.y, pick fin d.output, ?_, ?_, ?_, ⟨?_⟩, ?_⟩
    · intro j hj; obtain ⟨a, b, c, ha, hb, hc, -⟩ := h j hj; simp only [pick, xIdx, ha, Option.getD_some]
    · intro j hj; obtain ⟨a, b, c, ha, hb, hc, -⟩ := h j hj; simp only [pick, yIdx, hb, Option.getD_some]
    · intro j hj; obtain ⟨a, b, c, ha, hb, hc, -⟩ := h j hj; simp only [pick, outputIdx, hc, Option.getD_some]
    · intro j hj
      obtain ⟨a, b, c, ha, hb, hc, hab⟩ := h j hj
      simp only [pick, ha, hb, hc, Option.getD_some]
      rcases hab with h | h
      · exact Or.inl h.symm
      · exact Or.inr ⟨h.2, h.1⟩
    · rw [ho]; exact hf

/-- **The spec means what the hand-written claim says.** -/
theorem claim_iff : Spec.VecAdd.claim.Holds ↔ Claims.VecAdd.claim.Holds :=
  TVA.Claim.holds_iff_of_equiv Spec.VecAdd.claim Claims.VecAdd.claim instEquiv ok_iff
    (fun _ => rfl) (fun _ => rfl) (fun _ _ _ => Iff.rfl)
    (fun d _ init _ fin => post_iff d init fin)

end Spec.VecAdd


-- ===== the proof of the spec's claim (examples/vec_add_f32/Main.lean)
/-! **The spec's claim is proved**: the oracle proof of the hand-written claim
(`claims/vec_add_f32/oracle/Proof.lean`, `Claims.VecAdd.main`) carries over through the
equivalence `claim_iff`. -/

theorem Spec.VecAdd.main : Spec.VecAdd.claim.Holds :=
  Spec.VecAdd.claim_iff.2 Claims.VecAdd.main


