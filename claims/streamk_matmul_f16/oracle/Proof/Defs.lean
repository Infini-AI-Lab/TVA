import TVA.Proof
import Claim

/-!
# The proof's own quantities

The exact quantities the proof's per-element and per-program invariants are stated in (in `ℚ`), and accessors for the generated conditions.
-/

namespace Claims.StreamKMatmul

open TVA

/-- The number of `tl.dot` steps of a whole tile: `iters_per_tile = cdiv(K, 64)` (line 38). -/
def stepsK (K : Nat) : Nat := (K + 63) / 64

/-- The exact dot product of row values `va` and column values `vb` over `k < K`. -/
def dotSum (va vb : Nat → F16) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, (va k).toRat * (vb k).toRat

/-- The magnitude by which the tensor core aligns a `float16` operand value `q`: `0` for `0`, and
otherwise `|q|`, or the smallest normal magnitude `2^-14` when `|q|` is below it (a subnormal). It is
`|q|` for zero and normal values. The library's `Device.liftMag .f16`, which `Device.DotF16`
counts its magnitudes by. -/
def mag16 (q : ℚ) : ℚ := if q = 0 then 0 else max |q| (2 ^ (-14 : ℤ))

/-- The products of chunk `t`: `k ∈ [64·t, min(64·t + 64, K))`. -/
def chunk (K t : Nat) : Finset Nat := Finset.Ico (64 * t) (min (64 * t + 64) K)

/-- The exact sum of chunk `t`, `Σ_{k ∈ chunk t} va k · vb k`. -/
def chunkSum (va vb : Nat → F16) (K t : Nat) : ℚ :=
  ∑ k ∈ chunk K t, (va k).toRat * (vb k).toRat

/-- The lifted magnitude of chunk `t`, `Σ_{k ∈ chunk t} mag16 (va k) · mag16 (vb k)`: the
`Σ liftMag a · liftMag b` of `DotF16` for that `tl.dot`. -/
def chunkMag (va vb : Nat → F16) (K t : Nat) : ℚ :=
  ∑ k ∈ chunk K t, mag16 (va k).toRat * mag16 (vb k).toRat

/-- The exact sum of the first `s` chunks, `Σ_{u < s} chunkSum u` (`0` for `s = 0`). -/
def preQ (va vb : Nat → F16) (K s : Nat) : ℚ := ∑ u ∈ Finset.range s, chunkSum va vb K u

/-- The largest exact sum of consecutive chunks ending before chunk `t`:
`max_{s ≤ t} |pre t − pre s|`. A program whose range starts at chunk `s ≤ t` holds, before its
`tl.dot` of chunk `t`, an accumulator of exact value `pre t − pre s`, so this bounds the exact value
of the accumulator at chunk `t` whatever the split of the tile between programs. -/
def devQ (va vb : Nat → F16) (K t : Nat) : ℚ :=
  (Finset.range (t + 1)).sup' Finset.nonempty_range_add_one fun s => |preQ va vb K t - preQ va vb K s|

/-- **The magnitude the tolerance scales with**: `Σ_{t ≤ T} dev t + Σ_{t < T} chunkMag t`,
`T = stepsK K`: the largest exact values a program's accumulator can hold at the `T + 1` chunk
boundaries, whatever the split of the tile between programs, plus the products' lifted magnitudes.
It is what the `tl.dot`s scale their errors by (`DotF16`: `|acc|` plus the chunk's magnitude), and it
bounds the magnitudes of the partial sums the atomic additions add up. -/
def tolMag (va vb : Nat → F16) (K : Nat) : ℚ :=
  (∑ t ∈ Finset.range (stepsK K + 1), devQ va vb K t) +
    ∑ t ∈ Finset.range (stepsK K), chunkMag va vb K t

/-- **The tolerance of an element**: `2^-15 · tolMag + 2^-100`, whatever the split of its tile
between programs and the order of the atomic additions. -/
def tolQ (va vb : Nat → F16) (K : Nat) : ℚ := 2 ^ (-15 : ℤ) * tolMag va vb K + 2 ^ (-100 : ℤ)

/-- What the launch leaves in element `(i, j)` of `c`: some `float32` value `c`; and when row `i` of
`a` and column `j` of `b` hold finite values `va k`, `vb k` (`k < K`) in the initial memory, `c` is
finite and within `tolQ va vb K` of the exact sum `S = Σ va k · vb k`, whatever order the atomic
additions ran in. -/
def ElemFacts (d : Inst) (init fin : Mem) (i j : Nat) : Prop :=
  ∃ c : F32, fin.read .f32 (d.c.ptr ↑(i * d.stride_cm + j * d.stride_cn)).addr = some c ∧
    ∀ va vb : Nat → F16,
      (∀ k, k < d.K → init.read .f16 (d.a.ptr ↑(i * d.stride_am + k * d.stride_ak)).addr = some (va k) ∧
        (va k).isFinite = true) →
      (∀ k, k < d.K → init.read .f16 (d.b.ptr ↑(k * d.stride_bk + j * d.stride_bn)).addr = some (vb k) ∧
        (vb k).isFinite = true) →
      c.isFinite = true ∧ |c.toRat - dotSum va vb d.K| ≤ tolQ va vb d.K


theorem Inst.ok.am {d : Inst} (hd : d.ok) : d.stride_am < 2 ^ 31 := hd.stride_am_int32
theorem Inst.ok.ak {d : Inst} (hd : d.ok) : d.stride_ak < 2 ^ 31 := hd.stride_ak_int32
theorem Inst.ok.bk {d : Inst} (hd : d.ok) : d.stride_bk < 2 ^ 31 := hd.stride_bk_int32
theorem Inst.ok.bn {d : Inst} (hd : d.ok) : d.stride_bn < 2 ^ 31 := hd.stride_bn_int32
theorem Inst.ok.cm {d : Inst} (hd : d.ok) : d.stride_cm < 2 ^ 31 := hd.stride_cm_int32
theorem Inst.ok.cn' {d : Inst} (hd : d.ok) : 0 < d.stride_cn ∧ d.stride_cn < 2 ^ 31 :=
  ⟨hd.cn, hd.stride_cn_int32⟩
theorem Inst.ok.M_pos' {d : Inst} (hd : d.ok) : 0 < d.M := hd.M_pos.1.1
theorem Inst.ok.N_pos' {d : Inst} (hd : d.ok) : 0 < d.N := hd.M_pos.1.2
theorem Inst.ok.K_pos {d : Inst} (hd : d.ok) : 0 < d.K := hd.M_pos.2
theorem Inst.ok.K_mul' {d : Inst} (hd : d.ok) : d.K % 128 = 0 := hd.K_mul.1
theorem Inst.ok.total' {d : Inst} (hd : d.ok) :
    d.total_iters = tilesM d * tilesN d * stepsK d.K := by
  have h := hd.total
  unfold steps at h
  unfold stepsK
  have e : d.K + 64 - 1 = d.K + 63 := by omega
  rw [e] at h
  exact h
theorem Inst.ok.am_fit' {d : Inst} (hd : d.ok) : (d.M - 1) * d.stride_am < 2 ^ 31 := by
  have h := hd.am_fit
  have h1 : ((d.M - 1 : ℕ) : ℤ) = (d.M : ℤ) - 1 := by have := hd.M_pos'; omega
  rw [← h1] at h
  exact_mod_cast h
theorem Inst.ok.ak_fit' {d : Inst} (hd : d.ok) : (d.K - 1) * d.stride_ak < 2 ^ 31 := by
  have h := hd.ak_fit
  have h1 : ((d.K - 1 : ℕ) : ℤ) = (d.K : ℤ) - 1 := by have := hd.K_pos; omega
  rw [← h1] at h
  exact_mod_cast h
theorem Inst.ok.bk_fit' {d : Inst} (hd : d.ok) : (d.K - 1) * d.stride_bk < 2 ^ 31 := by
  have h := hd.bk_fit
  have h1 : ((d.K - 1 : ℕ) : ℤ) = (d.K : ℤ) - 1 := by have := hd.K_pos; omega
  rw [← h1] at h
  exact_mod_cast h
theorem Inst.ok.bn_fit' {d : Inst} (hd : d.ok) : (d.N - 1) * d.stride_bn < 2 ^ 31 := by
  have h := hd.bn_fit
  have h1 : ((d.N - 1 : ℕ) : ℤ) = (d.N : ℤ) - 1 := by have := hd.N_pos'; omega
  rw [← h1] at h
  exact_mod_cast h
theorem Inst.ok.cm_fit' {d : Inst} (hd : d.ok) : (d.M - 1) * d.stride_cm < 2 ^ 31 := by
  have h := hd.cm_fit
  have h1 : ((d.M - 1 : ℕ) : ℤ) = (d.M : ℤ) - 1 := by have := hd.M_pos'; omega
  rw [← h1] at h
  exact_mod_cast h
theorem Inst.ok.a_len {d : Inst} (hd : d.ok) :
    ∀ i k, i < d.M → k < d.K → i * d.stride_am + k * d.stride_ak < d.a.len := hd.a_fits
theorem Inst.ok.b_len {d : Inst} (hd : d.ok) :
    ∀ k j, k < d.K → j < d.N → k * d.stride_bk + j * d.stride_bn < d.b.len := hd.b_fits
theorem Inst.ok.c_len {d : Inst} (hd : d.ok) :
    ∀ i j, i < d.M → j < d.N → i * d.stride_cm + j * d.stride_cn < d.c.len := hd.c_fits
theorem Inst.ok.c_a {d : Inst} (hd : d.ok) : Disjoint (d.c.elems (cElems d)) (d.a.elems (aElems d)) :=
  hd.c_a_disj
theorem Inst.ok.c_b {d : Inst} (hd : d.ok) : Disjoint (d.c.elems (cElems d)) (d.b.elems (bElems d)) :=
  hd.c_b_disj

end Claims.StreamKMatmul
