import Claim
import TVA.Proof

/-!
# `block_scaled_matmul_mxfp8`: the proof's own definitions

* the `tl.dot_scaled` configurations of the kernel;
* the five descriptors the model passes (the launch's arguments of `model`);
* value-reading helpers: the value an element of a buffer holds in a memory, and the scaled
  products of one output element, in `ℚ` (the proof's own arithmetic; `Proof.Bridge` relates it to
  the claim's real-valued definitions);
* the step recursion `tolQ` over the exact products and its relatives, over `ℚ`;
* the footprints of the inputs and of the output.
-/

namespace Claims.BlockScaledMxfp8

open TVA

/-- The `tl.dot_scaled` configuration of the `mixed` signature: `"e4m3"` by `"e2m1"`, `e8m0` scales on
both sides, `32` elements per scale, the defaults `lhs_k_pack=True`, `rhs_k_pack=True` and
`fast_math=False`. -/
abbrev cfgMixed : ScaledCfg :=
  { lhs := .e4m3, rhs := .e2m1, lhsScale := .e8m0, rhsScale := .e8m0, group := 128 / 4,
    lhsKPack := true, rhsKPack := true, fastMath := false }

/-- The configuration of the `mxfp8` signature: `"e4m3"` by `"e4m3"`. -/
abbrev cfgMx : ScaledCfg :=
  { lhs := .e4m3, rhs := .e4m3, lhsScale := .e8m0, rhsScale := .e8m0, group := 128 / 4,
    lhsKPack := true, rhsKPack := true, fastMath := false }

/-! ## The descriptors the model passes -/

/-- `a`'s descriptor, as `model` passes it. -/
abbrev aDesc (d : Inst) : TensorDesc .f8e4nv := ⟨d.a.ptr 0, [d.M, d.K], [d.K, 1], [128, 128], .zero⟩

/-- `b`'s descriptor, as `model` passes it. -/
abbrev bDesc (d : Inst) : TensorDesc d.bdt :=
  ⟨d.b.ptr 0, [d.N, d.K / d.EB], [d.K / d.EB, 1], [256, 128 / d.EB], .zero⟩

/-- `a_scale`'s descriptor, as `model` passes it. -/
abbrev aScaleDesc (d : Inst) : TensorDesc .u8 :=
  ⟨d.a_scale.ptr 0, [1, d.M / 128, d.K / 128, 2, 256],
    [(((d.M / 128) * (d.K / 128)) * 2) * 256, ((d.K / 128) * 2) * 256, 2 * 256, 256, 1],
    [1, 1, 1, 2, 256], .zero⟩

/-- `b_scale`'s descriptor, as `model` passes it. -/
abbrev bScaleDesc (d : Inst) : TensorDesc .u8 :=
  ⟨d.b_scale.ptr 0, [1, d.N / 128, d.K / 128, 2, 256],
    [(((d.N / 128) * (d.K / 128)) * 2) * 256, ((d.K / 128) * 2) * 256, 2 * 256, 256, 1],
    [1, 2, 1, 2, 256], .zero⟩

/-- `c`'s descriptor, as `model` passes it. -/
abbrev cDesc (d : Inst) : TensorDesc .f16 := ⟨d.c.ptr 0, [d.M, d.N], [d.N, 1], [128, 256], .zero⟩

/-! ## The two signatures: `b` of `float8e4nv` (`mxfp8`) and of `uint8` (`mixed`) -/

/-- An instance whose `b` is `float8e4nv`. -/
abbrev dMx (M N K EB : Nat) (a b : Buf .f8e4nv) (as bs : Buf .u8) (c : Buf .f16) : Inst :=
  { M := M, N := N, K := K, bdt := .f8e4nv, EB := EB, a := a, b := b, a_scale := as,
    b_scale := bs, c := c }

/-- An instance whose `b` is `uint8` (packed `e2m1`). -/
abbrev dU8 (M N K EB : Nat) (a : Buf .f8e4nv) (b : Buf .u8) (as bs : Buf .u8) (c : Buf .f16) : Inst :=
  { M := M, N := N, K := K, bdt := .u8, EB := EB, a := a, b := b, a_scale := as,
    b_scale := bs, c := c }

/-- `float8e4nv` `b` has one element per byte. -/
theorem eb_mx {M N K EB : Nat} {a b : Buf .f8e4nv} {as bs : Buf .u8} {c : Buf .f16}
    (hd : (dMx M N K EB a b as bs c).ok) : EB = 1 := by
  rcases hd.dtype_eb with h | h
  · exact absurd h.1 (by simp)
  · exact h.2

/-- `uint8` `b` holds two `e2m1` elements per byte. -/
theorem eb_u8 {M N K EB : Nat} {a : Buf .f8e4nv} {b : Buf .u8} {as bs : Buf .u8} {c : Buf .f16}
    (hd : (dU8 M N K EB a b as bs c).ok) : EB = 2 := by
  rcases hd.dtype_eb with h | h
  · exact h.2
  · exact absurd h.1 (by simp)

/-! ## Value-reading helpers -/

/-- The value element `i` of a `float8e4nv` buffer holds in memory `m` (`+0` if it cannot be
read; every element the claim reads can). -/
def rd8 (m : Mem) (b : Buf .f8e4nv) (i : Nat) : F8E4 :=
  (m.read .f8e4nv (b.ptr (i : Int)).addr).getD (FloatV.ofPat 0)

/-- The byte element `i` of a `uint8` buffer holds in memory `m` (`0` if it cannot be read). -/
def rdU8 (m : Mem) (b : Buf .u8) (i : Nat) : U8 :=
  (m.read .u8 (b.ptr (i : Int)).addr).getD (IntV.ofNat 0)

/-- The bit pattern element `i` of a buffer holds in memory `m` (`0` if it cannot be read). -/
def rdBits {dt : DType} (m : Mem) (b : Buf dt) (i : Nat) : Nat :=
  ((m.read dt (b.ptr (i : Int)).addr).map dt.toBits).getD 0

/-- Element `(i, k)` of `a` in memory `m`. -/
def aR (d : Inst) (m : Mem) (i k : Nat) : F8E4 := (m.read .f8e4nv (d.a.ptr (aIdx d i k)).addr).getD default

/-- Element `(j, k)` of `b` in memory `m`. -/
def bR (d : Inst) (m : Mem) (j k : Nat) : d.bdt.Val := (m.read d.bdt (d.b.ptr (bIdx d j k)).addr).getD default

/-- Element `[i0, i1, i2, i3, i4]` of `a_scale` in memory `m`. -/
def asR (d : Inst) (m : Mem) (i0 i1 i2 i3 i4 : Nat) : U8 :=
  (m.read .u8 (d.a_scale.ptr (a_scaleIdx d i0 i1 i2 i3 i4)).addr).getD default

/-- Element `[i0, i1, i2, i3, i4]` of `b_scale` in memory `m`. -/
def bsR (d : Inst) (m : Mem) (i0 i1 i2 i3 i4 : Nat) : U8 :=
  (m.read .u8 (d.b_scale.ptr (b_scaleIdx d i0 i1 i2 i3 i4)).addr).getD default

/-- Element `(i, k)` of `a` (element `i·K + k` of its storage) in memory `m`. -/
def xa (d : Inst) (m : Mem) (i k : Nat) : F8E4 := rd8 m d.a (i * d.K + k)

/-- The value of an `e8m0` scale byte `s`: `2^(s - 127)`. -/
def scaleQ (s : U8) : ℚ := 2 ^ ((s.bits.toNat : Int) - 127)

/-- The value of an element of value `x` with its scale `s`: `x · 2^(s − 127)`. -/
def scaled (x : ℚ) (s : U8) : ℚ := x * scaleQ s

/-- Where the scale of element `(r, k)` lies in the flat scale storage of a matrix with `K` columns. -/
def sIdxO (K r k : Nat) : Nat :=
  (r / 128 * (K / 128) + k / 128) * 512 + 16 * (r % 32) + 4 * (r % 128 / 32) + k % 128 / 32

/-- The element format of `b`: `e2m1` when two elements share a byte, `e4m3` otherwise. -/
def bFmtM (d : Inst) : Format := if d.EB = 2 then Format.e2m1 else Format.e4m3

/-- The bits of element `(j, k)` of `b`. -/
def xbBitsM (d : Inst) (m : Mem) (j k : Nat) : Nat :=
  if d.EB = 2 then (rdBits m d.b (j * (d.K / 2) + k / 2) >>> (4 * (k % 2))) % 16
  else rdBits m d.b (j * d.K + k)

/-- Whether element `(j, k)` of `b` is finite. -/
def bFinM (d : Inst) (m : Mem) (j k : Nat) : Bool := (bFmtM d).isFinite (xbBitsM d m j k)

/-- The value of element `(j, k)` of `b`. -/
def bValM (d : Inst) (m : Mem) (j k : Nat) : ℚ := (bFmtM d).toRat (xbBitsM d m j k)

/-- The scale byte of element `(i, k)` of `a`. -/
def sa (d : Inst) (m : Mem) (i k : Nat) : U8 := rdU8 m d.a_scale (sIdxO d.K i k)

/-- The scale byte of element `(j, k)` of `b`. -/
def sb (d : Inst) (m : Mem) (j k : Nat) : U8 := rdU8 m d.b_scale (sIdxO d.K j k)

/-- The products of the reduction of one output element, from the values of its row of `a` and of
its row of `b`. -/
def prodQ (va vb : Nat → ℚ) (sa sb : Nat → U8) (k : Nat) : ℚ :=
  scaled (va k) (sa k) * scaled (vb k) (sb k)

/-- The products of output element `(i, j)` in memory `m`. -/
def prods (d : Inst) (m : Mem) (i j : Nat) : Nat → ℚ :=
  prodQ (fun k => (xa d m i k).toRat) (bValM d m j) (sa d m i) (sb d m j)

/-! ## The step recursion over `ℚ` -/

/-- The exact sum of the first `K` products. -/
def dotSumQ (p : Nat → ℚ) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, p k

/-- The sum of their magnitudes. -/
def dotAbsQ (p : Nat → ℚ) (K : Nat) : ℚ := ∑ k ∈ Finset.range K, |p k|

/-- The exact partial sum after `t` steps of the loop (the products `k < 128 t`). -/
def partSumQ (p : Nat → ℚ) (t : Nat) : ℚ := ∑ e ∈ Finset.range (128 * t), p e

/-- The magnitude of step `t`'s products. -/
def chunkAbsQ (p : Nat → ℚ) (t : Nat) : ℚ := ∑ e ∈ Finset.range 128, |p (128 * t + e)|

/-- The relative constant of one `tl.dot_scaled` step of `128` products. -/
def rhoQ : ℚ := Device.relDot16 128

/-- The absolute constant of one step. -/
def alphaQ : ℚ := Device.absDot16 128

/-- The step recursion after `t` steps. -/
def tolQ (p : Nat → ℚ) : Nat → ℚ
  | 0 => 0
  | t + 1 => tolQ p t + rhoQ * (|partSumQ p t| + tolQ p t + chunkAbsQ p t) + alphaQ

/-- The magnitude the loop's steps carry after `T` steps. -/
def stepMagQ (p : Nat → ℚ) (T : Nat) : ℚ :=
  ∑ t ∈ Finset.range T, (|partSumQ p t| + chunkAbsQ p t)

/-! ## Footprints -/

/-- The input bytes: the matrices `a`, `b` and the scale tensors. -/
def inEl (d : Inst) : Set Int :=
  d.a.elems {e | e < d.M * d.K} ∪ d.b.elems {e | e < d.N * (d.K / d.EB)} ∪
    d.a_scale.elems {e | e < d.M / 128 * (d.K / 128) * 512} ∪
    d.b_scale.elems {e | e < d.N / 128 * (d.K / 128) * 512}

/-- The output bytes: the matrix `c`. -/
def cEl (d : Inst) : Set Int := d.c.elems {e | e < d.M * d.N}

end Claims.BlockScaledMxfp8
