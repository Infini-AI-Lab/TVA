import Claim
import TVA.Proof

/-!
# `lora_shrink_bf16`: the proof's row-level quantities

The numbers the proof's invariants speak of, for one row: the chunks of a part of `K`, the
accumulators' bounds, the dot product, the tolerance. They are functions of the values of one row
`va` of `inputs` and one row `vb` of an adapter's weights (the invariants `LaneInv`, `PartOk` of the
walk of one program are about them), in `ℚ`, the form the library's `tl.dot` facts take. They are
not the claim: the claim's own quantities are the generated ones (`Claims.LoraShrink.partSum`, ...,
real-valued, about the tensors' values), and `Proof.Bridge` shows each of them is the cast of the
one here at the row of the element in question.
-/

namespace Claims.LoraShrink.Row

open TVA

/-- The host's `BLOCK_K`: `256` below 128 tokens, `32` from 128 (`Inst.ok.cfg`). -/
def bk (d : Inst) : Nat := if d.M < 128 then 256 else 32

/-- The host's `SPLIT_K`: `64` below 128 tokens, `8` from 128. -/
def sk (d : Inst) : Nat := if d.M < 128 then 64 else 8

/-- The grid's axis 0: `SPLIT_K · cdiv(M, 32) · cdiv(R, 16)`. -/
def grid0 (d : Inst) : Nat := sk d * ((d.M + 31) / 32) * ((d.R + 15) / 16)

/-- The kernel's `float32` `scaling` argument. -/
def scaling32 (d : Inst) : F32 := FloatV.hostF32 d.scaling

/-- The host's `EVEN_K`: `K % (BLOCK_K · SPLIT_K) == 0`. -/
def evenK (d : Inst) : Bool := decide (d.K % (bk d * sk d) = 0)

/-- The model at the instance's arguments with the configuration written out (`32`, `16`,
`bk d`, `sk d`, `8`, `evenK d`): the claim's `model d` on a covered instance (`model_eq`). -/
def modelN (d : Inst) : Kernel :=
  Translated.Claims.LoraShrink.lora_shrink_kernel (d.inp.ptr 0)
    (if d.S = 1 then Sum.inl (d.lora1.ptr 0) else Sum.inr (d.tab.ptr 0)) (d.out.ptr 0)
    (IntV.ofNat d.M) (IntV.ofNat d.R) (IntV.ofNat d.K) (d.tIdxBuf.ptr 0) (d.cntBuf.ptr 0)
    (d.startBuf.ptr 0) (d.idBuf.ptr 0) (scaling32 d) (IntV.ofNat d.K) (IntV.ofNat 1)
    (IntV.ofNat (d.R * d.K)) (IntV.ofNat d.K) (IntV.ofNat 1) (IntV.ofNat (d.M * d.R))
    (IntV.ofNat d.R) (IntV.ofNat 1) 32 16 (bk d) (evenK d) (sk d) 8 (if d.S = 1 then 1 else d.S)

/-- The launch with the configuration written out: the claim's `launch d` on a covered instance
(`launch_eq`). -/
def launchN (d : Inst) : Launch :=
  { grid := ![grid0 d, d.S, d.G],
    blocks := [[32], [16], [bk d], [32, 16], [32, bk d], [bk d, 16], [32, bk d], [bk d, 16]] }

/-- The `tl.dot` steps of the `SPLIT_K` programs of a tile together: `cdiv(K, BLOCK_K)`, one per
block of `BLOCK_K` consecutive `k` below `K` (block `b` is step `b / SPLIT_K` of the program of part
`b % SPLIT_K`; a block from `K` on is skipped, lines 155–157). -/
def blocks (d : Inst) : Nat := (d.K + bk d - 1) / bk d

/-- The `tl.dot` steps of the program of part `p < SPLIT_K`: the blocks `b < blocks` with
`b % SPLIT_K = p`. -/
def stepsOf (d : Inst) (p : Nat) : Nat := (blocks d + sk d - 1 - p) / sk d

/-- The width of a chunk of `Device.DotBF16Chunk` in one `tl.dot` of `K`-extent `BLOCK_K`: `64`
consecutive `k`, or all `BLOCK_K` when `BLOCK_K < 64` (`Device.chunk16`). -/
def cw (d : Inst) : Nat := min 64 (bk d)

/-- The chunks per `tl.dot`: `BLOCK_K / cw` (`chunks16 BLOCK_K`: `4` at `256`, `1` at `32`). -/
def cpb (d : Inst) : Nat := bk d / cw d

/-- The chunks of the program of part `p`, in the order it adds them: `cpb · stepsOf p`. -/
def nChunks (d : Inst) (p : Nat) : Nat := cpb d * stepsOf d p

/-- Chunk `q` of the program of part `p`: the `k < K` of chunk `q % cpb` of its step `q / cpb`,
whose block is `p + SPLIT_K · (q / cpb)`. -/
def chunkK (d : Inst) (p q : Nat) : Finset Nat :=
  (Finset.range d.K).filter fun k =>
    k / bk d = p + sk d * (q / cpb d) ∧ k % bk d / cw d = q % cpb d

/-- The exact sum of chunk `q` of part `p`. -/
def cSum (d : Inst) (va vb : Nat → BF16) (p q : Nat) : ℚ :=
  ∑ k ∈ chunkK d p q, (va k).toRat * (vb k).toRat

/-- The largest lifted product of chunk `q` of part `p` (`0` for an empty chunk; a `bfloat16`
subnormal counted at `2^-126`), the `Mj` bound `DotBF16Chunk` asks for on the products. -/
def cLift (d : Inst) (va vb : Nat → BF16) (p q : Nat) : ℚ :=
  (chunkK d p q).fold max 0 fun k =>
    Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat

/-- The exact part of the dot product the program of part `p` accumulates. -/
def partSum (d : Inst) (va vb : Nat → BF16) (p : Nat) : ℚ :=
  ∑ q ∈ Finset.range (nChunks d p), cSum d va vb p q

/-- `Device.DotBF16`'s relative constant for one step of `K`-extent `BLOCK_K`, with the step's
`float32` addition (`DotLoop.stepRel relDot16 BLOCK_K`). -/
def rho (d : Inst) : ℚ := DotLoop.stepRel Device.relDot16 (bk d)

/-- The absolute constant of the same step (`DotLoop.stepAbs absDot16 BLOCK_K`). -/
def alpha (d : Inst) : ℚ := DotLoop.stepAbs Device.absDot16 (bk d)

/-- The lifted magnitude of part `p`: `Σ liftMag a · liftMag b` over its `k`. -/
def partLift (d : Inst) (va vb : Nat → BF16) (p : Nat) : ℚ :=
  ∑ q ∈ Finset.range (nChunks d p), ∑ k ∈ chunkK d p q,
    Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat

/-- The exact partial sum of the first `g` chunks of part `p` (`pSum p (nChunks p) = partSum p`). -/
def pSum (d : Inst) (va vb : Nat → BF16) (p g : Nat) : ℚ :=
  ∑ q ∈ Finset.range g, cSum d va vb p q

/-- One chunk step of `Device.DotBF16Chunk` (its first arm, `2^-13`, `2^-20`, `2^-143`), from a
partial value within `e` of the exact partial sum `Pg` to the next, against the next exact partial
sum `Pg'`, `mg` the chunk's largest lifted product: the chunk's loss is at most
`2^-13·Mj + 2^-20·|s j + c_j| + 2^-143` with `Mj ≤ max |Pg| mg + e` and `|s j + c_j| ≤ |Pg'| + e`
(one chunk's loss added to the error carried from the chunks before). -/
def cStep (e Pg mg Pg' : ℚ) : ℚ :=
  (1 + Device.rhoChunk16 + Device.sigmaChunk16) * e + Device.rhoChunk16 * max |Pg| mg +
    Device.sigmaChunk16 * |Pg'| + Device.alphaChunk16

/-- `n` chunk steps of part `p` from its chunk `g0`, starting within `e`, against the partial sums
`P g` (the part's exact partial sums, or one `tl.dot`'s own from `0`). -/
def cChain (d : Inst) (va vb : Nat → BF16) (p g0 : Nat) (P : Nat → ℚ) (e : ℚ) : Nat → ℚ
  | 0 => e
  | n + 1 => cStep (cChain d va vb p g0 P e n) (P (g0 + n)) (cLift d va vb p (g0 + n))
      (P (g0 + n + 1))

/-- The error after step `t + 1` of part `p`'s loop (line 152, `accumulator += tl.dot(...)`, a
`tl.dot_add` of `BLOCK_K` products, `cpb` chunks), from the error `e` after step `t`, under either
form the library gives it:
* `tl.dot(a, b, acc)`: the step's `cpb` chunk steps continue the accumulator's chain (`cChain`
  from `e` against the part's exact partial sums);
* `tl.dot(a, b)` then the `float32` addition (`AccAdd`, fusable): the product's own chain from `0`
  (within `L` of the step's exact sum `D`), then the addition's error `3u·(|d| + |acc|) + 4η` with
  `|d| ≤ |D| + L` and `|acc| ≤ |P| + e`.
The larger of the two covers both. -/
def tripErr (d : Inst) (va vb : Nat → BF16) (p t : Nat) (e : ℚ) : ℚ :=
  let q := cpb d
  let P := pSum d va vb p
  let L := cChain d va vb p (t * q) (fun g => P g - P (t * q)) 0 q
  max (cChain d va vb p (t * q) P e q)
    (e + L + 3 * Format.binary32.u *
      (|P (t * q + q) - P (t * q)| + L + |P (t * q)| + e) + 4 * Format.binary32.eta)

/-- The error after `t` steps of part `p`, from the exact `+0.0` of `tl.zeros` (line 128). -/
def accErr (d : Inst) (va vb : Nat → BF16) (p : Nat) : Nat → ℚ
  | 0 => 0
  | t + 1 => tripErr d va vb p t (accErr d va vb p t)

/-- The chunk-by-chunk bound on the accumulator of part `p` against `partSum p`
(`Device.DotBF16Chunk`): the error after the part's `stepsOf p` steps. -/
def errChunk (d : Inst) (va vb : Nat → BF16) (p : Nat) : ℚ :=
  accErr d va vb p (stepsOf d p)

/-- The step-by-step bound on the same accumulator: `DotLoop.bound ρ α (stepsOf p) (partLift p)`
(`DotBF16` per `tl.dot` step with its addition, composed over the part's steps). -/
def errStep (d : Inst) (va vb : Nat → BF16) (p : Nat) : ℚ :=
  DotLoop.bound (rho d) (alpha d) (stepsOf d p) (partLift d va vb p)

/-- The bound on the accumulator of part `p`: the smaller of the two (both hold). -/
def errPart (d : Inst) (va vb : Nat → BF16) (p : Nat) : ℚ :=
  min (errChunk d va vb p) (errStep d va vb p)

/-- The exact dot product of row values `va` and weight-row values `vb` over `k < K`. -/
def dotSum (d : Inst) (va vb : Nat → BF16) : ℚ :=
  ∑ k ∈ Finset.range d.K, (va k).toRat * (vb k).toRat

/-- `Σ liftMag a · liftMag b` (a `bfloat16` subnormal counted at `2^-126`): the room the `tl.dot`s
need is stated on it. -/
def dotMag (d : Inst) (va vb : Nat → BF16) : ℚ :=
  ∑ k ∈ Finset.range d.K,
    Device.liftMag .bf16 (va k).toRat * Device.liftMag .bf16 (vb k).toRat

/-- A bound on the accumulators' magnitudes together: `Σ_{p < SPLIT_K} (|partSum p| + errPart p)`. -/
def partMag (d : Inst) (va vb : Nat → BF16) : ℚ :=
  ∑ p ∈ Finset.range (sk d), (|partSum d va vb p| + errPart d va vb p)

/-- The roundings of the `SPLIT_K` products by the kernel's `float32` `scaling` (`s32`), one
`float32` rounding each (`u = 2^-24`, `η = 2^-150`): `u · |s32| · partMag + SPLIT_K · η`. -/
def mulTol (d : Inst) (va vb : Nat → BF16) : ℚ :=
  Format.binary32.u * |(scaling32 d).toRat| * partMag d va vb +
    sk d * Format.binary32.eta

/-- A bound on the sum of the magnitudes of the `SPLIT_K` scaled parts the atomic additions add:
`|s32| · partMag + mulTol`. -/
def vMag (d : Inst) (va vb : Nat → BF16) : ℚ :=
  |(scaling32 d).toRat| * partMag d va vb + mulTol d va vb

/-- The `SPLIT_K` `float32` atomic additions into the `+0.0` element, in any order
(`Device.AtomicAddF32`'s `2^-23`, `2^-124` per addition, composed over the `SPLIT_K` additions):
`DotLoop.bound 2^-23 2^-124 SPLIT_K vMag`. -/
def atomTol (d : Inst) (va vb : Nat → BF16) : ℚ :=
  DotLoop.bound (2 ^ (-23 : ℤ)) (2 ^ (-124 : ℤ)) (sk d) (vMag d va vb)

/-- The `k` one program accumulates, in whole blocks: `BLOCK_K · cdiv(K, BLOCK_K · SPLIT_K)`
(`BLOCK_K` times the steps of part `0`, the most of any part). -/
def partLen (d : Inst) : Nat := bk d * stepsOf d 0

/-- The tolerance of an output element against the host's `scaling · S` (`scaling` the host's
double, `S = dotSum`): `2^-21` per `k` of a program's accumulation of the scaled lifted magnitude
`|scaling| · dotMag`, and an absolute floor `2^-100 · (1 + |scaling| + dotMag)`. It bounds the
accumulators' errors (`errPart`), the products by the kernel's `float32` `scaling`, the atomic
additions and the conversion of the host's double (README, Tolerances). -/
def tol (d : Inst) (va vb : Nat → BF16) : ℚ :=
  (partLen d : ℚ) * 2 ^ (-21 : ℤ) * (|d.scaling.toRat| * dotMag d va vb) +
    2 ^ (-100 : ℤ) * (1 + |d.scaling.toRat| + dotMag d va vb)


end Claims.LoraShrink.Row
