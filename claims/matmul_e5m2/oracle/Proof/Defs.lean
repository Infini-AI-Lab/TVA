import Proof.Pid

/-!
# The tile footprint and post-state of one program

Program `p` of the launch handles the block `(pid_m p, pid_n p)` of `128 × 256`
elements.  This file names the global row/column of a block element, the set of
matrix indices the program stores, the read footprint (both input matrices) and
the per-program post-state predicate `Q`.
-/

namespace Claims.MatmulE5m2

open TVA

/-- Global row of block row `x` of program `p` (not reduced modulo `M`). -/
def ocm (d : Inst) (p x : Nat) : Nat := pidm d p * 128 + x

/-- Global column of block column `y` of program `p` (not reduced modulo `N`). -/
def ocn (d : Inst) (p y : Nat) : Nat := pidn d p * 256 + y

/-- The matrix indices program `p` stores: its block, restricted to the matrix. -/
def cBlk (d : Inst) (p : Nat) : Set Nat :=
  {e | ∃ x y, x < 128 ∧ y < 256 ∧ ocm d p x < d.M ∧ ocn d p y < d.N ∧
        e = ocm d p x * d.stride_cm + ocn d p y * d.stride_cn}

/-- Everything program `p` reads: the whole `a` and `b` matrices. -/
def R (d : Inst) (_init : Mem) (_p : Nat) : Set Int :=
  d.a.elems (aElems d) ∪ d.b.elems (bElems d)

/-- Everything program `p` writes: its block of `c`. -/
def W (d : Inst) (_init : Mem) (p : Nat) : Set Int := d.c.elems (cBlk d p)

/-- Element `(i, k)` of `a`, as the initial memory holds it (`default` where it holds nothing:
`Pre` makes every element of the matrix present). -/
def pa (d : Inst) (init : Mem) (i k : Nat) : F8E5 :=
  (init.read .f8e5 (d.a.ptr (aIdx d i k)).addr).getD default

/-- Element `(k, j)` of `b`, as the initial memory holds it. -/
def pb (d : Inst) (init : Mem) (k j : Nat) : F8E5 :=
  (init.read .f8e5 (d.b.ptr (bIdx d k j)).addr).getD default

/-- What one lane of the launch leaves in element `(i, j)` of `c`, in the claim's own terms: the
value `c` is the `float16` rounding of an accumulation within `tol` of the exact product of the row
and column the initial memory holds, and finite and close when there is room. It is the
`out` clause of `Ensures` at one element, for the values `a` and `b` (`pa`, `pb`). -/
def LaneOut (d : Inst) (a : Nat → Nat → F8E5) (b : Nat → Nat → F8E5) (i j : Nat) (c : F16) : Prop :=
  (∀ k, k < d.K → ((a i k).isFinite = true) ∧ ((b k j).isFinite = true)) →
    (∃ v : F32, (((v.isFinite = true) ∧ (v.isFinite = true ∧ S_ok d a b i j ∧ tol_ok d a b i j ∧
      |v.toReal - (S d a b i j)| ≤ tol d a b i j)) ∧ (FloatV.NaNEq c (v.cvt : F16))) ∧
      ((S_ok d a b i j ∧ tol_ok d a b i j ∧ (|S d a b i j|) + (tol d a b i j) ≤
          ((Format.binary16.maxVal : ℚ) : ℝ)) →
        (((c).isFinite = true) ∧ ((c).isFinite = true ∧ S_ok d a b i j ∧ tol_ok d a b i j ∧
          |((c).toReal) - (S d a b i j)| ≤ ((tol d a b i j) +
            (((|S d a b i j|) + (tol d a b i j)) * ((Format.binary16.u : ℚ) : ℝ))) +
            ((Format.binary16.eta : ℚ) : ℝ)))))

/-- Program `p`'s post-state: every in-matrix element of its block holds a stored `float16` value
that meets `LaneOut`. -/
def Q (d : Inst) (init : Mem) (p : Nat) (m : Mem) : Prop :=
  ∀ x y, x < 128 → y < 256 → ocm d p x < d.M → ocn d p y < d.N →
    ∃ c : F16, m.read .f16 (d.c.ptr (cIdx d (ocm d p x) (ocn d p y))).addr = some c ∧
      LaneOut d (pa d init) (pb d init) (ocm d p x) (ocn d p y) c

end Claims.MatmulE5m2
