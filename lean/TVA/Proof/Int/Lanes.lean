import TVA.Proof.Int.Arith
import TVA.Triton

/-!
# Lanes of integer vectors

An offset vector such as `pid * BLOCK + tl.arange(0, BLOCK)` is a rank-1 tensor of `IntV`. A
proof follows the value of each lane `i` (`x.get1 i`, which is `x.get (i, ())`):

* `Tensor.get1_add`, `get1_sub`, `get1_mul`, `get1_neg`, `get1_sadd`, `get1_adds`, `get1_smul`,
  `get1_muls`, `get1_lt`, `get1_ltS`, `get1_le`, `get1_eq`, `get1_castInt` (`simp`): the
  `get1` forms of `Tensor`'s `get_*` lemmas, so that a lane of an expression is the expression of
  the lanes; `TVA.Proof.Int.Arith` then gives its value.
* the same at any tensor, rank 1 and 2 (`simp`): `get1_full`, `get2_full`, `get1_tl_full`,
  `get1_where`, `get1_tl_where`, `get1_map`, `get1_map2`, `get1_and`, `get1_or`, `get1_not` and
  their `get2_*` forms; `get2_add`, `get2_sub`, `get2_mul`, `get2_neg`, `get2_sadd`, `get2_adds`,
  `get2_smul`, `get2_muls`, `get2_lt`, `get2_ltS`, `get2_le`, `get2_eq`, `get2_castInt`. The
  `get_*` lemmas do not rewrite at an index written as a tuple (`(l, ())`): use these.
  `get1_eq_get`, `get2_eq_get` go back to `get`; `scalar_item`: `Tensor.scalar r.item = r`.
* at the tuple index the model's accesses produce (`x.get (i, ())`, `x.get (i, j, ())`):
  `get_tuple1`, `get_tuple2` turn them into `get1`/`get2` (not `@[simp]`; put them in a
  `simp only` set); `get_tl_where`, `get_tl_where_of_true`, `get_tl_where_of_false` at any index
  (and `get1_`/`get2_` forms); `get_tl_zeros`, `get2_tl_zeros_f32` (`bf16`, `f16`, `get1_`);
  `b[:, None]`/`b[None, :]` broadcast: `get2_bcastCols_unsqueeze1`, `get2_bcastRows_unsqueeze0`
  (and tuple forms `get_bcastCols_unsqueeze1`, …); `get2_eq_col_row`.
* `Tensor.toInt_get1_add`, `toInt_get1_sub`, `toInt_get1_mul`, `toInt_get1_sadd`,
  `toInt_get1_muls`: the value of a lane of `x + y`, `x - y`, `x * y`, `a + x`, `x * a` from the
  values of the operands' lanes, when it fits.
* Integer `tl.sum` (`Tensor.foldAll (· + ·)`): `toInt_foldAll_add` (its value, when the sum of
  the lanes fits), `foldAll_add_ofInt` (the wrapped sum at every value, with
  `IntV.toInt_ofInt_bmod`), `toList_rank1`. `tl.max`/`tl.min`: `Tensor.foldAll_max_spec`,
  `Tensor.foldAll_min_spec` (`TVA.Proof.Shared.Replay`).
* `I32.toInt_arange`, `I32.toInt_tl_arange`, `I32.toInt_sadd_arange`: the lanes of `tl.arange` and
  of `start + tl.arange(0, n)`.
* `idiv_ok`, `irem_ok`: every lane of `x // M`, `x % M` is defined when the lanes of `x` are
  natural and `M > 0` (the premise of the rule for `tl.idiv`, `tl.irem`); `idiv_toInt`,
  `irem_toInt`: the lane values of a result (`(r0 + tl.arange(0, BM)) % M` has lanes
  `(r0 + i) % M`).
-/
namespace TVA

namespace Tensor

variable {n : Nat} {sg : Bool} {w : Nat}

/-- Lane `i` of `x + y` is the sum of the lanes `i`. -/
@[simp] theorem get1_add (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x + y).get1 i = x.get1 i + y.get1 i := rfl

/-- Lane `i` of `x - y` is the difference of the lanes `i`. -/
@[simp] theorem get1_sub (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x - y).get1 i = x.get1 i - y.get1 i := rfl

/-- Lane `i` of `x * y` is the product of the lanes `i`. -/
@[simp] theorem get1_mul (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x * y).get1 i = x.get1 i * y.get1 i := rfl

/-- Lane `i` of `-x` is `-(x.get1 i)`. -/
@[simp] theorem get1_neg (x : Tensor [n] (IntV sg w)) (i : Fin n) : (-x).get1 i = -x.get1 i := rfl

/-- Lane `i` of `a + x`, for a scalar `a` (`block_start + offs`), is `a + x.get1 i`. -/
@[simp] theorem get1_sadd (a : IntV sg w) (x : Tensor [n] (IntV sg w)) (i : Fin n) :
    (a + x).get1 i = a + x.get1 i := rfl

/-- Lane `i` of `x + a`, for a scalar `a`, is `x.get1 i + a`. -/
@[simp] theorem get1_adds (x : Tensor [n] (IntV sg w)) (a : IntV sg w) (i : Fin n) :
    (x + a).get1 i = x.get1 i + a := rfl

/-- Lane `i` of `a * x`, for a scalar `a`, is `a * x.get1 i`. -/
@[simp] theorem get1_smul (a : IntV sg w) (x : Tensor [n] (IntV sg w)) (i : Fin n) :
    (a * x).get1 i = a * x.get1 i := rfl

/-- Lane `i` of `x * a`, for a scalar `a` (`offs * stride`), is `x.get1 i * a`. -/
@[simp] theorem get1_muls (x : Tensor [n] (IntV sg w)) (a : IntV sg w) (i : Fin n) :
    (x * a).get1 i = x.get1 i * a := rfl

/-- Lane `i` of `x < y` is `(x.get1 i).lt (y.get1 i)`. -/
@[simp] theorem get1_lt (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x.lt y).get1 i = (x.get1 i).lt (y.get1 i) := rfl

/-- Lane `i` of `x < a`, for a scalar `a` (the mask `offs < n`), is `(x.get1 i).lt a`. -/
@[simp] theorem get1_ltS (x : Tensor [n] (IntV sg w)) (a : IntV sg w) (i : Fin n) :
    (x.ltS a).get1 i = (x.get1 i).lt a := rfl

/-- Lane `i` of `x <= y` is `(x.get1 i).le (y.get1 i)`. -/
@[simp] theorem get1_le (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x.le y).get1 i = (x.get1 i).le (y.get1 i) := rfl

/-- Lane `i` of `x == y` is `(x.get1 i).eq (y.get1 i)`. -/
@[simp] theorem get1_eq (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x.eq y).get1 i = (x.get1 i).eq (y.get1 i) := rfl

/-- Lane `i` of `x.castInt` (`x.to(tl.int64)` of an integer vector) is the cast of lane `i`. -/
@[simp] theorem get1_castInt {sg' : Bool} {w' : Nat} (x : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x.castInt : Tensor [n] (IntV sg' w')).get1 i = IntV.cast (x.get1 i) := rfl

/-- Use for the lanes of `x + y` of signed vectors whose lanes have values `f i`, `g i`: lane `i`
has value `f i + g i` when every such sum fits. -/
theorem toInt_get1_add {x y : Tensor [n] (IntV true w)} {f g : Fin n → Int}
    (hx : ∀ i, (x.get1 i).toInt = f i) (hy : ∀ i, (y.get1 i).toInt = g i)
    (h : ∀ i, IntV.SFits w (f i + g i)) (i : Fin n) : ((x + y).get1 i).toInt = f i + g i := by
  rw [get1_add]; exact IntV.toInt_add (hx i) (hy i) (h i)

/-- Use for the lanes of `x - y` of signed vectors whose lanes have values `f i`, `g i`: lane `i`
has value `f i - g i` when every such difference fits. -/
theorem toInt_get1_sub {x y : Tensor [n] (IntV true w)} {f g : Fin n → Int}
    (hx : ∀ i, (x.get1 i).toInt = f i) (hy : ∀ i, (y.get1 i).toInt = g i)
    (h : ∀ i, IntV.SFits w (f i - g i)) (i : Fin n) : ((x - y).get1 i).toInt = f i - g i := by
  rw [get1_sub]; exact IntV.toInt_sub (hx i) (hy i) (h i)

/-- Use for the lanes of `x * y` of signed vectors whose lanes have values `f i`, `g i`: lane `i`
has value `f i * g i` when every such product fits. -/
theorem toInt_get1_mul {x y : Tensor [n] (IntV true w)} {f g : Fin n → Int}
    (hx : ∀ i, (x.get1 i).toInt = f i) (hy : ∀ i, (y.get1 i).toInt = g i)
    (h : ∀ i, IntV.SFits w (f i * g i)) (i : Fin n) : ((x * y).get1 i).toInt = f i * g i := by
  rw [get1_mul]; exact IntV.toInt_mul (hx i) (hy i) (h i)

/-- Use for `start + offs` (a signed scalar `a` of value `c` plus a vector whose lanes have values
`f i`): lane `i` has value `c + f i` when every such sum fits. -/
theorem toInt_get1_sadd {a : IntV true w} {x : Tensor [n] (IntV true w)} {c : Int}
    {f : Fin n → Int} (ha : a.toInt = c) (hx : ∀ i, (x.get1 i).toInt = f i)
    (h : ∀ i, IntV.SFits w (c + f i)) (i : Fin n) : ((a + x).get1 i).toInt = c + f i := by
  rw [get1_sadd]; exact IntV.toInt_add ha (hx i) (h i)

/-- Use for `offs * stride` (a vector whose lanes have values `f i` times a signed scalar `a` of
value `c`): lane `i` has value `f i * c` when every such product fits. -/
theorem toInt_get1_muls {a : IntV true w} {x : Tensor [n] (IntV true w)} {c : Int}
    {f : Fin n → Int} (ha : a.toInt = c) (hx : ∀ i, (x.get1 i).toInt = f i)
    (h : ∀ i, IntV.SFits w (f i * c)) (i : Fin n) : ((x * a).get1 i).toInt = f i * c := by
  rw [get1_muls]; exact IntV.toInt_mul (hx i) ha (h i)

/-! ## Lanes at a concrete index

The `get_*` lemmas of `TVA.Tensor` are stated for `x.get i` with `i : Idx s`; at an index written
as a tuple (`(l, ())`, `(l, c, ())`) `rw` and `simp` do not see through `Idx`. The lemmas below
state them for `get1` and `get2` (all `rfl`). -/

section AnyLanes
variable {α β γ : Type} {m : Nat}

/-- `get1` is `get` at `(i, ())`. -/
theorem get1_eq_get (x : Tensor [n] α) (i : Fin n) : x.get1 i = x.get (i, ()) := rfl

/-- `get2` is `get` at `(i, j, ())`. -/
theorem get2_eq_get (x : Tensor [m, n] α) (i : Fin m) (j : Fin n) : x.get2 i j = x.get (i, j, ()) :=
  rfl

/-- The rank-0 tensor of a rank-0 tensor's value is that tensor. -/
theorem scalar_item (r : Tensor [] α) : Tensor.scalar r.item = r := by
  cases r; congr

/-- Every lane of a broadcast scalar (`bc a`, `Tensor.full a`) is the scalar. -/
@[simp] theorem get1_full (a : α) (i : Fin n) : (Tensor.full a : Tensor [n] α).get1 i = a := rfl

/-- Every lane of a broadcast scalar (`bc a`, `Tensor.full a`) is the scalar. -/
@[simp] theorem get2_full (a : α) (i : Fin m) (j : Fin n) :
    (Tensor.full a : Tensor [m, n] α).get2 i j = a := rfl

/-- Every lane of `tl.full(shape, a)` is `a`. -/
@[simp] theorem get1_tl_full (a : α) (i : Fin n) : (tl.full [n] a).get1 i = a := rfl

/-- Every lane of `tl.full(shape, a)` is `a`. -/
@[simp] theorem get2_tl_full (a : α) (i : Fin m) (j : Fin n) : (tl.full [m, n] a).get2 i j = a :=
  rfl

/-- Lane `i` of `tl.where(c, x, y)` is lane `i` of `x` where `c` holds and of `y` elsewhere. -/
@[simp] theorem get1_where (c : Tensor [n] Bool) (x y : Tensor [n] α) (i : Fin n) :
    (Tensor.where_ c x y).get1 i = if c.get1 i then x.get1 i else y.get1 i := rfl

/-- Lane `(i, j)` of `tl.where(c, x, y)` is lane `(i, j)` of `x` where `c` holds and of `y`
elsewhere. -/
@[simp] theorem get2_where (c : Tensor [m, n] Bool) (x y : Tensor [m, n] α) (i : Fin m)
    (j : Fin n) :
    (Tensor.where_ c x y).get2 i j = if c.get2 i j then x.get2 i j else y.get2 i j := rfl

/-- Lane `i` of `tl.where(c, x, y)` is lane `i` of `x` where `c` holds and of `y` elsewhere. -/
@[simp] theorem get1_tl_where (c : Tensor [n] Bool) (x y : Tensor [n] α) (i : Fin n) :
    (tl.where c x y).get1 i = if c.get1 i then x.get1 i else y.get1 i := rfl

/-- Lane `(i, j)` of `tl.where(c, x, y)` is lane `(i, j)` of `x` where `c` holds and of `y`
elsewhere. -/
@[simp] theorem get2_tl_where (c : Tensor [m, n] Bool) (x y : Tensor [m, n] α) (i : Fin m)
    (j : Fin n) :
    (tl.where c x y).get2 i j = if c.get2 i j then x.get2 i j else y.get2 i j := rfl

/-- Lane `i` of `x.map f` is `f` of lane `i`. -/
@[simp] theorem get1_map (f : α → β) (x : Tensor [n] α) (i : Fin n) :
    (x.map f).get1 i = f (x.get1 i) := rfl

/-- Lane `(i, j)` of `x.map f` is `f` of lane `(i, j)`. -/
@[simp] theorem get2_map (f : α → β) (x : Tensor [m, n] α) (i : Fin m) (j : Fin n) :
    (x.map f).get2 i j = f (x.get2 i j) := rfl

/-- Lane `i` of `map2 f x y` is `f` of the lanes `i`. -/
@[simp] theorem get1_map2 (f : α → β → γ) (x : Tensor [n] α) (y : Tensor [n] β) (i : Fin n) :
    (Tensor.map2 f x y).get1 i = f (x.get1 i) (y.get1 i) := rfl

/-- Lane `(i, j)` of `map2 f x y` is `f` of the lanes `(i, j)`. -/
@[simp] theorem get2_map2 (f : α → β → γ) (x : Tensor [m, n] α) (y : Tensor [m, n] β) (i : Fin m)
    (j : Fin n) : (Tensor.map2 f x y).get2 i j = f (x.get2 i j) (y.get2 i j) := rfl

/-- Lane `i` of the mask `x & y` is the `and` of the lanes `i`. -/
@[simp] theorem get1_and (x y : Tensor [n] Bool) (i : Fin n) :
    (x.and y).get1 i = (x.get1 i && y.get1 i) := rfl

/-- Lane `(i, j)` of the mask `x & y` is the `and` of the lanes `(i, j)`. -/
@[simp] theorem get2_and (x y : Tensor [m, n] Bool) (i : Fin m) (j : Fin n) :
    (x.and y).get2 i j = (x.get2 i j && y.get2 i j) := rfl

/-- Lane `i` of the mask `x | y` is the `or` of the lanes `i`. -/
@[simp] theorem get1_or (x y : Tensor [n] Bool) (i : Fin n) :
    (x.or y).get1 i = (x.get1 i || y.get1 i) := rfl

/-- Lane `(i, j)` of the mask `x | y` is the `or` of the lanes `(i, j)`. -/
@[simp] theorem get2_or (x y : Tensor [m, n] Bool) (i : Fin m) (j : Fin n) :
    (x.or y).get2 i j = (x.get2 i j || y.get2 i j) := rfl

/-- Lane `i` of the mask `~x` is the negation of lane `i`. -/
@[simp] theorem get1_not (x : Tensor [n] Bool) (i : Fin n) : x.not.get1 i = !x.get1 i := rfl

/-- Lane `(i, j)` of the mask `~x` is the negation of lane `(i, j)`. -/
@[simp] theorem get2_not (x : Tensor [m, n] Bool) (i : Fin m) (j : Fin n) :
    x.not.get2 i j = !x.get2 i j := rfl

end AnyLanes

section IntLanes2
variable {m : Nat}

/-- Lane `(i, j)` of `x + y` is the sum of the lanes `(i, j)`. -/
@[simp] theorem get2_add (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x + y).get2 i j = x.get2 i j + y.get2 i j := rfl

/-- Lane `(i, j)` of `x - y` is the difference of the lanes `(i, j)`. -/
@[simp] theorem get2_sub (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x - y).get2 i j = x.get2 i j - y.get2 i j := rfl

/-- Lane `(i, j)` of `x * y` is the product of the lanes `(i, j)`. -/
@[simp] theorem get2_mul (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x * y).get2 i j = x.get2 i j * y.get2 i j := rfl

/-- Lane `(i, j)` of `-x` is `-(x.get2 i j)`. -/
@[simp] theorem get2_neg (x : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (-x).get2 i j = -x.get2 i j := rfl

/-- Lane `(i, j)` of `a + x`, for a scalar `a`, is `a + x.get2 i j`. -/
@[simp] theorem get2_sadd (a : IntV sg w) (x : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (a + x).get2 i j = a + x.get2 i j := rfl

/-- Lane `(i, j)` of `x + a`, for a scalar `a`, is `x.get2 i j + a`. -/
@[simp] theorem get2_adds (x : Tensor [m, n] (IntV sg w)) (a : IntV sg w) (i : Fin m) (j : Fin n) :
    (x + a).get2 i j = x.get2 i j + a := rfl

/-- Lane `(i, j)` of `a * x`, for a scalar `a`, is `a * x.get2 i j`. -/
@[simp] theorem get2_smul (a : IntV sg w) (x : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (a * x).get2 i j = a * x.get2 i j := rfl

/-- Lane `(i, j)` of `x * a`, for a scalar `a` (`offs * stride`), is `x.get2 i j * a`. -/
@[simp] theorem get2_muls (x : Tensor [m, n] (IntV sg w)) (a : IntV sg w) (i : Fin m) (j : Fin n) :
    (x * a).get2 i j = x.get2 i j * a := rfl

/-- Lane `(i, j)` of `x < y` is `(x.get2 i j).lt (y.get2 i j)`. -/
@[simp] theorem get2_lt (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x.lt y).get2 i j = (x.get2 i j).lt (y.get2 i j) := rfl

/-- Lane `(i, j)` of `x < a`, for a scalar `a`, is `(x.get2 i j).lt a`. -/
@[simp] theorem get2_ltS (x : Tensor [m, n] (IntV sg w)) (a : IntV sg w) (i : Fin m) (j : Fin n) :
    (x.ltS a).get2 i j = (x.get2 i j).lt a := rfl

/-- Lane `(i, j)` of `x <= y` is `(x.get2 i j).le (y.get2 i j)`. -/
@[simp] theorem get2_le (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x.le y).get2 i j = (x.get2 i j).le (y.get2 i j) := rfl

/-- Lane `(i, j)` of `x == y` is `(x.get2 i j).eq (y.get2 i j)`. -/
@[simp] theorem get2_eq (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x.eq y).get2 i j = (x.get2 i j).eq (y.get2 i j) := rfl

/-- Lane `(i, j)` of `x.castInt` is the cast of lane `(i, j)`. -/
@[simp] theorem get2_castInt {sg' : Bool} {w' : Nat} (x : Tensor [m, n] (IntV sg w)) (i : Fin m)
    (j : Fin n) : (x.castInt : Tensor [m, n] (IntV sg' w')).get2 i j = IntV.cast (x.get2 i j) := rfl

end IntLanes2

/-! ## Lanes at a tuple index, `tl.where`, `tl.zeros`, `b[:, None]`

The model's memory operations and pointer arithmetic produce lanes written `x.get (i, ())` and
`x.get (i, j, ())`. `get_tuple1` and `get_tuple2` turn them into `get1`/`get2`, after which the
`get1_*`/`get2_*` lemmas above apply: `simp only [Tensor.get_tuple2, Tensor.get2_tl_where, …]`.
They are not `@[simp]` (a global rewrite of every `get` at a tuple would change what a plain
`simp` leaves in existing proofs). -/

section TupleLanes
variable {α : Type} {m : Nat} {s : Shape}

/-- A lane at the tuple `(i, ())` is the `get1` lane `i`. -/
theorem get_tuple1 (x : Tensor [n] α) (i : Fin n) : x.get (i, ()) = x.get1 i := rfl

/-- A lane at the tuple `(i, j, ())` is the `get2` lane `(i, j)`. -/
theorem get_tuple2 (x : Tensor [m, n] α) (i : Fin m) (j : Fin n) : x.get (i, j, ()) = x.get2 i j :=
  rfl

/-- Lane `i` of `tl.where(c, x, y)`, at any index: `x`'s where `c` holds, `y`'s elsewhere. -/
theorem get_tl_where (c : Tensor s Bool) (x y : Tensor s α) (i : Idx s) :
    (tl.where c x y).get i = if c.get i then x.get i else y.get i := rfl

/-- **Where the condition holds, `tl.where(c, x, y)` takes `x`** (any index, also a tuple:
`Tensor.get_tl_where_of_true h` with `h : c.get (m, n, ()) = true`). -/
theorem get_tl_where_of_true {c : Tensor s Bool} {x y : Tensor s α} {i : Idx s}
    (h : c.get i = true) : (tl.where c x y).get i = x.get i := by
  rw [get_tl_where, h]; rfl

/-- **Where the condition fails, `tl.where(c, x, y)` takes `y`** (any index, also a tuple). -/
theorem get_tl_where_of_false {c : Tensor s Bool} {x y : Tensor s α} {i : Idx s}
    (h : c.get i = false) : (tl.where c x y).get i = y.get i := by
  rw [get_tl_where, h]; rfl

/-- Lane `i` of `tl.where(c, x, y)` where `c` holds is lane `i` of `x`. -/
theorem get1_tl_where_of_true {c : Tensor [n] Bool} {x y : Tensor [n] α} {i : Fin n}
    (h : c.get1 i = true) : (tl.where c x y).get1 i = x.get1 i := get_tl_where_of_true h

/-- Lane `i` of `tl.where(c, x, y)` where `c` fails is lane `i` of `y`. -/
theorem get1_tl_where_of_false {c : Tensor [n] Bool} {x y : Tensor [n] α} {i : Fin n}
    (h : c.get1 i = false) : (tl.where c x y).get1 i = y.get1 i := get_tl_where_of_false h

/-- Lane `(i, j)` of `tl.where(c, x, y)` where `c` holds is lane `(i, j)` of `x`. -/
theorem get2_tl_where_of_true {c : Tensor [m, n] Bool} {x y : Tensor [m, n] α} {i : Fin m}
    {j : Fin n} (h : c.get2 i j = true) : (tl.where c x y).get2 i j = x.get2 i j :=
  get_tl_where_of_true h

/-- Lane `(i, j)` of `tl.where(c, x, y)` where `c` fails is lane `(i, j)` of `y`. -/
theorem get2_tl_where_of_false {c : Tensor [m, n] Bool} {x y : Tensor [m, n] α} {i : Fin m}
    {j : Fin n} (h : c.get2 i j = false) : (tl.where c x y).get2 i j = y.get2 i j :=
  get_tl_where_of_false h

/-- Every lane of `tl.zeros(shape, dtype)` is `d.ofBits 0` (`+0` for a float dtype), at any
index. -/
theorem get_tl_zeros (d : DType) (i : Idx s) : (tl.zeros s d).get i = d.ofBits 0 := rfl

/-- Every lane of `tl.zeros([n], dtype)` is `d.ofBits 0`. -/
theorem get1_tl_zeros (d : DType) (i : Fin n) : (tl.zeros [n] d).get1 i = d.ofBits 0 := rfl

/-- Every lane of `tl.zeros([m, n], dtype)` is `d.ofBits 0`. -/
theorem get2_tl_zeros (d : DType) (i : Fin m) (j : Fin n) :
    (tl.zeros [m, n] d).get2 i j = d.ofBits 0 := rfl

/-- Every lane of `tl.zeros([n], tl.float32)` is `+0`. -/
theorem get1_tl_zeros_f32 (i : Fin n) : (tl.zeros [n] .f32).get1 i = (FloatV.ofPat 0 : F32) := rfl

/-- Every lane of `tl.zeros([m, n], tl.float32)` is `+0`. -/
theorem get2_tl_zeros_f32 (i : Fin m) (j : Fin n) :
    (tl.zeros [m, n] .f32).get2 i j = (FloatV.ofPat 0 : F32) := rfl

/-- Every lane of `tl.zeros([n], tl.bfloat16)` is `+0`. -/
theorem get1_tl_zeros_bf16 (i : Fin n) : (tl.zeros [n] .bf16).get1 i = (FloatV.ofPat 0 : BF16) :=
  rfl

/-- Every lane of `tl.zeros([m, n], tl.bfloat16)` is `+0`. -/
theorem get2_tl_zeros_bf16 (i : Fin m) (j : Fin n) :
    (tl.zeros [m, n] .bf16).get2 i j = (FloatV.ofPat 0 : BF16) := rfl

/-- Every lane of `tl.zeros([n], tl.float16)` is `+0`. -/
theorem get1_tl_zeros_f16 (i : Fin n) : (tl.zeros [n] .f16).get1 i = (FloatV.ofPat 0 : F16) := rfl

/-- Every lane of `tl.zeros([m, n], tl.float16)` is `+0`. -/
theorem get2_tl_zeros_f16 (i : Fin m) (j : Fin n) :
    (tl.zeros [m, n] .f16).get2 i j = (FloatV.ofPat 0 : F16) := rfl

/-- Lane `(i, j)` of `b[:, None]` broadcast to `n` columns (`bcastCols (unsqueeze1 b) n`) is
lane `i` of `b`. -/
theorem get2_bcastCols_unsqueeze1 (b : Tensor [m] α) (i : Fin m) (j : Fin n) :
    (b.unsqueeze1.bcastCols n).get2 i j = b.get1 i := rfl

/-- Lane `(i, j)` of `b[None, :]` broadcast to `m` rows (`bcastRows (unsqueeze0 b) m`) is lane
`j` of `b`. -/
theorem get2_bcastRows_unsqueeze0 (b : Tensor [n] α) (i : Fin m) (j : Fin n) :
    (b.unsqueeze0.bcastRows m).get2 i j = b.get1 j := rfl

/-- `get2_bcastCols_unsqueeze1` at the tuple `(i, j, ())`: lane `(i, j)` of `b[:, None]` broadcast
is `b.get (i, ())`. -/
theorem get_bcastCols_unsqueeze1 (b : Tensor [m] α) (i : Fin m) (j : Fin n) :
    (b.unsqueeze1.bcastCols n).get (i, j, ()) = b.get (i, ()) := rfl

/-- `get2_bcastRows_unsqueeze0` at the tuple `(i, j, ())`: lane `(i, j)` of `b[None, :]`
broadcast is `b.get (j, ())`. -/
theorem get_bcastRows_unsqueeze0 (b : Tensor [n] α) (i : Fin m) (j : Fin n) :
    (b.unsqueeze0.bcastRows m).get (i, j, ()) = b.get (j, ()) := rfl

/-- Lane `(i, j)` of `x[:, None] == y[None, :]` compares lane `i` of `x` with lane `j` of `y`. -/
theorem get2_eq_col_row {sg : Bool} {w : Nat} (x : Tensor [m] (IntV sg w))
    (y : Tensor [n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    ((x.col n).eq (y.row m)).get2 i j = (x.get1 i).eq (y.get1 j) := rfl

end TupleLanes

/-! ## Integer `tl.sum` of a rank-1 tensor -/

/-- The elements of a rank-1 tensor, in order (`toList`, what `foldAll` folds), are its lanes. -/
theorem toList_rank1 {α : Type} (x : Tensor [n] α) : x.toList = (List.finRange n).map x.get1 := by
  let g : Fin n → Idx [n] := fun i => (i, ())
  have hidx : Idx.all [n] = (List.finRange n).map g :=
    (rfl : Idx.all [n] = (List.finRange n).flatMap fun i => [g i]).trans List.map_eq_flatMap.symm
  exact (congrArg (fun l => l.map x.get) hidx).trans List.map_map

/-- **The integer `tl.sum` of a rank-1 tensor is the constant of the exact sum** of its lanes'
values `f l` (`Tensor.foldAll (· + ·) a x`, wrapping), at every value. -/
theorem foldAll_add_ofInt (x : Tensor [n] (IntV sg w)) (a : IntV sg w) {f : Nat → Int}
    (hx : ∀ l : Fin n, (x.get1 l).toInt = f l) :
    x.foldAll (· + ·) a = IntV.ofInt (a.toInt + ∑ l ∈ Finset.range n, f l) := by
  unfold Tensor.foldAll
  rw [toList_rank1, IntV.foldl_add_ofInt, List.map_map]
  congr 2
  rw [← Fin.sum_univ_eq_sum_range, ← List.sum_ofFn, List.ofFn_eq_map]
  exact congrArg List.sum (List.map_congr_left fun l _ => hx l)

/-- **The value of an integer `tl.sum`** of a rank-1 signed tensor whose lanes have values `f l`:
the exact sum, when the sum fits (the partial sums may wrap). -/
theorem toInt_foldAll_add (hw : 0 < w) (x : Tensor [n] (IntV true w)) {f : Nat → Int}
    (hx : ∀ l : Fin n, (x.get1 l).toInt = f l) (hb : IntV.SFits w (∑ l ∈ Finset.range n, f l)) :
    (x.foldAll (· + ·) 0).toInt = ∑ l ∈ Finset.range n, f l := by
  rw [foldAll_add_ofInt x 0 hx, IntV.toInt_zero, zero_add, IntV.toInt_ofInt hw hb]

end Tensor

namespace IntV

/-- Lane `i` of `Tensor.arange start n` (`tl.arange(start, start + n)`, `int32`) has value
`start + i` when the whole range is in `int32`. -/
theorem I32.toInt_arange {start : Int} {n : Nat} (hlo : -(2 ^ 31 : Int) ≤ start)
    (hhi : start + n ≤ 2 ^ 31) (i : Fin n) :
    ((Tensor.arange start n).get1 i).toInt = start + i := by
  rw [Tensor.get1_arange]
  have := i.isLt
  exact I32.toInt_ofInt ⟨by omega, by omega⟩

/-- Lane `i` of `tl.arange(0, n)` has value `i` when `n ≤ 2^31`. -/
theorem I32.toInt_tl_arange {n : Nat} (hn : n ≤ 2 ^ 31) (i : Fin (n - 0)) :
    ((tl.arange 0 n).get1 i).toInt = (i : Nat) := by
  have := I32.toInt_arange (start := ((0 : Nat) : Int)) (n := n - 0) (by norm_num)
    (by push_cast; omega) i
  exact this.trans (by simp)

/-- Lane `i` of `c + tl.arange(0, n)`, for an `int32` scalar `c` of natural value `r0`, has value
`r0 + i` when `r0 + n ≤ 2^31` (`pid * BLOCK + tl.arange(0, BLOCK)`). -/
theorem I32.toInt_sadd_arange {c : I32} {r0 n : Nat} (hc : c.toInt = r0) (h : r0 + n ≤ 2 ^ 31)
    (i : Fin (n - 0)) : ((c + tl.arange 0 n).get1 i).toInt = ((r0 + i : Nat) : Int) := by
  have hi := i.isLt
  exact IntV.add_nat hc (I32.toInt_tl_arange (by omega) i)
    (by simp only [Nat.sub_zero] at hi; omega)

end IntV

variable {n M w : Nat} {f : Fin n → Nat}

/-- Every lane of `x // y` is defined when the lanes of `x` have natural values `f i` and every
lane of `y` the value `M > 0` (the premise of the rule for `tl.idiv`). -/
theorem idiv_ok {x y : Tensor [n] (IntV true w)}
    (hx : ∀ i : Fin n, (x.get1 i).toInt = ((f i : Nat) : Int))
    (hy : ∀ i : Fin n, (y.get1 i).toInt = (M : Int)) (hM : 0 < M) :
    ∀ i, ∃ q, (x.get i).div? (y.get i) = some q := by
  rintro ⟨i, ⟨⟩⟩
  obtain ⟨q, hq, -⟩ := IntV.div?_nat (hx i) (hy i) hM
  exact ⟨q, hq⟩

/-- Lane `i` of a result `r` of `tl.idiv x y` (as in `idiv_ok`) has value `f i / M`. -/
theorem idiv_toInt {x y r : Tensor [n] (IntV true w)}
    (hx : ∀ i : Fin n, (x.get1 i).toInt = ((f i : Nat) : Int))
    (hy : ∀ i : Fin n, (y.get1 i).toInt = (M : Int)) (hM : 0 < M)
    (hr : ∀ i, (x.get i).div? (y.get i) = some (r.get i)) (i : Fin n) :
    (r.get1 i).toInt = ((f i / M : Nat) : Int) :=
  IntV.toInt_of_div?_nat (hr (i, ())) (hx i) (hy i) hM

/-- Every lane of `x % y` is defined when the lanes of `x` have natural values `f i` and every
lane of `y` the value `M > 0` (the premise of the rule for `tl.irem`). -/
theorem irem_ok {x y : Tensor [n] (IntV true w)}
    (hx : ∀ i : Fin n, (x.get1 i).toInt = ((f i : Nat) : Int))
    (hy : ∀ i : Fin n, (y.get1 i).toInt = (M : Int)) (hM : 0 < M) :
    ∀ i, ∃ q, (x.get i).rem? (y.get i) = some q := by
  rintro ⟨i, ⟨⟩⟩
  obtain ⟨q, hq, -⟩ := IntV.rem?_nat (hx i) (hy i) hM
  exact ⟨q, hq⟩

/-- Lane `i` of a result `r` of `tl.irem x y` (as in `irem_ok`) has value `f i % M`, below `M`:
rows wrapped by `% M` stay in the matrix. -/
theorem irem_toInt {x y r : Tensor [n] (IntV true w)}
    (hx : ∀ i : Fin n, (x.get1 i).toInt = ((f i : Nat) : Int))
    (hy : ∀ i : Fin n, (y.get1 i).toInt = (M : Int)) (hM : 0 < M)
    (hr : ∀ i, (x.get i).rem? (y.get i) = some (r.get i)) (i : Fin n) :
    (r.get1 i).toInt = ((f i % M : Nat) : Int) :=
  IntV.toInt_of_rem?_nat (hr (i, ())) (hx i) (hy i) hM

end TVA
