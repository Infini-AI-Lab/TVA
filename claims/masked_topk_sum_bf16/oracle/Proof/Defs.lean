import Claim
import TVA.Proof

/-!
# `masked_topk_sum_bf16`: the unrolled loop as copies of one slot

The translator unrolls `tl.static_range(topk)`: each signature's body is the prologue (the widened
`program_id(0)`, the columns `k`, the mask, `base = pid_m * topk`, the zero accumulator), then one
copy of the loop body per slot `j < topk`, then the epilogue (the conversion to `bfloat16` and the
store). `slotAdd` is the taken branch of one copy, `step32` / `step64` one copy at each `topk_ids`
dtype (the `int64` copy widens the literal `0` before comparing), `chain` the copies for the slots
`j, …, j + n - 1` followed by `rest`, and `body32` / `body64` the whole body. `model_body32` and
`model_body64` state the model's body at every covered `topk` in these terms (by `rfl`).
-/

namespace Claims.MaskedTopkSum

open TVA

/-- The taken branch of slot `j`: load the slot's row of `inp` on the columns `k` (masked by `km`),
widen it to `float32` and add it to `acc`. -/
def slotAdd (inp_ptr : Ptr .bf16) (K : I32) (base : I64) (k : Tensor [1024] I32)
    (km : Tensor [1024] Bool) (j : Nat) (acc : Tensor [1024] F32) : Prog (Tensor [1024] F32) := do
  let _t3 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar K)
  let x : Tensor [1024] BF16 ← tl.load ((inp_ptr + ((base + (IntV.ofInt (j : Int) : I64)) * _t3.item)) + k) (some km)
  let _t5 : Tensor [1024] F32 ← tl.cvt x
  tl.add acc _t5

/-- Slot `j` with `int32` ids, then `cont` with the new accumulator. -/
def step32 (ids_ptr : Ptr .i32) (inp_ptr : Ptr .bf16) (K : I32) (base : I64) (k : Tensor [1024] I32)
    (km : Tensor [1024] Bool) (j : Nat) (acc : Tensor [1024] F32)
    (cont : Tensor [1024] F32 → Prog Unit) : Prog Unit := do
  let eid : I32 ← tl.load1 ((ids_ptr + base) + (IntV.ofInt (j : Int) : I32))
  let acc : Tensor [1024] F32 ← (if IntV.le (IntV.ofInt 0 : I32) eid then
      slotAdd inp_ptr K base k km j acc
    else do
      pure acc)
  cont acc

/-- Slot `j` with `int64` ids, then `cont` with the new accumulator. -/
def step64 (ids_ptr : Ptr .i64) (inp_ptr : Ptr .bf16) (K : I32) (base : I64) (k : Tensor [1024] I32)
    (km : Tensor [1024] Bool) (j : Nat) (acc : Tensor [1024] F32)
    (cont : Tensor [1024] F32 → Prog Unit) : Prog Unit := do
  let eid : I64 ← tl.load1 ((ids_ptr + base) + (IntV.ofInt (j : Int) : I32))
  let _t3 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (IntV.ofInt 0 : I32))
  let acc : Tensor [1024] F32 ← (if IntV.le _t3.item eid then
      slotAdd inp_ptr K base k km j acc
    else do
      pure acc)
  cont acc

/-- The copies of the loop body for the slots `j, …, j + n - 1`, from the accumulator `acc`, then
`rest` with the final accumulator. -/
def chain (step : Nat → Tensor [1024] F32 → (Tensor [1024] F32 → Prog Unit) → Prog Unit)
    (rest : Tensor [1024] F32 → Prog Unit) : Nat → Nat → Tensor [1024] F32 → Prog Unit
  | _, 0, acc => rest acc
  | j, n + 1, acc => step j acc fun acc' => chain step rest (j + 1) n acc'

/-- The epilogue: the accumulator rounded to `bfloat16`, stored to row `pid_m` of `out`. -/
def tail (out_ptr : Ptr .bf16) (K : I32) (pid_m : I64) (k : Tensor [1024] I32) (km : Tensor [1024] Bool)
    (acc : Tensor [1024] F32) : Prog Unit := do
  let _t7 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar K)
  let _t8 : Tensor [1024] BF16 ← tl.cvt acc
  tl.store ((out_ptr + (pid_m * _t7.item)) + k) _t8 (some km)

/-- The columns of program `c`: `program_id(1) * 1024 + tl.arange(0, 1024)`. -/
def cols (c : Ctx) : Tensor [1024] I32 :=
  (bc ((tl.program_id c 1) * (IntV.ofInt 1024 : I32)) : Tensor [1024] I32) + (tl.arange 0 1024)

/-- The column mask `k < K`. -/
def kmask (c : Ctx) (K : I32) : Tensor [1024] Bool := Tensor.lt (cols c) (bc K : Tensor [1024] I32)

/-- The body with `int32` ids, `topk = n`. -/
def body32 (inp_ptr : Ptr .bf16) (ids_ptr : Ptr .i32) (out_ptr : Ptr .bf16) (K : I32) (n : Nat) (c : Ctx) :
    Prog Unit := do
  let _t1 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id c 0))
  chain (fun j acc cont => step32 ids_ptr inp_ptr K (_t1.item * (IntV.ofInt (n : Int) : I64)) (cols c)
      (kmask c K) j acc cont)
    (tail out_ptr K _t1.item (cols c) (kmask c K)) 0 n (tl.zeros [1024] .f32)

/-- The body with `int64` ids, `topk = n`. -/
def body64 (inp_ptr : Ptr .bf16) (ids_ptr : Ptr .i64) (out_ptr : Ptr .bf16) (K : I32) (n : Nat) (c : Ctx) :
    Prog Unit := do
  let _t1 : Tensor [] I64 ← tl.convert .i32 .i64 (Tensor.scalar (tl.program_id c 0))
  chain (fun j acc cont => step64 ids_ptr inp_ptr K (_t1.item * (IntV.ofInt (n : Int) : I64)) (cols c)
      (kmask c K) j acc cont)
    (tail out_ptr K _t1.item (cols c) (kmask c K)) 0 n (tl.zeros [1024] .f32)

/-- Every covered `topk` is one of the seven counts. -/
theorem topk_cases {d : Inst} (hd : d.ok) :
    d.topk = 1 ∨ d.topk = 2 ∨ d.topk = 3 ∨ d.topk = 4 ∨ d.topk = 6 ∨ d.topk = 8 ∨ d.topk = 10 :=
  hd.topk_const

/-- **The model's body with `int32` ids**, at every covered `topk` (the dispatcher's row, by `rfl`). -/
theorem model_body32 (topk : Nat) (h : topk = 1 ∨ topk = 2 ∨ topk = 3 ∨ topk = 4 ∨ topk = 6 ∨ topk = 8 ∨ topk = 10)
    (inp_ptr : Ptr .bf16) (ids_ptr : Ptr .i32) (out_ptr : Ptr .bf16) (K : I32) (c : Ctx) :
    (Translated.Claims.MaskedTopkSum._masked_topk_sum_kernel inp_ptr ids_ptr out_ptr K topk).body c =
      body32 inp_ptr ids_ptr out_ptr K topk c := by
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

/-- **The model's body with `int64` ids**, at every covered `topk` (the dispatcher's row, by `rfl`). -/
theorem model_body64 (topk : Nat) (h : topk = 1 ∨ topk = 2 ∨ topk = 3 ∨ topk = 4 ∨ topk = 6 ∨ topk = 8 ∨ topk = 10)
    (inp_ptr : Ptr .bf16) (ids_ptr : Ptr .i64) (out_ptr : Ptr .bf16) (K : I32) (c : Ctx) :
    (Translated.Claims.MaskedTopkSum._masked_topk_sum_kernel inp_ptr ids_ptr out_ptr K topk).body c =
      body64 inp_ptr ids_ptr out_ptr K topk c := by
  rcases h with rfl | rfl | rfl | rfl | rfl | rfl | rfl <;> rfl

end Claims.MaskedTopkSum
