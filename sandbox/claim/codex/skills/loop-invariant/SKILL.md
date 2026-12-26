---
name: loop-invariant
description: How to state and prove a loop invariant in a TVA proof - safe_forRange's premises, what the invariant carries, error bounds that grow with the trip, the library kits for dot, online softmax and recurrences, and the mistakes that make an invariant unprovable. Use before stating a loop's invariant and when its step will not go through.
---

# Loops and their invariants

```lean
safe_forRange (hrange : tl.RangeOk lo hi step) (I : Nat → σ → Mem → Prop) (Wt : Nat → Set Int)
  (hWt : trips write disjoint bytes) (hWk : the loop's writes are disjoint from the rest's)
  (h0 : I 0 init m)
  (hstep : ∀ t < tripCount, ∀ st m₁, I t st m₁ → Safe E R (Wt t) (fun st' m₂ => I (t + 1) st' m₂) m₁ (body (lo + t*step) st))
  (hk : ∀ st m₁, I tripCount st m₁ → Safe E R Wk Q m₁ (k st))
```

(`/app/lean/TVA/Proof/Rules/Loop.lean`; `safe_forN`, `safe_forN_bind`, `safe_while` likewise.) A loop that
stores nothing takes `Wt := fun _ => ∅` (`iterW_empty`).

## What the invariant carries

`I t st m` says, after `t` trips:

- **each carried value** (`st`: accumulators, running max, running sum) in terms of the data of trips `< t`:
  an exact closed form in `ℝ` (e.g. `Σ_{j<t} ...`), and the computed value's distance from it, a bound
  `B t` that grows with `t`;
- the **facts the next trip needs** about the carried values: finite, within range, a bound on magnitude
  (each trip's rounding lemmas need finite operands and room below the format's maximum);
- the **memory**: unchanged on `R` (loads in later trips read the initial values), and what earlier trips
  stored, if any.

## The fields, as a checklist

State the invariant as a `structure` (or a conjunction) with one field per fact, so adding a field later
does not break every `rcases`. For **each carried value** (running max `m`, sum `l`, accumulator `acc`, ...):

| Field | Example | Why the step needs it |
|---|---|---|
| exact value | `m.toReal = mh t` (the max over trips `< t`) | the error bounds are stated against it |
| error | `|l.toReal - L t| ≤ B t * L t` | the result |
| trip-0 value | `t = 0 → m = FloatV.negInf`, `t = 0 → l = 0` | the first trip is a special case (`exp(-∞ - x) = 0`, `-∞ - x` is not finite) |
| finiteness | `0 < t → m.isFinite = true`, `l.isFinite = true` | every rounding lemma needs finite operands |
| range | `|m.toReal| ≤ 2^11`, `|acc e| ≤ Amax` | room below the format's maximum: a subtraction, product or sum must not overflow |
| sign, lower bound | `0 < t → 2^-k ≤ l.toReal` | a later division by it |
| lanes | only for enabled lanes (`r ∈ pageBlock ...`) | masked lanes hold `-∞` or `0`, not data |

The walk-first skeleton (`plan-proof` section 4) tests the list: the step with one `sorry` per field, each
`sorry`'s context audited, shows which field is missing before you prove anything.

## Rules that save hours

- **Only the past.** `I t` may mention only values fixed after `t` trips. If the natural bound involves a value
  the next trip will choose (the next running maximum `m_{t+1}`, the next block), the step cannot be proved:
  use the current one (`m_t`) and let the step relate `m_t` to `m_{t+1}`, or quantify existentially over a
  history (`∃ hist, ...` fixed for trips `< t`).
- **Check `I 0` and the step first**, at `t = 0` and at the last trip: the bound `B t` at `t = tripCount`,
  plus the epilogue's errors, must fit the claim's tolerance at every corner of the covered instances
  (`/tmp/budget.py`, `plan-proof` section 2), before any one-step bound is proved.
- **Facts in the walk's order.** In the trip's walk, state each new value's facts (finite, range, error)
  right after the line that computes it: the next lines need them (an `exp` of a finite argument, a sum of
  finite lanes). A fact first derived inside the branch that needs it has to be re-derived, or moved, later.
- **Separate the numbers from the walk.** State the one-trip error bound as a pure lemma in `ℝ` ("if
  `|x - X| ≤ B t` and the step's roundings are within ..., then `|x' - X'| ≤ B (t+1)`"). Prove it apart (a
  good subagent task); the walk's step lemma then only collects the rule results and applies it.
- **Monotone bounds.** Make `B` monotone in `t` and in the data bounds, so the last step and the final
  bound reuse the same lemma (`B t ≤ B tripCount`).

## Library kits (read their module docstrings before writing your own)

- `acc += tl.dot(a, b)` loops: `TVA.Proof.Dot` - `DotLoop.dotAdd_step`, `DotLoop.accum`, `DotLoop.bound`,
  `DotLift.dotAdd_step`; chunked tolerances `TVA.Proof.Dot.Chunk8`, `Chunk16`.
- Online softmax (running max `m`, sum `l`, accumulator `acc`, rescaling by `alpha = exp(m_old - m_new)`):
  `TVA.Proof.Softmax` - exact invariant `Softmax.l_eq`, `Softmax.acc_eq`, `Softmax.ratio_eq`,
  `Softmax.wavg_blocks`; with rounding `Softmax.l_err`, `Softmax.acc_err`, one trip `Softmax.step_err`,
  the output `Softmax.err_final_mono`, `Softmax.ratio_err`. `Softmax.two_rpow_eq_exp` for `exp2`.
- Decayed recurrences `S (t+1) = g t · S t + U t`: `TVA.Proof.Recurrence` - `Recurrence.closed_cumsum`,
  `Recurrence.perturb_le_sum`, `Recurrence.perturb_mat_le_sum`.
- Sums in a reduction tree: `TVA.Proof.Float` - `sum_err_depth`, `sum_err_covers`, `Tree.errBound`, with
  `hP.sumDepth`.

`grep -n "theorem" /app/lean/TVA/Proof/Softmax/*.lean | head -80` shows a kit's statements at once.
