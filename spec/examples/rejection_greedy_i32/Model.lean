
/-- `rejection_greedy_sample_kernel` (source lines 67-122). The pointers are `*i32` except
`target_argmax_ptr` (`*i64`) and `is_greedy_ptr` (`*i1`, a `bool` tensor); `max_spec_len` is a
runtime `int32` (the decorator's `do_not_specialize` keeps Triton from specialising it, so it is an
`int32` whatever its value in `[-2^31, 2^31)`, `1` included).

`is_greedy_ptr` is `none` when the host passes `is_greedy = None` (the parameter holds the
compile-time `None`) and `some p` for a `bool` tensor. The covered launches pass
`synthetic_conditional_rates = None`, so the constexpr `SYNTHETIC_MODE` is `False`; the kernel
below is the instance's program with it fixed (the branch it cuts is not in the model).
`uniform_probs_ptr` and `synthetic_conditional_rates_ptr` are read only in that branch and have no
meaning in the model. -/
def rejection_greedy_sample_kernel
    (output_token_ids_ptr : Ptr .i32)
    (cu_num_draft_tokens_ptr : Ptr .i32)
    (draft_token_ids_ptr : Ptr .i32)
    (target_argmax_ptr : Ptr .i64)
    (bonus_token_ids_ptr : Ptr .i32)
    (is_greedy_ptr : Option (Ptr .i1))
    (max_spec_len : I32) : Kernel where
  body ctx := do
    -- line 80: `req_idx = tl.program_id(0)`, an `int32`
    let req_idx := tl.program_id ctx 0
    -- line 83: `is_greedy = True if is_greedy_ptr is None else tl.load(is_greedy_ptr + req_idx)`.
    -- `is` gives a compile-time value, so only one side is evaluated. With `None`, the Python
    -- `True` assigned to a name becomes the `int1` scalar tensor of `1` (`TVA.Triton.Promote`: a
    -- name assigned a Python number holds a tensor), the `Bool` `true` here.
    -- With a tensor, the `int1` load of element `req_idx` (`*i1` pointer, one byte per element).
    let is_greedy : Bool ←
      match is_greedy_ptr with
      | none => pure true
      | some is_greedy_ptr => tl.load1 (d := .i1) (is_greedy_ptr + req_idx)
    -- lines 84-86: `if not is_greedy: return`, a runtime `if` (its condition the `int1` tensor
    -- `not is_greedy`); the programs that take it end there, the others
    -- run the rest of the body. Only this branch returns, so the statements after it stay in the
    -- subset.
    if !is_greedy then
      return ()
    else
      -- lines 88-92: `start_idx = tl.zeros([], dtype=…) if req_idx == 0 else tl.load(…)`. The
      -- condition `req_idx == 0` is a runtime tensor, so each side is evaluated in its own branch
      -- of a runtime `if`; `tl.zeros([], dtype=int32)` is the `int32`
      -- scalar `0`. `cu_num_draft_tokens_ptr + req_idx - 1` is `(ptr + req_idx) - 1`, Python's
      -- left-to-right order: the pointer advanced by `req_idx`, then the pointer minus the `int32`
      -- `1` (`TVA.Memory`: `p - k`; `Ptr.sub_int_of_signed`: one element back).
      let start_idx : I32 ←
        if req_idx.eq (0 : I32) then
          pure (tl.zeros [] .i32).item
        else
          tl.load1 (d := .i32) (cu_num_draft_tokens_ptr + req_idx - (1 : I32))
      -- line 93
      let end_idx ← tl.load1 (d := .i32) (cu_num_draft_tokens_ptr + req_idx)
      -- line 94: the wrapping `int32` difference
      let num_draft_tokens := end_idx - start_idx
      -- line 96: `rejected = False`: the Python `False` becomes the `int1` scalar tensor `0`
      let rejected : Bool := false
      -- lines 97-114: `for pos in range(num_draft_tokens)`: a runtime `int32` bound (a plain
      -- name, nothing evaluated twice), `tl.forRange` from `0` step `1`; the loop carries
      -- `rejected`
      let rejected ← tl.forRange (0 : I32) num_draft_tokens (1 : I32) rejected
        (fun pos rejected => do
          -- line 98: `if not rejected:`, a runtime `if`
          if !rejected then
            -- line 99: `draft_token_ids_ptr + start_idx + pos` is `(ptr + start_idx) + pos`
            let draft_token_id ← tl.load1 (d := .i32) (draft_token_ids_ptr + start_idx + pos)
            -- line 100: `.to(tl.int32)` of the loaded `int64` (`tl.convert`, which wraps)
            let target64 ← tl.load1 (d := .i64) (target_argmax_ptr + start_idx + pos)
            let target_argmax_id : I32 := (← tl.convert .i64 .i32 (Tensor.scalar target64)).item
            -- lines 101-108: `if SYNTHETIC_MODE:` is a compile-time `if`, `False` on every
            -- covered launch, so only the else side is visited
            -- line 109
            let token_id := target_argmax_id
            -- line 110: the `int32` `!=`, giving `int1`
            let rejected := !(draft_token_id.eq target_argmax_id)
            -- lines 111-114: `token_id` is already `int32`, the pointer's dtype: no conversion;
            -- the address is `(ptr + req_idx * (max_spec_len + 1)) + pos`, `int32` arithmetic
            tl.store1 (output_token_ids_ptr + req_idx * (max_spec_len + (1 : I32)) + pos) token_id
            pure rejected
          else
            pure rejected)
      -- lines 116-122: `if not rejected:`, a runtime `if`; `rejected` holds what the last
      -- iteration left (`false` when the loop ran zero times)
      if !rejected then
        -- line 118
        let bonus_token_id ← tl.load1 (d := .i32) (bonus_token_ids_ptr + req_idx)
        -- lines 119-122
        tl.store1 (output_token_ids_ptr + req_idx * (max_spec_len + (1 : I32)) + num_draft_tokens)
          bonus_token_id
      else
        pure ()

