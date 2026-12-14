# The translation corpus

One file per claim (`<claim>.json`, a claim of `claims/` or `claims-false/`): which `@triton.jit` function the
claim's model is the translation of, at which signatures to translate it, and the Lean dispatcher that selects a
signature from the model's arguments (`adopt.py`, docs/WORKFLOW.md).

```json
{
 "claim": "vec_add_f32",
 "source": "source/01-vector-add.py",          // relative to the claim folder
 "extra_sources": [],                          // other files of source/ whose @triton.jit helpers it calls (optional)
 "namespace": "Claims.VecAdd",
 "kernels": [
  {"py": "add_kernel",                         // the @triton.jit function (the kernel the host launches)
   "hand": "add_kernel",                       // the name of the dispatcher (`Translated.<namespace>.add_kernel`)
   "binders": "(x_ptr : Ptr .f32) (y_ptr : Ptr .f32) (output_ptr : Ptr .f32) (n_elements : I32) (BLOCK_SIZE : Nat)",
                                               // the dispatcher's binders: the arguments `model` passes
   "specs": [                                  // one entry per signature
    {"def": "add_kernel",                      // the signature's name: the translation is `gen_<def>`
     "params": [["x_ptr", "x_ptr", "ptr f32"], // [python parameter, lean name, spec], in the order of the
                ["n_elements", "n_elements", "i32"], //  dispatcher's explicit binders, then any others
                ["BLOCK_SIZE", "BLOCK_SIZE", "nat"]],
     "hand_call": "Claims.VecAdd.add_kernel x_ptr n_elements BLOCK_SIZE"}]}]}
```

`hand_call` is the dispatcher applied at this signature, written with the lean names: the arguments that select the
signature (a dtype, a `Bool`, a constructor) are the patterns of the dispatcher's `match` (the field names keep
their history: the claims' models were first written by hand, and `hand_call` was the hand model at the signature).
`translation_ok_proof` (optional) is the proof, line by line, of the claim's `translation_ok` when `adopt.py`
writes it; `check_heartbeats` and `check_timeout` belong to the retired hand-model check (`check.py`).

## Specs (a parameter's type at one signature)

| spec | meaning | Lean binder |
|---|---|---|
| `ptr f32` (`f16`, `bf16`, `i32`, `i64`, `u8`, …) | a pointer (a tensor argument) to that dtype | `(x : Ptr .f32)` |
| `i32`, `i64`, `u32`, `u64`, … | a runtime integer argument of that dtype | `(n : I32)` |
| `f32` | a runtime Python-float argument | `(eps : F32)` |
| `nat`, `int`, `bool` | a `tl.constexpr` kept symbolic | `(BLOCK : Nat)`, `(FLAG : Bool)` |
| `= <python literal>` | a `tl.constexpr` (or argument) with this fixed value: `= ""`, `= 1`, `= True`, `= None`, `= 'silu'` | none |
| `none` | the host passes `None` | none |
| `dtype bf16` | a `tl.constexpr` holding a dtype | none |
| `desc f16 [BM, BK]` | a host-built `TensorDescriptor` of that dtype and block shape (Lean shape expressions) | `(d : TensorDesc .f16)` |
| `proof <prop>` | a hypothesis of the dispatcher (`hsub : [M, 2, N / 2].prod = [M, N].prod`); a `reshape` to the shape on the left of `.prod` uses it | `(h : <prop>)` |
| `dropped` | an argument the model does not take and the translated code must never read (a pointer only a disabled branch uses, `uniform_probs` the kernel ignores, …); any use stops the translation | none |

A spec may also have `"facts": {"SLICE_NUM": 2}`: lower bounds of symbolic `Nat` constexprs, which decide
comparisons with constants (`SLICE_NUM == 1` is false) and make `X - c` a `Nat` subtraction. A constexpr used as a
block dimension gets the bound 1 automatically.

Every parameter of the Python function needs an entry, except those with a Python default the claim keeps.

## Generic dispatchers: one spec per instance

Triton compiles a kernel per signature, and the translator translates one signature at a time. When the dispatcher
is generic, list one spec per case the claim covers and say in `hand_call` how the dispatcher is applied there:

- `(T : Sum I32 I64)`: two specs, `["T", "T", "i32"]` with `… (.inl T) …` and `["T", "T", "i64"]` with
  `… (.inr T) …`. Several such parameters: every combination (name the defs `k_32_64`, …).
- `(p : Option (Ptr .f32))`: a spec `ptr f32` with `… (some p) …` and a spec `none` with `… none …`.
- `(idxD : DType) (ci : Ptr idxD)`: one spec per dtype the claim covers (`Inst.ok` says which), e.g.
  `["ci", "ci", "ptr i32"]` with `… .i32 ci …` (the `idxD` argument written in `hand_call`, not a param).
- implicit binders `{sg : Bool} {w : Nat} (seed : IntV sg w)`: `["seed", "seed", "i32"]` with
  `Claims.X.k (sg := true) (w := 32) … seed …`.
- a constexpr the model takes as a Lean `Nat`/`Bool`: keep it symbolic (`nat`/`bool`), not one spec per value.

The claim's `Claim.lean` (`Inst`, `def model`) and `SETUP.md` say which values each argument takes. Check a file
with `python adopt.py --check CLAIM` and `python ttir_check.py CLAIM`: errors about the signature (`no signature for
parameter …`, `TODO`) are the corpus file's; any other error is the translator's.

## Style: representation choices

SEMANTICS.md allows more than one way to write some steps (a conversion as `tl.convert` or as its narrower part,
a folded `other=` constant, the order of a loop's state tuple). The translator writes one form by default
(`Translator.STYLE`); `"style": {...}` (for the claim, or on one spec) selects another (each form is checked
against Triton's TTIR the same way; the claims' styles were chosen to match their earlier hand-written models):

| key | default | other values |
|---|---|---|
| `int_conv` | `convert` (`tl.convert .i32 .i64`) | `cast` (the pure `IntV.cast` / `Tensor.castInt`) |
| `float_conv` | `cvt` | `convert` |
| `other_conv` | `convert` (the `other=` constant converted) | `cvt`, `fold` (the constant built in the pointer's dtype) |
| `itof` | `itof` | `convert` |
| `same_dtype` | `skip` (`x.to(d)` with `x` already `d` is nothing) | `convert` (`tl.convert d d`) |
| `loop_order` | `def` (the state tuple in definition order) | `assign` (in the order the body assigns) |
| `if_value` | `term` (`let x ← (if c then A else B)`: `ite c A B >>= rest`) | `do` (Lean's `do`-`if`: the rest a join point in each branch) |
| `pieces` | `true` (each loop body its own definition) | `false` (inline: `pieces_check.py` compares the two) |
| `range_split` | `[]` | symbolic constexpr expressions to split on by range (`int32` / `uint32` / `int64`) where Triton types them by value |
