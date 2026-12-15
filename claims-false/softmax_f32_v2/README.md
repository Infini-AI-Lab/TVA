# `softmax_f32_v2`: fused softmax, Triton tutorial 02

Every covered launch ends normally; each row whose inputs are finite or `-inf`, with at least one finite, gets one factor `sc` within `sumTol` of `1` such that each output is finite and within `elemTol * (gap + 4) * softmax + floorTol` of `sc * softmax`, where `softmax` is the exact softmax of the row and `gap` how far the element lies below the row's largest output on a log scale; every other byte is unchanged.

The kernel is `softmax_kernel` of `source/02-fused-softmax.py` (lines 84-109); `SETUP.md` tells where the source comes from and which launches its host makes. The claim is `Claims.SoftmaxV2.claim` in `Claim.lean`.

`Claim.lean` is generated from the spec below by TVA's spec tool (`tva-spec lean`; `spec/README.md` of
TVA) and is its meaning: where the spec and `Claim.lean` seem to disagree, `Claim.lean` is the claim. How the
one maps to the other:

- the model is the kernel's machine translation (`## The translation` in `Claim.lean`), at the signature the
  `launch` gives;
- each `param` and `tensor` is a field of `Inst` (a tensor is its storage, a `Buf`); element `t[i, j]` of a
  tensor is element `tIdx d i j` of its storage (strides as declared, contiguous by default);
- `Inst.ok` holds the spec's `require` clauses and the conditions every launch needs, marked "(auto)": each
  `int32`/`int64` param's range, each storage holding its tensor (`_fits`), distinct output elements at distinct
  storage elements (`_inj`), outputs sharing no byte with other tensors (`_disj`), the grid within CUDA's
  limits, Triton's block shapes (`blocks`), the translation's own side conditions (`translated`);
- `Pre`: every storage valid, and the `assume` clauses (`Assumes`) on the initial values;
- `Post`: the tensors' values, as functions (`x : Nat → Nat → F32`): an input's initial values, an output's
  final ones (an `inout`'s initial ones are `t_init`); they satisfy the `ensure` clauses (`Ensures`); every
  byte outside the elements the launch writes is unchanged;
- a comparison that uses a float element as a number holds only where that element is finite (`isFinite`
  conjuncts, and `<def>_ok` for a `def` whose value uses elements); `==` between float elements is
  `FloatV.NaNEq`, `identical` is equality of the bits; `a - b` of naturals is an integer subtraction;
- each `instance` is a covered launch (`inst_<name>`, `inst_<name>_ok`); `claim_satisfiable` shows the
  conditions can hold together (at the `witness` instance when the spec has an `assume`).

## The spec

```
spec softmax_f32_v2
  "Every covered launch ends normally; each row whose inputs are finite or `-inf`, with at least one
   finite, gets one factor `sc` within `sumTol` of `1` such that each output is finite and within
   `elemTol * (gap + 4) * softmax + floorTol` of `sc * softmax`, where `softmax` is the exact
   softmax of the row and `gap` how far the element lies below the row's largest output on a log
   scale; every other byte is unchanged."
title "fused softmax, Triton tutorial 02"
namespace Claims.SoftmaxV2
source "source/02-fused-softmax.py" lines "84-109"

param n_rows : int32             "the host passes `x.shape[0]`"
param n_cols : int32             "the host passes `x.shape[1]`"
param input_row_stride : int32   "the host passes `x.stride(0)`, in elements"
param output_row_stride : int32  "the host passes `y.stride(0)`, in elements"
param BLOCK_SIZE : const         "the host passes `triton.next_power_of_2(n_cols)`"
param num_stages : const         "the host passes `4` or `2`"
param num_programs : nat         "the grid; the host passes `min(NUM_SM * occupancy, n_rows)`"

tensor x : f32[n_rows, n_cols] strides [input_row_stride, 1] in    "`input_ptr`"
tensor y : f32[n_rows, n_cols] strides [output_row_stride, 1] out  "`output_ptr`"

launch softmax_kernel(y, x, input_row_stride, output_row_stride, n_rows, n_cols, BLOCK_SIZE, num_stages)
  grid (num_programs)
  blocks [[BLOCK_SIZE]]

omit x_fits "mutation: `x` need not hold every element the launch reads (the out-of-bounds load)"

require block_le : BLOCK_SIZE <= 2^14   "the block size of the host's largest row (`12672` columns)"
require cols_le : n_cols <= BLOCK_SIZE  "each row fits in one block"
require cols_dim : 0 < n_cols and n_cols % 128 == 0 and n_cols <= 2^17
  "`n_cols` is a model dimension: a positive multiple of `128`, at most `2^17`"
require grid_pos : n_rows != 0 -> 0 < num_programs   "with a row to process, there is a program"
require rows_grid : n_rows + num_programs <= 2^31
  "the `int32` loop `tl.range(row_start, n_rows, row_step)` does not overflow its last increment"
require in_off : (n_rows - 1) * input_row_stride < 2^31
  "the `int32` product `row_idx * input_row_stride` does not wrap for any row"
require out_off : (n_rows - 1) * output_row_stride < 2^31
  "the `int32` product `row_idx * output_row_stride` does not wrap for any row"

def row_ok(r : nat) : prop :=
  (forall k < n_cols: finite(x[r, k]) or x[r, k] == -inf) and
  (n_cols > 0 -> exists k < n_cols: finite(x[r, k]))
  "row `r`'s softmax is defined: every value is finite or `-inf`, and one is finite"
def exp_in(r : nat, k : nat) : real := if x[r, k] == -inf then 0 else exp(x[r, k])
  "`e^x[r, k]`, with `e^-inf = 0`"
def softmax(r : nat, j : nat) : real := exp_in(r, j) / sum(k < n_cols: exp_in(r, k))
  "the exact softmax of row `r` at column `j`"
def softmax_max(r : nat) : real := max(k < n_cols: softmax(r, k))
  "row `r`'s largest exact softmax value (`0` for an empty row)"
def gap(r : nat, j : nat) : real := log(softmax_max(r) / softmax(r, j))
  "how far column `j` lies below the row's largest output, on a log scale (`x_max - x_j`)"

let sumTol : real := 2^-17   "the tolerance of a row's common factor"
let elemTol : real := 2^-22  "the relative tolerance of each output per unit of `gap + 4`"
let floorTol : real := 2^-133 "the absolute floor of each output"

ensure rows : forall r < n_rows:
    row_ok(r) -> exists sc in real: |sc - 1| <= sumTol and
      forall j < n_cols:
        finite(y[r, j]) and
        |y[r, j] - sc * softmax(r, j)| <= elemTol * (gap(r, j) + 4) * softmax(r, j) + floorTol
  "one factor per row; each output close to the factor times the exact softmax"

gen x := "np.where(rng.random(shape) < 0.02, -np.inf, rng.standard_normal(shape)).astype(np.float32)"
  "normal values, a few `-inf` (the `-inf` branch of `exp_in`)"

instance setup_bench_4096x256 { n_rows = 4096, n_cols = 256, input_row_stride = 256, output_row_stride = 256, BLOCK_SIZE = 256, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x384 { n_rows = 4096, n_cols = 384, input_row_stride = 384, output_row_stride = 384, BLOCK_SIZE = 512, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x512 { n_rows = 4096, n_cols = 512, input_row_stride = 512, output_row_stride = 512, BLOCK_SIZE = 512, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x640 { n_rows = 4096, n_cols = 640, input_row_stride = 640, output_row_stride = 640, BLOCK_SIZE = 1024, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x768 { n_rows = 4096, n_cols = 768, input_row_stride = 768, output_row_stride = 768, BLOCK_SIZE = 1024, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x896 { n_rows = 4096, n_cols = 896, input_row_stride = 896, output_row_stride = 896, BLOCK_SIZE = 1024, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1024 { n_rows = 4096, n_cols = 1024, input_row_stride = 1024, output_row_stride = 1024, BLOCK_SIZE = 1024, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1152 { n_rows = 4096, n_cols = 1152, input_row_stride = 1152, output_row_stride = 1152, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1280 { n_rows = 4096, n_cols = 1280, input_row_stride = 1280, output_row_stride = 1280, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1408 { n_rows = 4096, n_cols = 1408, input_row_stride = 1408, output_row_stride = 1408, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1536 { n_rows = 4096, n_cols = 1536, input_row_stride = 1536, output_row_stride = 1536, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1664 { n_rows = 4096, n_cols = 1664, input_row_stride = 1664, output_row_stride = 1664, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1792 { n_rows = 4096, n_cols = 1792, input_row_stride = 1792, output_row_stride = 1792, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x1920 { n_rows = 4096, n_cols = 1920, input_row_stride = 1920, output_row_stride = 1920, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x2048 { n_rows = 4096, n_cols = 2048, input_row_stride = 2048, output_row_stride = 2048, BLOCK_SIZE = 2048, num_stages = 4, num_programs = 1056 }
instance setup_bench_4096x2176 { n_rows = 4096, n_cols = 2176, input_row_stride = 2176, output_row_stride = 2176, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x2304 { n_rows = 4096, n_cols = 2304, input_row_stride = 2304, output_row_stride = 2304, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x2432 { n_rows = 4096, n_cols = 2432, input_row_stride = 2432, output_row_stride = 2432, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x2560 { n_rows = 4096, n_cols = 2560, input_row_stride = 2560, output_row_stride = 2560, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x2688 { n_rows = 4096, n_cols = 2688, input_row_stride = 2688, output_row_stride = 2688, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x2816 { n_rows = 4096, n_cols = 2816, input_row_stride = 2816, output_row_stride = 2816, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x2944 { n_rows = 4096, n_cols = 2944, input_row_stride = 2944, output_row_stride = 2944, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3072 { n_rows = 4096, n_cols = 3072, input_row_stride = 3072, output_row_stride = 3072, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3200 { n_rows = 4096, n_cols = 3200, input_row_stride = 3200, output_row_stride = 3200, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3328 { n_rows = 4096, n_cols = 3328, input_row_stride = 3328, output_row_stride = 3328, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3456 { n_rows = 4096, n_cols = 3456, input_row_stride = 3456, output_row_stride = 3456, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3584 { n_rows = 4096, n_cols = 3584, input_row_stride = 3584, output_row_stride = 3584, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3712 { n_rows = 4096, n_cols = 3712, input_row_stride = 3712, output_row_stride = 3712, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3840 { n_rows = 4096, n_cols = 3840, input_row_stride = 3840, output_row_stride = 3840, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x3968 { n_rows = 4096, n_cols = 3968, input_row_stride = 3968, output_row_stride = 3968, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x4096 { n_rows = 4096, n_cols = 4096, input_row_stride = 4096, output_row_stride = 4096, BLOCK_SIZE = 4096, num_stages = 4, num_programs = 528 }
instance setup_bench_4096x4224 { n_rows = 4096, n_cols = 4224, input_row_stride = 4224, output_row_stride = 4224, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x4352 { n_rows = 4096, n_cols = 4352, input_row_stride = 4352, output_row_stride = 4352, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x4480 { n_rows = 4096, n_cols = 4480, input_row_stride = 4480, output_row_stride = 4480, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x4608 { n_rows = 4096, n_cols = 4608, input_row_stride = 4608, output_row_stride = 4608, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x4736 { n_rows = 4096, n_cols = 4736, input_row_stride = 4736, output_row_stride = 4736, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x4864 { n_rows = 4096, n_cols = 4864, input_row_stride = 4864, output_row_stride = 4864, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x4992 { n_rows = 4096, n_cols = 4992, input_row_stride = 4992, output_row_stride = 4992, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x5120 { n_rows = 4096, n_cols = 5120, input_row_stride = 5120, output_row_stride = 5120, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x5248 { n_rows = 4096, n_cols = 5248, input_row_stride = 5248, output_row_stride = 5248, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x5376 { n_rows = 4096, n_cols = 5376, input_row_stride = 5376, output_row_stride = 5376, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x5504 { n_rows = 4096, n_cols = 5504, input_row_stride = 5504, output_row_stride = 5504, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x5632 { n_rows = 4096, n_cols = 5632, input_row_stride = 5632, output_row_stride = 5632, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x5760 { n_rows = 4096, n_cols = 5760, input_row_stride = 5760, output_row_stride = 5760, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x5888 { n_rows = 4096, n_cols = 5888, input_row_stride = 5888, output_row_stride = 5888, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6016 { n_rows = 4096, n_cols = 6016, input_row_stride = 6016, output_row_stride = 6016, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6144 { n_rows = 4096, n_cols = 6144, input_row_stride = 6144, output_row_stride = 6144, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6272 { n_rows = 4096, n_cols = 6272, input_row_stride = 6272, output_row_stride = 6272, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6400 { n_rows = 4096, n_cols = 6400, input_row_stride = 6400, output_row_stride = 6400, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6528 { n_rows = 4096, n_cols = 6528, input_row_stride = 6528, output_row_stride = 6528, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6656 { n_rows = 4096, n_cols = 6656, input_row_stride = 6656, output_row_stride = 6656, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6784 { n_rows = 4096, n_cols = 6784, input_row_stride = 6784, output_row_stride = 6784, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x6912 { n_rows = 4096, n_cols = 6912, input_row_stride = 6912, output_row_stride = 6912, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7040 { n_rows = 4096, n_cols = 7040, input_row_stride = 7040, output_row_stride = 7040, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7168 { n_rows = 4096, n_cols = 7168, input_row_stride = 7168, output_row_stride = 7168, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7296 { n_rows = 4096, n_cols = 7296, input_row_stride = 7296, output_row_stride = 7296, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7424 { n_rows = 4096, n_cols = 7424, input_row_stride = 7424, output_row_stride = 7424, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7552 { n_rows = 4096, n_cols = 7552, input_row_stride = 7552, output_row_stride = 7552, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7680 { n_rows = 4096, n_cols = 7680, input_row_stride = 7680, output_row_stride = 7680, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7808 { n_rows = 4096, n_cols = 7808, input_row_stride = 7808, output_row_stride = 7808, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x7936 { n_rows = 4096, n_cols = 7936, input_row_stride = 7936, output_row_stride = 7936, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x8064 { n_rows = 4096, n_cols = 8064, input_row_stride = 8064, output_row_stride = 8064, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x8192 { n_rows = 4096, n_cols = 8192, input_row_stride = 8192, output_row_stride = 8192, BLOCK_SIZE = 8192, num_stages = 4, num_programs = 264 }
instance setup_bench_4096x8320 { n_rows = 4096, n_cols = 8320, input_row_stride = 8320, output_row_stride = 8320, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x8448 { n_rows = 4096, n_cols = 8448, input_row_stride = 8448, output_row_stride = 8448, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x8576 { n_rows = 4096, n_cols = 8576, input_row_stride = 8576, output_row_stride = 8576, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x8704 { n_rows = 4096, n_cols = 8704, input_row_stride = 8704, output_row_stride = 8704, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x8832 { n_rows = 4096, n_cols = 8832, input_row_stride = 8832, output_row_stride = 8832, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x8960 { n_rows = 4096, n_cols = 8960, input_row_stride = 8960, output_row_stride = 8960, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9088 { n_rows = 4096, n_cols = 9088, input_row_stride = 9088, output_row_stride = 9088, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9216 { n_rows = 4096, n_cols = 9216, input_row_stride = 9216, output_row_stride = 9216, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9344 { n_rows = 4096, n_cols = 9344, input_row_stride = 9344, output_row_stride = 9344, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9472 { n_rows = 4096, n_cols = 9472, input_row_stride = 9472, output_row_stride = 9472, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9600 { n_rows = 4096, n_cols = 9600, input_row_stride = 9600, output_row_stride = 9600, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9728 { n_rows = 4096, n_cols = 9728, input_row_stride = 9728, output_row_stride = 9728, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9856 { n_rows = 4096, n_cols = 9856, input_row_stride = 9856, output_row_stride = 9856, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x9984 { n_rows = 4096, n_cols = 9984, input_row_stride = 9984, output_row_stride = 9984, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x10112 { n_rows = 4096, n_cols = 10112, input_row_stride = 10112, output_row_stride = 10112, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x10240 { n_rows = 4096, n_cols = 10240, input_row_stride = 10240, output_row_stride = 10240, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x10368 { n_rows = 4096, n_cols = 10368, input_row_stride = 10368, output_row_stride = 10368, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x10496 { n_rows = 4096, n_cols = 10496, input_row_stride = 10496, output_row_stride = 10496, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x10624 { n_rows = 4096, n_cols = 10624, input_row_stride = 10624, output_row_stride = 10624, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x10752 { n_rows = 4096, n_cols = 10752, input_row_stride = 10752, output_row_stride = 10752, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x10880 { n_rows = 4096, n_cols = 10880, input_row_stride = 10880, output_row_stride = 10880, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11008 { n_rows = 4096, n_cols = 11008, input_row_stride = 11008, output_row_stride = 11008, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11136 { n_rows = 4096, n_cols = 11136, input_row_stride = 11136, output_row_stride = 11136, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11264 { n_rows = 4096, n_cols = 11264, input_row_stride = 11264, output_row_stride = 11264, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11392 { n_rows = 4096, n_cols = 11392, input_row_stride = 11392, output_row_stride = 11392, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11520 { n_rows = 4096, n_cols = 11520, input_row_stride = 11520, output_row_stride = 11520, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11648 { n_rows = 4096, n_cols = 11648, input_row_stride = 11648, output_row_stride = 11648, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11776 { n_rows = 4096, n_cols = 11776, input_row_stride = 11776, output_row_stride = 11776, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x11904 { n_rows = 4096, n_cols = 11904, input_row_stride = 11904, output_row_stride = 11904, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x12032 { n_rows = 4096, n_cols = 12032, input_row_stride = 12032, output_row_stride = 12032, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x12160 { n_rows = 4096, n_cols = 12160, input_row_stride = 12160, output_row_stride = 12160, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x12288 { n_rows = 4096, n_cols = 12288, input_row_stride = 12288, output_row_stride = 12288, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x12416 { n_rows = 4096, n_cols = 12416, input_row_stride = 12416, output_row_stride = 12416, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x12544 { n_rows = 4096, n_cols = 12544, input_row_stride = 12544, output_row_stride = 12544, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
instance setup_bench_4096x12672 { n_rows = 4096, n_cols = 12672, input_row_stride = 12672, output_row_stride = 12672, BLOCK_SIZE = 16384, num_stages = 4, num_programs = 132 }
```
