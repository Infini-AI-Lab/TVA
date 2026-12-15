# Setup of `seeded_dropout_f32`

Triton 3.8.0 tutorial 04, "Low-Memory Dropout" (`python/tutorials/04-low-memory-dropout.py`), kernel
`_seeded_dropout` and its host `seeded_dropout`.

## The source

`source/04-low-memory-dropout.py` is the tutorial file, unchanged: the `@triton.jit` kernel
`_seeded_dropout` (lines 110–131), the host `seeded_dropout` (lines 134–140) and the file's
demonstration of it (lines 143–155). The file also holds the baseline kernel `_dropout` (lines
44–63), its host `dropout` (lines 66–72) and its demonstration (lines 76–86), which read a keep mask from memory;
they are not part of this setup. The kernel has no `@triton.autotune` and no `@triton.heuristics`.

## The config

Launched directly: `seeded_dropout(x, p, seed)` allocates `output = torch.empty_like(x)` (it asserts
`x` contiguous) and launches `_seeded_dropout[grid](x, output, n_elements, p, seed,
BLOCK_SIZE=1024)` on the grid `(cdiv(n_elements, 1024),)`, with `n_elements = x.numel()`, the
Python `float` `p` and the Python `int` `seed` as runtime scalars, and no launch option (Triton's
defaults: `num_warps = 4`, `num_stages = 3`, `enable_fp_fusion = True`, `debug = False`).
`tl.rand` uses its default 10 Philox rounds.

## The launches

The claim must cover every launch the file makes through `seeded_dropout`, and every host launch
with the sizes, probabilities and seeds below:
- the file (lines 143–147): `x = torch.randn(10)` (`float32`), `p = 0.5`, the seed `123` twice
  (the same output both times) and the seed `512`;
- `x` any contiguous `float32` vector of `n` elements, `0 ≤ n < 2^31`, any values; `output` fresh;
- `p` any Python `float` whose `float32` lies in `[0, 1]` (a dropout probability; `0`, `-0.0`
  and `1` included);
- `seed` any Python `int` Triton accepts as an argument, `-2^63 ≤ seed < 2^64` (an `int32`,
  `int64` or `uint64` by its value; `1` is a compile-time constant);
- `BLOCK_SIZE = 1024`; the claim also covers direct launches with any `BLOCK_SIZE` up to `2^20`.

## Checked on the GPU

`tva-spec test spec.tvs` launches the kernel directly on each of the spec's 2 instances (none is
`notest`): `setup_seed123` and `setup_seed512`, the file's launches (`n = 10`, `BLOCK_SIZE = 1024`,
`p = 0.5`). It passes both at the port: `dropped` is tested bit for bit and so is the frame (sentinel
guards around every tensor); `kept` (an existential over a `float32`) was not evaluated. The other
sizes, probabilities and seeds above are not listed as instances: the claim covers them, the test does
not run them.
