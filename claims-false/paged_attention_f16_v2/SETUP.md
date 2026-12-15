# Setup of `paged_attention_f16`

A classic kernel written for TVA (not from a tutorial): decode-phase paged attention,
`paged_attention_kernel` (`source/paged_attention.py:30-72`), launched by its host wrapper
`paged_attention` (`source/paged_attention.py:75-97`).

## The source

`source/paged_attention.py` holds:
- `paged_attention_kernel`, the `@triton.jit` kernel: one program per (sequence, query head); it
  reads each sequence's keys and values through its block table (page `block_tables[s, j]` holds the
  sequence's tokens `j·PAGE … j·PAGE + PAGE − 1`), computes the page offset in `int64` (a cache can
  hold more than `2^31` elements), and runs an online softmax over the pages in `float32`;
- `paged_attention`, the host wrapper that launches it;
- `make_cache` and `reference`, test helpers (a random paged cache with distinct random pages per
  sequence, and attention in `float64`);
- the test under `if __name__ == "__main__":`.

There is no upstream file: the source is as written.

## The config

Launched directly: no autotuning. The wrapper launches with grid `(num_seqs, num_heads)` and
`num_warps=4`, and passes `QUERIES_PER_KV = num_heads // num_kv_heads`, `PAGE_SIZE` (the cache's
dimension 1) and `HEAD_DIM` (the query's last dimension) as compile-time values, and
`scale = head_dim ** -0.5`.

## The launches

The wrapper's launches as the test makes them, with shapes as variables:
- `float16` `q` (`[num_seqs, num_heads, head_dim]`), `k_cache`, `v_cache` (`[num_pages, PAGE,
  num_kv_heads, head_dim]`, the same strides) and output; `int32` `block_tables`
  (`[num_seqs, max_pages]`) and `seq_lens` (`[num_seqs]`, contiguous); last strides `1` (asserted);
- the test's head counts, head dims, page sizes and sequence lengths: `(32, 8, 128, 16)`,
  `(8, 8, 64, 16)` and `(16, 2, 128, 32)`, with lengths from `1` to `8191`
  (`[1, 15, 16, 17, 1000, 4096, 333]`, `[5, 64, 2049]`, `[31, 32, 33, 8191]`), `num_pages` the
  sequences' pages plus `50`;
- the wrapper's other shapes: head dims and page sizes any power of two up to `256` (pages of
  one token included), up to `2^16` pages per sequence, long decode sequences (32K to 64K tokens)
  included;
- each sequence's pages inside the cache (`make_cache` makes them distinct; the claim allows
  shared pages too), the cache of any size, more than `2^31` elements included.

## Checked on the GPU

`tva-spec test spec.tvs` launches the kernel directly on each of the spec's 5 instances (none is
`notest`): the test's three configurations, a cache of more than `2^31` elements (`setup_bigcache`)
and pages of one token (`setup_page1`). It checks the `ensure` clause on the results and the frame
(sentinel guards around every tensor, bit for bit). It passed 5 of 5 at the port, the tightest bound
used being 0.0105 of the tolerance.
