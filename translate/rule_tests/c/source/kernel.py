import triton
import triton.language as tl


@triton.jit
def k_maxidx(x_ptr, v_ptr, i_ptr, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    x = tl.load(x_ptr + rm[:, None] * BN + rn[None, :])
    v, i = tl.max(x, axis=1, return_indices=True)
    v0, i0 = tl.min(x, 0, return_indices=True, return_indices_tie_break_left=False, keep_dims=True)
    a = tl.argmax(x, 1, keep_dims=True)
    tl.store(v_ptr + rm, v.to(tl.float32) + tl.sum(v0.to(tl.float32), axis=1))
    tl.store(i_ptr + rm, i + tl.sum(i0, axis=1) + tl.sum(a, axis=1))


@triton.jit
def k_misc(x_ptr, y_ptr, n, B: tl.constexpr, K: tl.constexpr):
    tl.static_print(f"B={B} K={K!r}")
    cols = tl.arange(0, B)
    c = n > 0
    m = (cols < n) & c[:, None]
    x = tl.load(x_ptr + cols, mask=m, other=0.0)
    a, b = tl.broadcast(x[:, None], x[None, :])
    z = tl.zeros_like(x)
    acc = z
    for s in tl.static_range(B // K):
        part = tl.arange(s * K, (s + 1) * K)
        acc += tl.sum(tl.load(x_ptr + part))
    tl.store(y_ptr + cols, tl.sum(a * b, axis=1) + acc, mask=m)


@triton.jit
def k_bxor(x_ptr, n, B: tl.constexpr):
    cols = tl.arange(0, B)
    m = (cols < n) ^ (cols > 3)
    x = tl.load(x_ptr + cols, mask=m, other=0.0)
    tl.store(x_ptr + cols, x, mask=m)


@triton.jit
def k_boolcmp(x_ptr, n, B: tl.constexpr):
    cols = tl.arange(0, B)
    a = cols < n
    b = cols > 3
    m = (a == b) | (a < b) | (a != b) | (a >= b)
    x = tl.load(x_ptr + cols, mask=m, other=0.0)
    tl.store(x_ptr + cols, x, mask=m)


@triton.jit
def k_keyword(do, dq, n, B: tl.constexpr):
    # parameters named as Lean keywords (`do`: a common gradient name) are written `«do»`
    offs = tl.arange(0, B)
    m = offs < n
    tl.store(dq + offs, tl.load(do + offs, mask=m, other=0.0) * 2.0, mask=m)
