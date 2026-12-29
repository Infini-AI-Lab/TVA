import triton
import triton.language as tl

SCALE: tl.constexpr = tl.constexpr(2)


@triton.jit
def k_unary(x_ptr, y_ptr, n, B: tl.constexpr):
    cols = tl.program_id(0) * B + tl.arange(0, B)
    m = cols < n
    x = tl.load(x_ptr + cols, mask=m, other=1.0)
    a = tl.abs(x) + tl.cos(x) + tl.sin(x) + tl.exp2(x) + tl.log(x) + tl.log2(x) + tl.rsqrt(x)
    b = tl.math.abs(x) + tl.math.exp(x) + tl.math.exp2(x) + tl.math.log(x) + tl.math.log2(x)
    c = tl.math.rsqrt(x) + tl.math.sqrt(x) + tl.sigmoid(x)
    tl.store(y_ptr + cols, a + b + c, mask=m)


@triton.jit
def k_binary(x_ptr, y_ptr, z_ptr, n, B: tl.constexpr):
    cols = tl.program_id(0) * B + tl.arange(0, B)
    m = cols < n
    x = tl.load(x_ptr + cols, mask=m, other=0.0)
    y = tl.load(y_ptr + cols, mask=m, other=0.0)
    f = tl.fma(x, y, x)
    mx = tl.maximum(x, y)
    mn = tl.minimum(x, 0.5)
    w = tl.where(x > y, x, y)
    s = tl.cumsum(x, axis=0)
    full = tl.full((B,), 3.0, tl.float32)
    k = tl.constexpr(4)
    h = tl.cast(x, tl.float16).to(tl.float32) * k * SCALE
    tl.store(z_ptr + cols, f + mx + mn + w + s + full + h, mask=m)


@triton.jit
def k_argmin(x_ptr, i_ptr, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    x = tl.load(x_ptr + rm[:, None] * BN + rn[None, :])
    tl.store(i_ptr + rm, tl.argmin(x, axis=1))
