import triton
import triton.language as tl
from triton.language.math import erf as merf


@triton.jit
def k_math(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    y = 0.5 * x * (1 + tl.math.erf(x * 0.7071067811865476)) + merf(x) + tl.math.exp(x) + tl.math.sqrt(x * x)
    tl.store(y_ptr + offs, y, mask=m)


@triton.jit
def k_bitcast(x_ptr, y_ptr, h_ptr, s, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0)
    bits = x.to(tl.int32, bitcast=True)
    sign = (bits >> 31) & 1
    u = tl.cast(x, tl.uint32, bitcast=True)
    back = (u ^ 0x80000000).to(tl.float32, None, True)
    h = tl.load(h_ptr + offs, mask=m, other=0.0)
    hb = h.to(tl.int16, bitcast=True)
    sb = s.to(tl.int32, bitcast=True)
    tl.store(y_ptr + offs, back + sign.to(tl.float32) + hb.to(tl.float32) + sb.to(tl.float32), mask=m)


@triton.jit
def k_reduce(x_ptr, h_ptr, i_ptr, out_ptr, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    x = tl.load(x_ptr + rm[:, None] * BN + rn[None, :])
    h = tl.load(h_ptr + rm[:, None] * BN + rn[None, :])
    iv = tl.load(i_ptr + rm[:, None] * BN + rn[None, :])
    s_all = tl.sum(x)
    m_all = tl.max(h)
    r1 = tl.sum(x, axis=1, keep_dims=True)
    r0 = tl.min(x, axis=0, keep_dims=True)
    k_all = tl.sum(x, keep_dims=True)
    i_all = tl.sum(iv)
    y = x - r1 + r0 + k_all + s_all + m_all + i_all
    tl.store(out_ptr + rm[:, None] * BN + rn[None, :], y)


@triton.jit
def k_rank3(a_ptr, b_ptr, c_ptr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a = tl.load(a_ptr + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + rk[:, None] * BN + rn[None, :])
    prod = a[:, :, None] * b[None, :, :]
    c = tl.sum(prod, axis=1)
    c2 = tl.max(prod, axis=0)
    c3 = tl.sum(prod, axis=2)
    p3 = c_ptr + rm[:, None, None] * BK * BN + rk[None, :, None] * BN + rn[None, None, :]
    tl.store(p3, prod + 1.0)
    w = tl.expand_dims(rn, (0, 2))
    tl.store(c_ptr + rm[:, None] * BN + rn[None, :], c + tl.sum(c2, axis=0)[None, :] + tl.sum(c3) + tl.sum(w))


@triton.jit
def k_reshape(x_ptr, y_ptr, BM: tl.constexpr, BN: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    x = tl.load(x_ptr + rm[:, None] * BN + rn[None, :])
    flat = tl.reshape(x, (BM * BN,), can_reorder=True)
    v = x.view(BM * BN)
    e = tl.reshape(x, BM * BN)
    tl.store(y_ptr + tl.arange(0, BM * BN), flat + v + e)


@triton.jit
def k_bp3(x_ptr, y_ptr, A, B, C, sa, sb, sc, BA: tl.constexpr, BB: tl.constexpr, BC: tl.constexpr):
    p = tl.make_block_ptr(x_ptr, (A, B, C), (sa, sb, sc), (0, 0, 0), (BA, BB, BC), (2, 1, 0))
    q = tl.make_block_ptr(y_ptr, (A, B, C), (sa, sb, sc), (0, 0, 0), (BA, BB, BC), (2, 1, 0))
    v = tl.load(p, boundary_check=(0, 2), padding_option="zero")
    tl.store(q, v * 2.0, boundary_check=(0, 1, 2))
