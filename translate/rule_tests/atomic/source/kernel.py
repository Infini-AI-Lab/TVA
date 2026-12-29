import triton
import triton.language as tl


@triton.jit
def k_atomics(x_ptr, c_ptr, h_ptr, n, B: tl.constexpr):
    cols = tl.program_id(0) * B + tl.arange(0, B)
    m = cols < n
    x = tl.load(x_ptr + cols, mask=m, other=0.0)
    tl.atomic_add(c_ptr + cols * 0, x, mask=m)
    old = tl.atomic_add(c_ptr + 1 + cols, x, mask=m, sem="relaxed")
    tl.atomic_max(c_ptr + 2 + cols * 0, x, mask=m)
    tl.atomic_min(c_ptr + 3 + cols * 0, x, mask=m, sem="acq_rel", scope="gpu")
    prev = tl.atomic_xchg(c_ptr + 4 + cols, x, mask=m)
    iv = (x * 4).to(tl.int32)
    hist = tl.histogram(iv, 8)
    tl.store(h_ptr + tl.arange(0, 8), hist)
    tl.store(x_ptr + cols, old + prev, mask=m)


@triton.jit
def k_cas(lock_ptr, y_ptr, B: tl.constexpr):
    offs = tl.arange(0, B)
    got = tl.atomic_cas(lock_ptr + offs, tl.zeros((B,), dtype=tl.int32), tl.full((B,), 1, tl.int32))
    tl.store(y_ptr + offs, got)


@triton.jit
def k_rand(seed, y_ptr, z_ptr, B: tl.constexpr):
    offs = tl.program_id(0) * B + tl.arange(0, B)
    r = tl.rand(seed, offs)
    ri = tl.randint(seed, offs)
    tl.store(y_ptr + offs, r)
    tl.store(z_ptr + offs, ri)


@triton.jit
def k_dot_scaled(a_ptr, as_ptr, b_ptr, bs_ptr, c_ptr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rm = tl.arange(0, BM)
    rn = tl.arange(0, BN)
    rk = tl.arange(0, BK)
    rs = tl.arange(0, BK // 32)
    a = tl.load(a_ptr + rm[:, None] * BK + rk[None, :])
    b = tl.load(b_ptr + rk[:, None] * BN + rn[None, :])
    sa = tl.load(as_ptr + rm[:, None] * (BK // 32) + rs[None, :])
    sb = tl.load(bs_ptr + rn[:, None] * (BK // 32) + rs[None, :])
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    acc = tl.dot_scaled(a, sa, "e4m3", b, sb, "e4m3", acc)
    tl.store(c_ptr + rm[:, None] * BN + rn[None, :], acc)
