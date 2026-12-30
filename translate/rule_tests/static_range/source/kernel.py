import triton
import triton.language as tl


@triton.jit
def sr_acc(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(N):
        acc += tl.load(x_ptr + i * BLOCK + offs)
    tl.store(y_ptr + offs, acc)


@triton.jit
def sr_bounds(x_ptr, y_ptr, LO: tl.constexpr, HI: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for i in tl.static_range(LO, HI, 3):
        v = tl.load(x_ptr + (i + 8) * BLOCK + offs)
        tl.store(y_ptr + (i + 8) * BLOCK + offs, v * 2.0)
    for j in tl.static_range(HI, LO, -2):
        w = tl.load(x_ptr + (j + 8) * BLOCK + offs)
        tl.store(y_ptr + (j + 8) * BLOCK + offs, w + 1.0)


@triton.jit
def sr_kw(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for i in tl.static_range(1, N, step=2):
        tl.store(y_ptr + i * BLOCK + offs, tl.load(x_ptr + i * BLOCK + offs))


@triton.jit
def sr_cif(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(N):
        x = tl.load(x_ptr + i * BLOCK + offs)
        if i % 2 == 0:
            acc = acc + x
        else:
            acc = tl.maximum(acc, x)
        if i == N - 1:
            tl.store(y_ptr + BLOCK + offs, acc)
    tl.store(y_ptr + offs, acc)


@triton.jit
def sr_nested(x_ptr, y_ptr, A: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(A):
        for j in tl.static_range(i):
            acc += tl.load(x_ptr + (i * 4 + j) * BLOCK + offs)
        for t in tl.static_range(2):
            acc = acc + 0.5
    tl.store(y_ptr + offs, acc)


@triton.jit
def sr_persist(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    base = tl.program_id(0) * BLOCK
    for i in tl.static_range(N):
        p = x_ptr + base + i * 64 + offs
        v = tl.load(p)
        q = i * 2 + 1
        tl.store(y_ptr + base + q * 64 + offs, v)


@triton.jit
def sr_int_carried(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    off = 0
    for i in tl.static_range(N):
        tl.store(y_ptr + off + offs, tl.load(x_ptr + off + offs))
        off += BLOCK
    tl.store(y_ptr + off + offs, tl.load(x_ptr + offs))
