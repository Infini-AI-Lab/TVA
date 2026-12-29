import triton
import triton.language as tl


@triton.jit
def k_control(x_ptr, y_ptr, n, flag, B: tl.constexpr, MODE: tl.constexpr):
    pid = tl.program_id(0)
    npg = tl.num_programs(0)
    tl.static_assert(B >= 16, "block too small")
    tl.assume(n > 0)
    cols = pid * B + tl.arange(0, B)
    cols = tl.max_contiguous(tl.multiple_of(cols, 16), 16)
    m = cols < n
    x = tl.load(x_ptr + cols, mask=m, other=0.0)
    if MODE == 1 and B > 8:
        x = x * 2.0
    else:
        x = x + 1.0
    if flag > 0:
        x = x * 3.0
    s = 0.5 if MODE == 1 else 0.25
    tl.device_assert(n > 0, "n")
    tl.device_print("x", x)
    tl.debug_barrier()
    i = 0
    acc = tl.zeros([B], dtype=tl.float32)
    while i < flag:
        acc += x
        i += 1
    tl.store(y_ptr + cols, acc * s + npg, mask=m)


@triton.jit
def k_ptrcast(x_ptr, addr, B: tl.constexpr):
    p = addr.to(tl.pointer_type(tl.float32))
    cols = tl.arange(0, B)
    v = tl.load(p + cols)
    c = tl.max_constancy(v, B)
    tl.store(x_ptr + cols, c)
