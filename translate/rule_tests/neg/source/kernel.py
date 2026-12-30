import triton
import triton.language as tl

PLAIN_SCALE = 2


@triton.jit
def n_exp_f16(x_ptr, B: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, B))
    tl.store(x_ptr + tl.arange(0, B), tl.exp(x))


@triton.jit
def n_bitcast_width(x_ptr, y_ptr, B: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, B))
    tl.store(y_ptr + tl.arange(0, B), x.to(tl.int16, bitcast=True))


@triton.jit
def n_other_no_mask(x_ptr, B: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, B), other=0.0)
    tl.store(x_ptr + tl.arange(0, B), x)


@triton.jit
def n_bc_on_ptrs(x_ptr, B: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, B), boundary_check=(0,))
    tl.store(x_ptr + tl.arange(0, B), x)


@triton.jit
def n_bp_mask(x_ptr, n, B: tl.constexpr):
    p = tl.make_block_ptr(x_ptr, (n,), (1,), (0,), (B,), (0,))
    x = tl.load(p, mask=tl.arange(0, B) < n)
    tl.store(x_ptr + tl.arange(0, B), x)


@triton.jit
def n_pad_no_bc(x_ptr, n, B: tl.constexpr):
    p = tl.make_block_ptr(x_ptr, (n,), (1,), (0,), (B,), (0,))
    x = tl.load(p, padding_option="zero")
    tl.store(x_ptr + tl.arange(0, B), x)


@triton.jit
def n_reshape_size(x_ptr, B: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, B))
    y = tl.reshape(x, (B * 2,), can_reorder=True)
    tl.store(x_ptr + tl.arange(0, B * 2), y)


@triton.jit
def n_expand_dup(x_ptr, B: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, B))
    y = tl.expand_dims(x, (0, 0))
    tl.store(x_ptr + tl.arange(0, B)[None, None, :], y)


@triton.jit
def n_sqrt_rn_f64(x_ptr, B: tl.constexpr):
    x = tl.load(x_ptr + tl.arange(0, B))
    tl.store(x_ptr + tl.arange(0, B), tl.sqrt_rn(x))


@triton.jit
def n_bp_order(x_ptr, n, B: tl.constexpr):
    p = tl.make_block_ptr(x_ptr, (n,), (1,), (0,), (B,), (1,))
    x = tl.load(p)
    tl.store(x_ptr + tl.arange(0, B), x)


@triton.jit
def n_tuple_assign(y_ptr, B: tl.constexpr):
    shp = (B,)
    acc = tl.zeros(shp, dtype=tl.float32)
    tl.store(y_ptr + tl.arange(0, B), acc)


@triton.jit
def n_if_dtype(y_ptr, D: tl.constexpr, B: tl.constexpr):
    x = tl.zeros((B,), dtype=tl.float32)
    if D:
        x = x + 1.0
    tl.store(y_ptr + tl.arange(0, B), x)


@triton.jit
def n_dot_mixed(a_ptr, b_ptr, c_ptr, B: tl.constexpr):
    r = tl.arange(0, B)
    a = tl.load(a_ptr + r[:, None] * B + r[None, :])
    b = tl.load(b_ptr + r[:, None] * B + r[None, :])
    tl.store(c_ptr + r[:, None] * B + r[None, :], tl.dot(a, b))


@triton.jit
def n_rand_tseed(seed_ptr, x_ptr, B: tl.constexpr):
    offs = tl.arange(0, B)
    seeds = tl.load(seed_ptr + offs)
    tl.store(x_ptr + offs, tl.rand(seeds, offs))


@triton.jit
def n_plain_global(x_ptr, B: tl.constexpr):
    # a plain (not tl.constexpr) global read in a kernel: Triton's global_lookup rejects it
    offs = tl.arange(0, B)
    tl.store(x_ptr + offs, tl.load(x_ptr + offs) * PLAIN_SCALE)


@triton.jit
def n_cdiv_tensor(x_ptr, n, B: tl.constexpr):
    # triton.cdiv is a constexpr_function: a runtime argument fails
    m = triton.cdiv(n, B)
    tl.store(x_ptr, m)


@triton.jit
def n_int_mask(x_ptr, flag, B: tl.constexpr):
    # a mask of int32 (an int ANDed with a bool): Triton requires boolean masks
    offs = tl.arange(0, B)
    tl.store(x_ptr + offs, tl.zeros([B], tl.float32), mask=flag & (offs < 4))


@triton.jit
def n_poison_type(x_ptr, n_ptr, m, B: tl.constexpr):
    # `i` left by an int64 loop, redefined as int32 by a loop in a runtime branch: visit_If rejects the type change
    n = tl.load(n_ptr)
    for i in range(0, n, B):
        tl.store(x_ptr + i + tl.arange(0, B), tl.zeros([B], tl.float32))
    if m > 0:
        for i in range(0, m, B):
            tl.store(x_ptr + i + tl.arange(0, B), tl.zeros([B], tl.float32))


@triton.jit
def n_dot_scaled_fmt(a_ptr, s_ptr, c_ptr):
    # an e4m3 operand stored as float32: _bitcast_to_fp_type rejects it
    o = tl.arange(0, 64)
    a = tl.load(a_ptr + o[:, None] * 64 + o[None, :])
    s = tl.load(s_ptr + o[:, None] * 2 + tl.arange(0, 2)[None, :])
    c = tl.dot_scaled(a, s, "e4m3", a, s, "e4m3")
    tl.store(c_ptr + o[:, None] * 64 + o[None, :], c)


@triton.jit
def n_precision_int(a_ptr, c_ptr, P: tl.constexpr):
    # input_precision must be a string
    o = tl.arange(0, 32)
    a = tl.load(a_ptr + o[:, None] * 32 + o[None, :])
    tl.store(c_ptr + o[:, None] * 32 + o[None, :], tl.dot(a, a, input_precision=P))


@triton.jit
def n_element_ty(x_ptr, n, B: tl.constexpr):
    # `.element_ty` of a scalar dtype (not a pointer or block type)
    offs = tl.arange(0, B)
    tl.store(x_ptr + offs, tl.zeros([B], n.dtype.element_ty))


@triton.jit
def n_arange_empty(x_ptr, A: tl.constexpr, B: tl.constexpr):
    # arange's end must be greater than its start (here both 64)
    tl.store(x_ptr + tl.arange(A, B), 0.0)


@triton.jit
def n_while_int(x_ptr, n):
    # a while condition of int32: scf.condition takes int1 (no conversion, unlike `if`)
    i = 0
    while (i < n) & n:
        i += 1
    tl.store(x_ptr, i)


@triton.jit
def n_int_to_ptr32(x_ptr, a):
    # an int32 cast to a pointer: tt.int_to_ptr takes 64-bit integers
    p = a.to(tl.pointer_type(tl.float32))
    tl.store(p, 0.0)


@triton.jit
def n_full_range(x_ptr, W: tl.constexpr):
    # a tl.full constant outside the builder's int64 argument (2**64 - 1 for int32)
    tl.store(x_ptr + tl.arange(0, 64), tl.full([64], (1 << W) - 1, dtype=tl.int32))


@triton.jit
def n_cache_mod(x_ptr, C: tl.constexpr):
    # a cache modifier that is not one of Triton's strings
    tl.store(x_ptr, tl.load(x_ptr, cache_modifier=C))


@triton.jit
def n_cx_reassign(x_ptr):
    # a constexpr bound twice
    C: tl.constexpr = 1
    C: tl.constexpr = 2
    tl.store(x_ptr, C)


@triton.jit
def n_cas_lit64(p):
    # atomic_cas on int64 with Python ints (int32 tensors): no conversion
    tl.atomic_cas(p, 0, 1)


@triton.jit
def n_cas_block_scalar(p):
    # atomic_cas on a block of pointers with scalar operands: no broadcast
    tl.atomic_cas(p + tl.arange(0, 64), 0, 1)


@triton.jit
def n_store_grow(x_ptr):
    # a store whose value is larger than its pointers
    r = tl.arange(0, 32)
    tl.store(x_ptr + r[None, :], tl.zeros([32, 32], tl.float32))


@triton.jit
def n_bcast_incompatible(x_ptr):
    # broadcasting 64 against 32
    tl.store(x_ptr + tl.arange(0, 64), tl.arange(0, 64) + tl.arange(0, 32))


@triton.jit
def n_rand_fseed(x_ptr, s_ptr):
    # a float seed: philox's static_assert(seed.dtype.is_int())
    seed = tl.load(s_ptr)
    tl.store(x_ptr + tl.arange(0, 64), tl.rand(seed, tl.arange(0, 64)))


@triton.jit
def n_sr_step_zero(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for i in tl.static_range(0, N, 0):
        tl.store(y_ptr + i * BLOCK + offs, tl.load(x_ptr + offs))


@triton.jit
def n_sr_runtime_bound(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for i in tl.static_range(n):
        tl.store(y_ptr + i * BLOCK + offs, tl.load(x_ptr + offs))


@triton.jit
def n_sr_type_change(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(N):
        acc = (acc + tl.load(x_ptr + i * BLOCK + offs)).to(tl.float16)
    tl.store(y_ptr + offs, acc)


@triton.jit
def n_sr_after(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for i in tl.static_range(N):
        last = tl.load(x_ptr + i * BLOCK + offs)
    tl.store(y_ptr + offs, last)


@triton.jit
def n_sr_prev_read(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    for i in tl.static_range(N):
        x = tl.load(x_ptr + i * BLOCK + offs)
        if i > 0:
            tl.store(y_ptr + i * BLOCK + offs, x - prev)
        prev = x


@triton.jit
def n_sr_hoist(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for i in tl.static_range(N):
        acc += tl.load(x_ptr + i * BLOCK + offs)
        if i == 0:
            first = acc
        tl.store(y_ptr + i * BLOCK + offs, first)


@triton.jit
def n_sr_carried_product(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    acc = tl.load(x_ptr + offs)
    for i in tl.static_range(N):
        y = acc + 1.0
        acc = acc * tl.load(x_ptr + i * BLOCK + offs)
        tl.store(y_ptr + i * BLOCK + offs, y)


@triton.jit
def n_sr_dot_carried(a_ptr, b_ptr, c_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    r = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK, BLOCK), dtype=tl.float32)
    for i in tl.static_range(N):
        a = tl.load(a_ptr + i * BLOCK * BLOCK + r[:, None] * BLOCK + r[None, :])
        b = tl.load(b_ptr + r[:, None] * BLOCK + r[None, :])
        acc += tl.dot(a, b)
    acc = acc + 1.0
    tl.store(c_ptr + r[:, None] * BLOCK + r[None, :], acc)


@triton.jit
def n_sr_py_carried(x_ptr, y_ptr, N: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.arange(0, BLOCK)
    off: tl.constexpr = 0
    for i in tl.static_range(N):
        tl.store(y_ptr + off + offs, tl.load(x_ptr + off + offs))
        off += BLOCK
