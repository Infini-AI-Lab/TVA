"""`tva-spec test`: run the kernel on the GPU and check the spec on what it leaves.

For each `instance` of the spec (and each trial):

1. the `require` clauses are evaluated on the instance (an instance they reject is not covered:
   the test stops there);
2. each tensor gets its own storage holding exactly the tensor (strides as declared) plus a guard
   of `GUARD` elements on each side; inputs are filled with random values (`gen <tensor> :=
   "<python>"` gives others), outputs with a sentinel; the `assume` clauses are checked on them;
3. the kernel is launched directly, `kernel[grid](args...)`, with the arguments of `launch`;
4. the `ensure` clauses are evaluated on the inputs' initial values and the outputs' final ones,
   and the frame is checked: every element outside the ones the launch may write (guards, gaps
   between strided rows, inputs) is unchanged, bit for bit.

The kernel comes from the spec's `source` (imported by path, with `triton.testing.Mark.run`
disabled so a tutorial's benchmark does not run). Run with `CUDA_VISIBLE_DEVICES=<gpu>`.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time

import numpy as np

from .evalnp import Evaluator, Unsupported, const_eval, lets_env
from .lean import default_strides
from .syntax import FLOAT_DTYPES, Call, If, Name, Spec, SpecError

GUARD = 64
TORCH_DTYPE = {"f32": "float32", "f16": "float16", "bf16": "bfloat16", "f64": "float64",
               "i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64", "u8": "uint8",
               "i1": "bool", "f8e5": "float8_e5m2", "f8e4nv": "float8_e4m3fn"}
INT_VIEW = {1: "uint8", 2: "int16", 4: "int32", 8: "int64"}


def load_kernel(spec: Spec, here: str):
    import triton
    import triton.testing
    path = os.path.join(here, spec.source)
    orig = triton.testing.Mark.run
    triton.testing.Mark.run = lambda self, *a, **k: None
    try:
        sys.dont_write_bytecode = True
        ms = importlib.util.spec_from_file_location("tvaspec_kernel_src", path)
        mod = importlib.util.module_from_spec(ms)
        ms.loader.exec_module(mod)
    finally:
        triton.testing.Mark.run = orig
    return getattr(mod, spec.source_kernel or spec.launch.kernel)


def to_np(t) -> np.ndarray:
    """A torch tensor's values: float64 (exact) for floats, int64 for integers."""
    import torch
    if t.dtype.is_floating_point:
        return t.detach().to(torch.float64).cpu().numpy()
    return t.detach().to(torch.int64).cpu().numpy()


def to_bits_np(t) -> np.ndarray:
    """A tensor's bit patterns, as int64."""
    return bits(t).to("cpu").numpy().astype(np.int64)


def bits(t):
    import torch
    return t.view(getattr(torch, INT_VIEW[t.element_size()])).clone()


def run_tests(spec: Spec, here: str, only, seed: int, trials: int) -> int:
    import torch
    kernel = load_kernel(spec, here)
    insts = [i for i in spec.instances if not only or i.name in only]
    if not insts:
        print("no instance to test (add `instance <name> { ... }` to the spec)")
        return 1
    failures = 0
    for ins in insts:
        for trial in range(trials):
            rng = np.random.default_rng(seed + trial)
            ok = run_one(spec, kernel, ins, rng, torch)
            failures += not ok
    print(f"\n{'PASS' if not failures else 'FAIL'}: {len(insts) * trials - failures} of "
          f"{len(insts) * trials} runs meet the spec")
    return 1 if failures else 0


def run_one(spec, kernel, ins, rng, torch) -> bool:
    params = {k: const_eval(v, {}) for k, v in ins.values.items()}
    missing = [p.name for p in spec.params if p.name not in params]
    if missing:
        raise SpecError(f"instance {ins.name} gives no value to {missing}", ins.line)
    env = lets_env(spec, params)
    print(f"== instance {ins.name}: " + ", ".join(f"{k}={v}" for k, v in params.items()))
    ev = Evaluator(spec, env)
    # 1. the conditions
    bad = []
    for c in spec.clauses:
        if c.kind == "require":
            if not bool(np.all(ev.prop(c.body, {}))):
                bad.append(c.name)
    if bad:
        print(f"   not covered: the instance fails require {', '.join(bad)}")
        return False
    # 2. storages
    dev = "cuda"
    strides, store, views, written_all, made = {}, {}, {}, {}, {}
    for t in spec.tensors:
        st = [const_eval(s, env) for s in (t.strides or default_strides(t))]
        shape = [const_eval(s, env) for s in t.shape]
        strides[t.name] = st
        n = 0 if any(d == 0 for d in shape) else sum((d - 1) * s for d, s in zip(shape, st)) + 1
        tdt = getattr(torch, TORCH_DTYPE[t.dtype])
        buf = torch.empty(n + 2 * GUARD, dtype=tdt, device=dev)
        fill_sentinel(buf, torch)
        idx = view_index(shape, st)
        if t.role in ("in", "inout", "extra"):
            vals = gen_values(spec, t, shape, env, rng, made)
            made[t.name] = vals
            flat = torch.as_tensor(vals.reshape(-1), device=dev).to(tdt)
            if idx.numel():
                buf[GUARD + idx.reshape(-1)] = flat
        store[t.name] = buf
        views[t.name] = idx
    init = {k: v.clone() for k, v in store.items()}
    values, raw = {}, {}
    for t in spec.tensors:
        values[t.name] = Store(init[t.name][GUARD:])
        raw[t.name] = Store(init[t.name][GUARD:], raw=True)
        if t.role in ("inout", "out"):
            values[f"{t.name}_init"] = values[t.name]
            raw[f"{t.name}_init"] = raw[t.name]
    ev = Evaluator(spec, env, values, strides, raw)
    bad = []
    for c in spec.clauses:
        if c.kind == "assume":
            if not bool(np.all(ev.prop(c.body, {}))):
                bad.append(c.name)
    if bad:
        print(f"   the generated inputs fail assume {', '.join(bad)} (fix the `gen` hints)")
        return False
    # 3. launch
    args, kwargs = [], {}
    def py_value(a):
        if isinstance(a, If):
            return py_value(a.then if const_eval(a.cond, env) else a.other)
        if isinstance(a, Name) and a.id in ("none", "None"):
            return None
        if isinstance(a, Call) and a.fn == "some":
            return py_value(a.args[0])
        if isinstance(a, Name) and a.id in ev.tensors:
            return store[a.id][GUARD:]
        if isinstance(a, Call) and a.fn in ("int32", "int64"):
            return int(const_eval(a.args[0], env))
        v = const_eval(a, env)
        p = next((p for p in spec.params if isinstance(a, Name) and p.name == a.id), None)
        return float(v) if p is not None and p.type in FLOAT_DTYPES else v
    if spec.launch.py_args is not None:
        for key, (kind, v) in spec.launch.py_args:
            val = v if kind == "str" else {"None": None, "True": True, "False": False}[v] \
                if kind == "lit" else py_value(v)
            if key is None:
                args.append(val)
            else:
                kwargs[key] = val
    for a in ([] if spec.launch.py_args is not None else spec.launch.args):
        if isinstance(a, If) or isinstance(a, (Name, Call)) and (
                getattr(a, "id", None) == "none" or getattr(a, "fn", None) == "some"):
            args.append(py_value(a))
        elif isinstance(a, Name) and a.id in ev.tensors:
            args.append(store[a.id][GUARD:])
        elif isinstance(a, Call) and a.fn in ("int32", "int64"):
            args.append(int(const_eval(a.args[0], env)))
        else:
            v = const_eval(a, env)
            p = next((p for p in spec.params if isinstance(a, Name) and p.name == a.id), None)
            args.append(float(v) if p is not None and p.type in FLOAT_DTYPES else v)
    grid = tuple(int(const_eval(g, env)) for g in spec.launch.grid)
    opts = {k: v if isinstance(v, str) else int(const_eval(v, env))
            for k, v in spec.launch.options.items()}
    t0 = time.time()
    kernel[grid](*args, **kwargs, **opts)
    torch.cuda.synchronize()
    dt = time.time() - t0
    # 4. the spec on the results
    values, raw = {}, {}
    for t in spec.tensors:
        cur = (init if t.role == "in" else store)[t.name][GUARD:]
        values[t.name] = Store(cur)
        raw[t.name] = Store(cur, raw=True)
        if t.role != "in":
            values[f"{t.name}_init"] = Store(init[t.name][GUARD:])
            raw[f"{t.name}_init"] = Store(init[t.name][GUARD:], raw=True)
    ev = Evaluator(spec, env, values, strides, raw)
    all_ok = True
    for c in spec.clauses:
        if c.kind != "ensure":
            continue
        ev.clause = c.name
        try:
            r = bool(np.all(ev.prop(c.body, {})))
        except Unsupported as e:
            print(f"   ensure {c.name}: NOT TESTED ({e})")
            continue
        ratio = ev.stats.get(c.name)
        wit = ev.stats.get("_witness", {}).get(c.name)
        extra = f", tightest bound used {ratio:.3g} of its tolerance" if ratio is not None and np.isfinite(ratio) else ""
        print(f"   ensure {c.name}: {'ok' if r else 'FAILS'}{extra}" +
              (f" (first failure at {wit})" if not r and wit is not None else ""))
        all_ok &= r
        never = sorted({(ln, br) for (cl, ln, br), n in ev.cover.items() if cl == c.name and n == 0}
                       - {(ln, br) for (cl, ln, br), n in ev.cover.items() if cl == c.name and n > 0})
        for ln, br in never:
            what = "its premise never held" if br == "premise" else f"the `{br}` branch was never taken"
            print(f"   ensure {c.name}: line {ln}: {what} (the test did not exercise it; see `gen`)")
    # the frame
    wset = written_elements(spec, ev, env, views, strides)
    for t in spec.tensors:
        a, b = bits(init[t.name]), bits(store[t.name])
        changed = (a != b).nonzero().flatten().cpu().numpy() - GUARD
        allowed = wset.get(t.name, np.zeros(0, np.int64))
        extra = np.setdiff1d(changed, allowed) if changed.size else changed
        if extra.size:
            print(f"   frame: {t.name} changed at {extra.size} element(s) the launch may not write "
                  f"(first: storage index {int(extra[0])})")
            all_ok = False
    print(f"   {'ok' if all_ok else 'FAILS'} (kernel {dt * 1e3:.1f} ms incl. compile)")
    return all_ok


def torch_unique_np(idx) -> np.ndarray:
    import torch
    return torch.unique(idx.reshape(-1)).cpu().numpy()


def written_elements(spec, ev, env, views, strides) -> dict:
    """Storage indices each output may be written at: its whole tensor, or its `writes` sets."""
    out = {}
    for t in spec.tensors:
        if t.role in ("in", "extra"):
            continue
        wr = [w for w in spec.writes if w.tensor == t.name]
        if not wr:
            out[t.name] = torch_unique_np(views[t.name])
            continue
        acc = []
        for w in wr:
            acc.append(eval_writes(spec, ev, w, env, strides[t.name]))
        out[t.name] = np.unique(np.concatenate(acc)) if acc else np.zeros(0, np.int64)
    return out


def eval_writes(spec, ev, w, env, st):
    """The storage indices of a `writes` clause."""
    from .evalnp import V
    shapes = [int(const_eval(b.bound, env)) for b in w.binders]
    grids = np.meshgrid(*[np.arange(n) for n in shapes], indexing="ij") if shapes else []
    benv = {b.var: V(g, "nat") for b, g in zip(w.binders, grids)}
    ev.depth = 0
    idx = [np.broadcast_to(np.asarray(ev.as_number(ev.num(i, benv)).a, np.int64), tuple(shapes))
           for i in w.index]
    keep = np.ones(tuple(shapes), bool)
    if w.cond is not None:
        keep = np.broadcast_to(np.asarray(ev.prop(w.cond, benv)), tuple(shapes))
    off = sum(i * s for i, s in zip(idx, st))
    return np.asarray(off)[keep].astype(np.int64).reshape(-1)


def view_index(shape, st):
    """The storage index of every element of the view, on the GPU (int64, the view's shape)."""
    import torch
    if any(d == 0 for d in shape):
        return torch.zeros((0,), dtype=torch.int64, device="cuda")
    idx = torch.zeros(shape, dtype=torch.int64, device="cuda")
    for k, (d, s) in enumerate(zip(shape, st)):
        r = torch.arange(d, dtype=torch.int64, device="cuda").reshape(
            [d if j == k else 1 for j in range(len(shape))])
        idx = idx + r * s
    return idx


class Store:
    """A storage on the GPU, read element by element on demand: `store[pos]` (numpy indices) gives
    the values (float64 or int64), `.size` its length."""

    def __init__(self, t, raw: bool = False):
        self.t = t
        self.raw = raw
        self.size = t.numel()

    def __getitem__(self, pos):
        import torch
        p = torch.as_tensor(np.ascontiguousarray(pos, dtype=np.int64), device=self.t.device)
        g = self.t[p.reshape(-1)]
        out = to_bits_np(g) if self.raw else to_np(g)
        return out.reshape(np.shape(pos))


def fill_sentinel(buf, torch):
    if buf.dtype.is_floating_point:
        b = bits(buf)
        # a NaN with a payload no kernel produces (or, for fp8, 0x7f / 0x7e)
        pat = {2: 0x7E5A, 4: 0x7FA5A5A5, 8: 0x7FF5A5A5A5A5A5A5, 1: 0x7F}[buf.element_size()]
        b.fill_(pat if buf.element_size() != 8 else 0x7FF5A5A5A5A5A5A5 - (1 << 64) * 0)
        buf.copy_(b.view(buf.dtype))
    else:
        buf.fill_(0x5A if buf.element_size() > 1 else 0x5A)


def gen_values(spec, t, shape, env, rng, made=None):
    if t.name in spec.gens:
        # the tensors generated before this one (declaration order) are in scope by name
        scope = {"np": np, "rng": rng, "shape": tuple(shape), **env, **(made or {})}
        v = eval(spec.gens[t.name], scope)  # noqa: S307 - the spec author's test hint
        v = np.asarray(v)
        if v.shape != tuple(shape):
            v = np.broadcast_to(v, tuple(shape))
        return v
    if t.dtype in FLOAT_DTYPES:
        return rng.standard_normal(tuple(shape)).astype(np.float32)
    if t.dtype == "i1":
        return rng.integers(0, 2, tuple(shape)).astype(bool)
    return rng.integers(0, 16, tuple(shape)).astype(np.int64)
