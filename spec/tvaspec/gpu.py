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

from .evalnp import Evaluator, TooLarge, Unsupported, const_eval, instance_params, lets_env
from .lean import default_strides
from .syntax import DTYPES, FLOAT_DTYPES, Call, Family, If, Name, Num, Read, Spec, Str, SpecError, Quant, Bin, Tensor, Un

GUARD = 64
TORCH_DTYPE = {"u64": "int64", "f32": "float32", "f16": "float16", "bf16": "bfloat16", "f64": "float64",
               "i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64", "u8": "uint8",
               "i1": "bool", "f8e5": "float8_e5m2", "f8e4nv": "float8_e4m3fn"}
INT_VIEW = {1: "uint8", 2: "int16", 4: "int32", 8: "int64"}
TL_DTYPE = {"i1": "int1", "i8": "int8", "i16": "int16", "i32": "int32", "i64": "int64", "u8": "uint8",
            "u16": "uint16", "u32": "uint32", "u64": "uint64", "f16": "float16", "bf16": "bfloat16",
            "f32": "float32", "f64": "float64", "f8e5": "float8e5", "f8e4nv": "float8e4nv"}


def uses_base(e) -> bool:
    """Whether an expression mentions `base(t)` (known only once the storages exist)."""
    if isinstance(e, Call):
        return e.fn == "base" or any(uses_base(a) for a in e.args)
    if isinstance(e, Bin):
        return uses_base(e.a) or uses_base(e.b)
    if isinstance(e, Un):
        return uses_base(e.a)
    if isinstance(e, If):
        return uses_base(e.cond) or uses_base(e.then) or uses_base(e.other)
    if isinstance(e, Quant):
        return uses_base(e.body) or any(b.bound is not None and uses_base(b.bound) for b in e.binders)
    return False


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


MAX_ELEMS = 1 << 28        # the default budget of an instance's check: no array past this many elements,
MAX_SECONDS = 600          # and at most this many seconds (`--max-elems`, `--max-seconds`; 0: no limit)


def run_isolated(path: str, insts, seed: int, trials: int, max_elems: int, max_seconds: float, mem_gb: float) -> int:
    """`--mem-limit-gb`: each instance in a process of its own, under that memory limit (`systemd-run --user --scope -p
    MemoryMax`), and a time limit that covers the input generation too. An instance killed past either is reported as
    not tested; the others keep their results."""
    import re
    import subprocess
    failures, untested, runs = 0, 0, 0
    wall = (3 * max_seconds + 600) if max_seconds else None
    for ins in insts:
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem_gb:g}G", "-p", "MemorySwapMax=0",
               sys.executable, "-m", "tvaspec", "test", path, "--instance", ins.name, "--seed", str(seed),
               "--trials", str(trials), "--max-elems", str(max_elems), "--max-seconds", str(max_seconds)]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=wall)
            out, rc = p.stdout, p.returncode
        except subprocess.TimeoutExpired as e:
            out, rc = (e.stdout.decode() if isinstance(e.stdout, bytes) else (e.stdout or "")), "time"
        body = [ln for ln in out.splitlines() if ln.strip() and not re.match(r"(PASS|FAIL): ", ln)]
        print("\n".join(body), flush=True)
        runs += trials
        m = re.search(r"\((\d+) of them not fully tested", out)
        if rc == 0:
            untested += int(m.group(1)) if m else 0
        elif rc == 1:
            failures += len(re.findall(r"^   FAILS \(kernel", out, re.M)) or 1
        else:
            why = "the time limit" if rc == "time" else f"the memory limit ({mem_gb:g} GB)" if rc in (137, -9) \
                else f"exit {rc}"
            print(f"   NOT TESTED: the instance's process was stopped past {why} (in the input generation, the "
                  f"launch, or the check); --instance {ins.name} with a larger --mem-limit-gb runs it", flush=True)
            if rc not in (137, -9, "time"):
                failures += trials
            else:
                untested += trials
    print(f"\n{'PASS' if not failures else 'FAIL'}: {runs - failures} of {runs} runs meet the spec" +
          (f" ({untested} of them not fully tested: past the budget, --max-elems / --max-seconds / --mem-limit-gb)"
           if untested else ""))
    return 1 if failures else 0


def run_tests(spec: Spec, here: str, only, seed: int, trials: int, max_elems: int = MAX_ELEMS,
              max_seconds: float = MAX_SECONDS, mem_gb: float = 0, path: str = "") -> int:
    if mem_gb:
        insts = [i for i in spec.instances if not only or i.name in only]
        for i in insts:
            if i.notest and not only:
                print(f"== instance {i.name}: skipped (`notest`: covered in Lean, not run on the GPU; --instance {i.name} runs it)")
        insts = [i for i in insts if only or not i.notest]
        if not insts:
            print("no instance to test (add `instance <name> { ... }` to the spec)")
            return 1
        return run_isolated(path, insts, seed, trials, max_elems, max_seconds, mem_gb)
    import torch
    kernel = load_kernel(spec, here)
    insts = [i for i in spec.instances if not only or i.name in only]
    for i in insts:
        if i.notest and not only:      # `notest`: the Lean coverage proof stays, the GPU test skips it (unless named by --instance)
            print(f"== instance {i.name}: skipped (`notest`: covered in Lean, not run on the GPU; --instance {i.name} runs it)")
    insts = [i for i in insts if only or not i.notest]
    if not insts:
        print("no instance to test (add `instance <name> { ... }` to the spec)")
        return 1
    failures, untested = 0, 0
    for ins in insts:
        for trial in range(trials):
            rng = np.random.default_rng(seed + trial)
            budget = {"elems": max_elems or None,
                      "deadline": time.monotonic() + max_seconds if max_seconds else None, "untested": False}
            try:
                ok = run_one(spec, kernel, ins, rng, torch, budget)
            except TooLarge as e:
                print(f"   NOT TESTED: the check is too large ({e}); --instance {ins.name} with a larger "
                      "--max-elems / --max-seconds (0: no limit) runs it")
                ok, budget["untested"] = True, True
            except torch.OutOfMemoryError as e:
                # the instance's storages (and their index arrays) do not fit on this GPU: not a verdict on the kernel
                print(f"   NOT TESTED: the instance does not fit in the GPU's memory "
                      f"({str(e).splitlines()[0][:120]})")
                ok, budget["untested"] = True, True
                torch.cuda.empty_cache()
            failures += not ok
            untested += budget["untested"] and ok
    print(f"\n{'PASS' if not failures else 'FAIL'}: {len(insts) * trials - failures} of "
          f"{len(insts) * trials} runs meet the spec" +
          (f" ({untested} of them not fully tested: past the budget, --max-elems / --max-seconds)" if untested else ""))
    return 1 if failures else 0


def _ev(budget, *args):
    """An evaluator with the instance's budget (`TooLarge` past it)."""
    ev = Evaluator(*args)
    ev.max_elems, ev.deadline = budget["elems"], budget["deadline"]
    return ev


def run_one(spec, kernel, ins, rng, torch, budget) -> bool:
    params = instance_params(spec, ins)
    env = lets_env(spec, params)
    print(f"== instance {ins.name}: " + ", ".join(f"{k}={v}" for k, v in params.items()))
    ev = _ev(budget, spec, env)
    # 1. the conditions
    bad = []
    for c in spec.clauses:
        if c.kind == "require" and not uses_base(c.body):
            if not bool(np.all(ev.prop(c.body, {}))):
                bad.append(c.name)
    if bad:
        print(f"   not covered: the instance fails require {', '.join(bad)}")
        return False
    # 2. storages
    dev = "cuda"
    strides, store, views, written_all, made = {}, {}, {}, {}, {}
    fam, fam_init = {}, {}          # a family: its members' storages (lists)
    for t in spec.tensors:
        if isinstance(t, Family):
            continue
        st = [const_eval(s, env) for s in (t.strides or default_strides(t))]
        shape = [const_eval(s, env) for s in t.shape]
        strides[t.name] = st
        n = 0 if any(d == 0 for d in shape) else sum((d - 1) * s for d, s in zip(shape, st)) + 1
        tdt = getattr(torch, TORCH_DTYPE[env.get(t.dtype, t.dtype)])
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
    for t in spec.tensors:
        if isinstance(t, Family):
            alloc_family(spec, t, env, rng, torch, store, views, strides, fam, made)
    init = {k: v.clone() for k, v in store.items()}
    fam_init = {k: [b.clone() for b in v] for k, v in fam.items()}
    values, raw = {}, {}
    for t in spec.tensors:
        if isinstance(t, Family):
            values[t.name] = [Store(b[GUARD:]) for b in fam_init[t.name]]
            raw[t.name] = [Store(b[GUARD:], raw=True) for b in fam_init[t.name]]
            continue
        values[t.name] = Store(init[t.name][GUARD:])
        raw[t.name] = Store(init[t.name][GUARD:], raw=True)
        if t.role in ("inout", "out"):
            values[f"{t.name}_init"] = values[t.name]
            raw[f"{t.name}_init"] = raw[t.name]
    bases = {t.name: store[t.name].data_ptr() + GUARD * store[t.name].element_size() for t in spec.tensors
             if not isinstance(t, Family)}
    for t in spec.tensors:
        if isinstance(t, Family):
            bases[t.name] = [b.data_ptr() + GUARD * b.element_size() for b in fam[t.name]]
    ev = _ev(budget, spec, env, values, strides, raw, bases)
    bad = []
    for c in spec.clauses:
        if c.kind == "require" and uses_base(c.body) and not bool(np.all(ev.prop(c.body, {}))):
            print(f"   not covered: the instance fails require {c.name} (a storage's address)")
            return False
    for c in spec.clauses:
        if c.kind == "assume":
            if not bool(np.all(ev.prop(c.body, {}))):
                bad.append(c.name)
    if bad:
        print(f"   the generated inputs fail assume {', '.join(bad)} (fix the `gen` hints)")
        return False
    # 3. launch
    args, kwargs = [], {}
    def py_scalar(a):
        """A scalar launch argument as Python passes it: a float for a float or `double` param, a `tl` dtype
        for a `dtype` param."""
        if isinstance(a, Name) and a.id in ("True", "False", "None"):
            return {"True": True, "False": False, "None": None}[a.id]
        v = const_eval(a, env)
        if isinstance(a, Num) and a.is_float or isinstance(a, Un) and a.op == "-" and isinstance(a.a, Num) and a.a.is_float:
            return float(v)
        p = next((p for p in spec.params if isinstance(a, Name) and p.name == a.id), None)
        if p is not None and p.type == "dtype":
            import triton.language as tl
            return getattr(tl, TL_DTYPE[v])
        return float(v) if p is not None and (p.type in FLOAT_DTYPES or p.type == "double") else v

    def make_desc(a):
        """`tdesc(t, block=[...])`: the host's `TensorDescriptor` of tensor `t`'s view."""
        from triton.tools.tensor_descriptor import TensorDescriptor
        t = a.args[0].id
        shape = [int(const_eval(x, env)) for x in ev.tensors[t].shape]
        view = torch.as_strided(store[t][GUARD:], shape, strides[t])
        return TensorDescriptor(view, shape, list(strides[t]), [int(const_eval(x, env)) for x in a.args[1].args],
                                a.args[2].id)

    def py_value(a):
        if isinstance(a, Str):
            return a.value
        if isinstance(a, If):
            return py_value(a.then if const_eval(a.cond, env) else a.other)
        if isinstance(a, Name) and a.id in ("none", "None"):
            return None
        if isinstance(a, Call) and a.fn == "some":
            return py_value(a.args[0])
        if isinstance(a, Name) and a.id in ev.tensors:
            return store[a.id][GUARD:]
        if isinstance(a, Read) and a.tensor in fam:          # `f[e]`: member `e`'s storage
            return fam[a.tensor][int(const_eval(a.index[0], env))][GUARD:]
        if isinstance(a, Call) and a.fn in ("int32", "int64"):
            return int(const_eval(a.args[0], env))
        if isinstance(a, Call) and a.fn == "tdesc":
            return make_desc(a)
        return py_scalar(a)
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
        elif isinstance(a, Read) and a.tensor in fam:
            args.append(py_value(a))
        elif isinstance(a, Call) and a.fn in ("int32", "int64"):
            args.append(int(const_eval(a.args[0], env)))
        elif isinstance(a, Call) and a.fn == "tdesc":
            args.append(make_desc(a))
        else:
            args.append(py_scalar(a))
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
        if isinstance(t, Family):
            values[t.name] = [Store(b[GUARD:]) for b in fam_init[t.name]]
            raw[t.name] = [Store(b[GUARD:], raw=True) for b in fam_init[t.name]]
            continue
        cur = (init if t.role == "in" else store)[t.name][GUARD:]
        values[t.name] = Store(cur)
        raw[t.name] = Store(cur, raw=True)
        if t.role != "in":
            values[f"{t.name}_init"] = Store(init[t.name][GUARD:])
            raw[f"{t.name}_init"] = Store(init[t.name][GUARD:], raw=True)
    ev = _ev(budget, spec, env, values, strides, raw, bases)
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
        except TooLarge as e:
            print(f"   ensure {c.name}: NOT TESTED (too large: {e})")
            ev.pend, budget["untested"] = [], True
            continue
        ratio = ev.finish_ratio(c.name)
        wit = ev.stats.get("_witness", {}).get(c.name)
        extra = f", tightest bound used {ratio:.3g} of its tolerance" if ratio is not None and np.isfinite(ratio) else ""
        print(f"   ensure {c.name}: {'ok' if r else 'FAILS'}{extra}" +
              (f" (first failure at {wit})" if not r and wit is not None else ""))
        if r and ratio is not None and np.isfinite(ratio) and ratio > 1 + 1e-9:
            # the verdict and the ratio come from the same comparisons: a bound used beyond its tolerance cannot pass
            print(f"   ensure {c.name}: INCONSISTENT (a bound used {ratio:.3g} of its tolerance, but the clause holds): "
                  "a failure of the test's evaluation, not a pass")
            r = False
        all_ok &= r
        never = sorted({(ln, br) for (cl, ln, br), n in ev.cover.items() if cl == c.name and n == 0}
                       - {(ln, br) for (cl, ln, br), n in ev.cover.items() if cl == c.name and n > 0})
        for ln, br in never:
            what = "its premise never held" if br == "premise" else f"the `{br}` branch was never taken"
            print(f"   ensure {c.name}: line {ln}: {what} (the test did not exercise it; see `gen`)")
    # the frame
    try:
        wset = written_elements(spec, ev, env, views, strides)
    except TooLarge as e:
        print(f"   frame: NOT TESTED (too large: {e})")
        budget["untested"] = True
        print(f"   {'ok' if all_ok else 'FAILS'} (kernel {dt * 1e3:.1f} ms incl. compile)")
        return all_ok
    for t in spec.tensors:
        if isinstance(t, Family):          # an input: every member is unchanged, guards included
            for g, (b0, b1) in enumerate(zip(fam_init[t.name], fam[t.name])):
                if (bits(b0) != bits(b1)).any():
                    print(f"   frame: {t.name}[{g}] changed")
                    all_ok = False
            continue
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


def alloc_family(spec, t, env, rng, torch, store, views, strides, fam, made):
    """The members of a family (each its own storage, as a tensor's: its view plus a guard on each side), and the table's
    entries: `tab[g]` is the address of member `g`'s element `0`."""
    count = const_eval(t.shape[0], env)
    st_exprs = t.strides[1:] if t.strides is not None else default_strides(Tensor(t.name, t.dtype, t.shape[1:], None, "in", "", t.line))
    members, mstrides = [], []
    for g in range(count):
        e2 = {**env, t.var: g}
        shape = [const_eval(s_, e2) for s_ in t.shape[1:]]
        st = [const_eval(s_, e2) for s_ in st_exprs]
        n = 0 if any(d == 0 for d in shape) else sum((d - 1) * s_ for d, s_ in zip(shape, st)) + 1
        tdt = getattr(torch, TORCH_DTYPE[t.dtype])
        buf = torch.empty(n + 2 * GUARD, dtype=tdt, device="cuda")
        fill_sentinel(buf, torch)
        idx = view_index(shape, st)
        vals = gen_values(spec, t, shape, e2, rng, made)
        flat = torch.as_tensor(vals.reshape(-1), device="cuda").to(tdt)
        if idx.numel():
            buf[GUARD + idx.reshape(-1)] = flat
        members.append(buf)
        mstrides.append(st)
    fam[t.name] = members
    strides[t.name] = mstrides
    via = next(u for u in spec.tensors if u.name == t.via)
    if via.when is None or const_eval(via.when, env):
        tab, vidx = store[via.name], views[via.name]
        for g in range(count):
            tab[GUARD + int(vidx.reshape(-1)[g])] = members[g].data_ptr() + GUARD * members[g].element_size()


def torch_unique_np(idx) -> np.ndarray:
    import torch
    return torch.unique(idx.reshape(-1)).cpu().numpy()


def written_elements(spec, ev, env, views, strides) -> dict:
    """Storage indices each output may be written at: its whole tensor, or its `writes` sets."""
    out = {}
    for t in spec.tensors:
        if t.role in ("in", "extra"):
            continue
        if t.when is not None and not const_eval(t.when, env):
            out[t.name] = np.zeros(0, np.int64)          # not passed: nothing is written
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
    """The storage indices of a `writes` clause. The binders are bound as the evaluator binds variables: the `k`-th (outermost
    first) has shape `(n_k,) + (1,) * k`, so a quantifier inside the clause (`if exists p < m: ...`) adds its axis at the
    right depth; the arrays have the shape `(n_last, ..., n_0)`."""
    from .evalnp import V
    shapes = [int(const_eval(b.bound, env)) for b in w.binders]
    full = tuple(reversed(shapes))
    benv = {b.var: V(np.arange(n, dtype=np.int64).reshape((n,) + (1,) * k), "nat")
            for k, (b, n) in enumerate(zip(w.binders, shapes))}
    ev.depth = len(shapes)
    try:
        idx = [np.broadcast_to(np.asarray(ev.as_number(ev.num(i, benv)).a, np.int64), full) for i in w.index]
        keep = np.ones(full, bool)
        if w.cond is not None:
            keep = np.broadcast_to(np.asarray(ev.prop(w.cond, benv)), full)
    finally:
        ev.depth = 0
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
        self.host = None

    def __getitem__(self, pos):
        import torch
        if self.host is None and self.t.numel() * self.t.element_size() <= 2 ** 30:
            self.host = self.t.detach().cpu()      # one copy: reading element by element from a busy GPU costs a sync each
        src = self.host if self.host is not None else self.t
        p = torch.as_tensor(np.ascontiguousarray(pos, dtype=np.int64), device=src.device)
        g = src[p.reshape(-1)]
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
    dt = env.get(t.dtype, t.dtype)          # a dtype parameter's value in this instance
    if dt in FLOAT_DTYPES:
        return rng.standard_normal(tuple(shape)).astype(np.float32)
    if dt == "i1":
        return rng.integers(0, 2, tuple(shape)).astype(bool)
    return rng.integers(0, 16, tuple(shape)).astype(np.int64)
