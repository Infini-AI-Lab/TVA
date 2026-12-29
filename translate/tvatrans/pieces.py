"""Named pieces: each loop body of a translated kernel as its own Lean definition.

The translator writes a kernel as one `def … : Kernel` whose loops are `tl.forRange lo hi step init fun (i : T) pat =>
do …` and `tl.whileLoop init (fun pat => do …) (fun pat => do …)`. `lift` moves each such `fun` to a top-level
definition (`<def>_L<source line>`, and `…_cond` for a `while` condition) that takes the variables the body uses from
its scope, and puts `(<piece> <those variables>)` in its place: lambda lifting, so the kernel is the same term once the
pieces are unfolded. Pieces are emitted before their users (an inner loop's piece before the outer loop's).

The translator hands over the kernel as statements (stmt.py), whose nesting is their indentation: a loop is a `for`
or `while` statement with its induction variable, carried pattern and types, and source line as fields. The scope of a
loop is the definition's binders, `ctx`, and what the statements before it at its level or an enclosing one bind
(`Line.binds`; an `if` binds after its block). A loop inside a loop kept inline, or in the scope of a name bound
without a type, stays inline too (`lift` reports it in `kept`).
"""
import re

TOK = re.compile(r"«[^»]*»|[A-Za-z_][A-Za-z0-9_'!?]*")


def indent(l):
    return l.ind

def split_top(s, sep):
    """`s` split at the top-level (parenthesis depth 0) occurrences of `sep`."""
    out, depth, cur, i = [], 0, "", 0
    while i < len(s):
        c = s[i]
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
        if depth == 0 and s.startswith(sep, i):
            out.append(cur)
            cur, i = "", i + len(sep)
            continue
        cur += c
        i += 1
    out.append(cur)
    return [x.strip() for x in out]


def pat_names(pat):
    pat = pat.strip()
    if pat.startswith("("):
        return [x.strip() for x in split_top(pat[1:-1], ",")]
    return [pat]


def bind_types(pat, typ):
    """[(name, type)] of a (tuple) pattern bound at type `typ`, or None if the arity does not match."""
    names = pat_names(pat)
    if len(names) == 1:
        return [(names[0], typ.strip())]
    ts = split_top(typ, "×")
    if len(ts) != len(names):
        return None
    return [(n, t[1:-1] if t.startswith("(") and t.endswith(")") and balanced_outer(t) else t)
            for n, t in zip(names, ts)]


def balanced_outer(t):
    """Whether the parentheses at the ends of `t` match each other."""
    d = 0
    for i, c in enumerate(t):
        d += c == "("
        d -= c == ")"
        if d == 0 and i < len(t) - 1:
            return False
    return True


def header_binders(header):
    """[(name, type)] of the explicit binders `(x : T)` of a `def` header."""
    out, i = [], header.find(" ")
    while True:
        j = header.find("(", i)
        if j < 0:
            break
        d, k = 0, j
        while k < len(header):
            d += header[k] == "("
            d -= header[k] == ")"
            if d == 0:
                break
            k += 1
        inner = header[j + 1:k]
        if " : " in inner and re.fullmatch(r"\S+", inner.split(" : ", 1)[0]):
            n, t = inner.split(" : ", 1)
            out.append((n, t))
        i = k + 1
        if header[i:].lstrip().startswith(":"):
            break
    return out


def scope_at(lines, k, base):
    """The bindings in scope at statement `k` of a block whose first statements are `lines` (`base`: the bindings in
    scope at its top), latest binding of a name first; None if a name is bound without a type or the statement is
    inside a loop kept inline."""
    found, seen = [], set()
    m = lines[k].ind
    for l in reversed(lines[:k]):
        if l.ind > m:
            continue  # inside a block closed before statement k
        if l.ind < m:
            m = l.ind  # an enclosing block's opener: an `if`'s own binding is after its block
            if l.kind not in ("if", "else"):
                return None
            continue
        bt = l.binds
        if bt is None:
            return None
        for n, t in bt:
            if n not in seen and n != "_":
                seen.add(n)
                found.append((n, t))
    for n, t in base:
        if n not in seen:
            seen.add(n)
            found.append((n, t))
    return found


def uses(text):
    return set(TOK.findall(text))


def free_vars(body_text, scope, extra=()):
    """The bindings of `scope` the body uses, closed under the names their types use, in `scope`'s binding order
    (parameters first)."""
    by = {n: t for n, t in scope}
    need = (uses(body_text) | set(extra)) & set(by)
    todo = list(need)
    while todo:
        n = todo.pop()
        for u in uses(by[n]) & set(by):
            if u not in need:
                need.add(u)
                todo.append(u)
    order = [n for n, _ in reversed(scope)]  # scope lists the latest binding first; emit in binding order
    seen, out = set(), []
    for n in order:
        if n in need and n not in seen:
            seen.add(n)
            out.append((n, by[n]))
    return out


def reindent(lines, base_from, base_to):
    return [l.with_(ind=base_to + l.ind - base_from) for l in lines]


class Lifter:
    def __init__(self, defname):
        self.defname = defname
        self.pieces = []  # (name, text), in definition order
        self.by_text = {}
        self.kept = []

    def name(self, line, suffix, text):
        if text in self.by_text:
            return self.by_text[text], False
        base = f"{self.defname}_L{line}{suffix}"
        n, k = base, 2
        used = {p for p, _ in self.pieces}
        while n in used:
            n, k = f"{base}_{k}", k + 1
        self.by_text[text] = n
        return n, True

    def piece(self, line, suffix, fvs, extra_binders, typ, pat, body):
        """Define a piece `fun pat => do body` with binders `fvs` + `extra_binders`, of type `typ`; return the call."""
        binders = " ".join(f"({n} : {t})" for n, t in list(fvs) + list(extra_binders))
        lines = reindent(body, min(l.ind for l in body), 2)
        key = f"{binders} : {typ} := fun {pat} => do\n" + "\n".join(lines)
        nm, new = self.name(line, suffix, key)
        if new:
            self.pieces.append((nm, f"def {nm} {key}\n"))
        return f"({nm}{''.join(' ' + n for n, _ in fvs)})"

    def lift(self, lines, base):
        """`lines` (a `do` block) with each loop lifted; `base`: the bindings in scope at its top."""
        out = list(lines)
        k = 0
        while k < len(out):
            l = out[k]
            if l.kind not in ("for", "while"):
                k += 1
                continue
            e = k + 1
            while e < len(out) and out[e].ind > l.ind:
                e += 1
            region = out[k + 1:e]
            # closing parentheses of enclosing terms (an `if` term the loop ends, `append_tail`) printed after the
            # body's last line stay with the loop's line, not with the lifted body
            code = "\n".join(str(x).split("--@ev")[0] for x in [l] + region)  # the loop line opens `(fun` of a while
            extra = max(0, code.count(")") - code.count("("))
            if extra:
                lastl = region[-1]
                assert lastl.suffix.endswith(")" * extra), (lastl, extra)
                region = region[:-1] + [lastl.with_(suffix=lastl.suffix[:-extra])]
            sc = scope_at(out, k, base)
            if sc is None:
                self.kept.append((self.defname, str(l.src), "scope"))
                k += 1
                continue
            # the loop state: its type, and the names the body's pattern binds (also when the loop is a block's last
            # statement, printed without `let`)
            state_t = l.typ if l.name is not None else "Unit"
            pat = l.pat
            pat_bt = list(l.vars)
            if l.kind == "for":
                iv, ivt = l.iv, l.ivt
                inner = self.lift(region, [(iv, ivt)] + pat_bt + sc)
                text = "\n".join(inner)
                fvs = free_vars(text, sc)
                fvs = [(n, t) for n, t in fvs if n != iv and n not in [x for x, _ in pat_bt]]
                call = self.piece(str(l.src), "", fvs, [(iv, ivt)], f"{state_t} → Prog ({state_t})", pat, inner)
                out[k:e] = [l.with_(call=call, suffix=l.suffix + ")" * extra)]
            else:
                # the condition's statements, `) (fun pat => do`, the body's, `)` (with the loop's end event)
                mid = next(i for i, x in enumerate(region) if x.kind == "while_body")
                last = len(region) - 1
                assert region[last].kind == "while_end", region[last]
                cond, body = region[:mid], region[mid + 1:last]
                end = region[last]
                if end.ev or end.ends:
                    body = body + [end.with_(kind="mark", ind=body[-1].ind)]
                cond = self.lift(cond, pat_bt + sc)
                body = self.lift(body, pat_bt + sc)
                names = [x for x, _ in pat_bt]
                fc = [(n, t) for n, t in free_vars("\n".join(cond), sc) if n not in names]
                fb = [(n, t) for n, t in free_vars("\n".join(body), sc) if n not in names]
                cc = self.piece(str(l.src), "_cond", fc, [], f"{state_t} → Prog Bool", pat, cond)
                cb = self.piece(str(l.src), "", fb, [], f"{state_t} → Prog ({state_t})", pat, body)
                out[k:e] = [l.with_(call=f"{cc} {cb}", suffix=l.suffix + ")" * extra)]
            k += 1
        return out


def lift_kernel(defname, header, lines):
    """(pieces text, kernel text, kept) for the kernel `def … : Kernel where` (`header`) whose `body ctx := do` block
    is the statements `lines`."""
    lf = Lifter(defname)
    base = [("ctx", "Ctx")] + list(reversed(header_binders(header)))
    body = lf.lift(lines, base)
    pieces = "\n".join(t for _, t in lf.pieces)
    return pieces, "\n".join([header, "  body ctx := do"] + body) + "\n", lf.kept
