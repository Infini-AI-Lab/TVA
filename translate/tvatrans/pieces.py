"""Named pieces: each loop body of a translated kernel as its own Lean definition.

The translator writes a kernel as one `def … : Kernel` whose loops are `tl.forRange lo hi step init fun (i : T) pat =>
do …` and `tl.whileLoop init (fun pat => do …) (fun pat => do …)`. `lift` moves each such `fun` to a top-level
definition (`<def>_L<source line>`, and `…_cond` for a `while` condition) that takes the variables the body uses from
its scope, and puts `(<piece> <those variables>)` in its place: lambda lifting, so the kernel is the same term once the
pieces are unfolded. Pieces are emitted before their users (an inner loop's piece before the outer loop's).

The scope of a loop is read from the text, which the translator writes with one binding per line: the definition's
binders, `ctx`, and each `let x : T …` / `let (x, y) : T × U …` at the loop's block level or an enclosing one (a `let`
whose right-hand side encloses the loop is not yet in scope). A loop whose body uses a name bound in any other way, or
a `let` without a type, stays inline (`lift` reports it in `kept`).
"""
import re

TOK = re.compile(r"«[^»]*»|[A-Za-z_][A-Za-z0-9_'!?]*")
LINE_MARK = re.compile(r" /- L(\d+) -/")
FOR_HEAD = re.compile(r"^(?P<pre>.*?tl\.forRange .*?) fun \((?P<iv>\S+) : (?P<ivt>[^()]+)\) (?P<pat>\(.*?\)|\S+) => do"
                      r" /- L(?P<line>\d+) -/(?P<tail>(?: --@ev.*)?)$")
WHILE_HEAD = re.compile(r"^(?P<pre>.*?tl\.whileLoop .*?) \(fun (?P<pat>\(.*?\)|\S+) => do /- L(?P<line>\d+) -/"
                        r"(?P<tail>(?: --@ev.*)?)$")
LET = re.compile(r"^let (?P<pat>\([^)]*\)|\S+) : (?P<typ>.+?) (?:←|:=) ")
LET_UNTYPED = re.compile(r"^let (?P<pat>\([^)]*\)|\S+) (?:←|:=) ")


def indent(l):
    return len(l) - len(l.lstrip(" "))


def code(l):
    """A line without its trailing event comment."""
    i = l.find(" --@ev")
    return l if i < 0 else l[:i]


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
    """The bindings in scope at line `k` of a block whose first lines are `lines` (`base`: the bindings in scope at
    its top), latest binding of a name first; None if the enclosing text binds a name in a way not read here."""
    found, seen = [], set()
    m = indent(lines[k])
    for l in reversed(lines[:k]):
        if not l.strip():
            continue
        i = indent(l)
        c = code(l).strip()
        if i > m:
            continue  # inside a block closed before line k
        if i < m:
            m = i  # an enclosing block's opener: its own `let` binds after its block
            if not (c.endswith(" then do") or c.endswith("else do") or c.endswith(":= do")
                    or c.startswith("let ") or c.startswith("if ") or c.startswith("else")):
                return None
            if " fun " in c or c.startswith("fun ") or " match " in c:
                return None
            continue
        if c.startswith("let "):
            mm = LET.match(c)
            if not mm:
                if LET_UNTYPED.match(c):
                    return None
                continue
            bt = bind_types(mm.group("pat"), mm.group("typ"))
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
    out = []
    for l in lines:
        if not l.strip():
            out.append(l)
            continue
        out.append(" " * (base_to + indent(l) - base_from) + l.lstrip(" "))
    return out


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
        lines = reindent(body, min(indent(l) for l in body if l.strip()), 2)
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
            fm, wm = FOR_HEAD.match(code(l) + (l[len(code(l)):] if " --@ev" in l else "")), None
            if not fm:
                wm = WHILE_HEAD.match(l)
            if not fm and not wm:
                k += 1
                continue
            h = indent(l)
            e = k + 1
            while e < len(out) and (not out[e].strip() or indent(out[e]) > h):
                e += 1
            region = out[k + 1:e]
            sc = scope_at(out, k, base)
            pre_text = code(l)
            lhs = re.match(r"^\s*let (?P<pat>\([^)]*\)|\S+) : (?P<typ>.+?) ← ", pre_text)
            if sc is None or (lhs is None and wm):
                self.kept.append((self.defname, (fm or wm).group("line"), "scope"))
                out[k] = LINE_MARK.sub("", l)
                k += 1
                continue
            state_t = lhs.group("typ") if lhs else "Unit"
            m = fm or wm
            pat = m.group("pat")
            pat_bt = bind_types(pat, state_t) if pat != "_" else []
            if pat_bt is None:
                self.kept.append((self.defname, m.group("line"), "pattern"))
                out[k] = LINE_MARK.sub("", l)
                k += 1
                continue
            if fm:
                iv, ivt = fm.group("iv"), fm.group("ivt")
                inner = self.lift(region, [(iv, ivt)] + pat_bt + sc)
                text = "\n".join(inner)
                fvs = free_vars(text, sc)
                fvs = [(n, t) for n, t in fvs if n != iv and n not in [x for x, _ in pat_bt]]
                call = self.piece(fm.group("line"), "", fvs, [(iv, ivt)], f"{state_t} → Prog ({state_t})", pat, inner)
                out[k:e] = [f"{fm.group('pre')} {call}{fm.group('tail')}"]
            else:
                # cond lines, `) (fun pat => do`, body lines, `)` (with the loop's end event)
                mid = next(i for i, x in enumerate(region) if code(x).strip().startswith(") (fun "))
                last = len(region) - 1
                assert code(region[last]).strip() == ")", region[last]
                cond, body = region[:mid], region[mid + 1:last]
                end_tag = region[last][len(code(region[last])):]
                if end_tag:
                    body = body + [" " * indent(body[-1]) + "--@ev" + end_tag[len(" --@ev"):]]
                cond = self.lift(cond, pat_bt + sc)
                body = self.lift(body, pat_bt + sc)
                names = [x for x, _ in pat_bt]
                fc = [(n, t) for n, t in free_vars("\n".join(cond), sc) if n not in names]
                fb = [(n, t) for n, t in free_vars("\n".join(body), sc) if n not in names]
                cc = self.piece(wm.group("line"), "_cond", fc, [], f"{state_t} → Prog Bool", pat, cond)
                cb = self.piece(wm.group("line"), "", fb, [], f"{state_t} → Prog ({state_t})", pat, body)
                out[k:e] = [f"{wm.group('pre')} {cc} {cb}{wm.group('tail')}"]
            k += 1
        return out


def lift_kernel(text):
    """(pieces text, kernel text, kept) for a translated `def … : Kernel where\\n  body ctx := do\\n …`."""
    lines = text.rstrip("\n").split("\n")
    header = lines[0]
    m = re.match(r"def (\S+) ", header)
    if not m or lines[1].strip() != "body ctx := do":
        return "", text, []
    lf = Lifter(m.group(1))
    base = [("ctx", "Ctx")] + list(reversed(header_binders(header)))
    body = lf.lift(lines[2:], base)
    pieces = "\n".join(t for _, t in lf.pieces)
    return pieces, "\n".join(lines[:2] + body) + "\n", lf.kept
