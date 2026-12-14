#!/usr/bin/env python3
"""One-time migration: the claim's model is the translation alone.

  migrate.py CLAIM... [--write]

For an adopted claim, Claim.lean keeps the translation (`Translated`), the conditions, `model` / `modelOk` (the
translation at the instance's arguments), the specification and the claim. Moved to `oracle/Proof/Hand.lean` (which
imports `Claim`; the oracle modules import it in place of `Claim`): the hand-written kernel definitions and what
reaches them (`handModel`, helpers), and the lemmas that the translation is the hand model (`…_sig_eq`, `…_eq`), so
the proofs, which reason about the hand model, run unchanged. The dispatcher's binders go to the corpus
(`"binders"`), from which `adopt.py` writes the translation section without a hand definition.

Without --write: report what would move.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from check import claim_dir  # noqa: E402

CMD = re.compile(r"^(?:@\[|set_option |/--|/-!|(?:noncomputable |private |protected |partial |unsafe )*"
                 r"(?:def|abbrev|theorem|lemma|structure|inductive|instance|class|opaque|axiom|macro|syntax|elab|open|"
                 r"namespace|end|section|variable|attribute|example|universe|#\w+)\b)")
NAMED = re.compile(r"^(?:(?:noncomputable|private|protected|partial|unsafe) )*(?:def|abbrev|theorem|lemma|structure|"
                   r"inductive|instance|class|opaque) (\S+)", re.M)
QTOK = re.compile(r"«[^»]*»|[A-Za-z_][\w'!?]*(?:\.[A-Za-z_][\w'!?]*)*")


def blocks(text):
    """The top-level commands of `text` (each with its docstring / attributes / `set_option … in` prefix), in order:
    [(kind, name, text)]; kind: 'cmd' (named), 'doc' (a `/-!` comment), 'other'."""
    lines = text.split("\n")
    out, cur, depth, pending = [], [], 0, []

    def flush():
        nonlocal cur
        if cur:
            t = "\n".join(cur)
            body = t
            m = NAMED.search(body)
            first = next((l for l in cur if l.strip()), "")
            if first.startswith("/-!"):
                out.append(("doc", None, t))
            elif m and not first.startswith("--"):
                out.append(("cmd", m.group(1), t))
            else:
                out.append(("other", None, t))
        cur = []

    prefix_open = False
    for l in lines:
        starts = depth == 0 and l[:1] not in ("", " ", "\t") and CMD.match(l) is not None
        if starts:
            s = l.strip()
            # a docstring, an attribute or a `set_option … in` is a prefix of the command after it
            is_prefix = s.startswith("/--") or s.startswith("@[") or (s.startswith("set_option ") and s.endswith(" in"))
            if not prefix_open:
                flush()
            prefix_open = is_prefix
        cur.append(l)
        depth += len(re.findall(r"/-", l)) - len(re.findall(r"-/", l))
    flush()
    return out


def strip_comments(text):
    out, i, depth = [], 0, 0
    while i < len(text):
        if text.startswith("/-", i):
            depth += 1
            i += 2
        elif depth and text.startswith("-/", i):
            depth -= 1
            i += 2
        elif not depth and text.startswith("--", i):
            j = text.find("\n", i)
            i = len(text) if j < 0 else j
        else:
            if not depth:
                out.append(text[i])
            i += 1
    return "".join(out)


def refs(text):
    return set(QTOK.findall(strip_comments(text)))


def is_ref(tokens, name, ns):
    for t in tokens:
        if t.startswith("Translated."):
            continue
        t = t.removeprefix("_root_.")
        if t == name or t == f"{ns}.{name}":
            return True
        # `Mode.kd` used by dot notation (`m.kd`): counted (keeps more, never less)
        if "." in name and (t.endswith("." + name.rsplit(".", 1)[1]) or t == name.rsplit(".", 1)[1]):
            return True
    return False


def split_claim(text, ns):
    """(head, model section, translation section, rest): head ends where the claim's first `namespace ns` starts;
    the model section runs to the `end ns` before the translation; the translation section to its `end`."""
    i = text.index(f"\nnamespace {ns}\n") + 1
    t0 = text.index("\n/-! ## The translation", i)
    j = text.rindex(f"\nend {ns}\n", i, t0) + 1
    t1 = text.index(f"\nend Translated.{ns}\n", t0) + len(f"\nend Translated.{ns}\n")
    return text[:i], text[i:j], text[j:t1], text[t1:]


def plan(k):
    cfg = json.load(open(os.path.join(HERE, "corpus", k + ".json")))
    cfg["_k"] = k
    ns = cfg["namespace"]
    d = claim_dir(k)
    text = open(os.path.join(d, "Claim.lean")).read()
    head, model, trans, rest = split_claim(text, ns)
    hands = [kern["hand"] for kern in cfg["kernels"]]
    mb, tb, rb = blocks(model), blocks(trans), blocks(rest)
    # the hand names: the kernels, `handModel`, and every named command of the model section or the rest that uses one
    H = set(hands) | {"handModel"}
    changed = True
    while changed:
        changed = False
        for kind, name, t in mb + rb:
            if kind == "cmd" and name not in H and any(is_ref(refs(t), h, ns) for h in H):
                H.add(name)
                changed = True
    STRUCT = {"Inst", "Inst.ok", "launch", "Pre", "Post", "claim", "model", "modelOk", "translation_ok"}
    bad = sorted(H & STRUCT)
    # the translation section: the `rfl` lemmas (and the kernel-only `rfl` tactic they use) are the hand link
    tmove = [(kind, name, t) for kind, name, t in tb
             if kind == "cmd" and (name.endswith("_sig_eq") or re.search(r"_eq$", name) and "theorem " in t
                                   or re.search(r"_sig_eq_\d+$", name))
             or kind == "other" and 'elab "tr_kernel_rfl"' in t]
    rmove = [(kind, name, t) for kind, name, t in rb if kind == "cmd" and name in H]
    # the model section's definitions that what stays reaches (constants and helpers the conditions use); the
    # rest is the hand transcription
    # roots: the generated section (its bare names are its own definitions) and the rest that stays
    from adopt import translation_section
    section, _ = translation_section(k, text)
    own = set(NAMED.findall(section))
    stoks = {t for t in refs(section) if t not in own}
    defs = {name: t for kind, name, t in mb if kind == "cmd"}
    reach, todo = set(), [stoks] + [refs(b[2]) for b in rb if b not in rmove]
    while todo:
        toks = todo.pop()
        for n, t in defs.items():
            if n not in reach and is_ref(toks, n, ns):
                reach.add(n)
                todo.append(refs(t))
    bad += sorted(n for n in reach if n in H)
    mmove = [(kind, name, t) for kind, name, t in mb if kind == "cmd" and name not in reach or kind == "doc"]
    # binders of each dispatcher (`def <hand> <binders> : Kernel :=` in the translation section)
    binders = {}
    for h in hands:
        m = re.search(r"^def " + re.escape(h) + r" (.*?) : Kernel :=$", trans, re.M)
        binders[h] = m.group(1) if m else None
    return dict(cfg=cfg, ns=ns, d=d, text=text, head=head, model=model, trans=trans, rest=rest, H=H, bad=bad,
                mb=mb, tb=tb, rb=rb, mmove=mmove, tmove=tmove, rmove=rmove, binders=binders)


def opens_of(model, ns):
    m = re.search(r"^namespace " + re.escape(ns) + r"\s*\n((?:\s*(?:open [^\n]*|set_option [^\n]*|variable [^\n]*)\n)*)",
                  model, re.M)
    return "".join(l.strip() + "\n" for l in (m.group(1) if m else "").splitlines() if l.strip())


HOLDS_CONGR = """/-- Two models that agree on every covered instance make the same claim. -/
theorem holds_congr (c : TVA.Claim) (k : c.Inst → Kernel) (h : ∀ d, c.ok d → c.kernel d = k d) :
    c.Holds ↔ ({ c with kernel := k } : TVA.Claim).Holds := by
  constructor
  · intro H P hP d hd init hpre
    have e := h d hd
    have := H P hP d hd init hpre
    rw [e] at this
    exact this
  · intro H P hP d hd init hpre
    have e := h d hd
    have := H P hP d hd init hpre
    show Correct _ (c.kernel d) _ _ _
    rw [e]
    exact this
"""

GLUE = re.compile(r"(?:/-- The model of record \(the translation\) is the hand model[^\n]*\n)?"
                  r"theorem model_eq \(d : Inst\) : model d = handModel d := by\n(?:  [^\n]*\n)+\n*"
                  r"theorem claim_eq : claim = \{ claim with kernel := handModel \} := by\n(?:  [^\n]*\n)+\n*"
                  r"theorem (main|refute) : (¬ )?claim\.Holds := by\n  rw \[claim_eq\]\n  exact \w+_hand\n")


def glue(p, name, neg):
    ns, rest = p["ns"], p["rest"]
    okname = "Inst.ok d" if re.search(r"^structure Inst\.ok", rest, re.M) else "claim.ok d"
    helpers = [n for _, n, _ in p["rmove"] if n != "handModel" and re.search(rf"^def {re.escape(n)}Tr\b", rest, re.M)]
    unf = ", ".join(["model", "handModel", "modelOk"] + [x for h in helpers for x in (h, h + "Tr", h + "Ok")])
    hands = [kern["hand"] for kern in p["cfg"]["kernels"]]
    alts = "".join(f" | exact Translated.{ns}.{h}_eq (hok := hok) .." for h in hands)
    use = (f"(holds_congr claim handModel model_eq).2 {name}_hand" if not neg else
           f"fun H => {name}_hand ((holds_congr claim handModel model_eq).1 H)")
    return (f"/-- The model of record (the translation) is the hand model (`Proof.Hand`) on every covered instance "
            f"(`translation_ok`, `Translated.<k>_eq`). -/\n"
            f"theorem model_eq (d : Inst) (hd : {okname}) : model d = handModel d := by\n"
            f"  have hok := translation_ok d hd\n"
            f"  simp only [{unf}] at hok ⊢\n"
            f"  (try split_ifs at hok ⊢) <;> first{alts}\n\n"
            f"theorem {name} : {neg}claim.Holds := {use}\n")


def apply(p):
    ns, d = p["ns"], p["d"]
    from adopt import translation_section
    section, link = translation_section(p["cfg"]["_k"], p["text"])
    drop = set(p["mmove"] + p["rmove"])
    keep = lambda bs: "\n".join(b[2] for b in bs if b not in drop)
    rest = keep(p["rb"]).replace(
        "/-- The model of record: the hand model's arguments, the machine translation of the kernel (`Translated`). -/",
        "/-- The model of record: the machine translation of the kernel (`Translated`) at the instance's arguments. -/")
    claim = p["head"] + keep(p["mb"]) + "\n" + section + "\n" + rest
    claim = re.sub(r"\n{3,}", "\n\n", claim)
    ops = opens_of(p["model"], ns)
    globals_ = "".join(l + "\n" for l in p["model"].splitlines() if l.startswith("set_option ") and not l.endswith(" in"))
    hand = (f"import Claim\n\n/-!\n# The hand-written model (proof only)\n\nThe transcription of the kernel that this "
            f"claim's proof reasons about, moved here from `Claim.lean` (whose model is the translation, "
            f"`Translated`), and the lemmas that the translation is this model where its range assumptions hold "
            f"(`…_sig_eq`, `…_eq`).\n-/\n\n"
            f"namespace {ns}\n\n{ops}{globals_}\n" + "\n".join(t for _, _, t in p["mmove"]) + f"\n\nend {ns}\n\n"
            + link + f"\nnamespace {ns}\n\n{ops}\n" + "\n".join(t for _, _, t in p["rmove"]) + "\n\n"
            + HOLDS_CONGR + f"\nend {ns}\n")
    hand = re.sub(r"\n{3,}", "\n\n", hand)
    return claim, hand


def main():
    write = "--write" in sys.argv
    for k in [a for a in sys.argv[1:] if not a.startswith("--")]:
        p = plan(k)
        if p["bad"] or None in p["binders"].values():
            print(f"{k}: STOP bad={p['bad']} binders={p['binders']}")
            continue
        claim, hand = apply(p)
        print(f"{k}: move model {[n for _, n, _ in p['mmove']]} trans {[n for _, n, _ in p['tmove']]} "
              f"rest {[n for _, n, _ in p['rmove']]}")
        if write:
            d = p["d"]
            open(os.path.join(d, "Claim.lean"), "w").write(claim)
            os.makedirs(os.path.join(d, "oracle", "Proof"), exist_ok=True)
            open(os.path.join(d, "oracle", "Proof", "Hand.lean"), "w").write(hand)
            nglue = 0
            for dp, _, fs in os.walk(os.path.join(d, "oracle")):
                for f in fs:
                    fp = os.path.join(dp, f)
                    if f.endswith(".lean") and fp != os.path.join(d, "oracle", "Proof", "Hand.lean"):
                        t = open(fp).read()
                        t2 = re.sub(r"^import Claim$", "import Proof.Hand", t, flags=re.M)
                        t2, n = GLUE.subn(lambda m: glue(p, m.group(1), m.group(2) or ""), t2)
                        nglue += n
                        if t2 != t:
                            open(fp, "w").write(t2)
            if nglue != 1:
                print(f"{k}: WARNING glue replaced {nglue} times")
            cp = os.path.join(HERE, "corpus", k + ".json")
            cfg = json.load(open(cp))
            cfg.pop("_k", None)
            for kern in cfg["kernels"]:
                kern["binders"] = p["binders"][kern["hand"]]
            json.dump(cfg, open(cp, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
