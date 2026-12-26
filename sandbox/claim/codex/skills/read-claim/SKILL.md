---
name: read-claim
description: How to read and understand the fixed claim (/app/claim) before proving anything - what each part of Claim.lean means, how it maps to the kernel source, what Post demands, and the notes to write in /tmp/claim-notes.md. Use at the start of the task, and again whenever a lemma about the claim's definitions surprises you.
---

# Reading the claim

The claim is a Lean statement about one Triton kernel. Everything you prove later is about the definitions
in `/app/claim/Claim.lean`, not about the Python source or the README's prose. Read it once, carefully, and
write down what you learn; most failed attempts started from a misread definition.

## The order

Read these in one step (one command for all of them):

```
sed -n '1,200p' /app/claim/README.md; cat /app/claim/claim.json; sed -n '1,120p' /app/claim/SETUP.md
grep -n "^def\|^structure\|^abbrev\|^theorem\|^noncomputable def\|^  [a-zA-Z_]* :" /app/claim/Claim.lean
```

then read `Claim.lean` whole (a few hundred lines: read it in two or three large slices, not twenty
small ones), with the kernel source `/app/claim/source/*.py` beside it (the README gives the kernel's lines).

1. **README.md**: the kernel in words, what is claimed, the conditions, the tolerance and why it holds (its
   "Tolerances" section is the proof's error analysis in outline: follow it). "line N" means a line of
   `Claim.lean`, "source line N" a line of the source.
2. **`Inst`** (the structure of an instance): every parameter of a launch: sizes, strides, compile-time
   constants (`BLOCK_*`, `HEAD_DIM`, ...), and the buffers (`Buf`: base pointer, dtype, length).
3. **`Inst.ok`**: the conditions on an instance. These are your hypotheses (`hd : d.ok`): powers of two,
   bounds below `2^31` that keep `int32` index arithmetic from wrapping, buffer lengths that keep every
   access in bounds, disjointness of outputs from inputs. List each field's name: you will cite them.
4. **The model** (`def model` or `def <kernel>_kernel`, the `do` block): the kernel transcribed line by line
   into `tl.*` operations, each line commented with its source line. Map every model line to the source
   line, and note for each: its dtype, whether it is masked, which buffer it reads or writes.
5. **`launch`**: the grid (1-D `grid1` or 2-D), how a program finds its ids (`tl.program_id c 0`, `... 1`),
   the block shapes.
6. **`Pre`**: what the initial memory satisfies (valid buffers, values of index tables such as a block
   table or `seq_lens`).
7. **`Post`**: what the final memory must satisfy. Usually: each output element holds a value of the
   output's dtype, which (under a values condition such as "finite inputs, bounded magnitudes") is within a
   tolerance of an exact reference in the reals; and every byte outside the outputs is unchanged. Write
   `Post` out for one output element in your own words, with the reference and the tolerance.
8. **`claim`**: packs the above; `TVA.Claim.Holds` (`/app/lean/TVA/Claim.lean`) is the theorem you prove.

For any name you do not know: `grep -n "def NAME\|theorem NAME" /app/claim/Claim.lean /app/lean/TVA -r`, or
`#print NAME` / `#check @NAME` in `/tmp/T.lean` (`import Claim`), `lean-check /tmp/T.lean`.
Read `/app/docs/SEMANTICS.md` for an operation whose meaning you are unsure of (masked lanes, pointer
arithmetic, integer wrapping, `tl.dot`, reductions): the semantics decides, not intuition from CUDA or NumPy.

## Write /tmp/claim-notes.md

Before planning, write (short, one line each):

- the instance parameters and the `Inst.ok` fields, by name, grouped: sizes, powers of two, `int32` bounds,
  in-bounds, disjointness;
- the grid and what program `i` (or `(i, j)`) computes, in one sentence;
- for each buffer: read or written, which elements program `i` touches (its *tile*), with the index formula;
- each loop: bounds, trip count, the carried values (accumulators, running max, ...);
- `Post` for one output element, and the tolerance as a formula;
- the device facts the README names (`Device.ExpF32`, `Device.DivFull`, `Device.SumDepth`, ...);
- the largest covered instance (each size at its bound), and the tolerance evaluated there.

These notes are what `plan-proof` starts from; they also come back after a compaction if you keep them
short and point to them from `/tmp/plan.md`.

## Is the claim true?

Most claims are true and their conditions were chosen for that. A claim is false only if some *covered*
launch (satisfying `Inst.ok` and `Pre`) faults, races, or ends outside `Post`. Check the usual suspects
against the definitions, not the prose: an access whose mask does not keep it inside its buffer; an `int32`
product that can reach `2^31` under the stated bounds; two programs writing the same element; a tolerance
that is too small at the largest instance. If one of them really fails, read the `refute` skill. If you
only suspect it, go on with the proof: the walk will show it.
