#!/usr/bin/env python3
"""Generates oracle/Proof/SafeProg.lean: one walk theorem per signature of the generated body
(`gen__chunk_scan_fwd_kernel_{none,some}_{16,32,64,128}`).  The walks of the four block sizes differ
only in the literal `BLOCK_SIZE_DSTATE`, so the script instantiates one tactic script per variant
(`walk/{none,some}_{prefix,A,B,C}.txt`, `@BS@` the block size) at each of the four sizes.
Usage: gen_safeprog.py OUT.lean [BS ...]"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1]
BSS = [int(x) for x in sys.argv[2:]] or [16, 32, 64, 128]
NS = "Translated.Claims.SsdChunkScan"
SIMP = {"none": "ofInt1_I64, ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64",
        "some": "ofInt64_I32, ofInt63_I32, ofInt64_I64, ofInt32_I64"}

HEADER = '''import Proof.Decode
import Proof.PtrLemmas
import Proof.LoadLemmas
import Proof.Reads
import Proof.Loop

/-!
# One program of the launch

The model's body is the generated code of the signature the instance selects
(`gen__chunk_scan_fwd_kernel_{none,some}_{16,32,64,128}`: without or with initial states, and the
block size `BLOCK_SIZE_DSTATE`). Each signature's body is walked here, statement by statement, with
the proof kit's rules: the program ids and the set-up (`pid_c`, the metadata loads, the pointers,
`chunk_size_limit`, `seq_idx`, the scale), the state term, the loop over `K` (the generated
`gen_<sig>_L397`, whose text is the same for the four block sizes, so one lemma per variant,
`loop_none` / `loop_some`, serves all) and the epilogue. `SafeProg.lean` is written by
`gen_safeprog.py` from the variant's tactic script (`walk/*.txt`).
-/

namespace Claims.SsdChunkScan.Pf

open TVA

'''

def part(name):
    p = os.path.join(HERE, 'walk', name)
    return open(p).read() if os.path.exists(p) else ''

def theorem(var, bs):
    hyp = {'none': "(hN : d.hasInit = false)", 'some': "(hN : d.hasInit = true)"}[var]
    unfold = ("simp only [model, hN, Bool.false_eq_true, ite_false, ite_true,\n"
              f"    {NS}._chunk_scan_fwd_kernel]\n"
              f"  simp only [hb, {NS}.gen__chunk_scan_fwd_kernel_{var}_{bs}, {SIMP[var]}]\n")
    head = f'''set_option maxHeartbeats 16000000 in
/-- **The signature `gen__chunk_scan_fwd_kernel_{var}_{bs}`**: one program is safe on its tile. -/
theorem safe_{var}_{bs} {{E : Env}} {{d : Inst}} {{init : Mem}} (hd : d.ok) (hpre : Pre d init) (dev : Dev E)
    {hyp} (hb : d.BSD = {bs}) {{i k pm pn h : Nat}} (hi : i < gx d * d.nmeta * d.nheads)
    (hkd : kOf d i = k) (hpmd : pmOf d i = pm) (hpnd : pnOf d i = pn) (hhd : hOf d i = h) :
    Safe E (R d) (Wt d k pm pn h) (fun _ m => Qt d init k pm pn h m) init
      ((model d).body ((launch d).ctx i)) := by
  obtain ⟨hk, hh, hpm, hpn, ha⟩ := decode_lt hd hi
  rw [hkd] at hk; rw [hhd] at hh; rw [hpmd] at hpm; rw [hpnd] at hpn
  have S : Std d init E k pm pn h := std_of_pre hd hpre dev hk hpm hpn hh
  have Sf := S
  have pid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat k := by rw [pid1_eq, hkd]
  have pid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat h := by rw [pid2_eq, hhd]
  obtain ⟨-, hvcb, hvx, hvdt, hvdA, hvseq, hvC, hvst, hvD, hvin, hvci, hvco, hvout, hmeta, hcb0, -, -, -, -, -⟩ := Sf
  {unfold}'''
    body = part(f'{var}_prefix.txt') + part(f'{var}_A.txt') + part(f'{var}_B.txt') + part(f'{var}_C.txt') + part(f'{var}_D.txt')
    if not part(f'{var}_C.txt'): raise SystemExit(f"walk/{var}_C.txt missing")
    return head + body.replace('@BS@', str(bs)) + "\n"

out = HEADER
for var in os.environ.get('VARS', 'none some').split():
    if not os.path.exists(os.path.join(HERE, 'walk', f'{var}_prefix.txt')): continue
    for bs in BSS:
        out += theorem(var, bs)
out += "end Claims.SsdChunkScan.Pf\n"
open(OUT, 'w').write(out)
