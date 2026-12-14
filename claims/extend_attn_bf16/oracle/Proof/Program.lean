import Proof.Preamble
import Proof.TileQ
import Proof.PrefStep
import Proof.ExtStep
import Proof.Epilogue
import Proof.LoopRange

/-!
# The loops and the whole program

`loopP_core`: the cached-part loop (`safe_forRange`, invariant `LoopInvP`) over any body that keeps the
invariant; `loopE_core`: the new-token loop (invariant `LoopInvE`) over any body that keeps it;
`safe_program` (in `Proof.Safe`) walks the translated kernel and applies them.
-/

namespace Claims.ExtendAttn

open TVA

/-- Nothing is seen before the first cached-part trip. -/
theorem seenP_zero (d : Inst) (m : Mem) (b i : Nat) : seenP d m b i 0 = ∅ := by
  simp [seenP]

/-- **The cached-part loop** starts from `e_max = -∞`, `deno = 0`, `acc = 0`, keeps `LoopInvP` over its
`cdiv(pre, 64)` trips (whatever the body is, if one trip keeps the invariant), and the rest `k` runs
from the final state. -/
theorem loopP_core {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {i : Nat} (hi : i < (launch d).size) {s : Sc d} (hs : ScOk d init i s)
    {e_max : Tensor [d.BM] F32} (hr0 : ∀ j, e_max.get j = FloatV.negInf)
    {body : I32 → LoopSt d → Prog (LoopSt d)} {k : LoopSt d → Prog Unit}
    (hbody : ∀ n : Nat, n < tripsPre d init (bOf d i) → ∀ sn : I32, sn.toInt = ((BN * n : Nat) : Int) →
      ∀ (st : LoopSt d) (m : Mem), LoopInvP d init i n st m →
        Safe ((launch d).env P) (Rf d) ∅ (fun st' m' => LoopInvP d init i (n + 1) st' m') m (body sn st))
    (hk : ∀ st : LoopSt d, LoopInvP d init i (tripsPre d init (bOf d i)) st init →
      Safe ((launch d).env P) (Rf d) (Wf d init i) (fun _ m => Q d init i m) init (k st)) :
    Safe ((launch d).env P) (Rf d) (Wf d init i) (fun _ m => Q d init i m) init
      (tl.forRange (IntV.ofInt 0 : I32) s.cur_seq_len_prefix (IntV.ofNat BN : I32)
        ((tl.zeros [d.BM, d.BD] .f32, tl.zeros [d.BM] .f32, e_max) : LoopSt d) body >>= k) := by
  obtain ⟨hb, -, -⟩ := prog_range hi
  obtain ⟨-, -, -, hpe⟩ := req_sizes hpre hb
  have hpre2 : preOf d init (bOf d i) < 2 ^ 18 + 1 := by omega
  have h0 : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
  have hB : (IntV.ofNat BN : I32).toInt = BN := IntV.I32.toInt_ofNat (by norm_num [BN])
  obtain ⟨hrange, htrip⟩ := range_ok (lo := (IntV.ofInt 0 : I32)) (hi := s.cur_seq_len_prefix)
    (L := 0) (H := preOf d init (bOf d i)) h0 hs.pre (Nat.zero_le _) (by norm_num; omega)
  have key := safe_forRange (E := (launch d).env P) (R := Rf d)
    (Q := fun _ m => Q d init i m) (m := init)
    (init := ((tl.zeros [d.BM, d.BD] .f32, tl.zeros [d.BM] .f32, e_max) : LoopSt d))
    (body := body) (k := k) hrange
    (fun n st m => LoopInvP d init i n st m) (fun _ => ∅) (Wk := Wf d init i)
    (fun _ _ _ _ => by simp) (by simp)
    ⟨rfl, fun r hr => ?_⟩
    (fun t ht st m hI => ?_)
    (fun st m hI => ?_)
  · simpa [BN] using key
  · rw [seenP_zero]
    exact RowFl.zero _ _ _ _ _ _ _ (hr0 _) (tl.zeros_get_f32 _) (fun e => tl.zeros_get_f32 _)
  · have h64 : (IntV.ofNat 64 : I32).toInt = 64 := IntV.I32.toInt_ofNat (by norm_num)
    have ht' : t < tripsPre d init (bOf d i) := by
      rw [htrip] at ht; unfold tripsPre BN; omega
    have hsn : (IntV.ofInt ((IntV.ofInt 0 : I32).toInt + (t : Int) * (IntV.ofNat 64 : I32).toInt) : I32).toInt
        = ((BN * t : Nat) : Int) := by
      rw [h0, h64, IntV.I32.toInt_ofInt (by unfold tripsPre BN at ht'; push_cast; omega)]
      push_cast [BN]; ring
    exact hbody t ht' _ hsn st m hI
  · have hm0 := hI.1
    subst hm0
    have e : (preOf d m (bOf d i) - 0 + 63) / 64 = tripsPre d m (bOf d i) := by
      unfold tripsPre BN; omega
    rw [htrip, e] at hI
    exact hk st hI

/-- `cur_block_m_end`'s value: `min(ext, (m + 1) * BLOCK_M)`. -/
theorem cbe_val {d : Inst} (hd : d.ok) {init : Mem} {i : Nat} (hi : i < (launch d).size)
    {s : Sc d} (hs : ScOk d init i s) :
    ((tl.iminimum (Tensor.scalar s.cur_seq_len_extend)
        (toQv d.cm (Tensor.scalar ((s.cur_block_m + IntV.ofInt 1) *
          IntV.ofNat d.BM)))).item).toInt = (blockEnd d init i : Int) := by
  obtain ⟨-, -, hm⟩ := prog_range hi
  have hnb := hd.nb_lt
  have hbm := bm_le hd
  have hB : (IntV.ofNat d.BM : I32).toInt = d.BM := IntV.I32.toInt_ofNat (by omega)
  have h1 : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := by
    simpa using (IntV.I32.toInt_ofInt (x := 1) (by norm_num))
  have hm1 : (s.cur_block_m + IntV.ofInt 1).toInt = ((mOf d i + 1 : Nat) : Int) :=
    IntV.I32.add_nat hs.blk h1 (by omega)
  have hmb : (mOf d i + 1) * d.BM ≤ 2 ^ 16 * 128 := Nat.mul_le_mul (by omega) hbm
  have h2 : ((s.cur_block_m + IntV.ofInt 1) * IntV.ofNat d.BM).toInt =
      (((mOf d i + 1) * d.BM : Nat) : Int) := IntV.I32.mul_nat hm1 hB (by omega)
  show (IntV.min s.cur_seq_len_extend
    ((toQv d.cm (Tensor.scalar ((s.cur_block_m + IntV.ofInt 1) * IntV.ofNat d.BM))).item)).toInt = _
  rw [IntV.toInt_min, toQv_scalar_item, castQ_toInt, h2, hs.ext]
  unfold blockEnd
  push_cast; rfl

/-- **The new-token loop**, from its start `lo` (the value `extStart`) to the end `cbe` of the block,
given the cached-part loop's final state: whatever the body is, if one trip keeps `LoopInvE`, the loop
keeps it, and the rest `k` runs from the final state (`K` trips, past the block's end, at most the
row's trips). -/
theorem loopE_core {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {i : Nat} (hi : i < (launch d).size)
    (hm : mOf d i * d.BM < extOf d init (bOf d i))
    {lo cbe : QI d.cm} (hlo : lo.toInt = (extStart d i : Int))
    (hcbe : cbe.toInt = (blockEnd d init i : Int)) {st : LoopSt d}
    (hI : LoopInvP d init i (tripsPre d init (bOf d i)) st init)
    {body : QI d.cm → LoopSt d → Prog (LoopSt d)} {k : LoopSt d → Prog Unit}
    (hbody : ∀ n : Nat, extStart d i + BN * n < blockEnd d init i → ∀ sn : QI d.cm,
      sn.toInt = ((extStart d i + BN * n : Nat) : Int) → ∀ (st : LoopSt d) (m : Mem),
      LoopInvE d init i (extStart d i) n st m →
        Safe ((launch d).env P) (Rf d) ∅
          (fun st' m' => LoopInvE d init i (extStart d i) (n + 1) st' m') m (body sn st))
    (hk : ∀ (st : LoopSt d) (K : Nat), blockEnd d init i ≤ extStart d i + BN * K →
      K ≤ (blockEnd d init i + BN - 1) / BN → LoopInvE d init i (extStart d i) K st init →
      Safe ((launch d).env P) (Rf d) (Wf d init i) (fun _ m => Q d init i m) init (k st)) :
    Safe ((launch d).env P) (Rf d) (Wf d init i) (fun _ m => Q d init i m) init
      (tl.forRange lo cbe (IntV.ofNat BN : QI d.cm) st body >>= k) := by
  obtain ⟨hb, -, hmb⟩ := prog_range hi
  have hbm := bm_le hd
  have hblk : blockEnd d init i ≤ 2 ^ 18 := by
    unfold blockEnd
    have := (req_sizes hpre hb).2.1
    have := hd.maxExt_le
    omega
  have hesle : extStart d i < blockEnd d init i := by
    unfold blockEnd extStart
    have hmm : (mOf d i + 1) * d.BM = mOf d i * d.BM + d.BM := by ring
    have hbp : 0 < d.BM := by rw [hd.bm]; split_ifs <;> omega
    split_ifs
    · have := Nat.div_mul_le_self (mOf d i * d.BM - d.sw) BN
      simp only [BN] at this ⊢
      omega
    · omega
  obtain ⟨hrange, htrip⟩ := range_ok (lo := lo) (hi := cbe)
    (L := extStart d i) (H := blockEnd d init i) hlo hcbe hesle.le
    (lt_of_le_of_lt (by omega : blockEnd d init i + 64 ≤ 2 ^ 31 - 1) (by
      have := lt_pow_qoW d.cm (n := 2 ^ 31 - 1) (by norm_num)
      omega))
  have key := safe_forRange (E := (launch d).env P) (R := Rf d)
    (Q := fun _ m => Q d init i m) (m := init) (init := st)
    (body := body) (k := k) hrange
    (fun k st m => LoopInvE d init i (extStart d i) k st m) (fun _ => ∅) (Wk := Wf d init i)
    (fun _ _ _ _ => by simp) (by simp)
    ⟨rfl, fun r hr => ?_⟩
    (fun t ht st m hI => ?_)
    (fun st m hI => ?_)
  · simpa [BN] using key
  · have := hI.2 r hr
    rw [← seen_start hd hpre hi hr] at this
    simpa using this
  · have hm0 : init = m := hI.1.symm
    subst hm0
    rw [htrip] at ht
    have hk : extStart d i + BN * t < blockEnd d init i := by unfold BN; omega
    have h64 : (IntV.ofNat 64 : IntV true (qoW d.cm)).toInt = 64 :=
      IntV.toInt_ofNat (lt_pow_qoW d.cm (by norm_num))
    have hsn : (IntV.ofInt (lo.toInt + (t : Int) *
        (IntV.ofNat 64 : IntV true (qoW d.cm)).toInt) : QI d.cm).toInt =
        ((extStart d i + BN * t : Nat) : Int) := by
      rw [hlo, h64, IntV.toInt_ofInt (by have := qoW_ge d.cm; omega)]
      · push_cast [BN]; ring
      · have : extStart d i + BN * t < 2 ^ (qoW d.cm - 1) :=
          lt_pow_qoW d.cm (by omega)
        have h2 := IntV.sfits_natCast (w := qoW d.cm) (n := extStart d i + BN * t) this
        push_cast [BN] at h2 ⊢
        convert h2 using 2; ring
    exact hbody t hk _ hsn st init hI
  · have hm0 : init = m := hI.1.symm
    subst hm0
    rw [htrip] at hI
    refine hk st _ ?_ ?_ hI
    · unfold BN; omega
    · unfold BN; omega


end Claims.ExtendAttn
