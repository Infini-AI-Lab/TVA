import Proof.Defs
import Proof.Facts
import Proof.Loop
import Proof.Steps

/-!
# `lora_shrink_bf16`: one trip of the loop

The four kinds of trip of the loop over `K` (lines 137-180) all preserve `LoopInv`.
-/

namespace Claims.LoraShrink.Row

open TVA

/-- The body of one trip of the loop (lines 137-180), for the trip number `t`, as the translation
writes it for `EVEN_K` (`gen_lora_shrink_kernel_ptr_EVEN_K_L136`; the table signature's loop body is
the same term). -/
def bodyProgE (d : Inst) (i t : Nat) (x : LState d) : Prog (LState d) :=
  Translated.Claims.LoraShrink.gen_lora_shrink_kernel_ptr_EVEN_K_L136 (IntV.ofNat 1)
    (IntV.ofNat 1) 32 16 (bk d) (IntV.ofNat (part d i)) (IntV.ofNat (bk d * sk d))
    (IntV.ofNat t) x

section Full

variable {P : Platform} {d : Inst} {init : Mem} {i : Nat}

/-- **A trip over a whole block** (the unmasked loads and `tl.dot_add`): the invariant holds one trip later. -/
theorem step_fullE (hP : Device P) (hd : d.ok) (hpre : Pre d init) (hi : i < (launchN d).size)
    (hact : Active d i) (hs : slice d i < d.S) (hp : part d i < sk d) {t : Nat}
    (ht : t < stepsOf d (part d i)) (hfull : (part d i + sk d * t + 1) * bk d ≤ d.K)
    {st : LState d} (hI : LoopInv d init i t st init) :
    Safe ((launchN d).env P) (Rall d) ∅ (fun st' m' => LoopInv d init i (t + 1) st' m') init
      (bodyProgE d i t st) := by
  have hI' := hI
  obtain ⟨-, hpa, hpb, -⟩ := hI
  have hinpV := hpre.inpV
  have hloraV := hpre.wV
  have hmlen := hact.mlen_pos
  have hbk := bk_pos d
  have hkk : ∀ kk : Nat, kk < bk d → t * (bk d * sk d) + part d i * bk d + kk < d.K := by
    intro kk hk
    have h2 : (part d i + sk d * t) * bk d + kk < d.K := by nlinarith
    have h3 : (part d i + sk d * t) * bk d = t * (bk d * sk d) + part d i * bk d := by ring
    omega
  have hlidx := hact.lora_idx hd
  have hlt : ∀ kk : Nat, kk < bk d → (part d i + sk d * t) * bk d + kk < d.K := by
    intro kk hk
    have := hkk kk hk
    have h3 : (part d i + sk d * t) * bk d = t * (bk d * sk d) + part d i * bk d := by ring
    omega
  unfold bodyProgE Translated.Claims.LoraShrink.gen_lora_shrink_kernel_ptr_EVEN_K_L136
  simp only [IntV.ofNat_mul_ofNat (part d i) (bk d), IntV.ofNat_mul_ofNat (bk d * sk d) 1]
  refine safe_load_buf (wbuf d (slice d i))
    (g := fun idx : Idx [bk d, 16] => bIdx d i idx.1 idx.2.1 t) (en := fun _ => true)
    (Buf.addrs_of_get_all _ ?_) ?_ (hloraV _ hs) ?_ fun tb hb1 _ => ?_
  · rintro ⟨kk, n, u⟩
    exact hpb kk n
  · rintro ⟨kk, n, u⟩ _
    exact hd.lora_len hs hlidx.1 (tileN_lt hd hi n.isLt) (hkk kk kk.isLt)
  · refine w_elems_sub hs ?_
    rintro j ⟨⟨kk, n, u⟩, _, rfl⟩
    exact w_mem hlidx.1 (tileN_lt hd hi n.isLt) (hkk kk kk.isLt)
  refine safe_load_buf d.inp (g := fun idx : Idx [32, bk d] => aIdx d i idx.1 idx.2.1 t)
    (en := fun _ => true) (Buf.addrs_of_get_all _ ?_) ?_ hinpV ?_ fun ta ha1 _ => ?_
  · rintro ⟨r, kk, u⟩
    exact hpa r kk
  · rintro ⟨r, kk, u⟩ _
    have hrow := (hact.row hd (Nat.mod_lt (r : Nat) hmlen)).1
    have := hd.inp_len hrow (hkk kk kk.isLt)
    exact this
  · refine inp_elems_sub ?_
    rintro j ⟨⟨r, kk, u⟩, _, rfl⟩
    have hrow := (hact.row hd (Nat.mod_lt (r : Nat) hmlen)).1
    exact inp_mem hrow (hkk kk kk.isLt)
  refine safe_dot_add (hP.dotTotal _ _ _ _) fun r hr => safe_ret ?_
  exact trip_inv hP hd hact hp ht hI' hr
    (fun r' kk => ⟨fun _ => ha1 (r', kk, ()) rfl, fun h => absurd (hlt kk kk.isLt) h⟩)
    (fun kk n => ⟨fun _ => hb1 (kk, n, ()) rfl, fun h => absurd (hlt kk kk.isLt) h⟩)

end Full

/-- **One trip of the loop** (`EVEN_K`) preserves `LoopInv`. -/
theorem body_stepE {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre0 : Pre d init) {i : Nat} (hi : i < (launchN d).size) (hactive : Active d i)
    (hev : evenK d = true) (hs : slice d i < d.S) {t : Nat} (ht : t < numIters d)
    {st : LState d} (hI' : LoopInv d init i t st init) :
    Safe ((launchN d).env P) (Rall d) ∅ (fun st' m' => LoopInv d init i (t + 1) st' m') init
      (bodyProgE d i t st) := by
  have hp : part d i < sk d := Nat.mod_lt _ (sk_pos d)
  have ht' : t < stepsOf d (part d i) := by rw [evenK_stepsOf hev hp]; exact ht
  exact step_fullE hP hd hpre0 hi hactive hs hp ht' (evenK_block hev hp ht) hI'

/-- The body of one trip of the loop (lines 137-180), for the trip number `t`, as the translation
writes it without `EVEN_K` (`gen_lora_shrink_kernel_ptr_no_EVEN_K_L136`; the table signature's loop
body is the same term). -/
def bodyProgN (d : Inst) (i t : Nat) (x : LState d) : Prog (LState d) :=
  Translated.Claims.LoraShrink.gen_lora_shrink_kernel_ptr_no_EVEN_K_L136 (IntV.ofNat d.K)
    (IntV.ofNat 1) (IntV.ofNat 1) 32 16 (bk d) (IntV.ofNat (part d i)) (IntV.ofNat (bk d * sk d))
    (IntV.ofNat t) x

/-- **One trip of the loop** preserves `LoopInv`. -/
theorem body_stepN {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre0 : Pre d init) {i : Nat} (hi : i < (launchN d).size) (hactive : Active d i)
    (hev : ¬ evenK d = true)
    (hs : slice d i < d.S) {t : Nat} (ht : t < numIters d) {st : LState d}
    (hI' : LoopInv d init i t st init) :
    Safe ((launchN d).env P) (Rall d) ∅ (fun st' m' => LoopInv d init i (t + 1) st' m') init
      (bodyProgN d i t st) := by
  unfold bodyProgN Translated.Claims.LoraShrink.gen_lora_shrink_kernel_ptr_no_EVEN_K_L136
  simp only [IntV.ofNat_mul_ofNat (part d i) (bk d), IntV.ofNat_mul_ofNat (bk d * sk d) 1]
  have hbk256 : bk d ≤ 256 := by rcases bk_sk_cases d with ⟨h, -⟩ | ⟨h, -⟩ <;> omega
  have hSTEP : bk d * sk d < 2 ^ 31 := by
    rcases bk_sk_cases d with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1, h2] <;> norm_num
  have hSTEP2 : bk d * sk d ≤ 2 ^ 14 := by
    rcases bk_sk_cases d with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1, h2] <;> norm_num
  have hSTEPpos : 0 < bk d * sk d := Nat.mul_pos (bk_pos d) (sk_pos d)
  have hKtop := hd.K_top
  have hnum_lt : numIters d < 2 ^ 31 := by
    unfold numIters
    exact lt_of_le_of_lt (Nat.div_le_self _ _) (by omega)
  have hp : part d i < sk d := Nat.mod_lt _ (sk_pos d)
  have htS : t * (bk d * sk d) < d.K := by
    have h1 := (Nat.le_div_iff_mul_le hSTEPpos).mp (show t + 1 ≤ numIters d from ht)
    rw [Nat.succ_mul] at h1
    omega
  have hpb : part d i * bk d ≤ 2 ^ 14 := by
    have h1 : part d i ≤ 63 := by
      have := hp; rcases bk_sk_cases d with ⟨-, h⟩ | ⟨-, h⟩ <;> omega
    have h2 : bk d ≤ 256 := by rcases bk_sk_cases d with ⟨h, -⟩ | ⟨h, -⟩ <;> omega
    calc part d i * bk d ≤ 63 * 256 := Nat.mul_le_mul h1 h2
      _ ≤ 2 ^ 14 := by norm_num
  have hbase : (IntV.ofNat t * IntV.ofNat (bk d * sk d) + IntV.ofNat (part d i * bk d) : I32).toInt =
      ((t * (bk d * sk d) + part d i * bk d : Nat) : Int) := by
    have ht31 : t < 2 ^ 31 := by omega
    exact IntV.I32.add_nat (IntV.I32.mul_nat (IntV.I32.toInt_ofNat ht31)
      (IntV.I32.toInt_ofNat hSTEP) (by omega)) (IntV.I32.toInt_ofNat (by omega)) (by omega)
  have hbk31 : bk d < 2 ^ 31 := by rcases bk_sk_cases d with ⟨h, -⟩ | ⟨h, -⟩ <;> omega
  have hle1 : ((IntV.ofNat d.K : I32).le (IntV.ofNat t * IntV.ofNat (bk d * sk d) +
      IntV.ofNat (part d i * bk d)) = true) ↔ d.K ≤ t * (bk d * sk d) + part d i * bk d := by
    rw [IntV.le_eq, hbase, IntV.I32.toInt_ofNat (by omega)]
    simp only [decide_eq_true_eq]
    exact Int.ofNat_le
  have hle2 : (((IntV.ofNat t * IntV.ofNat (bk d * sk d) + IntV.ofNat (part d i * bk d) +
      IntV.ofNat (bk d) : I32).le (IntV.ofNat d.K)) = true) ↔
        t * (bk d * sk d) + part d i * bk d + bk d ≤ d.K := by
    rw [IntV.le_eq, IntV.I32.add_nat hbase (IntV.I32.toInt_ofNat hbk31) (by omega),
      IntV.I32.toInt_ofNat (by omega)]
    simp only [decide_eq_true_eq]
    exact Int.ofNat_le
  have hsplit : ∀ b : Nat, (part d i + sk d * t) * bk d = t * (bk d * sk d) + part d i * bk d := by
    intro _; ring
  by_cases hk1 : d.K ≤ t * (bk d * sk d) + part d i * bk d
  · simp only [hle1.mpr hk1, ite_true]
    have hge : stepsOf d (part d i) ≤ t := by
      by_contra hlt
      have h1 := (lt_blocks_iff d _).mp ((lt_stepsOf_iff d hp t).mp (not_le.mp hlt))
      have := hsplit 0
      omega
    exact step_skip hge hI'
  · have hk1' : ¬ ((IntV.ofNat d.K : I32).le (IntV.ofNat t * IntV.ofNat (bk d * sk d) +
        IntV.ofNat (part d i * bk d)) = true) := fun h => hk1 (hle1.mp h)
    simp only [hk1']
    have ht' : t < stepsOf d (part d i) := by
      refine (lt_stepsOf_iff d hp t).mpr ((lt_blocks_iff d _).mpr ?_)
      have := hsplit 0
      omega
    by_cases hk2 : t * (bk d * sk d) + part d i * bk d + bk d ≤ d.K
    · simp only [hle2.mpr hk2, ite_true]
      have hfullE := step_fullE hP hd hpre0 hi hactive hs hp ht' (by have := hsplit 0; nlinarith) hI'
      unfold bodyProgE Translated.Claims.LoraShrink.gen_lora_shrink_kernel_ptr_EVEN_K_L136 at hfullE
      simp only [IntV.ofNat_mul_ofNat (part d i) (bk d), IntV.ofNat_mul_ofNat (bk d * sk d) 1] at hfullE
      exact hfullE
    · have hk2' : ¬ (((IntV.ofNat t * IntV.ofNat (bk d * sk d) + IntV.ofNat (part d i * bk d) +
          IntV.ofNat (bk d) : I32).le (IntV.ofNat d.K)) = true) := fun h => hk2 (hle2.mp h)
      simp only [hk2']
      have hpre := hpre0
      have hact := hactive
      have hI := hI'
      have ht := ht'
      have _hpart : d.K < (part d i + sk d * t + 1) * bk d := by
        have := hsplit 0
        nlinarith
      set base : I32 := IntV.ofNat t * IntV.ofNat (bk d * sk d) + IntV.ofNat (part d i * bk d)
        with hbdef
      have hI' := hI
      obtain ⟨-, hpa, hpb, -⟩ := hI
      have hinpV := hpre.inpV
      have hloraV := hpre.wV
      have hmlen := hact.mlen_pos
      have hbk := bk_pos d
      have hlidx := hact.lora_idx hd
      have hK := hd.K_top
      have hblk : (part d i + sk d * t) * bk d = t * (bk d * sk d) + part d i * bk d := by ring
      have hN : t * (bk d * sk d) + part d i * bk d < d.K := by
        have h := (lt_blocks_iff d _).mp ((lt_stepsOf_iff d hp t).mp ht)
        omega
      have hbk31 : bk d ≤ 256 := by rcases bk_sk_cases d with h | h <;> omega
      have hmask : ∀ kk : Fin (bk d),
          ((base + tl.arange 0 (bk d)).ltS (IntV.ofNat d.K : I32)).get1 kk =
            decide ((part d i + sk d * t) * bk d + kk < d.K) := by
        intro kk
        have hkk := kk.isLt
        have hv : (base + (tl.arange 0 (bk d)).get1 kk).toInt =
            ((t * (bk d * sk d) + part d i * bk d + kk : Nat) : Int) :=
          IntV.I32.add_nat hbase (IntV.I32.toInt_tl_arange (n := bk d) (by omega) kk) (by omega)
        rw [Tensor.get1_ltS, Tensor.get1_sadd, IntV.lt_eq, hv, IntV.I32.toInt_ofNat (by omega)]
        simp only [hblk]
        exact decide_eq_decide.mpr Int.ofNat_lt
      simp only [Prog.bind_eq, Prog.bind_assoc, Prog.pure_eq, Prog.ret_bind, Bool.false_eq_true,
        ite_false]
      refine safe_convert (d := .f32) (d' := .bf16) (fun _ => conv_zero_ex) fun o1 ho1 => ?_
      have ho1' : ∀ idx, o1.get idx = FloatV.ofPat 0 := fun idx => conv_zero_bf16 (ho1 idx)
      refine safe_load_buf (wbuf d (slice d i))
        (g := fun idx : Idx [bk d, 16] => bIdx d i idx.1 idx.2.1 t)
        (en := fun idx : Idx [bk d, 16] => decide ((part d i + sk d * t) * bk d + idx.1 < d.K))
        (Buf.addrs_of_get _ ?_ ?_) ?_ (hloraV _ hs) ?_ fun tb hb1 hb2 => ?_
      · rintro ⟨kk, n, u⟩
        exact hmask kk
      · rintro ⟨kk, n, u⟩ _
        exact hpb kk n
      · rintro ⟨kk, n, u⟩ hen
        have hlt := of_decide_eq_true hen
        exact hd.lora_len hs hlidx.1 (tileN_lt hd hi n.isLt) (by omega)
      · refine w_elems_sub hs ?_
        rintro j ⟨⟨kk, n, u⟩, hen, rfl⟩
        have hlt := of_decide_eq_true hen
        exact w_mem hlidx.1 (tileN_lt hd hi n.isLt) (by omega)
      refine safe_convert (d := .f32) (d' := .bf16) (fun _ => conv_zero_ex) fun o2 ho2 => ?_
      have ho2' : ∀ idx, o2.get idx = FloatV.ofPat 0 := fun idx => conv_zero_bf16 (ho2 idx)
      refine safe_load_buf d.inp (g := fun idx : Idx [32, bk d] => aIdx d i idx.1 idx.2.1 t)
        (en := fun idx : Idx [32, bk d] => decide ((part d i + sk d * t) * bk d + idx.2.1 < d.K))
        (Buf.addrs_of_get _ ?_ ?_) ?_ hinpV ?_ fun ta ha1 ha2 => ?_
      · rintro ⟨r, kk, u⟩
        exact hmask kk
      · rintro ⟨r, kk, u⟩ _
        exact hpa r kk
      · rintro ⟨r, kk, u⟩ hen
        have hlt := of_decide_eq_true hen
        have hrow := (hact.row hd (Nat.mod_lt (r : Nat) hmlen)).1
        exact hd.inp_len hrow (by omega)
      · refine inp_elems_sub ?_
        rintro j ⟨⟨r, kk, u⟩, hen, rfl⟩
        have hlt := of_decide_eq_true hen
        have hrow := (hact.row hd (Nat.mod_lt (r : Nat) hmlen)).1
        exact inp_mem hrow (by omega)
      refine safe_dot_add (hP.dotTotal _ _ _ _) fun r hr => safe_ret ?_
      refine trip_inv hP hd hact hp ht hI' hr ?_ ?_
      · intro r' kk
        refine ⟨fun hlt => ha1 (r', kk, ()) (by simp [hlt]), fun hnlt => ?_⟩
        have := ha2 (r', kk, ()) (by simp [hnlt]) o2 rfl
        exact this.trans (ho2' _)
      · intro kk n
        refine ⟨fun hlt => hb1 (kk, n, ()) (by simp [hlt]), fun hnlt => ?_⟩
        have := hb2 (kk, n, ()) (by simp [hnlt]) o1 rfl
        exact this.trans (ho1' _)


end Claims.LoraShrink.Row
