import Proof.Spec
import Proof.ExtGlue
import Proof.RowFacts
import Proof.TileQ
import Proof.ExtMask
import Proof.ExtTiles

/-!
# One trip of the new-token loop

The three signatures that reach the new-token loop each have their own generated body:
`gen_fwd_kernel_qo_i32_L459` (tree mask, `int32` `qo_indptr`, with a window), `gen_fwd_kernel_qo_i32_L459_2`
(tree mask, without a window) and `gen_fwd_kernel_qo_i64_L459_3` (causal, `int64` `qo_indptr`, with or
without a window). `ext_trip_genA`, `ext_trip_genB`, `ext_trip_genC` walk them for one trip: the masks (tree
mask, causal, window), the tile skip, the loads of `k` and `v`, the score `tl.dot`, the online-softmax update
and `tl.dot_add`; the collected relations (`ExtData`) carry the invariant (`ext_trip`). The walks run on the
generated text; the scalar and tensor expressions are read lane by lane with the `get2_*` lemmas.

`dA` and `dC` are the instances of the two `qo_indptr` types (the section variables are its fields), so
that the values of `qo_indptr`'s type are `I32` and `I64` for the generated bodies.
-/

namespace Claims.ExtendAttn

open TVA

theorem get2_mul {m n : Nat} {sg : Bool} {w : Nat} (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x * y).get2 i j = x.get2 i j * y.get2 i j := rfl
theorem get2_add {m n : Nat} {sg : Bool} {w : Nat} (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x + y).get2 i j = x.get2 i j + y.get2 i j := rfl
theorem get2_sadd {m n : Nat} {sg : Bool} {w : Nat} (a : IntV sg w) (x : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (a + x).get2 i j = a + x.get2 i j := rfl
theorem get2_castInt {m n : Nat} {sg sg' : Bool} {w w' : Nat} (x : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x.castInt : Tensor [m, n] (IntV sg' w')).get2 i j = IntV.cast (x.get2 i j) := rfl
theorem get2_full {m n : Nat} {α : Type} (a : α) (i : Fin m) (j : Fin n) :
    (Tensor.full a : Tensor [m, n] α).get2 i j = a := rfl

theorem get2_and {m n : Nat} (x y : Tensor [m, n] Bool) (i : Fin m) (j : Fin n) :
    (x.and y).get2 i j = (x.get2 i j && y.get2 i j) := rfl
theorem get2_not {m n : Nat} (x : Tensor [m, n] Bool) (i : Fin m) (j : Fin n) :
    x.not.get2 i j = !x.get2 i j := rfl
theorem get2_eq {m n : Nat} {sg : Bool} {w : Nat} (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x.eq y).get2 i j = IntV.eq (x.get2 i j) (y.get2 i j) := rfl
theorem get2_le {m n : Nat} {sg : Bool} {w : Nat} (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x.le y).get2 i j = IntV.le (x.get2 i j) (y.get2 i j) := rfl
theorem get2_lt {m n : Nat} {sg : Bool} {w : Nat} (x y : Tensor [m, n] (IntV sg w)) (i : Fin m) (j : Fin n) :
    (x.lt y).get2 i j = IntV.lt (x.get2 i j) (y.get2 i j) := rfl
theorem get2_map {m n : Nat} {α β : Type} (f : α → β) (x : Tensor [m, n] α) (i : Fin m) (j : Fin n) :
    (x.map f).get2 i j = f (x.get2 i j) := rfl

theorem ext_not_not_true {b : Bool} (h : ¬ (!b) = true) : b = true := by simpa using h

theorem get1_lt' {n : Nat} {sg : Bool} {w : Nat} (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x.lt y).get1 i = IntV.lt (x.get1 i) (y.get1 i) := rfl
theorem get1_add' {n : Nat} {sg : Bool} {w : Nat} (x y : Tensor [n] (IntV sg w)) (i : Fin n) :
    (x + y).get1 i = x.get1 i + y.get1 i := rfl
theorem get1_full' {n : Nat} {α : Type} (a : α) (i : Fin n) : (Tensor.full a : Tensor [n] α).get1 i = a := rfl

theorem safe_convB_name {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem} {s : Shape}
    {x : Tensor s Bool} {k : Tensor s I32 → Prog α}
    (h : ∀ fm : Tensor s Bool, fm = x → Safe E R W Q m (k (fm.map b2i))) :
    Safe E R W Q m (tl.convert .i1 .i32 x >>= k) := safe_convB.2 (h x rfl)

set_option hygiene false in
macro "ext_tile" : tactic => `(tactic| (
  repeat refine safe_conv64.2 ?_
  refine k_load_safe (S := _) hd hpre hi _ _ (fun e c => kmask_lane hd hpre hi hcbe hsn hk e c) ?_ fun kt hKF => ?_
  · intro e c hc he
    simp only [Tensor.get2_ptrAdd, Buf.ptr_offset, get2_add, get2_mul, get2_sadd, get2_full,
      Tensor.get2_bcastRows, Tensor.get2_bcastCols, Tensor.get2_unsqueeze0, Tensor.get2_unsqueeze1]
    congr 1
    exact (zero_add _).trans (koff_val hd hpre hi hs hsn e c hc he)
  refine safe_dot (hP.dotTotal _ _ _ _) fun qk0 hqk0 => ?_
  refine safe_mul fun qk1 hqk1 => ?_
  refine safe_max1 (by decide) true fun row_max hrm => ?_
  refine safe_maximum fun n_e_max hnm => ?_
  refine safe_sub fun x1 hx1 => ?_
  refine safe_math (fun _ => hP.mathTotal _ _ _) fun re hre => ?_
  refine safe_sub fun x2 hx2 => ?_
  refine safe_math (fun _ => hP.mathTotal _ _ _) fun p hp => ?_
  refine safe_sum1 (by decide) fun sm hsm => ?_
  refine safe_mul_add fun deno' hden => ?_
  repeat refine safe_conv64.2 ?_
  refine v_load_safe (S := _) hd hpre hi _ _ (fun c e => vmask_lane hd hpre hi hcbe hsn hk c e) ?_ fun vt hVF => ?_
  · intro c e hc he
    simp only [Tensor.get2_ptrAdd, Buf.ptr_offset, get2_add, get2_mul, get2_sadd, get2_full,
      Tensor.get2_bcastRows, Tensor.get2_bcastCols, Tensor.get2_unsqueeze0, Tensor.get2_unsqueeze1]
    congr 1
    exact (zero_add _).trans (voff_val hd hpre hi hs hsn e c hc he)
  refine safe_cvt ⟨Format.binary32_std, Format.bfloat16_std, Or.inl rfl⟩ fun p16 hp16 => ?_
  refine safe_mul fun a1 ha1 => ?_
  refine safe_dot_add (hP.dotTotal _ _ _ _) fun acc' hacc' => ?_
  refine safe_ret ⟨rfl, ext_trip hP hd hpre hi hk rfl
    { q := q, k := kt, v := vt, FM := _, acc := acc, deno := deno, e_max := e_max, qk0 := qk0,
      qk1 := qk1, row_max := row_max, n_e_max := n_e_max, x1 := x1, re := re, x2 := x2, p := p,
      sm := sm, deno' := deno', p16 := p16, a1 := a1, acc' := acc',
      hdot1 := hqk0, hmul1 := hqk1, hmax := hrm, hnm := hnm, hsub1 := hx1, hexp1 := hre,
      hsub2 := hx2, hexp2 := hp, hsum := hsm, hden := hden, hcvt := hp16, hmul2 := ha1,
      hdot2 := hacc' } hq hKF hVF ?_ hI2⟩))

section TripA
variable {sw batch T S NI NM H HKV D BD BM maxExt : ℕ} {sm : F64}
  {sqt sqh skt skh svt svh sot soh sbkt sbkh sbvt sbvh : ℕ}
  {qb kk vv oo kb vb : Buf DType.bf16} {qo : Buf (qoD true)} {kvp : Buf DType.i32} {kvi : Buf DType.i64}
  {cmask : Buf DType.i1} {mip wko : Buf DType.i64}
local notation "dA" => (Inst.mk true sw batch T S NI NM H HKV D BD BM maxExt sm sqt sqh skt skh svt svh sot soh sbkt sbkh sbvt sbvh qb kk vv oo kb vb qo kvp kvi cmask mip wko)

set_option maxHeartbeats 16000000 in
theorem ext_trip_genA {P : Platform} (hP : Device P) (hd : Inst.ok dA) {init : Mem}
    (hpre : Pre dA init) {i : Nat} (hi : i < (launch dA).size)
    {s : Sc dA} (hs : ScOk dA init i s)
    (hsw : 0 < sw) {v u : I64}
    (hv : v.toInt = (mStart dA init (bOf dA i) : Int))
    (hu : u.toInt = (wOff dA init (bOf dA i) : Int))
    {q : Tensor [BM, BD] BF16} (hq : QFacts dA init i q) {k : Nat}
    (hk : extStart dA i + BN * k < blockEnd dA init i) {cbe : I32}
    (hcbe : cbe.toInt = (blockEnd dA init i : Int)) {sn : I32}
    (hsn : sn.toInt = ((extStart dA i + BN * k : Nat) : Int)) {st : LoopSt dA} {m : Mem}
    (hI : LoopInvE dA init i (extStart dA i) k st m) :
    Safe (((launch dA).env P)) (Rf dA) ∅ (fun st' m' => LoopInvE dA init i (extStart dA i) (k + 1) st' m') m
      (Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i32_L459 sw (kk.ptr 0) (vv.ptr 0) (cmask.ptr 0)
                (FloatV.hostF32 sm) (IntV.ofNat skt) (IntV.ofNat skh) (IntV.ofNat svt) (IntV.ofNat svh)
                BD BD BM BN s.cur_block_m s.cur_kv_head s.cur_seq_extend_start_idx s.cur_seq_len_prefix
                s.cur_seq_len v u (tl.arange 0 BD) (tl.arange 0 BD) (tl.arange 0 BM) (maskM dA s) (maskD dA)
                (maskD dA) q (tl.arange 0 BN) cbe sn st) := by
  obtain ⟨hm0, hI2⟩ := hI
  subst m
  obtain ⟨acc, deno, e_max⟩ := st
  unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i32_L459
  refine safe_conv64.2 ?_
  refine safe_conv64.2 ?_
  refine safe_conv_zero_i1.2 ?_
  refine tree_load_gen (S := extStart dA i + BN * k) hd hpre hi rfl ?_ ?_ fun cmk hcmk => ?_
  · intro r c
    exact mask2_lane hd hpre hi hs hcbe hsn hk r c
  · intro r c hr hb
    simp only [Tensor.get2_ptrAdd, Tensor.get2_ptrAddT, Ptr.add_int, Buf.ptr_offset, Tensor.get2_bcastCols,
      Tensor.get2_bcastRows, Tensor.get2_unsqueeze0, Ptr.offset_offset, get2_mul, get2_castInt, get2_add,
      get2_sadd, get2_full, Tensor.get2_unsqueeze1]
    obtain ⟨hb0, -, -⟩ := prog_range hi
    have hrb : mOf dA i * BM + r < extOf dA init (bOf dA i) := hr
    have hext := ext_le_pow hd hpre hi
    have hext12 : extOf dA init (bOf dA i) ≤ 2 ^ 12 := by
      have := (req_sizes hpre hb0).2.1
      have := hd.cm_maxExt rfl
      omega
    have hsz := (req_sizes hpre hb0).2.2.2
    have hwle := wOff_le hpre hb0 rfl
    have hit : ((Tensor.scalar (s.cur_seq_len : I32)).castInt.item : I64).toInt =
        ((preOf dA init (bOf dA i) + extOf dA init (bOf dA i) : Nat) : Int) := by
      have h1 : (IntV.cast (s.cur_seq_len : I32) : I64).toInt = (s.cur_seq_len : I32).toInt :=
        IntV.toInt_cast _ (by show qoW true ≤ 64; decide)
      have h2 : (s.cur_seq_len : I32).toInt = ((preOf dA init (bOf dA i) + extOf dA init (bOf dA i) : Nat) : Int) := by
        have := hs.len; push_cast at this ⊢; exact this
      exact h1.trans h2
    have hrl : (((Tensor.scalar (s.cur_seq_len : I32)).castInt.item : I64) + u).toInt =
        ((preOf dA init (bOf dA i) + extOf dA init (bOf dA i) + wOff dA init (bOf dA i) : Nat) : Int) := by
      refine IntV.add_nat hit hu ?_
      norm_num; omega
    have hmr : (IntV.cast (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r) : I64).toInt =
        ((mOf dA i * BM + r : Nat) : Int) :=
      (IntV.toInt_cast _ (by norm_num)).trans (mrow_lane hd hi hs r)
    have hroff : ((IntV.cast (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r) : I64) *
        (((Tensor.scalar (s.cur_seq_len : I32)).castInt.item : I64) + u)).toInt =
        (((mOf dA i * BM + r) * (preOf dA init (bOf dA i) + extOf dA init (bOf dA i) + wOff dA init (bOf dA i)) : Nat) : Int) := by
      refine IntV.mul_nat hmr hrl ?_
      have : (mOf dA i * BM + r) * (preOf dA init (bOf dA i) + extOf dA init (bOf dA i) + wOff dA init (bOf dA i)) ≤
          2 ^ 12 * (2 ^ 18 + 2 ^ 40) := Nat.mul_le_mul (by omega) (by omega)
      norm_num at this ⊢; omega
    have e1 : s.cur_seq_len_prefix.toInt = preOf dA init (bOf dA i) := hs.pre
    have e3 : ((((tl.arange 0 BN : Tensor [BN] I32).unsqueeze0.bcastRows BM).get2 r c)).toInt = c := ar_toInt c
    have gen : ∀ (P : I64), P.toInt = (((mOf dA i * BM + r) * (preOf dA init (bOf dA i) + extOf dA init (bOf dA i) +
        wOff dA init (bOf dA i)) : Nat) : Int) →
        cmask.ptr (0 + v.toInt + P.toInt + u.toInt + s.cur_seq_len_prefix.toInt + sn.toInt +
          ((((tl.arange 0 BN : Tensor [BN] I32).unsqueeze0.bcastRows BM).get2 r c)).toInt) =
        cmask.ptr (maskIdx dA init (bOf dA i) (mOf dA i * BM + r) (extStart dA i + BN * k + c) : Nat) := by
      intro P hP
      congr 1
      unfold maskIdx
      rw [hP, e1, e3, hsn, hu, hv]
      push_cast
      ring
    exact gen _ hroff

  · refine safe_convB.2 ?_
    refine safe_convB_name ?_
    intro fm hfm
    have hSk := hk
    have hFM : ∀ (r : Fin BM) (c : Fin BN), fm.get2 r c =
        (decide (validRow dA init i r) && vE dA init i r (extStart dA i + BN * k) c) := by
      intro r c
      rw [hfm]
      simp only [get2_and, get2_not, get2_eq, get2_le, get2_map, Tensor.get2_bcastCols, Tensor.get2_bcastRows,
        Tensor.get2_unsqueeze0, Tensor.get2_unsqueeze1, get2_full, get2_add, get2_sadd, get1_lt', get1_add', get1_full']
      have hn : IntV.lt (sn + (tl.arange 0 BN : Tensor [BN] I32).get1 c) cbe =
          decide (extStart dA i + BN * k + c < blockEnd dA init i) := mn_lane hd hpre hi hcbe hsn hk c
      have hw : IntV.le (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r)
          (sn + (tl.arange 0 BN : Tensor [BN] I32).get1 c + (IntV.ofNat sw : I32)) =
          decide (winLane dA i r (extStart dA i + BN * k + c)) := by
        have hc := c.isLt
        have h1 := ext_le_pow hd hpre hi
        have h2 := blockEnd_le_ext dA init i
        have h3 : sw ≤ 2 ^ 18 := hd.sw_le
        have hBN : BN * k = 64 * k := by rw [show BN = 64 from rfl]
        have hA : (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r).toInt =
            ((mOf dA i * BM + r : Nat) : Int) := mrow_lane hd hi hs r
        have hB : (sn + (tl.arange 0 BN : Tensor [BN] I32).get1 c + (IntV.ofNat sw : I32)).toInt =
            ((extStart dA i + BN * k + c + sw : Nat) : Int) :=
          IntV.add_nat (IntV.add_nat hsn (ar_toInt c) (lt_pow_qoW true (by simp [BN] at hc; omega)))
            (IntV.toInt_ofNat (lt_pow_qoW true (by omega))) (lt_pow_qoW true (by simp [BN] at hc; omega))
        rw [IntV.le_eq, hA, hB]
        simp only [winLane, hsw, true_implies, Nat.cast_le]
      rw [maskM_lane hd hi hs r, hn, hcmk r c, b2i_ne, hw]
      have hC := lane_core hpre hi r (extStart dA i + BN * k) c
        (decide (validRow dA init i r)) (decide (extStart dA i + BN * k + c < blockEnd dA init i))
        (maskBit dA init (bOf dA i) (mOf dA i * BM + r) (extStart dA i + BN * k + c)) rfl rfl
        (fun _ => by simp only [mpLane, show Inst.cm dA = true from rfl, ite_true])
      rw [← hC]
      cases decide (validRow dA init i r) <;> cases decide (extStart dA i + BN * k + c < blockEnd dA init i) <;>
        cases maskBit dA init (bOf dA i) (mOf dA i * BM + r) (extStart dA i + BN * k + c) <;>
        cases decide (winLane dA i r (extStart dA i + BN * k + c)) <;> rfl
    dsimp only
    rw [← hfm]
    split
    ·
      ext_tile
      exact hFM
    · rename_i hc
      have hsk : IntV.eq (Tensor.foldAll IntV.max imin32 (Tensor.foldRows IntV.max imin32 (fm.map b2i)))
          (IntV.ofInt 0) = true := ext_not_not_true hc
      have hnone := (skip_iff (by have h := hd.bm; dsimp only at h; split_ifs at h <;> omega) fm).mp hsk
      exact safe_ret (ext_skip_inv hd hpre hi hk _ ⟨rfl, hI2⟩ fm hFM hnone)


set_option maxHeartbeats 16000000 in
theorem ext_trip_genB {P : Platform} (hP : Device P) (hd : Inst.ok dA) {init : Mem}
    (hpre : Pre dA init) {i : Nat} (hi : i < (launch dA).size)
    {s : Sc dA} (hs : ScOk dA init i s)
    (hsw : ¬ 0 < sw) {v : I64}
    (hv : v.toInt = (mStart dA init (bOf dA i) : Int))
    {q : Tensor [BM, BD] BF16} (hq : QFacts dA init i q) {k : Nat}
    (hk : extStart dA i + BN * k < blockEnd dA init i) {cbe : I32}
    (hcbe : cbe.toInt = (blockEnd dA init i : Int)) {sn : I32}
    (hsn : sn.toInt = ((extStart dA i + BN * k : Nat) : Int)) {st : LoopSt dA} {m : Mem}
    (hI : LoopInvE dA init i (extStart dA i) k st m) :
    Safe (((launch dA).env P)) (Rf dA) ∅ (fun st' m' => LoopInvE dA init i (extStart dA i) (k + 1) st' m') m
      (Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i32_L459_2 (kk.ptr 0) (vv.ptr 0) (cmask.ptr 0)
                (FloatV.hostF32 sm) (IntV.ofNat skt) (IntV.ofNat skh) (IntV.ofNat svt) (IntV.ofNat svh)
                BD BD BM BN s.cur_block_m s.cur_kv_head s.cur_seq_extend_start_idx s.cur_seq_len_prefix
                s.cur_seq_len v (IntV.ofInt 0) (tl.arange 0 BD) (tl.arange 0 BD) (tl.arange 0 BM) (maskM dA s) (maskD dA)
                (maskD dA) q (tl.arange 0 BN) cbe sn st) := by
  obtain ⟨hm0, hI2⟩ := hI
  subst m
  obtain ⟨acc, deno, e_max⟩ := st
  unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i32_L459_2
  refine safe_conv_zero_i1.2 ?_
  refine tree_load_gen (S := extStart dA i + BN * k) hd hpre hi rfl ?_ ?_ fun cmk hcmk => ?_
  · intro r c
    exact mask2_lane hd hpre hi hs hcbe hsn hk r c
  · intro r c hr hb
    simp only [Tensor.get2_ptrAdd, Tensor.get2_ptrAddT, Ptr.add_int, Buf.ptr_offset, Tensor.get2_bcastCols,
      Tensor.get2_bcastRows, Tensor.get2_unsqueeze0, Ptr.offset_offset, get2_mul, get2_castInt, get2_add,
      get2_sadd, get2_full, Tensor.get2_unsqueeze1]
    obtain ⟨hb0, -, -⟩ := prog_range hi
    have hrb : mOf dA i * BM + r < extOf dA init (bOf dA i) := hr
    have hext := ext_le_pow hd hpre hi
    have hext12 : extOf dA init (bOf dA i) ≤ 2 ^ 12 := by
      have := (req_sizes hpre hb0).2.1
      have := hd.cm_maxExt rfl
      omega
    have hsz := (req_sizes hpre hb0).2.2.2
    have hw0 : wOff dA init (bOf dA i) = 0 := by simp [wOff, hsw]
    have h0 : (IntV.ofInt 0 : I32).toInt = 0 := IntV.toInt_ofInt_zero
    have hlen : (id s.cur_seq_len : I32).toInt = ((preOf dA init (bOf dA i) + extOf dA init (bOf dA i) : Nat) : Int) := by
      have := hs.len; push_cast at this ⊢; exact this
    have hrl : ((id s.cur_seq_len : I32) + (IntV.ofInt 0 : I32)).toInt =
        ((preOf dA init (bOf dA i) + extOf dA init (bOf dA i) + 0 : Nat) : Int) := by
      have := IntV.add_nat hlen (h0.trans (by rfl : (0 : Int) = ((0 : Nat) : Int))) (lt_pow_qoW true (by omega))
      exact this
    have hmr : (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r).toInt =
        ((mOf dA i * BM + r : Nat) : Int) := mrow_lane hd hi hs r
    have hroff : ((s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r) *
        ((id s.cur_seq_len : I32) + (IntV.ofInt 0 : I32))).toInt =
        (((mOf dA i * BM + r) * (preOf dA init (bOf dA i) + extOf dA init (bOf dA i) + 0) : Nat) : Int) := by
      refine IntV.mul_nat hmr hrl (lt_pow_qoW true ?_)
      have : (mOf dA i * BM + r) * (preOf dA init (bOf dA i) + extOf dA init (bOf dA i) + 0) ≤
          2 ^ 12 * 2 ^ 18 := Nat.mul_le_mul (by omega) (by omega)
      norm_num at this ⊢; omega
    have e1 : s.cur_seq_len_prefix.toInt = preOf dA init (bOf dA i) := hs.pre
    have e3 : ((((tl.arange 0 BN : Tensor [BN] I32).unsqueeze0.bcastRows BM).get2 r c)).toInt = c := ar_toInt c
    have gen : ∀ (P : I32), P.toInt = (((mOf dA i * BM + r) * (preOf dA init (bOf dA i) + extOf dA init (bOf dA i) +
        0) : Nat) : Int) →
        cmask.ptr (0 + v.toInt + P.toInt + (IntV.ofInt 0 : I32).toInt + s.cur_seq_len_prefix.toInt + sn.toInt +
          ((((tl.arange 0 BN : Tensor [BN] I32).unsqueeze0.bcastRows BM).get2 r c)).toInt) =
        cmask.ptr (maskIdx dA init (bOf dA i) (mOf dA i * BM + r) (extStart dA i + BN * k + c) : Nat) := by
      intro P hP
      congr 1
      unfold maskIdx
      rw [hP, e1, e3, hsn, h0, hv, hw0]
      push_cast
      ring
    exact gen _ hroff
  · refine safe_convB.2 ?_
    refine safe_convB_name ?_
    intro fm hfm
    have hFM : ∀ (r : Fin BM) (c : Fin BN), fm.get2 r c =
        (decide (validRow dA init i r) && vE dA init i r (extStart dA i + BN * k) c) := by
      intro r c
      rw [hfm]
      simp only [get2_and, get2_not, get2_eq, get2_le, get2_map, Tensor.get2_bcastCols, Tensor.get2_bcastRows,
        Tensor.get2_unsqueeze0, Tensor.get2_unsqueeze1, get2_full, get2_add, get2_sadd, get1_lt', get1_add', get1_full']
      have hn : IntV.lt (sn + (tl.arange 0 BN : Tensor [BN] I32).get1 c) cbe =
          decide (extStart dA i + BN * k + c < blockEnd dA init i) := mn_lane hd hpre hi hcbe hsn hk c
      have hW : decide (winLane dA i r (extStart dA i + BN * k + c)) = true := by
        simp [winLane, hsw]
      rw [maskM_lane hd hi hs r, hn, hcmk r c, b2i_ne]
      have hC := lane_core hpre hi r (extStart dA i + BN * k) c
        (decide (validRow dA init i r)) (decide (extStart dA i + BN * k + c < blockEnd dA init i))
        (maskBit dA init (bOf dA i) (mOf dA i * BM + r) (extStart dA i + BN * k + c)) rfl rfl
        (fun _ => by simp only [mpLane, show Inst.cm dA = true from rfl, ite_true])
      rw [hW, Bool.and_true] at hC
      rw [← hC]
      cases decide (validRow dA init i r) <;> cases decide (extStart dA i + BN * k + c < blockEnd dA init i) <;>
        cases maskBit dA init (bOf dA i) (mOf dA i * BM + r) (extStart dA i + BN * k + c) <;> rfl
    dsimp only
    rw [← hfm]
    split
    ·
      ext_tile
      exact hFM
    · rename_i hc
      have hsk : IntV.eq (Tensor.foldAll IntV.max imin32 (Tensor.foldRows IntV.max imin32 (fm.map b2i)))
          (IntV.ofInt 0) = true := ext_not_not_true hc
      have hnone := (skip_iff (by have h := hd.bm; dsimp only at h; split_ifs at h <;> omega) fm).mp hsk
      exact safe_ret (ext_skip_inv hd hpre hi hk _ ⟨rfl, hI2⟩ fm hFM hnone)

end TripA

section TripC
variable {sw batch T S NI NM H HKV D BD BM maxExt : ℕ} {sm : F64}
  {sqt sqh skt skh svt svh sot soh sbkt sbkh sbvt sbvh : ℕ}
  {qb kk vv oo kb vb : Buf DType.bf16} {qo : Buf (qoD false)} {kvp : Buf DType.i32} {kvi : Buf DType.i64}
  {cmask : Buf DType.i1} {mip wko : Buf DType.i64}
local notation "dC" => (Inst.mk false sw batch T S NI NM H HKV D BD BM maxExt sm sqt sqh skt skh svt svh sot soh sbkt sbkh sbvt sbvh qb kk vv oo kb vb qo kvp kvi cmask mip wko)

set_option maxHeartbeats 16000000 in
theorem ext_trip_genC {P : Platform} (hP : Device P) (hd : Inst.ok dC) {init : Mem}
    (hpre : Pre dC init) {i : Nat} (hi : i < (launch dC).size)
    {s : Sc dC} (hs : ScOk dC init i s)
    {q : Tensor [BM, BD] BF16} (hq : QFacts dC init i q) {k : Nat}
    (hk : extStart dC i + BN * k < blockEnd dC init i) {cbe : I64}
    (hcbe : cbe.toInt = (blockEnd dC init i : Int)) {sn : I64}
    (hsn : sn.toInt = ((extStart dC i + BN * k : Nat) : Int)) {st : LoopSt dC} {m : Mem}
    (hI : LoopInvE dC init i (extStart dC i) k st m) :
    Safe (((launch dC).env P)) (Rf dC) ∅ (fun st' m' => LoopInvE dC init i (extStart dC i) (k + 1) st' m') m
      (Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_L459_3 sw (kk.ptr 0) (vv.ptr 0)
                (FloatV.hostF32 sm) (IntV.ofNat skt) (IntV.ofNat skh) (IntV.ofNat svt) (IntV.ofNat svh)
                BD BD BM BN s.cur_block_m s.cur_kv_head s.cur_seq_extend_start_idx
                (tl.arange 0 BD) (tl.arange 0 BD) (tl.arange 0 BM) (maskM dC s) (maskD dC)
                (maskD dC) q (tl.arange 0 BN) cbe sn st) := by
  obtain ⟨hm0, hI2⟩ := hI
  subst m
  obtain ⟨acc, deno, e_max⟩ := st
  unfold Translated.Claims.ExtendAttn.gen_fwd_kernel_qo_i64_L459_3
  refine safe_conv64.2 ?_
  refine safe_conv64.2 ?_
  refine safe_conv64.2 ?_
  by_cases hsw : 0 < sw
  · simp only [hsw, ite_true, pure_bind]
    refine safe_conv64.2 ?_
    refine safe_conv64.2 ?_
    refine safe_convB_name ?_
    intro fm hfm
    have hFM : ∀ (r : Fin BM) (c : Fin BN), fm.get2 r c =
        (decide (validRow dC init i r) && vE dC init i r (extStart dC i + BN * k) c) := by
      intro r c
      rw [hfm]
      simp only [get2_and, get2_le, get2_castInt, Tensor.get2_bcastCols, Tensor.get2_bcastRows,
        Tensor.get2_unsqueeze0, Tensor.get2_unsqueeze1, get2_full, get2_add, get2_sadd, get1_lt', get1_add',
        get1_full', Tensor.get1_castInt]
      have hn : IntV.lt (sn + (IntV.cast ((tl.arange 0 BN : Tensor [BN] I32).get1 c) : I64)) cbe =
          decide (extStart dC i + BN * k + c < blockEnd dC init i) := mn_lane hd hpre hi hcbe hsn hk c
      have hcs : IntV.le (sn + (IntV.cast ((tl.arange 0 BN : Tensor [BN] I32).get1 c) : I64))
          (IntV.cast (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r) : I64) =
          decide (extStart dC i + BN * k + c ≤ mOf dC i * BM + r) := causal_lane hd hpre hi hs hsn hk r c
      have hw : IntV.le (IntV.cast (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r) : I64)
          (sn + (IntV.cast ((tl.arange 0 BN : Tensor [BN] I32).get1 c) : I64) + (IntV.ofNat sw : I64)) =
          decide (winLane dC i r (extStart dC i + BN * k + c)) := by
        have hc := c.isLt
        have h1 := ext_le_pow hd hpre hi
        have h2 := blockEnd_le_ext dC init i
        have h3 : sw ≤ 2 ^ 18 := hd.sw_le
        have hBN : BN * k = 64 * k := by rw [show BN = 64 from rfl]
        have hA : (IntV.cast (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r) : I64).toInt =
            ((mOf dC i * BM + r : Nat) : Int) :=
          (IntV.toInt_cast _ (by norm_num)).trans (mrow_lane hd hi hs r)
        have hcc : (IntV.cast ((tl.arange 0 BN : Tensor [BN] I32).get1 c) : I64).toInt = (c : Int) :=
          (IntV.toInt_cast _ (by norm_num)).trans (ar_toInt c)
        have hB : (sn + (IntV.cast ((tl.arange 0 BN : Tensor [BN] I32).get1 c) : I64) + (IntV.ofNat sw : I64)).toInt =
            ((extStart dC i + BN * k + c + sw : Nat) : Int) :=
          IntV.add_nat (IntV.add_nat hsn hcc (lt_pow_qoW false (by simp [BN] at hc; omega)))
            (IntV.toInt_ofNat (lt_pow_qoW false (by omega))) (lt_pow_qoW false (by simp [BN] at hc; omega))
        rw [IntV.le_eq, hA, hB]
        simp only [winLane, hsw, true_implies, Nat.cast_le]
      rw [maskM_lane hd hi hs r, hn, hcs, hw]
      have hC := lane_core hpre hi r (extStart dC i + BN * k) c
        (decide (validRow dC init i r)) (decide (extStart dC i + BN * k + c < blockEnd dC init i))
        (decide (extStart dC i + BN * k + c ≤ mOf dC i * BM + r)) rfl rfl
        (fun _ => by simp only [mpLane, show Inst.cm dC = false from rfl, decide_eq_true_eq]; simp)
      rw [← hC]
      cases decide (validRow dC init i r) <;> cases decide (extStart dC i + BN * k + c < blockEnd dC init i) <;>
        cases decide (extStart dC i + BN * k + c ≤ mOf dC i * BM + r) <;>
        cases decide (winLane dC i r (extStart dC i + BN * k + c)) <;> rfl
    try dsimp only
    rw [← hfm]
    split
    · ext_tile
      exact hFM
    · rename_i hc
      have hsk : IntV.eq (Tensor.foldAll IntV.max imin32 (Tensor.foldRows IntV.max imin32 (fm.map b2i)))
          (IntV.ofInt 0) = true := ext_not_not_true hc
      have hnone := (skip_iff (by have h := hd.bm; dsimp only at h; split_ifs at h <;> omega) fm).mp hsk
      exact safe_ret (ext_skip_inv hd hpre hi hk _ ⟨rfl, hI2⟩ fm hFM hnone)
  · simp only [hsw, ite_false, pure_bind, Bool.not_false, ite_true]
    ext_tile
    intro r c
    change Tensor.get2 (_ : Tensor [BM, BN] Bool) r c = _
    dsimp only
    simp only [get2_and, get2_le, get2_castInt, Tensor.get2_bcastCols, Tensor.get2_bcastRows,
      Tensor.get2_unsqueeze0, Tensor.get2_unsqueeze1, get2_full, get2_add, get2_sadd, get1_lt', get1_add',
      get1_full', Tensor.get1_castInt]
    have hn : IntV.lt (sn + (IntV.cast ((tl.arange 0 BN : Tensor [BN] I32).get1 c) : I64)) cbe =
        decide (extStart dC i + BN * k + c < blockEnd dC init i) := mn_lane hd hpre hi hcbe hsn hk c
    have hcs : IntV.le (sn + (IntV.cast ((tl.arange 0 BN : Tensor [BN] I32).get1 c) : I64))
        (IntV.cast (s.cur_block_m * IntV.ofNat BM + (tl.arange 0 BM : Tensor [BM] I32).get1 r) : I64) =
        decide (extStart dC i + BN * k + c ≤ mOf dC i * BM + r) := causal_lane hd hpre hi hs hsn hk r c
    have hW : decide (winLane dC i r (extStart dC i + BN * k + c)) = true := by
      simp [winLane, hsw]
    rw [maskM_lane hd hi hs r, hn, hcs]
    have hC := lane_core hpre hi r (extStart dC i + BN * k) c
      (decide (validRow dC init i r)) (decide (extStart dC i + BN * k + c < blockEnd dC init i))
      (decide (extStart dC i + BN * k + c ≤ mOf dC i * BM + r)) rfl rfl
      (fun _ => by simp only [mpLane, show Inst.cm dC = false from rfl, decide_eq_true_eq]; simp)
    rw [hW, Bool.and_true] at hC
    rw [← hC]
    cases decide (validRow dC init i r) <;> cases decide (extStart dC i + BN * k + c < blockEnd dC init i) <;>
      cases decide (extStart dC i + BN * k + c ≤ mOf dC i * BM + r) <;> rfl
end TripC
end Claims.ExtendAttn
