import Proof.Common
import Proof.Basic
import Proof.Meta
import Proof.State
import Proof.Ocs
import Proof.TailNE
import Proof.TailI

/-!
# One program is safe

`safe_program` walks the model of one program, one `tl.*` operation at a time, from the grid
indices to the stores. The model's dispatcher selects one of 18 translated signatures; the proof
splits `d` into its fields (so that the index dtypes are known), refolds it as `d`, and runs the
stages (prologue, the early return, the offset line, the tail) as tactic macros.
-/

namespace Claims.RotaryVarlen

open TVA

/-- The product of a program's chunk and `BT` is far below the `I64` range: it is a token index of
the launch. -/
theorem chunk_mul_lt {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) : chunkI d init i * d.BT < 2 ^ 62 := by
  have hBT := bt_le hd
  by_cases hv : d.isVarlen = true
  · have hs := seq_facts hd hpre hv
    have hax : ax0 d i < d.NT := by
      have h := ax0_lt hi
      simpa [g0, hv] using h
    obtain ⟨hseqN, hlt⟩ := hs.ci_ok (ax0 d i) hax
    have hseqT : seqLen d init (chSeq d init (ax0 d i)) ≤ d.T := by
      have h1 : cuN d init (chSeq d init (ax0 d i)) ≤ cuN d init (chSeq d init (ax0 d i) + 1) :=
        hs.cu_mono _ hseqN
      have h2 : cuN d init (chSeq d init (ax0 d i) + 1) ≤ cuN d init d.N :=
        cuN_mono_le hs (by omega) le_rfl
      have h3 : cuN d init d.N = d.T := hs.cu_last
      simp only [seqLen]
      omega
    have hc : chunkI d init i = chChunk d init (ax0 d i) := chunkI_true hv init i
    have ht := hd.t_lt
    have h3 : (2 : Nat) ^ 31 < 2 ^ 62 := by norm_num
    rw [hc]
    omega
  · have hv2 : d.isVarlen = false := by cases h : d.isVarlen <;> simp_all
    have hc : chunkI d init i = ax0 d i := chunkI_false hv2 init i
    have h1 : chunkI d init i < 2 ^ 31 := by
      have h := ax0_lt hi
      have hg : g0 d < 2 ^ 31 := hd.grid_t
      rw [hc]
      omega
    have hle : chunkI d init i * d.BT ≤ 2 ^ 31 * 2 ^ 20 := Nat.mul_le_mul h1.le hBT
    have h2 : (2 : Nat) ^ 31 * 2 ^ 20 = 2 ^ 51 := by norm_num
    have h3 : (2 : Nat) ^ 51 < 2 ^ 62 := by norm_num
    omega

/-- The `I64` value of `BT`. -/
theorem ofNat_bt_toInt {d : Inst} (hd : d.ok) :
    (IntV.ofNat d.BT : I64).toInt = (d.BT : Int) := by
  refine ofNat_toInt  ?_
  have h := bt_le hd
  have h1 : (2 : Nat) ^ 20 ≤ 2 ^ 63 := by norm_num
  have h2 : d.BT < 2 ^ 63 := by omega
  have h3 : (2 : Int) ^ (64 - 1) = (2 : Int) ^ 63 := by norm_num
  rw [h3]
  exact_mod_cast h2

/-- The chunk and `BT` product, as an `Int`, fits `I64`. -/
theorem chunk_mul_lt_int {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) : (chunkI d init i : Int) * (d.BT : Int) < 2 ^ 63 := by
  have h := chunk_mul_lt hd hpre hi
  have h1 : ((chunkI d init i * d.BT : Nat) : Int) < (2 : Int) ^ 62 := by exact_mod_cast h
  have h2 : (2 : Int) ^ 62 < (2 : Int) ^ 63 := by norm_num
  push_cast at h1
  omega

/-- The early return: when the chunk starts at or past the sequence's length, no lane is on. -/
theorem early_return {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {i : Nat}
    (hi : i < (launch d).size) {i_t T_n : I64}
    (hit : i_t.toInt = (chunkI d init i : Int)) (hT : T_n.toInt = (lenI d init i : Int))
    (hc : IntV.le T_n (i_t * (IntV.ofNat d.BT : I64)) = true) (l c : Nat)
    (hlan : laneOn d init i l) : False := by
  have hcle : T_n.toInt ≤ (i_t * (IntV.ofNat d.BT : I64)).toInt := by
    have h := hc
    rw [IntV.le_eq] at h
    exact of_decide_eq_true h
  have hbT := ofNat_bt_toInt hd
  have hX : (i_t * (IntV.ofNat d.BT : I64)).toInt
      = (chunkI d init i : Int) * (d.BT : Int) := by
    have hfits : IntV.SFits 64 (i_t.toInt * (IntV.ofNat d.BT : I64).toInt) := by
      rw [hit, hbT]
      have hlt := chunk_mul_lt_int hd hpre hi
      simp only [IntV.SFits]
      constructor
      · have hnn : (0 : Int) ≤ (chunkI d init i : Int) * (d.BT : Int) := by positivity
        have h2 : (0 : Int) < 2 ^ 63 := by norm_num
        omega
      · exact chunk_mul_lt_int hd hpre hi
    rw [IntV.toInt_mul rfl rfl hfits, hit, hbT]
  have hloc : (locI d init i l : Int) = (chunkI d init i : Int) * (d.BT : Int) + (l : Int) := by
    simp only [locI]
    push_cast
    ring
  have hlan1 : (locI d init i l : Int) < (lenI d init i : Int) := hlan.1
  omega


/-! ## The stage macros -/

/-- A `have x := v` of the program that the proof does not need by name: inline it. -/
macro "inl_have" : tactic => `(tactic| (peel inl_x h_inl; subst inl_x))

/- The prologue of a padded batch: `i_t`, `x_h`, `y_h`, `T_n` and their facts. -/
set_option hygiene false in
macro "pro_pad" : tactic => `(tactic| (
  have hv2 : d.isVarlen = false := rfl
  inl_have
  inl_have
  peel i_t h_it
  inl_have
  inl_have
  inl_have
  inl_have
  peel x_h h_x
  inl_have
  peel y_h h_y
  generalize hTn : (IntV.cast (IntV.ofNat d.T : I32) : I64) = T_n
  inl_have
  have hT32 : d.T < 2 ^ 31 := hd.t_lt
  have hk1 : (IntV.cast (IntV.ofNat (ax1 d i) : I32) : I64).toInt = (ax1 d i : Int) :=
    i64_of_cast32 (by have h := ax1_lt hi; have hb := hd.b_le; omega)
  have hk2 : (IntV.cast (IntV.ofNat d.T : I32) : I64).toInt = (d.T : Int) := i64_of_cast32 hT32
  have hit : i_t.toInt = (chunkI d init i : Int) := by
    rw [h_it, chunkI_false hv2]
    exact i64_of_cast32 (lt_trans (ax0_lt hi) hd.grid_t)
  have hT : T_n.toInt = (lenI d init i : Int) := by
    rw [← hTn, hk2]
    simp [lenI, lenAt, hv2]
  have hbos : bosI d init i = ax1 d i * d.T := by
    simp [bosI, bosAt, hv2, seqI_false hv2]
  have hx : x_h.addr = (d.x.ptr ((bosI d init i * d.H + ax2 d i) * d.D)).addr := by
    rw [h_x, hbos]
    exact ptr_packed d.x d hd hi hv2 hk1 hk2
  have hy : y_h.addr = (d.y.ptr ((bosI d init i * d.H + ax2 d i) * d.D)).addr := by
    rw [h_y, hbos]
    exact ptr_packed d.y d hd hi hv2 hk1 hk2
))

/- The offset line with one `int` offset. -/
set_option hygiene false in
macro "off_int" : tactic => `(tactic| (
  inl_have
  inl_have
  inl_have
  peel o_cs h_ocs
  have hoff31 : d.off < 2 ^ 31 := hd.off_lt
  have hoffoF : d.offT = false := rfl
  have hocs : ∀ l : Fin d.BT, (o_cs.get (l, ())).toInt = posI d init i l.val := by
    rw [h_ocs]
    refine ocs_lane hd hpre hi hit (r := (IntV.cast (IntV.ofNat d.off : I32) : I64)) ?_
    rw [IntV.toInt_cast (w := 32) (w' := 64) _ (by norm_num), IntV.I32.toInt_ofNat hoff31]
    simp [offAt, hoffoF]
))

/- The tail's final glue: the early return. -/
set_option hygiene false in
macro "early" : tactic => `(tactic| (
  refine safe_ret (a := ()) ?_
  intro l c hl hcR hlan
  exact (early_return hd hpre hi hit hT hc l c hlan).elim
))



/- The offset line with a tensor of offsets, padded batch (`seq_offsets + i_n`, `i_n` the batch
entry), for an `int32` tensor. -/
set_option hygiene false in
macro "off_pp32" : tactic => `(tactic| (
  inl_have
  inl_have
  have hnlt : seqI d init i < nSeq d := seqI_lt hd hpre hi
  have ho : d.offT = true := rfl
  have hv2' : d.isVarlen = false := rfl
  obtain ⟨hvo, raw, hraw, hrawv⟩ := offs_read hd hpre ho hnlt
  have hn_k : (IntV.cast (IntV.ofNat (ax1 d i) : I32) : I64).toInt = (seqI d init i : Int) := by
    rw [seqI_false hv2']
    exact i64_of_cast32 (by have h := ax1_lt hi; have hb := hd.b_le; omega)
  have haddr := ptr_off1 d.offs _ _ hn_k
  refine safe_load1 (v0 := raw) (by rw [haddr]; exact hraw)
    (by rw [haddr]; exact offs_span_sub_R ho ⟨seqI d init i, by simpa [nSeq] using hnlt, rfl⟩) ?_
  inl_have
  peel o_cs h_ocs
  have hocs : ∀ l : Fin d.BT, (o_cs.get (l, ())).toInt = posI d init i l.val := by
    rw [h_ocs]
    exact ocs_lane hd hpre hi hit (r := (IntV.cast raw : I64)) (cast32_toInt (by exact hrawv))
))

set_option hygiene false in
macro "off_pp64" : tactic => `(tactic| (
  inl_have
  inl_have
  have hnlt : seqI d init i < nSeq d := seqI_lt hd hpre hi
  have ho : d.offT = true := rfl
  have hv2' : d.isVarlen = false := rfl
  obtain ⟨hvo, raw, hraw, hrawv⟩ := offs_read hd hpre ho hnlt
  have hn_k : (IntV.cast (IntV.ofNat (ax1 d i) : I32) : I64).toInt = (seqI d init i : Int) := by
    rw [seqI_false hv2']
    exact i64_of_cast32 (by have h := ax1_lt hi; have hb := hd.b_le; omega)
  have haddr := ptr_off1 d.offs _ _ hn_k
  refine safe_load1 (v0 := raw) (by rw [haddr]; exact hraw)
    (by rw [haddr]; exact offs_span_sub_R ho ⟨seqI d init i, by simpa [nSeq] using hnlt, rfl⟩) ?_
  peel o_cs h_ocs
  have hocs : ∀ l : Fin d.BT, (o_cs.get (l, ())).toInt = posI d init i l.val := by
    rw [h_ocs]
    exact ocs_lane hd hpre hi hit (r := raw) (by exact hrawv)
))

/- The offset line with a tensor of offsets, packed batch (`seq_offsets + i_n`, `i_n` a variable
with `hin`). -/
set_option hygiene false in
macro "off_vp32" : tactic => `(tactic| (
  inl_have
  inl_have
  have hnlt : seqI d init i < nSeq d := seqI_lt hd hpre hi
  have ho : d.offT = true := rfl
  obtain ⟨hvo, raw, hraw, hrawv⟩ := offs_read hd hpre ho hnlt
  have haddr := ptr_off1 d.offs _ _ hin
  refine safe_load1 (v0 := raw) (by rw [haddr]; exact hraw)
    (by rw [haddr]; exact offs_span_sub_R ho ⟨seqI d init i, by simpa [nSeq, show d.varlen = true from rfl] using hnlt, rfl⟩) ?_
  inl_have
  peel o_cs h_ocs
  have hocs : ∀ l : Fin d.BT, (o_cs.get (l, ())).toInt = posI d init i l.val := by
    rw [h_ocs]
    exact ocs_lane hd hpre hi hit (r := (IntV.cast raw : I64)) (cast32_toInt (by exact hrawv))
))

set_option hygiene false in
macro "off_vp64" : tactic => `(tactic| (
  inl_have
  inl_have
  have hnlt : seqI d init i < nSeq d := seqI_lt hd hpre hi
  have ho : d.offT = true := rfl
  obtain ⟨hvo, raw, hraw, hrawv⟩ := offs_read hd hpre ho hnlt
  have haddr := ptr_off1 d.offs _ _ hin
  refine safe_load1 (v0 := raw) (by rw [haddr]; exact hraw)
    (by rw [haddr]; exact offs_span_sub_R ho ⟨seqI d init i, by simpa [nSeq, show d.varlen = true from rfl] using hnlt, rfl⟩) ?_
  peel o_cs h_ocs
  have hocs : ∀ l : Fin d.BT, (o_cs.get (l, ())).toInt = posI d init i l.val := by
    rw [h_ocs]
    exact ocs_lane hd hpre hi hit (r := raw) (by exact hrawv)
))

/- The prologue of a packed batch with `int32` `cu_seqlens` and `chunk_indices`. -/
set_option hygiene false in
macro "pro_vi32" : tactic => `(tactic| (
  have hv : d.isVarlen = true := rfl
  have hidxok : d.idx = .i32 ∨ d.idx = .i64 := hd.idx_ok
  have hs : SeqFacts d init := seq_facts hd hpre hv
  have hg : g0 d = d.NT := by simp [g0, hv]
  have haxNT : ax0 d i < d.NT := by rw [← hg]; exact ax0_lt hi
  have hseqI_lt : seqI d init i < d.N := by simpa [nSeq, hv] using seqI_lt hd hpre hi
  have hseqI_le : seqI d init i ≤ d.N := le_of_lt hseqI_lt
  have hseqI_le1 : seqI d init i + 1 ≤ d.N := by omega
  have hci0 : 2 * ax0 d i < d.ci.len := by have h := hd.ci_len hv; omega
  have hci1 : 2 * ax0 d i + 1 < d.ci.len := by have h := hd.ci_len hv; omega
  have hcu0 : seqI d init i < d.cu.len := by have h := hd.cu_len hv; omega
  have hcu1 : seqI d init i + 1 < d.cu.len := by have h := hd.cu_len hv; omega
  obtain ⟨hchSeqN, hchBT⟩ := hs.ci_ok (ax0 d i) haxNT
  obtain ⟨vn, hvn_some, hvn0⟩ := hs.ci_some (2 * ax0 d i) (by omega)
  obtain ⟨vt, hvt_some, hvt0⟩ := hs.ci_some (2 * ax0 d i + 1) (by omega)
  obtain ⟨raw_n, hread_n, hval_n⟩ := exists_read_of_idxAt hvn_some
  obtain ⟨raw_t, hread_t, hval_t⟩ := exists_read_of_idxAt hvt_some
  have hchSeq : chSeq d init (ax0 d i) = vn.toNat := by
    simp only [chSeq, hvn_some, Option.getD_some]
  have hchChunk : chChunk d init (ax0 d i) = vt.toNat := by
    simp only [chChunk, hvt_some, Option.getD_some]
  have hseqvn : seqI d init i = vn.toNat := by rw [seqI_true hv]; exact hchSeq
  have hchunkvt : chunkI d init i = vt.toNat := by rw [chunkI_true hv]; exact hchChunk
  have hvn_lt : vn < 2 ^ 31 := by
    have h1 : (vn.toNat : Int) < (d.N : Int) := by
      have h1' : vn.toNat < d.N := by rw [← hchSeq]; exact hchSeqN
      exact_mod_cast h1'
    have hN : (d.N : Int) < 2 ^ 31 := by
      have hN' : d.N < 2 ^ 31 := hd.n_lt hv
      exact_mod_cast hN'
    have hEq : (vn.toNat : Int) = vn := Int.toNat_of_nonneg hvn0
    omega
  have hBTpos : 0 < d.BT := by obtain ⟨e, he⟩ := hd.bt_pow2; rw [he]; positivity
  have hseqLen_le : seqLen d init (chSeq d init (ax0 d i)) ≤ d.T := by
    have hmono : cuN d init (chSeq d init (ax0 d i) + 1) ≤ cuN d init d.N :=
      cuN_mono_le hs (by omega) le_rfl
    rw [hs.cu_last] at hmono
    calc seqLen d init (chSeq d init (ax0 d i))
        = cuN d init (chSeq d init (ax0 d i) + 1)
            - cuN d init (chSeq d init (ax0 d i)) := rfl
      _ ≤ cuN d init (chSeq d init (ax0 d i) + 1) := Nat.sub_le _ _
      _ ≤ d.T := hmono
  have hvt_lt : vt < 2 ^ 31 := by
    have h2 : vt.toNat * d.BT < seqLen d init (chSeq d init (ax0 d i)) := by
      rw [← hchunkvt, chunkI_true hv]
      exact hchBT
    have h3 : vt.toNat * d.BT < d.T := lt_of_lt_of_le h2 hseqLen_le
    have h4 : vt.toNat ≤ vt.toNat * d.BT := Nat.le_mul_of_pos_right _ hBTpos
    have h5 : vt.toNat < d.T := lt_of_le_of_lt h4 h3
    have h5' : (vt.toNat : Int) < (d.T : Int) := by exact_mod_cast h5
    have hT : (d.T : Int) < 2 ^ 31 := by exact_mod_cast hd.t_lt
    have hEq : (vt.toNat : Int) = vt := Int.toNat_of_nonneg hvt0
    omega
  obtain ⟨vb, hvb_some, hvb0⟩ := hs.cu_some (seqI d init i) hseqI_le
  obtain ⟨ve, hve_some, hve0⟩ := hs.cu_some (seqI d init i + 1) hseqI_le1
  obtain ⟨raw_b, hread_b, hval_b⟩ := exists_read_of_idxAt hvb_some
  obtain ⟨raw_e, hread_e, hval_e⟩ := exists_read_of_idxAt hve_some
  have hcu_vb : cuN d init (seqI d init i) = vb.toNat := by
    simp only [cuN, hvb_some, Option.getD_some]
  have hcu_ve : cuN d init (seqI d init i + 1) = ve.toNat := by
    simp only [cuN, hve_some, Option.getD_some]
  have hvb_le : (vb : Int) ≤ (d.T : Int) := by
    have hmono : cuN d init (seqI d init i) ≤ cuN d init d.N :=
      cuN_mono_le hs hseqI_le le_rfl
    rw [hs.cu_last] at hmono
    have h1 : vb.toNat ≤ d.T := by rw [← hcu_vb]; exact hmono
    have h1' : (vb.toNat : Int) ≤ (d.T : Int) := by exact_mod_cast h1
    have hEq : (vb.toNat : Int) = vb := Int.toNat_of_nonneg hvb0
    omega
  have hvb_lt : vb < 2 ^ 31 := by
    have hT : (d.T : Int) < 2 ^ 31 := by exact_mod_cast hd.t_lt
    omega
  have hve_lt : ve < 2 ^ 31 := by
    have hmono : cuN d init (seqI d init i + 1) ≤ cuN d init d.N :=
      cuN_mono_le hs hseqI_le1 le_rfl
    rw [hs.cu_last] at hmono
    have h1 : ve.toNat ≤ d.T := by rw [← hcu_ve]; exact hmono
    have h1' : (ve.toNat : Int) ≤ (d.T : Int) := by exact_mod_cast h1
    have hEq : (ve.toNat : Int) = ve := Int.toNat_of_nonneg hve0
    have hT : (d.T : Int) < 2 ^ 31 := by exact_mod_cast hd.t_lt
    omega
  have hvbve_nat : vb.toNat ≤ ve.toNat := by
    rw [← hcu_vb, ← hcu_ve]
    exact hs.cu_mono (seqI d init i) hseqI_lt
  have hbos_eq : bosI d init i = vb.toNat := by
    simp only [bosI, bosAt]
    rw [ite_eq_left hv]
    exact hcu_vb
  have hbos_le : bosI d init i ≤ d.T := by
    have h1 : vb.toNat ≤ d.T := by
      have hEq : (vb.toNat : Int) = vb := Int.toNat_of_nonneg hvb0
      omega
    omega
  have hlen_eq : lenI d init i = ve.toNat - vb.toNat := by
    simp only [lenI, lenAt]
    rw [ite_eq_left hv]
    simp only [seqLen, hcu_ve, hcu_vb]
  have hlenI : (lenI d init i : Int) = ve - vb := by
    rw [hlen_eq, Nat.cast_sub hvbve_nat, Int.toNat_of_nonneg hve0,
      Int.toNat_of_nonneg hvb0]
  have hn_addr : (d.ci.ptr 0 + (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64)
      * (IntV.ofInt 2 : I64)).addr
      = (d.ci.ptr ((2 * ax0 d i : Nat) : Int)).addr := ci_ptr1 d hd hi
  have ht_addr : (d.ci.ptr 0 + (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64)
      * (IntV.ofInt 2 : I64) + (IntV.ofInt 1 : I32)).addr
      = (d.ci.ptr ((2 * ax0 d i + 1 : Nat) : Int)).addr := ci_ptr2 d hd hi
  inl_have
  inl_have
  inl_have
  refine safe_load1 (v0 := raw_n) (by rw [hn_addr]; exact hread_n)
    (by rw [hn_addr]; exact ci_span_sub_R hv ⟨ax0 d i, 0, haxNT, by omega, by simp only [ciIdx]; omega⟩) ?_
  refine safe_convert (fun _ => ⟨_, ConvRel.iff_cast_i32_i32.mpr rfl⟩) ?_
  intro r4 hr4
  have hitem_n : r4.item = IntV.ofInt (idxVal d.idxD raw_n) := convRel_item_i32 hidxok (hr4 ())
  refine safe_load1 (v0 := raw_t) (by rw [ht_addr]; exact hread_t)
    (by rw [ht_addr]; exact ci_span_sub_R hv ⟨ax0 d i, 1, haxNT, by omega, by simp only [ciIdx]; omega⟩) ?_
  inl_have
  peel i_n h_in
  peel i_t h_it
  have hkn : i_n.toInt = (seqI d init i : Int) := by
    rw [h_in, hitem_n, hval_n, hseqvn, i32_ofInt_val hvn0 hvn_lt, Int.toNat_of_nonneg hvn0]
  have hkt : i_t.toInt = (chunkI d init i : Int) := by
    rw [h_it, IntV.toInt_cast (w := 32) (w' := 64) _ (by norm_num)]
    have h1 : raw_t.toInt = vt := hval_t
    rw [h1, hchunkvt, Int.toNat_of_nonneg hvt0]
  refine safe_load1 (v0 := raw_b) (by rw [cu_ptr1 d.cu hkn]; exact hread_b)
    (by rw [cu_ptr1 d.cu hkn]; exact cu_span_sub_R hv ⟨seqI d init i, by omega, rfl⟩) ?_
  inl_have
  refine safe_load1 (v0 := raw_e) (by rw [cu_ptr2 d.cu hkn]; exact hread_e)
    (by rw [cu_ptr2 d.cu hkn]; exact cu_span_sub_R hv ⟨seqI d init i + 1, by omega, rfl⟩) ?_
  inl_have
  peel bos h_bos
  peel eos h_eos
  peel T_n h_T
  peel x_h h_x
  peel y_h h_y
  have hkb : bos.toInt = (bosI d init i : Int) := by
    rw [h_bos, IntV.toInt_cast (w := 32) (w' := 64) _ (by norm_num)]
    have h1 : raw_b.toInt = vb := hval_b
    rw [h1, hbos_eq, Int.toNat_of_nonneg hvb0]
  have heos : eos.toInt = ve := by
    rw [h_eos, IntV.toInt_cast (w := 32) (w' := 64) _ (by norm_num)]
    have h1 : raw_e.toInt = ve := hval_e
    rw [h1]
  have hbos' : bos.toInt = vb := by rw [hkb, hbos_eq, Int.toNat_of_nonneg hvb0]
  have hit := hkt
  have hT : T_n.toInt = (lenI d init i : Int) := by
    rw [h_T, i64_sub_of heos hbos' (sfits64_of (by omega) (by omega)), hlenI]
  have hin := hkn
  have hx : x_h.addr = (d.x.ptr ((bosI d init i * d.H + ax2 d i) * d.D)).addr := by
    rw [h_x]; exact ptr_varlen d.x d hd hi hkb hbos_le
  have hy : y_h.addr = (d.y.ptr ((bosI d init i * d.H + ax2 d i) * d.D)).addr := by
    rw [h_y]; exact ptr_varlen d.y d hd hi hkb hbos_le
))

/- The prologue of a packed batch with `int64` `cu_seqlens` and `chunk_indices`. -/
set_option hygiene false in
macro "pro_vi64" : tactic => `(tactic| (
  have hv : d.isVarlen = true := rfl
  have hidxok : d.idx = .i32 ∨ d.idx = .i64 := hd.idx_ok
  have hs : SeqFacts d init := seq_facts hd hpre hv
  have hg : g0 d = d.NT := by simp [g0, hv]
  have haxNT : ax0 d i < d.NT := by rw [← hg]; exact ax0_lt hi
  have hseqI_lt : seqI d init i < d.N := by simpa [nSeq, hv] using seqI_lt hd hpre hi
  have hseqI_le : seqI d init i ≤ d.N := le_of_lt hseqI_lt
  have hseqI_le1 : seqI d init i + 1 ≤ d.N := by omega
  have hci0 : 2 * ax0 d i < d.ci.len := by have h := hd.ci_len hv; omega
  have hci1 : 2 * ax0 d i + 1 < d.ci.len := by have h := hd.ci_len hv; omega
  have hcu0 : seqI d init i < d.cu.len := by have h := hd.cu_len hv; omega
  have hcu1 : seqI d init i + 1 < d.cu.len := by have h := hd.cu_len hv; omega
  obtain ⟨hchSeqN, hchBT⟩ := hs.ci_ok (ax0 d i) haxNT
  obtain ⟨vn, hvn_some, hvn0⟩ := hs.ci_some (2 * ax0 d i) (by omega)
  obtain ⟨vt, hvt_some, hvt0⟩ := hs.ci_some (2 * ax0 d i + 1) (by omega)
  obtain ⟨raw_n, hread_n, hval_n⟩ := exists_read_of_idxAt hvn_some
  obtain ⟨raw_t, hread_t, hval_t⟩ := exists_read_of_idxAt hvt_some
  have hchSeq : chSeq d init (ax0 d i) = vn.toNat := by
    simp only [chSeq, hvn_some, Option.getD_some]
  have hchChunk : chChunk d init (ax0 d i) = vt.toNat := by
    simp only [chChunk, hvt_some, Option.getD_some]
  have hseqvn : seqI d init i = vn.toNat := by rw [seqI_true hv]; exact hchSeq
  have hchunkvt : chunkI d init i = vt.toNat := by rw [chunkI_true hv]; exact hchChunk
  have hvn_lt : vn < 2 ^ 31 := by
    have h1 : (vn.toNat : Int) < (d.N : Int) := by
      have h1' : vn.toNat < d.N := by rw [← hchSeq]; exact hchSeqN
      exact_mod_cast h1'
    have hN : (d.N : Int) < 2 ^ 31 := by
      have hN' : d.N < 2 ^ 31 := hd.n_lt hv
      exact_mod_cast hN'
    have hEq : (vn.toNat : Int) = vn := Int.toNat_of_nonneg hvn0
    omega
  have hBTpos : 0 < d.BT := by obtain ⟨e, he⟩ := hd.bt_pow2; rw [he]; positivity
  have hseqLen_le : seqLen d init (chSeq d init (ax0 d i)) ≤ d.T := by
    have hmono : cuN d init (chSeq d init (ax0 d i) + 1) ≤ cuN d init d.N :=
      cuN_mono_le hs (by omega) le_rfl
    rw [hs.cu_last] at hmono
    calc seqLen d init (chSeq d init (ax0 d i))
        = cuN d init (chSeq d init (ax0 d i) + 1)
            - cuN d init (chSeq d init (ax0 d i)) := rfl
      _ ≤ cuN d init (chSeq d init (ax0 d i) + 1) := Nat.sub_le _ _
      _ ≤ d.T := hmono
  have hvt_lt : vt < 2 ^ 31 := by
    have h2 : vt.toNat * d.BT < seqLen d init (chSeq d init (ax0 d i)) := by
      rw [← hchunkvt, chunkI_true hv]
      exact hchBT
    have h3 : vt.toNat * d.BT < d.T := lt_of_lt_of_le h2 hseqLen_le
    have h4 : vt.toNat ≤ vt.toNat * d.BT := Nat.le_mul_of_pos_right _ hBTpos
    have h5 : vt.toNat < d.T := lt_of_le_of_lt h4 h3
    have h5' : (vt.toNat : Int) < (d.T : Int) := by exact_mod_cast h5
    have hT : (d.T : Int) < 2 ^ 31 := by exact_mod_cast hd.t_lt
    have hEq : (vt.toNat : Int) = vt := Int.toNat_of_nonneg hvt0
    omega
  obtain ⟨vb, hvb_some, hvb0⟩ := hs.cu_some (seqI d init i) hseqI_le
  obtain ⟨ve, hve_some, hve0⟩ := hs.cu_some (seqI d init i + 1) hseqI_le1
  obtain ⟨raw_b, hread_b, hval_b⟩ := exists_read_of_idxAt hvb_some
  obtain ⟨raw_e, hread_e, hval_e⟩ := exists_read_of_idxAt hve_some
  have hcu_vb : cuN d init (seqI d init i) = vb.toNat := by
    simp only [cuN, hvb_some, Option.getD_some]
  have hcu_ve : cuN d init (seqI d init i + 1) = ve.toNat := by
    simp only [cuN, hve_some, Option.getD_some]
  have hvb_le : (vb : Int) ≤ (d.T : Int) := by
    have hmono : cuN d init (seqI d init i) ≤ cuN d init d.N :=
      cuN_mono_le hs hseqI_le le_rfl
    rw [hs.cu_last] at hmono
    have h1 : vb.toNat ≤ d.T := by rw [← hcu_vb]; exact hmono
    have h1' : (vb.toNat : Int) ≤ (d.T : Int) := by exact_mod_cast h1
    have hEq : (vb.toNat : Int) = vb := Int.toNat_of_nonneg hvb0
    omega
  have hvb_lt : vb < 2 ^ 31 := by
    have hT : (d.T : Int) < 2 ^ 31 := by exact_mod_cast hd.t_lt
    omega
  have hve_lt : ve < 2 ^ 31 := by
    have hmono : cuN d init (seqI d init i + 1) ≤ cuN d init d.N :=
      cuN_mono_le hs hseqI_le1 le_rfl
    rw [hs.cu_last] at hmono
    have h1 : ve.toNat ≤ d.T := by rw [← hcu_ve]; exact hmono
    have h1' : (ve.toNat : Int) ≤ (d.T : Int) := by exact_mod_cast h1
    have hEq : (ve.toNat : Int) = ve := Int.toNat_of_nonneg hve0
    have hT : (d.T : Int) < 2 ^ 31 := by exact_mod_cast hd.t_lt
    omega
  have hvbve_nat : vb.toNat ≤ ve.toNat := by
    rw [← hcu_vb, ← hcu_ve]
    exact hs.cu_mono (seqI d init i) hseqI_lt
  have hbos_eq : bosI d init i = vb.toNat := by
    simp only [bosI, bosAt]
    rw [ite_eq_left hv]
    exact hcu_vb
  have hbos_le : bosI d init i ≤ d.T := by
    have h1 : vb.toNat ≤ d.T := by
      have hEq : (vb.toNat : Int) = vb := Int.toNat_of_nonneg hvb0
      omega
    omega
  have hlen_eq : lenI d init i = ve.toNat - vb.toNat := by
    simp only [lenI, lenAt]
    rw [ite_eq_left hv]
    simp only [seqLen, hcu_ve, hcu_vb]
  have hlenI : (lenI d init i : Int) = ve - vb := by
    rw [hlen_eq, Nat.cast_sub hvbve_nat, Int.toNat_of_nonneg hve0,
      Int.toNat_of_nonneg hvb0]
  have hn_addr : (d.ci.ptr 0 + (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64)
      * (IntV.ofInt 2 : I64)).addr
      = (d.ci.ptr ((2 * ax0 d i : Nat) : Int)).addr := ci_ptr1 d hd hi
  have ht_addr : (d.ci.ptr 0 + (IntV.cast (IntV.ofNat (ax0 d i) : I32) : I64)
      * (IntV.ofInt 2 : I64) + (IntV.ofInt 1 : I32)).addr
      = (d.ci.ptr ((2 * ax0 d i + 1 : Nat) : Int)).addr := ci_ptr2 d hd hi
  inl_have
  inl_have
  inl_have
  refine safe_load1 (v0 := raw_n) (by rw [hn_addr]; exact hread_n)
    (by rw [hn_addr]; exact ci_span_sub_R hv ⟨ax0 d i, 0, haxNT, by omega, by simp only [ciIdx]; omega⟩) ?_
  have hitem_n : (IntV.cast raw_n : I32) = IntV.ofInt (idxVal d.idxD raw_n) :=
    convRel_i32_eq (P := P) hidxok (ConvRel.iff_cast_i64_i32.mpr rfl)
  inl_have
  refine safe_load1 (v0 := raw_t) (by rw [ht_addr]; exact hread_t)
    (by rw [ht_addr]; exact ci_span_sub_R hv ⟨ax0 d i, 1, haxNT, by omega, by simp only [ciIdx]; omega⟩) ?_
  refine safe_convert (fun _ => ⟨_, ConvRel.iff_cast_i64_i64.mpr rfl⟩) ?_
  intro r6 hr6
  have hitem_t : r6.item = IntV.ofInt (idxVal d.idxD raw_t) := convRel_item_i64 hidxok (hr6 ())
  peel i_n h_in
  peel i_t h_it
  have hkn : i_n.toInt = (seqI d init i : Int) := by
    rw [h_in, hitem_n, hval_n, hseqvn, i32_ofInt_val hvn0 hvn_lt, Int.toNat_of_nonneg hvn0]
  have hkt : i_t.toInt = (chunkI d init i : Int) := by
    rw [h_it, hitem_t, hval_t, hchunkvt, i64_ofInt_val hvt0 hvt_lt, Int.toNat_of_nonneg hvt0]
  refine safe_load1 (v0 := raw_b) (by rw [cu_ptr1 d.cu hkn]; exact hread_b)
    (by rw [cu_ptr1 d.cu hkn]; exact cu_span_sub_R hv ⟨seqI d init i, by omega, rfl⟩) ?_
  refine safe_convert (fun _ => ⟨_, ConvRel.iff_cast_i64_i64.mpr rfl⟩) ?_
  intro r8 hr8
  have hitem_b : r8.item = IntV.ofInt (idxVal d.idxD raw_b) := convRel_item_i64 hidxok (hr8 ())
  refine safe_load1 (v0 := raw_e) (by rw [cu_ptr2 d.cu hkn]; exact hread_e)
    (by rw [cu_ptr2 d.cu hkn]; exact cu_span_sub_R hv ⟨seqI d init i + 1, by omega, rfl⟩) ?_
  refine safe_convert (fun _ => ⟨_, ConvRel.iff_cast_i64_i64.mpr rfl⟩) ?_
  intro r10 hr10
  have hitem_e : r10.item = IntV.ofInt (idxVal d.idxD raw_e) := convRel_item_i64 hidxok (hr10 ())
  peel bos h_bos
  peel eos h_eos
  peel T_n h_T
  peel x_h h_x
  peel y_h h_y
  have hkb : bos.toInt = (bosI d init i : Int) := by
    rw [h_bos, hitem_b, hval_b, hbos_eq, i64_ofInt_val hvb0 hvb_lt, Int.toNat_of_nonneg hvb0]
  have heos : eos.toInt = ve := by
    rw [h_eos, hitem_e, hval_e, i64_ofInt_val hve0 hve_lt]
  have hbos' : bos.toInt = vb := by rw [hkb, hbos_eq, Int.toNat_of_nonneg hvb0]
  have hit := hkt
  have hT : T_n.toInt = (lenI d init i : Int) := by
    rw [h_T, i64_sub_of heos hbos' (sfits64_of (by omega) (by omega)), hlenI]
  have hin := hkn
  have hx : x_h.addr = (d.x.ptr ((bosI d init i * d.H + ax2 d i) * d.D)).addr := by
    rw [h_x]; exact ptr_varlen d.x d hd hi hkb hbos_le
  have hy : y_h.addr = (d.y.ptr ((bosI d init i * d.H + ax2 d i) * d.D)).addr := by
    rw [h_y]; exact ptr_varlen d.y d hd hi hkb hbos_le
))

set_option maxHeartbeats 0 in
/-- **One program.** Program `i` of the grid, run alone from `init`, is safe: it reads `R`, writes
`W`, and leaves `Q` there. -/
theorem safe_program (P : Platform) {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    {i : Nat} (hi : i < (launch d).size) :
    Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  have hidx0 := hd.idxD_dtype
  have hoffd0 := hd.offD_dtype
  simp only [model, Translated.Claims.RotaryVarlen.rotary_embedding_kernel]
  revert hd hpre hi hidx0 hoffd0
  obtain ⟨varlen, offT, interleaved, idxD, offD, B, T, H, D, R', TR, BT, BD, N, NT, off, x, cos, sin, y, cu, ci, offs⟩ := d
  intro hd hpre hi hidx0 hoffd0
  set d : Inst := { varlen := varlen, offT := offT, interleaved := interleaved, idxD := idxD, offD := offD, B := B, T := T, H := H, D := D, R := R', TR := TR, BT := BT, BD := BD, N := N, NT := NT, off := off, x := x, cos := cos, sin := sin, y := y, cu := cu, ci := ci, offs := offs } with hdd
  have hidx' : idxD = .i32 ∨ idxD = .i64 := hidx0
  have hoffd' : offD = .i32 ∨ offD = .i64 := hoffd0
  clear hidx0 hoffd0
  have hpid0 : tl.program_id ((launch d).ctx i) 0 = IntV.ofNat (ax0 d i) := by
    simp only [tl.program_id, ctx_pid0]
  have hpid1 : tl.program_id ((launch d).ctx i) 1 = IntV.ofNat (ax1 d i) := by
    simp only [tl.program_id, ctx_pid1]
  have hpid2 : tl.program_id ((launch d).ctx i) 2 = IntV.ofNat (ax2 d i) := by
    simp only [tl.program_id, ctx_pid2]
  rcases hidx' with rfl | rfl <;> rcases hoffd' with rfl | rfl <;> cases varlen <;> cases offT <;>
    cases interleaved
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp32
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp32
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i32_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i32_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp32
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i32_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i32_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp32
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp64
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp64
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_int_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i64_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i64_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp64
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i64_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i32_ptr_i64_interleaved, hpid0, hpid1, hpid2]
    pro_vi32
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp64
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp32
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i32_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp32
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i32_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i32_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp32
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i32_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i32_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp32
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_int_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_no_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp64
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_none_ptr_i64_interleaved, hpid0, hpid1, hpid2]
    pro_pad
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_pp64
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (IntV.ofNat d.off) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_int_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_int
      have hint : d.interleaved = true := rfl
      tail_i
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i64_no_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i64_no_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp64
      have hint : d.interleaved = false := rfl
      tail_ne
  · show Safe ((launch d).env P) (R d init i) (W d init i) (fun _ m => Q d init i m) init
      ((Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i64_interleaved (d.x.ptr 0) (d.cos.ptr 0) (d.sin.ptr 0) (d.y.ptr 0) (d.cu.ptr 0) (d.ci.ptr 0) (d.offs.ptr 0) (IntV.ofNat d.T) d.B d.H d.D d.R d.TR d.BT d.BD).body ((launch d).ctx i))
    simp (config := {zeta := false}) only [Translated.Claims.RotaryVarlen.gen_rotary_embedding_kernel_i64_ptr_i64_interleaved, hpid0, hpid1, hpid2]
    pro_vi64
    refine safe_if (fun hc => ?_) (fun hc => ?_)
    · early
    · off_vp64
      have hint : d.interleaved = true := rfl
      tail_i

end Claims.RotaryVarlen
