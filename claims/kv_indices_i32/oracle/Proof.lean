import Proof.Basic
import Proof.Trip
import Proof.Tail
import Proof.Disj1
import Proof.Disj2
import Proof.Post

/-!
# `kv_indices_i32`: `create_flashinfer_kv_indices_triton`

Program `b` serves request `b`: it reads its index entries and its window of `req_to_token`,
and writes its window of `kv_indices`. The proof has four steps:

1. `Proof.Trip`: one trip of the 512-wide copy loop is safe (`safe_trip`);
2. `Proof.Tail`: the loop and the trip count (`safe_tail`);
3. `safe_program_aux`: the generated program's scalar loads and conversions at each of the twelve signatures, then the tail;
4. `main`: by `correct_of_safe`, using `Proof.Disj1` and `Proof.Disj2` (footprints of distinct
   programs do not meet) and `Proof.Post` (the windows give `Post`).
-/

namespace Claims.KvIndices

open TVA

/-! ## One program -/

set_option linter.unusedSimpArgs false

set_option hygiene false in
macro "tac_true" : tactic => `(tactic| (
    have hi31 : b < 2 ^ 31 := by have := hd.grid_x; omega
    have hlen : b < d.req_pool_indices.len := by have := rplen hd; omega
    have hkl : b < d.kv_indptr.len := by have := plen hd; omega
    have hHS : d.hasStart = true := rfl
    simp only [hctx]
    obtain ⟨v0, hv0⟩ := Buf.read_some d.req_pool_indices (pre_rp hpre) hlen
    refine safe_load1 (v0 := v0) ?_ ?_ ?_
    · rw [Buf.ptr_zero_add_int d.req_pool_indices (IntV.I32.toInt_ofNat hi31)]
      exact hv0
    · intro x hx
      rw [Buf.ptr_zero_add_int d.req_pool_indices (IntV.I32.toInt_ofNat hi31)] at hx
      simp only [R]
      exact Or.inl (Or.inl (Or.inl (Or.inl ⟨b, rfl, hx⟩)))
    refine safe_convert (d := d.dP) (d' := .i64) (x := Tensor.scalar v0) ?_ ?_
    · intro u
      simpa only [Tensor.scalar] using exists_convRel_i64 hd.dP_dtype E.P v0
    · intro r hr
      have hp : r.item.toInt = rpiI d init b := by
        have h := hr ()
        have hv : r.item.toInt = ivOf v0 := by
          simpa only [Tensor.scalar, Tensor.item] using convRel_i64_ivOf hd.dP_dtype h
        rw [hv]
        simp only [rpiI, rpi, Buf.val_of_read hv0, dPInt_eq]
      obtain ⟨v1, hv1⟩ := Buf.read_some d.kv_indptr (pre_kp hpre) hkl
      refine safe_load1 (v0 := v1) ?_ ?_ ?_
      · rw [Buf.ptr_zero_add_int d.kv_indptr (IntV.I32.toInt_ofNat hi31)]
        exact hv1
      · intro x hx
        rw [Buf.ptr_zero_add_int d.kv_indptr (IntV.I32.toInt_ofNat hi31)] at hx
        simp only [R]
        exact Or.inl (Or.inl (Or.inl (Or.inr ⟨b, rfl, hx⟩)))
      have hoff : v1.toInt = indI d init b := by
        simp only [indI, ind, Buf.val_of_read hv1]
      have hstart : (d.kv_start_idx.ptr 0).addr ≠ 0 := by
        simpa only [Buf.ptr, Int.zero_mul, Int.add_zero] using hd.start_nz hHS
      rw [ite_eq_left hstart]
      have hsl : b < d.kv_start_idx.len := by have := stlen hd hHS; omega
      have hvs : d.kv_start_idx.Valid init := (pre_st hpre) hHS
      obtain ⟨v2, hv2⟩ := Buf.read_some d.kv_start_idx hvs hsl
      simp only [Prog.bind_eq]
      rw [Prog.bind_assoc]
      refine safe_load1 (v0 := v2) ?_ ?_ ?_
      · rw [Buf.ptr_zero_add_int d.kv_start_idx (IntV.I32.toInt_ofNat hi31)]
        exact hv2
      · intro z hz
        rw [Buf.ptr_zero_add_int d.kv_start_idx (IntV.I32.toInt_ofNat hi31)] at hz
        simp only [R, hHS]
        exact Or.inl (Or.inr ⟨b, rfl, hz⟩)
      rw [Prog.bind_assoc]
      refine safe_convert (d := d.dS) (d' := .i32) (x := Tensor.scalar v2) ?_ ?_
      · intro u
        simpa only [Tensor.scalar] using exists_convRel_i32 hd.dS_dtype E.P v2
      · intro c hc
        obtain ⟨-, -, hi0, hi1, -⟩ := req_ok hd hpre hb
        have hsidx : sidxI d init b = ivOf v2 := by
          simp only [sidxI, sidx, Buf.val_of_read hv2, hHS, dSInt_eq, ↓reduceIte]
        have hfit : IntV.SFits 32 (ivOf v2) := by
          rw [← hsidx]
          exact IntV.I32.sfits (by linarith) hi1
        have hx : c.item.toInt = sidxI d init b := by
          have h := hc ()
          have hv : c.item.toInt = ivOf v2 := by
            simpa only [Tensor.scalar, Tensor.item] using convRel_i32_ivOf hd.dS_dtype h hfit
          rw [hv, hsidx]
        exact safe_tail hd hpre E b hb r.item c.item c.item v1 rfl hp hx hoff

  ))

set_option hygiene false in
macro "tac_false" : tactic => `(tactic| (
    have hi31 : b < 2 ^ 31 := by have := hd.grid_x; omega
    have hlen : b < d.req_pool_indices.len := by have := rplen hd; omega
    have hkl : b < d.kv_indptr.len := by have := plen hd; omega
    simp only [hctx]
    obtain ⟨v0, hv0⟩ := Buf.read_some d.req_pool_indices (pre_rp hpre) hlen
    refine safe_load1 (v0 := v0) ?_ ?_ ?_
    · rw [Buf.ptr_zero_add_int d.req_pool_indices (IntV.I32.toInt_ofNat hi31)]
      exact hv0
    · intro x hx
      rw [Buf.ptr_zero_add_int d.req_pool_indices (IntV.I32.toInt_ofNat hi31)] at hx
      simp only [R]
      exact Or.inl (Or.inl (Or.inl (Or.inl ⟨b, rfl, hx⟩)))
    refine safe_convert (d := d.dP) (d' := .i64) (x := Tensor.scalar v0) ?_ ?_
    · intro u
      simpa only [Tensor.scalar] using exists_convRel_i64 hd.dP_dtype E.P v0
    · intro r hr
      have hp : r.item.toInt = rpiI d init b := by
        have h := hr ()
        have hv : r.item.toInt = ivOf v0 := by
          simpa only [Tensor.scalar, Tensor.item] using convRel_i64_ivOf hd.dP_dtype h
        rw [hv]
        simp only [rpiI, rpi, Buf.val_of_read hv0, dPInt_eq]
      obtain ⟨v1, hv1⟩ := Buf.read_some d.kv_indptr (pre_kp hpre) hkl
      refine safe_load1 (v0 := v1) ?_ ?_ ?_
      · rw [Buf.ptr_zero_add_int d.kv_indptr (IntV.I32.toInt_ofNat hi31)]
        exact hv1
      · intro x hx
        rw [Buf.ptr_zero_add_int d.kv_indptr (IntV.I32.toInt_ofNat hi31)] at hx
        simp only [R]
        exact Or.inl (Or.inl (Or.inl (Or.inr ⟨b, rfl, hx⟩)))
      have hoff : v1.toInt = indI d init b := by
        simp only [indI, ind, Buf.val_of_read hv1]
      have hHS' : d.hasStart = false := rfl
      have hs0 : sidxI d init b = 0 := by
        simp only [sidxI, sidx, hHS', Bool.false_eq_true, ↓reduceIte]
      have hx : (IntV.ofInt 0 : I32).toInt = sidxI d init b := by
        rw [IntV.toInt_ofInt (w := 32) (by norm_num) (IntV.I32.sfits (by norm_num) (by norm_num)), hs0]
      exact safe_tail hd hpre E b hb r.item (IntV.ofInt 0) (IntV.ofInt 0) v1 rfl hp hx hoff

  ))

/-- **One program** of the grid (program `b`, any context `ctx` whose `program_id(0)` is `b`) is safe from
`init`: it reads its request's index entries and table window, writes its window of `kv_indices`,
and ends with `Q`. The program is the generated one: `model`, the dispatcher
`create_flashinfer_kv_indices_triton` and the signature's `gen_kv_indices_<sig>`, unfolded at
each of the twelve covered signatures (`tac_true`: with a `kv_start_idx`; `tac_false`: without);
the loop is `tailProg`, the generated text from line 120 on. -/
theorem safe_program_aux {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    (b : Nat) (hb : b < d.bs) (ctx : Ctx) (hctx : ctx.pid 0 = b) :
    Safe E (R d init b) (W d init b) (fun _ m => Q d init b m) init
      ((model d).body ctx) := by
  obtain ⟨mcl,bs,dP,dL,hs,dS,tl_,kt,ml,r2t,rpb,slb,kvp,ksb,kvi⟩ := d
  have hP : dP = .i64 ∨ dP = .i32 := hd.dP_dtype
  have hL : dL = .i64 ∨ dL = .i32 := hd.dL_dtype
  have hS : dS = .i64 ∨ dS = .i32 := hd.dS_dtype
  rcases hP with rfl | rfl
  · rcases hL with rfl | rfl
    · cases hs
      · have hS0 : dS = .i32 := hd.ds_none (by simp)
        subst hS0
        simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
        set d : Inst := { max_context_len := mcl, bs := bs, dP := .i64, dL := .i64, hasStart := false, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
        tac_false
      · rcases hS with rfl | rfl
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i64, dL := .i64, hasStart := true, dS := .i64, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i64, dL := .i64, hasStart := true, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true
    · cases hs
      · have hS0 : dS = .i32 := hd.ds_none (by simp)
        subst hS0
        simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
        set d : Inst := { max_context_len := mcl, bs := bs, dP := .i64, dL := .i32, hasStart := false, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
        tac_false
      · rcases hS with rfl | rfl
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i64, dL := .i32, hasStart := true, dS := .i64, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i64, dL := .i32, hasStart := true, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true
  · rcases hL with rfl | rfl
    · cases hs
      · have hS0 : dS = .i32 := hd.ds_none (by simp)
        subst hS0
        simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
        set d : Inst := { max_context_len := mcl, bs := bs, dP := .i32, dL := .i64, hasStart := false, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
        tac_false
      · rcases hS with rfl | rfl
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i32, dL := .i64, hasStart := true, dS := .i64, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i32, dL := .i64, hasStart := true, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true
    · cases hs
      · have hS0 : dS = .i32 := hd.ds_none (by simp)
        subst hS0
        simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
        set d : Inst := { max_context_len := mcl, bs := bs, dP := .i32, dL := .i32, hasStart := false, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
        tac_false
      · rcases hS with rfl | rfl
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i32, dL := .i32, hasStart := true, dS := .i64, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true
        · simp only [model, Translated.Claims.KvIndices.create_flashinfer_kv_indices_triton, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i32_i64_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i32_none, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i32, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_i64, Translated.Claims.KvIndices.gen_create_flashinfer_kv_indices_triton_i64_i64_none, tl.program_id, ↓reduceIte, ite_true, Bool.false_eq_true]
          set d : Inst := { max_context_len := mcl, bs := bs, dP := .i32, dL := .i32, hasStart := true, dS := .i32, table_len := tl_, kv_total := kt, maxLen := ml, req_to_token := r2t, req_pool_indices := rpb, seq_lens := slb, kv_indptr := kvp, kv_start_idx := ksb, kv_indices := kvi : Inst } with hdd
          tac_true

/-! ## The claim -/

/-- **The claim.** Each program is safe on its own window (`safe_program_aux`), the footprints are
disjoint, and the programs' results give `Post`; the model is the generated program. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun i => R d init (i : Nat)) (fun i => W d init (i : Nat))
    (fun i m => Q d init (i : Nat) m) (launch_valid hd)
    (fun i => safe_program_aux hd hpre _ (i : Nat)
      (lt_of_lt_of_eq i.isLt (launch_size d)) _ (Launch.ctx_grid1_pid0_fin i))
    (fun i j hij => W_disj_aux hd hpre hij) (fun i => R_disj_W_aux hd hpre i)
    (fun fin hloc hfr => post_of_aux hd hpre hloc hfr)

end Claims.KvIndices
