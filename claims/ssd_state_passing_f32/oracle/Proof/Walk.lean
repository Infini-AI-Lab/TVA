import Claim
import TVA.Proof
import Proof.Loop

/-!
# One program: the loads and stores before the loop

Program `(pm, h)` of the grid first loads the initial states (zeros without), stores them into
slot `0` of `out`, and runs the loop. This file computes the lanes' pointers from the program ids
and walks those lines of the model's program, so that `safe_program_I` / `safe_program_N` give the
program's `Safe`.
-/
namespace Claims.SsdStatePassing

open TVA Classical

/-- A program id below `2^31` is its own `int32` value. -/
theorem program_id_toInt {c : Ctx} {a : Fin 3} {n : Nat} (hc : c.pid a = n) (hn : n < 2 ^ 31) :
    (tl.program_id c a).toInt = (n : Int) := by
  unfold tl.program_id
  rw [hc]
  exact IntV.I32.toInt_ofNat hn

/-- The lanes of `pid_m * 1024 + tl.arange(0, 1024)` of program `pm`. -/
theorem offsM_lane {d : Inst} (hd : d.ok) {c : Ctx} {pm : Nat} (hc0 : c.pid 0 = pm)
    (hpm : pm * BL < d.dim) (k : Fin 1024) :
    (((bc (tl.program_id c 0 * IntV.ofInt 1024) : Tensor [1024] I32) + tl.arange 0 1024).get1 k).toInt =
      ((pm * 1024 + k : Nat) : Int) := by
  have hdl := hd.dim_lt
  rw [BL_eq] at hpm
  have hp : pm * 1024 + 1024 ≤ 2 ^ 31 := by omega
  have hpid : (tl.program_id c 0).toInt = (pm : Int) :=
    program_id_toInt hc0 (by omega)
  have hstart : (tl.program_id c 0 * IntV.ofInt 1024 : I32).toInt = ((pm * 1024 : Nat) : Int) := by
    have h1024 : (IntV.ofInt 1024 : I32).toInt = ((1024 : Nat) : Int) := by
      have := IntV.I32.toInt_ofInt (x := 1024) ⟨by norm_num, by norm_num⟩
      simpa using this
    exact IntV.I32.mul_nat hpid h1024 (by omega)
  exact IntV.I32.toInt_sadd_arange hstart hp k

set_option maxRecDepth 8000 in
/-- The lanes of a pointer block `(b.ptr 0 + X) + offs * bc s` with `s = 1`. -/
theorem ptr_lane1 {dt : DType} (b : Buf dt) {X : I32} {x : Nat} (hX : X.toInt = x)
    {offs : Tensor [BL - 0] I32} {pm : Nat}
    (hoff : ∀ k : Fin BL, (offs.get1 k).toInt = ((pm * BL + k : Nat) : Int))
    (hb : pm * BL + BL < 2 ^ 31) {s : I32} (hs : s.toInt = ((1 : Nat) : Int)) (k : Fin BL) :
    (((b.ptr 0 + X) + offs * (bc s : Tensor [BL - 0] I32)).get1 k) =
      b.ptr ((x + (pm * BL + k) : Nat) : Int) := by
  have hk := k.isLt
  have h1 : (offs.get1 k * s).toInt = (((pm * BL + k) * 1 : Nat) : Int) :=
    IntV.I32.mul_nat (hoff k) hs (by omega)
  show ((b.ptr 0 + X).offset (offs.get1 k * s).toInt) = _
  rw [h1, Ptr.add_int, hX, Buf.ptr_offset, Buf.ptr_offset]
  congr 1
  push_cast
  ring

/-- A block of the grid starts below `dim`. -/
theorem block_lt {d : Inst} (hd : d.ok) {pm : Nat} (hpm : pm < gx d) : pm * BL < d.dim := by
  have h := chunk_pos hd
  unfold gx at hpm
  rw [BL_eq] at *
  have h1 := (Nat.le_div_iff_mul_le (by norm_num : 0 < 1024)).mp (show pm + 1 ≤ (d.dim + 1024 - 1) / 1024 by omega)
  omega

/-- A block's lanes are `int32` values. -/
theorem block_fits {d : Inst} (hd : d.ok) {pm : Nat} (hpm : pm * BL < d.dim) :
    pm * BL + BL < 2 ^ 31 := by
  have := hd.dim_lt
  have h2 : BL = 1024 := BL_eq
  omega

/-- The head offset `h · dim` is an `int32` value. -/
theorem h_dim_lt {d : Inst} (hd : d.ok) {h : Nat} (hh : h < d.nheads) : h * d.dim < 2 ^ 31 := by
  have h1 := hd.st_lt
  have h2 := nchunks_pos hd
  have h3 : (h + 1) * d.dim ≤ d.nheads * d.dim := Nat.mul_le_mul_right _ hh
  have h4 : d.nheads * d.dim ≤ d.nchunks * (d.nheads * d.dim) := Nat.le_mul_of_pos_left _ h2
  rw [Nat.succ_mul] at h3
  omega

/-- `dim` is an `int32` value. -/
theorem dim_lt31 {d : Inst} (hd : d.ok) : d.dim < 2 ^ 31 := by have := hd.dim_lt; omega

/-- `pid_b · A + pid_h · B` for `pid_b = 0`, `pid_h = h`. -/
theorem batch_head {c : Ctx} {h : Nat} (hc1 : c.pid 1 = 0) (hc2 : c.pid 2 = h)
    {A B : I32} {a b : Nat} (hA : A.toInt = a) (hB : B.toInt = b) (hh : h < 2 ^ 31)
    (hlt : h * b < 2 ^ 31) :
    (tl.program_id c 1 * A + tl.program_id c 2 * B).toInt = ((h * b : Nat) : Int) := by
  have e1 : (tl.program_id c 1).toInt = ((0 : Nat) : Int) := program_id_toInt hc1 (by norm_num)
  have e2 : (tl.program_id c 2).toInt = (h : Int) := program_id_toInt hc2 hh
  have m1 : (tl.program_id c 1 * A).toInt = ((0 * a : Nat) : Int) :=
    IntV.I32.mul_nat e1 hA (by simp)
  have m2 : (tl.program_id c 2 * B).toInt = ((h * b : Nat) : Int) :=
    IntV.I32.mul_nat e2 hB hlt
  rw [IntV.I32.add_nat m1 m2 (by simpa using hlt)]
  simp

/-- `pid_h · B` for `pid_h = h`. -/
theorem head_only {c : Ctx} {h : Nat} (hc2 : c.pid 2 = h) {B : I32} {b : Nat} (hB : B.toInt = b)
    (hh : h < 2 ^ 31) (hlt : h * b < 2 ^ 31) :
    (tl.program_id c 2 * B).toInt = ((h * b : Nat) : Int) :=
  IntV.I32.mul_nat (program_id_toInt hc2 hh) hB hlt

/-- The `seq_idx` pointer is the start of the buffer. -/
theorem seq_ptr_eq {d : Inst} (hd : d.ok) {c : Ctx} (hc1 : c.pid 1 = 0) :
    d.seq_idx.ptr 0 + tl.program_id c 1 * IntV.ofNat d.seqlen = d.seq_idx.ptr 0 := by
  have e1 : (tl.program_id c 1).toInt = ((0 : Nat) : Int) := program_id_toInt hc1 (by norm_num)
  have m1 : (tl.program_id c 1 * IntV.ofNat d.seqlen : I32).toInt = ((0 * d.seqlen : Nat) : Int) :=
    IntV.I32.mul_nat e1 (IntV.I32.toInt_ofNat (seqlen_lt hd)) (by simp)
  rw [Ptr.add_int, m1, Buf.ptr_offset]
  simp

/-- The elements the first store writes are slot `0`. -/
theorem laneSet_sub_slot0 {d : Inst} {h pm : Nat} (hn0 : 0 < d.nchunks) :
    d.out.elems (laneSet (fun m => stIdx d 0 h m) pm d.dim) ⊆ slotW d h pm 0 := by
  rw [slotW_out hn0]
  refine d.out.elems_mono ?_
  rintro j ⟨k, hk, rfl⟩
  exact ⟨pm * BL + k, ⟨by omega, by have := k.isLt; omega, hk⟩, rfl⟩

/-- The slots after the first are outside the store into slot `0`. -/
theorem iterW_sub {d : Inst} (hd : d.ok) {h pm : Nat} (hh : h < d.nheads) (hn0 : 0 < d.nchunks) :
    iterW (fun t => slotW d h pm (t + 1)) d.nchunks ⊆
      Wp d h pm \ d.out.elems (laneSet (fun m => stIdx d 0 h m) pm d.dim) := by
  rintro x ⟨t, ht, hx⟩
  refine ⟨⟨t + 1, by omega, hx⟩, fun hxo => ?_⟩
  exact Set.disjoint_left.mp (slotW_disjoint hd hh (by omega) (by omega) (by omega))
    hx (laneSet_sub_slot0 hn0 hxo)

/-- The lanes of a pointer block moved on by a scalar. -/
theorem ptr_lane2 {dt : DType} (b : Buf dt) {X : I32} {x : Nat} (hX : X.toInt = x)
    {offs : Tensor [BL - 0] I32} {pm : Nat}
    (hoff : ∀ k : Fin BL, (offs.get1 k).toInt = ((pm * BL + k : Nat) : Int))
    (hb : pm * BL + BL < 2 ^ 31) {s : I32} (hs : s.toInt = ((1 : Nat) : Int))
    {s2 : I32} {n2 : Nat} (hs2 : s2.toInt = n2) (k : Fin BL) :
    ((((b.ptr 0 + X) + offs * (bc s : Tensor [BL - 0] I32)) + (bc s2 : Tensor [BL - 0] I32)).get1 k) =
      b.ptr ((x + (pm * BL + k) + n2 : Nat) : Int) := by
  rw [get1_map_add, ptr_lane1 b hX hoff hb hs k, hs2, Buf.ptr_offset]
  congr 1

/-- The `dA_cumsum` pointer is the last entry of chunk `0` of head `h`. -/
theorem dA_ptr_eq {d : Inst} (hd : d.ok) {c : Ctx} {h : Nat} (hc1 : c.pid 1 = 0)
    (hc2 : c.pid 2 = h) (hh : h < d.nheads) :
    d.dA.ptr 0 + ((tl.program_id c 1 * IntV.ofNat (d.nheads * (d.nchunks * d.chunk)) +
        tl.program_id c 2 * IntV.ofNat (d.nchunks * d.chunk)) +
      (IntV.ofNat d.chunk - IntV.ofInt 1) * IntV.ofInt 1) = d.dA.ptr (dAIdx d h 0 (d.chunk - 1) : Int) := by
  have hdA := hd.dA_lt
  have hch := chunk_pos hd
  have h3 : (h + 1) * (d.nchunks * d.chunk) ≤ d.nheads * (d.nchunks * d.chunk) :=
    Nat.mul_le_mul_right _ hh
  have h4 : d.chunk ≤ d.nchunks * d.chunk := Nat.le_mul_of_pos_left _ (nchunks_pos hd)
  rw [Nat.succ_mul] at h3
  have hlt : h * (d.nchunks * d.chunk) < 2 ^ 31 := by omega
  have hh31 : h < 2 ^ 31 := by have := hd.heads_lt; omega
  have a1 := batch_head hc1 hc2 (IntV.I32.toInt_ofNat hdA) (IntV.I32.toInt_ofNat (by omega : d.nchunks * d.chunk < 2 ^ 31)) hh31 hlt
  have c1 : ((IntV.ofNat d.chunk : I32) - IntV.ofInt 1).toInt = ((d.chunk - 1 : Nat) : Int) :=
    IntV.I32.sub_nat (IntV.I32.toInt_ofNat (chunk_lt hd)) toInt_one (by omega) (chunk_lt hd)
  have c2 : (((IntV.ofNat d.chunk : I32) - IntV.ofInt 1) * IntV.ofInt 1 : I32).toInt =
      (((d.chunk - 1) * 1 : Nat) : Int) := IntV.I32.mul_nat c1 toInt_one (by have := chunk_lt hd; omega)
  rw [Ptr.add_int, IntV.I32.add_nat a1 c2 (by omega), Buf.ptr_offset]
  congr 1
  unfold dAIdx
  push_cast
  ring

/-- The batch and head offset of a pointer into a `(nchunks, nheads, dim)` tensor. -/
theorem st_head {d : Inst} (hd : d.ok) {c : Ctx} {h : Nat} (hc1 : c.pid 1 = 0) (hc2 : c.pid 2 = h)
    (hh : h < d.nheads) :
    (tl.program_id c 1 * IntV.ofNat (d.nchunks * (d.nheads * d.dim)) +
      tl.program_id c 2 * IntV.ofNat d.dim).toInt = ((h * d.dim : Nat) : Int) :=
  batch_head hc1 hc2 (IntV.I32.toInt_ofNat hd.st_lt) (IntV.I32.toInt_ofNat (dim_lt31 hd))
    (by have := hd.heads_lt; omega) (h_dim_lt hd hh)

/-- The batch and head offset of a pointer into `final_states`. -/
theorem fin_head {d : Inst} (hd : d.ok) {c : Ctx} {h : Nat} (hc1 : c.pid 1 = 0) (hc2 : c.pid 2 = h)
    (hh : h < d.nheads) :
    (tl.program_id c 1 * IntV.ofNat (d.nheads * d.dim) +
      tl.program_id c 2 * IntV.ofNat d.dim).toInt = ((h * d.dim : Nat) : Int) :=
  batch_head hc1 hc2 (IntV.I32.toInt_ofNat (sSc_lt hd)) (IntV.I32.toInt_ofNat (dim_lt31 hd))
    (by have := hd.heads_lt; omega) (h_dim_lt hd hh)

/-- The head offset of a pointer into `initial_states`. -/
theorem in_head {d : Inst} (hd : d.ok) {c : Ctx} {h : Nat} (hc2 : c.pid 2 = h)
    (hh : h < d.nheads) :
    (tl.program_id c 2 * IntV.ofNat d.dim).toInt = ((h * d.dim : Nat) : Int) :=
  head_only hc2 (IntV.I32.toInt_ofNat (dim_lt31 hd)) (by have := hd.heads_lt; omega) (h_dim_lt hd hh)

theorem toInt_one_nat : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := toInt_one

/-- **A program with initial states** is safe: it reads only inputs, writes only its slots, and
every slot ends done. -/
theorem safe_program_I {d : Inst} (hd : d.ok) {P : Platform} (hP : Device P) {init : Mem}
    (hpre : Pre d init) (hinit : d.hasInit = true) {pm h : Nat} (hpm : pm < gx d)
    (hh : h < d.nheads) {c : Ctx} (hc0 : c.pid 0 = pm) (hc1 : c.pid 1 = 0) (hc2 : c.pid 2 = h) :
    Safe ((launch d).env P) (Rin d) (Wp d h pm) (fun _ m' => Done d init pm h d.nchunks m') init
      ((model d).body c) := by
  have hpmd := block_lt hd hpm
  have hoff := offsM_lane hd hc0 hpmd
  have hb := block_fits hd hpmd
  have hdim31 := dim_lt31 hd
  have hmask := mask_lane'' (pm := pm) hdim31 hoff
  have hn0 : 0 < d.nchunks := nchunks_pos hd
  have hnreq : 0 < d.nreq := hd.nreq_pos
  have hs1 : (IntV.ofNat 1 : I32).toInt = ((1 : Nat) : Int) := toInt_ofNat1
  have hs1' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := toInt_one
  have hh31 : h < 2 ^ 31 := by have := hd.heads_lt; omega
  obtain ⟨hvs, hvd, hvi, hvq, hvc, hvo0, hvf0, seqf, cof, hseqr, hcor, hass⟩ := hpre
  have hpre' : Pre d init := ⟨hvs, hvd, hvi, hvq, hvc, hvo0, hvf0, seqf, cof, hseqr, hcor, hass⟩
  simp only [model, Translated.Claims.SsdStatePassing._state_passing_fwd_kernel, hinit, ite_true,
    Translated.Claims.SsdStatePassing.gen__state_passing_fwd_kernel_some]
  refine safe_load_buf d.initst (g := fun i : Idx [BL - 0] => inIdx d 0 h (pm * BL + (i.1 : Nat)))
    (en := fun i : Idx [BL - 0] => decide (pm * BL + (i.1 : Nat) < d.dim))
    (addrs_lane d.initst (g := fun k : Fin BL => inIdx d 0 h (pm * BL + k)) hmask ?hp) ?hin (hvi hinit) ?hR fun st0 hst0 hoth => ?_
  case hp =>
    intro k
    refine (ptr_lane1 d.initst (x := h * d.dim) (in_head hd hc2 hh) hoff hb hs1 k).trans ?_
    congr 1
    unfold inIdx
    push_cast
    ring
  case hin =>
    intro i hi
    exact hd.initst_fits hinit 0 h _ hnreq hh (of_decide_eq_true hi)
  case hR =>
    refine sub_Rin_initst hinit ?_
    rintro j ⟨i, hi, rfl⟩
    exact mem_initstElems hnreq hh (of_decide_eq_true hi)
  have hW0 : d.out.elems (laneSet (fun m => stIdx d 0 h m) pm d.dim) ⊆ Wp d h pm :=
    (laneSet_sub_slot0 hn0).trans (fun x hx => ⟨0, by omega, hx⟩)
  refine safe_store_lanes d.out (fun m => stIdx d 0 h m) (n := d.dim) (pm := pm) ?_ ?_ hmask ?hop hvo0 hW0
    fun m' hread hframe hpres => ?_
  case hop =>
    intro k
    refine (ptr_lane1 d.out (x := h * d.dim) (st_head hd hc1 hc2 hh) hoff hb hs1' k).trans ?_
    congr 1
    unfold stIdx
    push_cast
    ring
  · intro k k' hk hk' e
    exact Fin.ext (by have := (stIdx_inj hh hh hk hk' e).2.2; omega)
  · intro k hk
    exact lt_of_lt_of_le (stIdx_lt hn0 hh hk) hd.out_len
  have hagree : ∀ x ∈ Rin d, m' x = init x := fun x hx =>
    hframe x (fun hxo => Set.disjoint_left.mp (slotW_disjoint_Rin hd hh (le_refl 0 |>.trans (by omega)))
      ((laneSet_sub_slot0 hn0) hxo) hx)
  refine (safe_loop_I hd hP hpre' hinit hh hoff (seq_ptr_eq hd hc1) rfl ?_ ?_ (m := m') ?_).mono
    (fun _ _ hq => hq) (iterW_sub hd hh hn0)
  · intro k
    refine (ptr_lane1 d.initst (x := h * d.dim) (in_head hd hc2 hh) hoff hb hs1 k).trans ?_
    congr 1
    unfold inIdx
    push_cast
    ring
  · intro k
    refine (ptr_lane1 d.finalst (x := h * d.dim) (fin_head hd hc1 hc2 hh) hoff hb hs1' k).trans ?_
    congr 1
    try (unfold finIdx; push_cast; ring)
  refine ⟨hagree, hpres, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k hk hV
    have hr := hst0 (k, ()) (decide_eq_true hk)
    obtain ⟨hf, hv⟩ := init_read hV hinit hnreq hh hk hr
    obtain ⟨hok1, hok2⟩ := ok_of_vals hV hh hk hnreq (show 0 ≤ d.nchunks by omega)
    refine ⟨hf, hok1, hok2, ?_⟩
    have hv' : (st0.get1 k).toReal = startV d (vI init d) 0 h (pm * BL + k) := hv
    rw [sRef_zero, tol_zero, ← hv', sub_self, abs_zero]
  · intro k
    refine (ptr_lane1 d.states (x := h * d.dim) (st_head hd hc1 hc2 hh) hoff hb hs1' k).trans ?_
    congr 1
    unfold stIdx
    push_cast
    ring
  · exact dA_ptr_eq hd hc1 hc2 hh
  · intro k
    refine (ptr_lane2 d.out (x := h * d.dim) (st_head hd hc1 hc2 hh) hoff hb hs1' (sSc_toInt hd) k).trans ?_
    congr 1
    unfold stIdx sSc
    push_cast
    ring
  · show (IntV.ofInt 0 : I32).toInt = _
    rw [toInt_zero]
    simp [prevReq]
  · show (IntV.ofInt 0 : I32).toInt = _
    rw [toInt_zero]
    simp [prevReq, pc_zero]
  · refine ⟨fun m hm => ?_, fun c' hc1' hc2' => absurd hc2' (by omega)⟩
    obtain ⟨hm1, hm2, hm3⟩ := hm
    have hk : m - pm * BL < BL := by omega
    have hk' : m - pm * BL < 1024 := hk
    have hmk : pm * BL + (m - pm * BL) = m := by omega
    refine ⟨st0.get1 ⟨m - pm * BL, hk'⟩, ?_, ?_⟩
    · unfold slotRead
      rw [ite_eq_left hn0]
      have h1 : m'.read .f32 (d.out.ptr (stIdx d 0 h (pm * BL + (m - pm * BL)) : Int)).addr =
          some (st0.get1 ⟨m - pm * BL, hk'⟩) :=
        hread ⟨m - pm * BL, hk⟩ (by show pm * BL + (m - pm * BL) < d.dim; omega)
      rwa [hmk] at h1
    · rw [ite_eq_left hinit]
      refine ⟨st0.get1 ⟨m - pm * BL, hk'⟩, ?_, FloatV.NaNEq.refl _⟩
      have h1 : init.read .f32 (d.initst.ptr (inIdx d 0 h (pm * BL + (m - pm * BL)) : Int)).addr =
          some (st0.get1 ⟨m - pm * BL, hk'⟩) :=
        hst0 (⟨m - pm * BL, hk⟩, ()) (decide_eq_true (by show pm * BL + (m - pm * BL) < d.dim; omega))
      rwa [hmk] at h1

/-- **A program without initial states** is safe. -/
theorem safe_program_N {d : Inst} (hd : d.ok) {P : Platform} (hP : Device P) {init : Mem}
    (hpre : Pre d init) (hnoinit : d.hasInit = false) {pm h : Nat} (hpm : pm < gx d)
    (hh : h < d.nheads) {c : Ctx} (hc0 : c.pid 0 = pm) (hc1 : c.pid 1 = 0) (hc2 : c.pid 2 = h) :
    Safe ((launch d).env P) (Rin d) (Wp d h pm) (fun _ m' => Done d init pm h d.nchunks m') init
      ((model d).body c) := by
  have hpmd := block_lt hd hpm
  have hoff := offsM_lane hd hc0 hpmd
  have hb := block_fits hd hpmd
  have hdim31 := dim_lt31 hd
  have hmask := mask_lane'' (pm := pm) hdim31 hoff
  have hn0 : 0 < d.nchunks := nchunks_pos hd
  have hnreq : 0 < d.nreq := hd.nreq_pos
  have hs1' : (IntV.ofInt 1 : I32).toInt = ((1 : Nat) : Int) := toInt_one
  have hnone : ¬ (d.hasInit = true) := by simp [hnoinit]
  have hvo0 := hpre.2.2.2.2.2.1
  have hW0 : d.out.elems (laneSet (fun m => stIdx d 0 h m) pm d.dim) ⊆ Wp d h pm :=
    (laneSet_sub_slot0 hn0).trans (fun x hx => ⟨0, by omega, hx⟩)
  simp only [model, Translated.Claims.SsdStatePassing._state_passing_fwd_kernel, hnone, ite_false,
    Translated.Claims.SsdStatePassing.gen__state_passing_fwd_kernel_none]
  refine safe_store_lanes d.out (fun m => stIdx d 0 h m) (n := d.dim) (pm := pm) ?_ ?_ hmask ?hop hvo0 hW0
    fun m' hread hframe hpres => ?_
  case hop =>
    intro k
    refine (ptr_lane1 d.out (x := h * d.dim) (st_head hd hc1 hc2 hh) hoff hb hs1' k).trans ?_
    congr 1
    unfold stIdx
    push_cast
    ring
  · intro k k' hk hk' e
    exact Fin.ext (by have := (stIdx_inj hh hh hk hk' e).2.2; omega)
  · intro k hk
    exact lt_of_lt_of_le (stIdx_lt hn0 hh hk) hd.out_len
  have hagree : ∀ x ∈ Rin d, m' x = init x := fun x hx =>
    hframe x (fun hxo => Set.disjoint_left.mp (slotW_disjoint_Rin hd hh (le_refl 0 |>.trans (by omega)))
      ((laneSet_sub_slot0 hn0) hxo) hx)
  refine (safe_loop_N hd hP hpre hnoinit hh hoff (seq_ptr_eq hd hc1) ?_ (m := m') ?_).mono
    (fun _ _ hq => hq) (iterW_sub hd hh hn0)
  · intro k
    refine (ptr_lane1 d.finalst (x := h * d.dim) (fin_head hd hc1 hc2 hh) hoff hb hs1' k).trans ?_
    congr 1
    try (unfold finIdx; push_cast; ring)
  refine ⟨hagree, hpres, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro k hk
    change SlotOk init d h (pm * BL + k) 0 (FloatV.ofPat 0 : F32)
    intro hV
    have hzf : (FloatV.ofPat 0 : F32).isFinite = true := FloatV.isFinite_ofPat_zero Format.binary32_regular
    obtain ⟨hok1, hok2⟩ := ok_of_vals hV hh hk hnreq (show 0 ≤ d.nchunks by omega)
    refine ⟨hzf, hok1, hok2, ?_⟩
    rw [sRef_zero, tol_zero]
    simp [startV, hnoinit]
  · intro k
    refine (ptr_lane1 d.states (x := h * d.dim) (st_head hd hc1 hc2 hh) hoff hb hs1' k).trans ?_
    congr 1
    unfold stIdx
    push_cast
    ring
  · exact dA_ptr_eq hd hc1 hc2 hh
  · intro k
    refine (ptr_lane2 d.out (x := h * d.dim) (st_head hd hc1 hc2 hh) hoff hb hs1' (sSc_toInt hd) k).trans ?_
    congr 1
    unfold stIdx sSc
    push_cast
    ring
  · show (IntV.ofInt 0 : I32).toInt = _
    rw [toInt_zero]
    simp [prevReq]
  · refine ⟨fun m hm => ?_, fun c' hc1' hc2' => absurd hc2' (by omega)⟩
    obtain ⟨hm1, hm2, hm3⟩ := hm
    have hk : m - pm * BL < BL := by omega
    have hk' : m - pm * BL < 1024 := hk
    have hmk : pm * BL + (m - pm * BL) = m := by omega
    refine ⟨(tl.zeros [1024] .f32).get1 ⟨m - pm * BL, hk'⟩, ?_, ?_⟩
    · unfold slotRead
      rw [ite_eq_left hn0]
      have h1 : m'.read .f32 (d.out.ptr (stIdx d 0 h (pm * BL + (m - pm * BL)) : Int)).addr =
          some ((tl.zeros [1024] .f32).get1 ⟨m - pm * BL, hk'⟩) :=
        hread ⟨m - pm * BL, hk⟩ (by show pm * BL + (m - pm * BL) < d.dim; omega)
      rwa [hmk] at h1
    · rw [ite_eq_right (by simp [hnoinit])]
      rfl

end Claims.SsdStatePassing
