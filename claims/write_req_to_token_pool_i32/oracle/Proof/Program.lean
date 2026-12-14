import Proof.Copy
import Proof.Disj

/-!
# `write_req_to_token_pool_i32`: one program

Program `b` loads its four scalars, runs the prefix copy loop (generated `..._L77`), sums
`extend_lens[0 … b - 1]` (`..._L89`) and runs the copy loop of the new locations (`..._L93`). The
walk follows the translation of the kernel; the loops use `safe_copy_loop` with the trip lemmas
of `Proof.Trip`.
-/

namespace Claims.WriteReqToTokenPool

open TVA

/-! ## Footprint pieces and loads -/

theorem R_rpi (d : Inst) (init : Mem) (b : Nat) : d.req_pool_indices.elems {b} ⊆ R d init b :=
  fun z hz => by simp only [R, Set.mem_union]; tauto
theorem R_pp (d : Inst) (init : Mem) (b : Nat) : d.prefix_pointers.elems {b} ⊆ R d init b :=
  fun z hz => by simp only [R, Set.mem_union]; tauto
theorem R_pre (d : Inst) (init : Mem) (b : Nat) : d.prefix_lens.elems {b} ⊆ R d init b :=
  fun z hz => by simp only [R, Set.mem_union]; tauto
theorem R_seq (d : Inst) (init : Mem) (b : Nat) : d.seq_lens.elems {b} ⊆ R d init b :=
  fun z hz => by simp only [R, Set.mem_union]; tauto
theorem R_ext (d : Inst) (init : Mem) (b : Nat) : d.extend_lens.elems {i | i < b} ⊆ R d init b :=
  fun z hz => by simp only [R, Set.mem_union]; tauto
theorem R_prefix (d : Inst) (init : Mem) (b : Nat) :
    (d.prefixT b).elems (win 0 (pre d init b)) ⊆ R d init b :=
  fun z hz => by simp only [R, Set.mem_union]; tauto
theorem R_out (d : Inst) (init : Mem) (b : Nat) :
    d.out_cache_loc.elems (win (cumM d init b) (seq d init b - pre d init b)) ⊆ R d init b :=
  fun z hz => by simp only [R, Set.mem_union]; tauto

/-- `b.ptr 0 + k` is `b.ptr k`. -/
theorem ptr_zero_add {d : DType} {sg : Bool} {w : Nat} (b : Buf d) (k : IntV sg w) :
    (b.ptr 0 + k) = b.ptr k.toInt := by
  simp [Buf.ptr, Ptr.offset]

/-- A scalar load of element `i` of a valid buffer at `ptr 0 + i`. -/
theorem load_at {dt : DType} {b : Buf dt} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len)
    (hi31 : i < 2 ^ 31) :
    ∃ v, m.read dt (b.ptr 0 + (IntV.ofNat i : I32)).addr = some v ∧
      m.read dt (b.ptr (i : Int)).addr = some v := by
  obtain ⟨v, hv'⟩ := b.read_some hv hi
  refine ⟨v, ?_, hv'⟩
  rw [ptr_zero_add, IntV.I32.toInt_ofNat hi31]
  exact hv'

/-- The span of `ptr 0 + i` is that of element `i`. -/
theorem span_at {dt : DType} (b : Buf dt) {i : Nat} (hi31 : i < 2 ^ 31) :
    Mem.span dt (b.ptr 0 + (IntV.ofNat i : I32)).addr ⊆ b.elems {i} := by
  rw [ptr_zero_add, IntV.I32.toInt_ofNat hi31]
  exact b.span_sub_elems rfl

/-- An unsigned value `x` read back gives the pointer's address. -/
theorem bits_of_toInt {vq : U64} {x : Int} (h : vq.toInt = x) : ((vq.bits.toNat : Nat) : Int) = x := by
  simpa [IntV.toInt] using h

/-- The table's length is at most `2^62` (its bytes lie in `[0, 2^64)`). -/
theorem table_len_lt {d : Inst} {m : Mem} (hv : d.req_to_token.Valid m) :
    (d.req_to_token.len : Int) ≤ 2 ^ 62 := by
  obtain ⟨h0, h1, -, -⟩ := hv
  have : (DType.bytes .i32 : Int) = 4 := by simp [DType.bytes]
  rw [this] at h1
  linarith

/-! ## Facts from the generated conditions -/

theorem rpi_len {d : Inst} (hd : d.ok) {b : Nat} (hb : b < d.bs) : b < d.req_pool_indices.len := by
  have := hd.req_pool_indices_fits b hb; simpa [req_pool_indicesIdx] using this
theorem pp_len {d : Inst} (hd : d.ok) {b : Nat} (hb : b < d.bs) : b < d.prefix_pointers.len := by
  have := hd.prefix_pointers_fits b hb; simpa [prefix_pointersIdx] using this
theorem pre_len {d : Inst} (hd : d.ok) {b : Nat} (hb : b < d.bs) : b < d.prefix_lens.len := by
  have := hd.prefix_lens_fits b hb; simpa [prefix_lensIdx] using this
theorem seq_len {d : Inst} (hd : d.ok) {b : Nat} (hb : b < d.bs) : b < d.seq_lens.len := by
  have := hd.seq_lens_fits b hb; simpa [seq_lensIdx] using this
theorem ext_len {d : Inst} (hd : d.ok) {b : Nat} (hb : b < d.bs) : b < d.extend_lens.len := by
  have := hd.extend_lens_fits b hb; simpa [extend_lensIdx] using this

/-- The table's tensor lies in its storage. -/
theorem tbl_sub_bytes {d : Inst} (hd : d.ok) : tbl d ⊆ d.req_to_token.bytes :=
  d.req_to_token.elems_sub_bytes fun j ⟨i0, i1, h0, h1, he⟩ => by
    rw [he]; exact hd.req_to_token_fits i0 i1 h0 h1

/-- A window inside one row of the table lies in the table's storage. -/
theorem row_fits {d : Inst} (hd : d.ok) {r p L t0 : Int} (ht0 : t0 = r * (d.max_context_len : Int) + p)
    (hr : 0 < L → 0 ≤ r ∧ r < d.rows) (hp : 0 ≤ p) (hpL : p + L ≤ d.max_context_len) :
    ∀ o : Nat, (o : Int) < L → 0 ≤ t0 + o ∧ t0 + o < d.req_to_token.len := by
  intro o ho
  have hL : 0 < L := lt_of_le_of_lt (by positivity) ho
  obtain ⟨hr0, hr1⟩ := hr hL
  have h := hd.req_to_token_fits r.toNat (p.toNat + o) (by omega) (by omega)
  simp only [req_to_tokenIdx] at h
  have e1 : (r.toNat : Int) = r := Int.toNat_of_nonneg hr0
  have e2 : (p.toNat : Int) = p := Int.toNat_of_nonneg hp
  have h' : ((r.toNat * d.max_context_len + (p.toNat + o) : Nat) : Int) < d.req_to_token.len := by
    exact_mod_cast h
  push_cast at h'
  rw [e1, e2] at h'
  constructor
  · rw [ht0]; positivity
  · rw [ht0]; linarith

/-- `req_pool_indices[b] * max_context_len` in `int64`, for a request that writes. -/
theorem rowbase_toInt {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) {b : Nat}
    (hb : b < d.bs) (hpos : 0 < seq d init b) {vr : I64} (hr : vr.toInt = rpi d init b) :
    (vr * (IntV.ofNat d.max_context_len : I64)).toInt = rpi d init b * (d.max_context_len : Int) := by
  obtain ⟨hp0, hps, hsm, hrow⟩ := req_facts hpre hb
  obtain ⟨hr0, hr1⟩ := hrow hpos
  have hlen := table_len_lt (pre_table_valid hpre)
  have hm : (IntV.ofNat d.max_context_len : I64).toInt = (d.max_context_len : Int) :=
    IntV.I64.toInt_ofNat (by have := hd.mcl_le; omega)
  have hnn : 0 ≤ rpi d init b * (d.max_context_len : Int) := by positivity
  have hf := row_fits hd (r := rpi d init b) (p := 0) (L := 1) (t0 := rpi d init b * (d.max_context_len : Int) + 0)
    rfl (fun _ => ⟨hr0, hr1⟩) le_rfl (by omega) 0 (by norm_num)
  have : rpi d init b * (d.max_context_len : Int) < 2 ^ 62 := by
    have := hf.2; simp at this; linarith
  exact IntV.toInt_mul hr hm (IntV.I64.sfits (by linarith) (by linarith))

open Translated.Claims.WriteReqToTokenPool in
/-- **One program** of the grid is safe from `init`: it reads its request's entries, its prefix
and its window of `out_cache_loc`, writes its row's window of the table, and ends with `Q`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    (i : Fin (launch d).size) :
    Safe E (R d init (i : Nat)) (W d init (i : Nat)) (fun _ m => Q d init (i : Nat) m) init
      ((model d).body ((launch d).ctx i)) := by
  simp only [model, write_req_to_token_pool_triton, gen_write_req_to_token_pool_triton]
  simp only [tl.program_id, launch_pid]
  have hb : (i : Nat) < d.bs := lt_of_lt_of_eq i.isLt (launch_size d)
  generalize (i : Nat) = b at hb ⊢
  have hb31 : b < 2 ^ 31 := by have := hd.bs_le; omega
  obtain ⟨vr, hvr, hvr'⟩ := load_at (pre_rpi_valid hpre) (rpi_len hd hb) hb31
  refine safe_load1 hvr ((span_at _ hb31).trans (R_rpi d init b)) ?_
  obtain ⟨vp, hvp, hvp'⟩ := load_at (pre_pre_valid hpre) (pre_len hd hb) hb31
  refine safe_load1 hvp ((span_at _ hb31).trans (R_pre d init b)) ?_
  obtain ⟨vs, hvs, hvs'⟩ := load_at (pre_seq_valid hpre) (seq_len hd hb) hb31
  refine safe_load1 hvs ((span_at _ hb31).trans (R_seq d init b)) ?_
  obtain ⟨vq, hvq, hvq'⟩ := load_at (pre_pp_valid hpre) (pp_len hd hb) hb31
  refine safe_load1 hvq ((span_at _ hb31).trans (R_pp d init b)) ?_
  have hr : vr.toInt = rpi d init b := (valOf_of_read hvr').symm
  have hp : vp.toInt = pre d init b := (valOf_of_read hvp').symm
  have hs : vs.toInt = seq d init b := (valOf_of_read hvs').symm
  have hq : vq.toInt = uvalOf init d.prefix_pointers b := (uvalOf_of_read hvq').symm
  obtain ⟨hp0, hps, hsm, hrow⟩ := req_facts hpre hb
  have hmcl := hd.mcl_le
  have hcb := cum_bounds hpre
  have hlen62 := table_len_lt (pre_table_valid hpre)
  -- the table's window of the first loop, and of the second
  have hwin1 : d.req_to_token.elems (win (rpi d init b * (d.max_context_len : Int)) (pre d init b))
      ⊆ tbl d := d.req_to_token.elems_mono (by
    have := win_sub_elems (d := d) (r := rpi d init b) (p := 0) (L := pre d init b)
      (fun h => hrow (by linarith)) le_rfl (by linarith)
    simpa using this)
  have hwin2 : d.req_to_token.elems (win (rpi d init b * (d.max_context_len : Int) + pre d init b)
      (seq d init b - pre d init b)) ⊆ tbl d := d.req_to_token.elems_mono (by
    refine win_sub_elems (d := d) (r := rpi d init b) (p := pre d init b) (L := seq d init b - pre d init b)
      (fun h => hrow (by linarith)) hp0 (by linarith))
  have hsub : d.req_to_token.elems (win (rpi d init b * (d.max_context_len : Int)) (pre d init b)) ∪
      d.req_to_token.elems (win (rpi d init b * (d.max_context_len : Int) + pre d init b)
        (seq d init b - pre d init b)) ⊆ W d init b := by
    intro z hz
    rw [← Buf.elems_union] at hz
    have h := d.req_to_token.elems_mono (win_union_sub _ _ _ hp0 (by linarith)) hz
    simp only [W, rowElems]
    rwa [add_sub_cancel] at h
  have h511 : (IntV.ofInt 511 : I64).toInt = 511 := IntV.I64.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have h512 : (IntV.ofInt 512 : I64).toInt = 512 := IntV.I64.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hL1 : pre d init b ≤ 2 ^ 22 := by linarith
  have hp511 : (vp + IntV.ofInt 511 : I64).toInt = pre d init b + 511 :=
    IntV.toInt_add hp h511 (IntV.I64.sfits (by linarith) (by linarith))
  refine safe_idiv1 (by rw [hp511]; linarith) (by rw [h512]; norm_num) fun n hn => ?_
  have hn' : n.item.toInt = (pre d init b + 511) / 512 := by rw [hn, hp511, h512]
  refine Safe.mono (safe_copy_loop (d := d) (d.prefixT b) (s0 := 0)
    (t0 := rpi d init b * (d.max_context_len : Int)) hp0 hL1 hn' hwin1 ?_
    (d.req_to_token.elems_disjoint (win_disjoint_next _ _ (seq d init b - pre d init b)))
    (fun _ _ => rfl) (pre_table_valid hpre) ?_) (fun _ _ h => h) hsub
  · intro t i m₁ hi ht hfr1 hV
    have hpos : 0 < pre d init b := by
      have : (0 : Int) ≤ t := by positivity
      nlinarith
    obtain ⟨hpl, hbase, hpv⟩ := prefix_facts hd hpre hb hpos
    have hplen : d.plen b > 0 := by omega
    refine safe_trip_prefix (d.prefixT b) (bits_of_toInt (hq.trans hbase)) hp
      (rowbase_toInt hd hpre hb (by linarith) hr) hi hL1 ht ?_
      (row_fits hd (r := rpi d init b) (p := 0) (L := pre d init b) (by simp)
        (fun _ => hrow (by linarith)) le_rfl (by linarith))
      ((R_disj_tbl hd hpre hb).mono_right (R_prefix d init b)) hpv (R_prefix d init b)
      (tbl_sub_bytes hd) hfr1 hV
    intro o ho
    have := hd.prefixT_fits b o hb hplen (by omega)
    simp only [prefixTIdx] at this
    constructor
    · simp
    · simpa using this
  intro m' hC hF hV
  have hfr' : ∀ z, z ∉ tbl d → m' z = init z := fun z hz => hF z fun h => hz (hwin1 h)
  refine safe_convert (fun _ => ⟨_, rfl⟩) fun c0 hc0 => ?_
  have hc0' : c0.item.toInt = 0 := by
    have h := ConvRel.toInt_i32_i64 (hc0 ())
    rw [show c0.item = c0.get () from rfl, h]
    exact IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hlo : (IntV.ofInt 0 : I32).toInt = 0 := IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hst : (IntV.ofInt 1 : I32).toInt = 1 := IntV.I32.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hbv : (IntV.ofNat b : I32).toInt = b := IntV.I32.toInt_ofNat hb31
  have hN : tl.tripCount (IntV.ofInt 0 : I32).toInt (IntV.ofNat b : I32).toInt
      (IntV.ofInt 1 : I32).toInt = b := by
    simp only [tl.tripCount, hlo, hst, hbv]
    simp
  have hrange : tl.RangeOk (IntV.ofInt 0 : I32) (IntV.ofNat b : I32) (IntV.ofInt 1 : I32) := by
    have hir : IntV.maxInt true 32 = 2 ^ 31 - 1 := by norm_num [IntV.maxInt]
    refine ⟨by rw [hst]; norm_num, ?_, ?_, ?_⟩
    · rw [hbv, hst, hir]; have := hd.bs_le; omega
    · rw [hlo, hir]; norm_num
    · rw [hst, hir]; norm_num
  let I : Nat → I64 → Mem → Prop := fun t cs m => cs.toInt = cumM d init t ∧ m = m'
  rw [show d.req_to_token.elems (win (rpi d init b * (d.max_context_len : Int) + pre d init b)
      (seq d init b - pre d init b)) = iterW (fun _ => (∅ : Set Int))
        (tl.tripCount (IntV.ofInt 0 : I32).toInt (IntV.ofNat b : I32).toInt
          (IntV.ofInt 1 : I32).toInt) ∪
      d.req_to_token.elems (win (rpi d init b * (d.max_context_len : Int) + pre d init b)
        (seq d init b - pre d init b)) by simp]
  refine safe_forRange hrange I (fun _ => ∅) (by simp) (by simp) ⟨by
      rw [hc0']; simp [cumM], rfl⟩ ?_ ?_
  · intro t ht cs m₁ ⟨hcs, hm₁⟩
    subst hm₁
    rw [hN] at ht
    have ht31 : t < 2 ^ 31 := by omega
    have hi : (IntV.ofInt ((IntV.ofInt 0 : I32).toInt + (t : Int) * (IntV.ofInt 1 : I32).toInt) :
        I32) = (IntV.ofNat t : I32) := by
      apply IntV.toInt_inj.mp
      rw [hlo, hst, IntV.I32.toInt_ofNat ht31, IntV.I32.toInt_ofInt ⟨by omega, by omega⟩]
      ring
    rw [hi]
    simp only [gen_write_req_to_token_pool_triton_L89]
    have htl : t < d.extend_lens.len := ext_len hd (by omega)
    obtain ⟨ve, hve, hve'⟩ := load_at (pre_ext_valid hpre) htl ht31
    have hread : m₁.read .i64 (d.extend_lens.ptr 0 + (IntV.ofNat t : I32)).addr = some ve := by
      rw [ptr_zero_add, IntV.I32.toInt_ofNat ht31, ← hve']
      refine Mem.read_congr fun x hx => hfr' x fun hx' => ?_
      exact Set.disjoint_left.mp (R_disj_tbl hd hpre hb) hx'
        (R_ext d init b (d.extend_lens.span_sub_elems (S := {i | i < b}) (j := t) ht hx))
    refine safe_load1 hread ((span_at d.extend_lens ht31).trans
      ((d.extend_lens.elems_mono (fun j (hj : j ∈ ({t} : Set Nat)) => by
        rw [Set.mem_singleton_iff.mp hj]; exact ht)).trans (R_ext d init b))) ?_
    refine safe_ret ⟨?_, rfl⟩
    have he : ve.toInt = elen d init t := (valOf_of_read hve').symm
    obtain ⟨c0', c1'⟩ := hcb t (by omega)
    obtain ⟨e0, e1⟩ := ext_facts hpre (show t < d.bs by omega)
    have hsum : cumM d init (t + 1) = cumM d init t + elen d init t := Finset.sum_range_succ _ _
    rw [hsum]
    have h8 : (t : Int) ≤ 8192 := by have := hd.bs_le; omega
    exact IntV.toInt_add hcs he (IntV.I64.sfits (by linarith) (by nlinarith))
  · intro cs m₁ ⟨hcs, hm₁⟩
    subst hm₁
    rw [hN] at hcs
    obtain ⟨c0', c1'⟩ := hcb b (by omega)
    have hb8 : (b : Int) ≤ 8192 := by have := hd.bs_le; omega
    have hL : (vs - vp).toInt = seq d init b - pre d init b :=
      IntV.toInt_sub hs hp (IntV.I64.sfits (by linarith) (by linarith))
    have hL2 : seq d init b - pre d init b ≤ 2 ^ 22 := by linarith
    have hwinfo := window_facts hpre hb
    have hs511 : (vs - vp + IntV.ofInt 511 : I64).toInt = (seq d init b - pre d init b) + 511 :=
      IntV.toInt_add hL h511 (IntV.I64.sfits (by linarith) (by linarith))
    refine safe_idiv1 (by rw [hs511]; linarith) (by rw [h512]; norm_num) fun n2 hn2 => ?_
    have hn2' : n2.item.toInt = (seq d init b - pre d init b + 511) / 512 := by
      rw [hn2, hs511, h512]
    refine safe_last ?_
    refine Safe.mono (safe_copy_loop (d := d) d.out_cache_loc (s0 := cumM d init b)
      (t0 := rpi d init b * (d.max_context_len : Int) + pre d init b)
      (by linarith) hL2 hn2' hwin2 ?_ (Set.disjoint_empty _) hfr' hV (k := pure) ?_)
      (fun _ _ h => h) (by simp)
    · intro t i m₂ hi ht hfr1 hV2
      have hpos : 0 < seq d init b := by
        have : (0 : Int) ≤ t := by positivity
        nlinarith
      refine safe_trip_new (r0 := rpi d init b * (d.max_context_len : Int)) (p0 := pre d init b)
        hcs hL (rowbase_toInt hd hpre hb hpos hr) hp rfl hi hL2 ht ?_
        (row_fits hd (r := rpi d init b) (p := pre d init b) (L := seq d init b - pre d init b) rfl
          (fun _ => hrow hpos) hp0 (by linarith))
        ((R_disj_tbl hd hpre hb).mono_right (R_out d init b)) (pre_out_valid hpre) (R_out d init b)
        (tbl_sub_bytes hd) hfr1 hV2
      intro o ho
      have h0 : 0 ≤ cumM d init b + o := by positivity
      have hlt : (cumM d init b + o).toNat < d.nout := by omega
      have := hd.out_cache_loc_fits (cumM d init b + o).toNat hlt
      simp only [out_cache_locIdx] at this
      exact ⟨h0, by omega⟩
    · intro m'' hC2 hF2 hV2
      refine safe_ret ⟨fun o ho => ?_, hC2⟩
      obtain ⟨v, hv1, hv2⟩ := hC o ho
      refine ⟨v, hv1, ?_⟩
      rw [read_frame hF2 ?_]
      · exact hv2
      · rintro j ⟨o', -, hj⟩ hje
        have : (0 : Int) ≤ o' := by positivity
        rw [hj] at hje
        linarith

end Claims.WriteReqToTokenPool
