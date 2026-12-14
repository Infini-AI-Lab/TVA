import Proof.Program

/-!
# `write_req_to_token_pool_i32`: the programs' results give `Post`

Each written table element is in its program's write footprint, where the final memory agrees
with that program's memory; every other byte is written by no program and keeps its initial
value. The value functions of the generated `Post` are read off the memories (`pickI`, `pickI32`):
every element they are asked about is readable.
-/

namespace Claims.WriteReqToTokenPool

open TVA

/-- The `int64` value element `j` of `b` holds in `m` (`default` when absent). -/
def pickI (m : Mem) (b : Buf .i64) (j : Nat) : I64 := (m.read .i64 (b.ptr (j : Int)).addr).getD default

/-- The `int32` value element `j` of `b` holds in `m` (`default` when absent). -/
def pickI32 (m : Mem) (b : Buf .i32) (j : Nat) : I32 := (m.read .i32 (b.ptr (j : Int)).addr).getD default

theorem read_pick {m : Mem} {b : Buf .i64} {j : Nat} {v : I64}
    (h : m.read .i64 (b.ptr (j : Int)).addr = some v) : pickI m b j = v := by
  unfold pickI; rw [h]; rfl

theorem init_read_pick {b : Buf .i64} {m : Mem} (hv : b.Valid m) {i : Nat} (hi : i < b.len) :
    m.read .i64 (b.ptr (i : Int)).addr = some (pickI m b i) := by
  obtain ⟨v, h⟩ := b.read_some hv hi
  rw [read_pick h]; exact h

/-- The cast `int64 → int32` is the value modulo `2^32`. -/
theorem cast_toInt (v : I64) : (IntV.cast v : I32).toInt = Int.bmod v.toInt (2 ^ 32) := by
  rw [IntV.cast_eq_ofInt]
  simp only [IntV.toInt, IntV.ofInt, ite_true, BitVec.toInt_ofInt]

/-- A table element of a request's row window is in that program's write footprint. -/
theorem span_sub_W {d : Inst} {init : Mem} {b : Nat} {j : Nat} (hj0 : (j : Int) < seq d init b)
    (hr0 : 0 ≤ rpi d init b * (d.max_context_len : Int)) :
    Mem.span .i32 (d.req_to_token.ptr (rpi d init b * (d.max_context_len : Int) + j)).addr ⊆
      W d init b := by
  have e : rpi d init b * (d.max_context_len : Int) + j =
      (((rpi d init b * (d.max_context_len : Int) + j).toNat : Nat) : Int) :=
    (Int.toNat_of_nonneg (by positivity)).symm
  rw [e]
  refine d.req_to_token.span_sub_elems ⟨j, hj0, ?_⟩
  rw [← e]

/-- **The specification** from the programs' results. -/
theorem post_of {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init (i : Nat) m ∧
      ∀ x ∈ R d init (i : Nat) ∪ W d init (i : Nat), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d init (i : Nat)) → fin x = init x) :
    Post d init fin := by
  have hfin : ∀ b, b < d.bs → ∃ m, Q d init b m ∧ ∀ x ∈ W d init b, fin x = m x := by
    intro b hb
    obtain ⟨m, hQ, hag⟩ := hloc ⟨b, by rw [launch_size]; exact hb⟩
    exact ⟨m, hQ, fun x hx => hag x (Or.inr hx)⟩
  have hfr' : ∀ x, (∀ b, b < d.bs → x ∉ W d init b) → fin x = init x :=
    fun x hx => hfr x fun i => hx i (lt_of_lt_of_eq i.isLt (launch_size d))
  -- what the programs establish, about the final memory
  have key1 : ∀ b, b < d.bs → ∀ o : Nat, (o : Int) < pre d init b →
      ∃ v : I64, init.read .i64 ((d.prefixT b).ptr (o : Int)).addr = some v ∧
        fin.read .i32 (d.req_to_token.ptr (rpi d init b * (d.max_context_len : Int) + o)).addr =
          some (IntV.cast v) := by
    intro b hb o ho
    obtain ⟨hp0, hps, -, hrow⟩ := req_facts hpre hb
    obtain ⟨hr0, -⟩ := hrow (by linarith)
    obtain ⟨m, ⟨hQ1, -⟩, hag⟩ := hfin b hb
    obtain ⟨v, hv1, hv2⟩ := hQ1 o ho
    refine ⟨v, by simpa using hv1, ?_⟩
    rw [Mem.read_congr fun x hx => hag x (span_sub_W (by linarith) (by positivity) hx)]
    exact hv2
  have key2 : ∀ b, b < d.bs → ∀ j : Nat, pre d init b ≤ (j : Int) → (j : Int) < seq d init b →
      ∃ v : I64, init.read .i64 (d.out_cache_loc.ptr (cumM d init b + ((j : Int) - pre d init b))).addr =
          some v ∧
        fin.read .i32 (d.req_to_token.ptr (rpi d init b * (d.max_context_len : Int) + j)).addr =
          some (IntV.cast v) := by
    intro b hb j hj1 hj2
    obtain ⟨hp0, hps, -, hrow⟩ := req_facts hpre hb
    obtain ⟨hr0, -⟩ := hrow (by linarith)
    obtain ⟨m, -, hag⟩ := hfin b hb
    obtain ⟨m, ⟨-, hQ2⟩, hag⟩ := hfin b hb
    have ho : (((j : Int) - pre d init b).toNat : Int) = (j : Int) - pre d init b :=
      Int.toNat_of_nonneg (by linarith)
    obtain ⟨v, hv1, hv2⟩ := hQ2 ((j : Int) - pre d init b).toNat (by rw [ho]; linarith)
    rw [ho] at hv1 hv2
    refine ⟨v, hv1, ?_⟩
    rw [Mem.read_congr fun x hx => hag x (span_sub_W hj2 (by positivity) hx)]
    rw [show rpi d init b * (d.max_context_len : Int) + pre d init b + ((j : Int) - pre d init b) =
      rpi d init b * (d.max_context_len : Int) + j by ring] at hv2
    exact hv2
  -- every element of the table's tensor can be read in the final memory
  have tread : ∀ i0 i1, i0 < d.rows → i1 < d.max_context_len →
      ∃ v, fin.read .i32 (d.req_to_token.ptr (req_to_tokenIdx d i0 i1)).addr = some v := by
    intro i0 i1 h0 h1
    by_cases h : ∃ b, b < d.bs ∧ ∃ j : Nat, (j : Int) < seq d init b ∧
        ((req_to_tokenIdx d i0 i1 : Nat) : Int) = rpi d init b * (d.max_context_len : Int) + j
    · obtain ⟨b, hb, j, hj, he⟩ := h
      rw [he]
      by_cases hjp : (j : Int) < pre d init b
      · obtain ⟨v, -, hv⟩ := key1 b hb j hjp
        exact ⟨_, hv⟩
      · obtain ⟨v, -, hv⟩ := key2 b hb j (by linarith) hj
        exact ⟨_, hv⟩
    · obtain ⟨v, hv⟩ := d.req_to_token.read_some (pre_table_valid hpre) (hd.req_to_token_fits i0 i1 h0 h1)
      refine ⟨v, ?_⟩
      rw [← hv]
      refine Mem.read_congr fun x hx => hfr' x fun b hb hxW => ?_
      obtain ⟨e', ⟨o, ho, he'⟩, hx'⟩ := hxW
      have hne : ((e' : Nat) : Int) = ((req_to_tokenIdx d i0 i1 : Nat) : Int) := by
        by_contra hne
        exact Set.disjoint_left.mp (d.req_to_token.span_disjoint hne) hx' hx
      exact h ⟨b, hb, o, ho, by rw [← hne]; exact he'⟩
  -- the values read from the initial memory
  have hpl : ∀ b, b < d.bs → pre d init b = (pickI init d.prefix_lens b).toInt :=
    fun b hb => valOf_of_read (init_read_pick (pre_pre_valid hpre) (pre_len hd hb))
  have hsl : ∀ b, b < d.bs → seq d init b = (pickI init d.seq_lens b).toInt :=
    fun b hb => valOf_of_read (init_read_pick (pre_seq_valid hpre) (seq_len hd hb))
  have hrp : ∀ b, b < d.bs → rpi d init b = (pickI init d.req_pool_indices b).toInt :=
    fun b hb => valOf_of_read (init_read_pick (pre_rpi_valid hpre) (rpi_len hd hb))
  have hel : ∀ b, b < d.bs → elen d init b = (pickI init d.extend_lens b).toInt :=
    fun b hb => valOf_of_read (init_read_pick (pre_ext_valid hpre) (ext_len hd hb))
  refine ⟨fun i0 i1 => pickI32 fin d.req_to_token (req_to_tokenIdx d i0 i1),
    fun i => pickI init d.req_pool_indices i, fun i => pickI init d.prefix_lens i,
    fun i => pickI init d.seq_lens i, fun i => pickI init d.extend_lens i,
    fun i => pickI init d.out_cache_loc i, fun g i1 => pickI init (d.prefixT g) i1,
    ?_, fun i0 hi0 => init_read_pick (pre_rpi_valid hpre) (rpi_len hd hi0),
    fun i0 hi0 => init_read_pick (pre_pre_valid hpre) (pre_len hd hi0),
    fun i0 hi0 => init_read_pick (pre_seq_valid hpre) (seq_len hd hi0),
    fun i0 hi0 => init_read_pick (pre_ext_valid hpre) (ext_len hd hi0), ?_, ?_, ⟨?_, ?_⟩, ?_⟩
  · intro i0 i1 h0 h1
    obtain ⟨v, hv⟩ := tread i0 i1 h0 h1
    simp only [pickI32, hv, Option.getD_some]
  · intro i0 hi0
    have hn : i0 < d.out_cache_loc.len := by
      have := hd.out_cache_loc_fits i0 hi0
      simpa [out_cache_locIdx] using this
    exact init_read_pick (pre_out_valid hpre) hn
  · intro g i1 hg hpl' hi1
    unfold Pre at hpre
    obtain ⟨-, -, -, -, -, -, -, hpv, -⟩ := hpre
    have := hd.prefixT_fits g i1 hg hpl' hi1
    simp only [prefixTIdx] at this
    exact init_read_pick (hpv g hg hpl') this
  · -- prefix_part
    intro b hb j hj hlt
    rw [← hpl b hb] at hlt
    obtain ⟨hp0, hps, hsm, hrow⟩ := req_facts hpre hb
    obtain ⟨hr0, hr1⟩ := hrow (by linarith)
    obtain ⟨v, hv1, hv2⟩ := key1 b hb j hlt
    have hidx : ((req_to_tokenIdx d (Int.toNat (pickI init d.req_pool_indices b).toInt) j : Nat) : Int) =
        rpi d init b * (d.max_context_len : Int) + j := by
      rw [← hrp b hb]
      simp only [req_to_tokenIdx]
      push_cast
      rw [Int.toNat_of_nonneg hr0]
    simp only [pickI32]
    rw [hidx, hv2]
    simp only [Option.getD_some]
    have : pickI init (d.prefixT b) j = v := read_pick (by simpa using hv1)
    rw [this, cast_toInt]
  · -- new_part
    intro b hb j hj hlt1 hlt2
    rw [← hpl b hb] at hlt1
    rw [← hsl b hb] at hlt2
    obtain ⟨hp0, hps, hsm, hrow⟩ := req_facts hpre hb
    obtain ⟨hr0, hr1⟩ := hrow (by linarith)
    obtain ⟨v, hv1, hv2⟩ := key2 b hb j hlt1 hlt2
    have hidx : ((req_to_tokenIdx d (Int.toNat (pickI init d.req_pool_indices b).toInt) j : Nat) : Int) =
        rpi d init b * (d.max_context_len : Int) + j := by
      rw [← hrp b hb]
      simp only [req_to_tokenIdx]
      push_cast
      rw [Int.toNat_of_nonneg hr0]
    have hcum : cum d (fun i => pickI init d.extend_lens i) b = cumM d init b :=
      (cum_eq hel hb.le).symm
    have hc0 := (cum_bounds hpre b hb.le).1
    simp only [pickI32]
    rw [hidx, hv2]
    simp only [Option.getD_some]
    rw [hcum, ← hpl b hb]
    have hnn : 0 ≤ cumM d init b + ((j : Int) - pre d init b) := by linarith
    have : pickI init d.out_cache_loc (cumM d init b + ((j : Int) - pre d init b)).toNat = v :=
      read_pick (by rw [Int.toNat_of_nonneg hnn]; exact hv1)
    rw [this, cast_toInt]
  · -- frame
    intro z hz
    refine hfr' z fun b hb hzW => hz ?_
    refine d.req_to_token.elems_mono ?_ hzW
    rintro e ⟨o, ho, he⟩
    obtain ⟨hp0, hps, hsm, hrow⟩ := req_facts hpre hb
    obtain ⟨hr0, hr1⟩ := hrow (by have : (0 : Int) ≤ o := by positivity
                                  linarith)
    refine ⟨b, o, hb, by omega, by rw [← hsl b hb]; exact ho, ?_⟩
    have hidx : ((req_to_tokenIdx d (Int.toNat (pickI init d.req_pool_indices b).toInt) o : Nat) : Int) =
        rpi d init b * (d.max_context_len : Int) + o := by
      rw [← hrp b hb]
      simp only [req_to_tokenIdx]
      push_cast
      rw [Int.toNat_of_nonneg hr0]
    have : (e : Int) = ((req_to_tokenIdx d (Int.toNat (pickI init d.req_pool_indices b).toInt) o : Nat) : Int) := by
      rw [hidx]; exact he
    exact_mod_cast this

end Claims.WriteReqToTokenPool
