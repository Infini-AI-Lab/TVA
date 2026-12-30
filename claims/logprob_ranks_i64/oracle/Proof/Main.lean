import Proof.Trip

/-!
# The claim

Program `r` reads its token id and its row of logits and writes element `r` of the output. This
file walks the body (the two conversions, the two scalar loads, the loop by `safe_forRange` with
the invariant `n = cnt d r t`, the conversion and the store), then puts the programs together with
`correct_of_safe`.
-/

namespace Claims.LogprobRanks

open TVA

/-- The body of the program with program id `pid`, written as binds. -/
def bodyP (d : Inst) (pid : I32) : Prog Unit :=
  tl.convert .i32 .i64 (Tensor.scalar pid) >>= fun r1 =>
  tl.convert .i32 .i64 (Tensor.scalar (IntV.ofNat d.stride : I32)) >>= fun r2 =>
  tl.load1 (d.tok.ptr 0 + r1.item) >>= fun token_id =>
  tl.load1 ((d.logits.ptr 0 + r1.item * r2.item) + token_id) >>= fun x =>
  tl.forRange (0 : I32) (IntV.ofNat d.V) (IntV.ofNat d.BLOCK : I32) (0 : I32)
    (tripBody d (d.logits.ptr 0 + r1.item * r2.item) x) >>= fun n =>
  tl.convert .i32 .i64 (Tensor.scalar n) >>= fun r3 =>
  tl.store1 (d.out.ptr 0 + r1.item) r3.item

/-- The model of record's body is `bodyP`: on each of the three covered dtypes, the translation's kernel
(`gen__ranks_kernel_<dt>`) and `bodyP` are the same program. -/
theorem body_eq (d : Inst) (hd : d.ok) (c : Ctx) : (model d).body c = bodyP d (tl.program_id c 0) := by
  obtain ⟨dt, B, V, stride, BLOCK, logits, tok, out⟩ := d
  have h := hd.dt_dtype
  simp only at h
  rcases h with rfl | rfl | rfl <;> rfl

/-- Program `i` of the launch has program id `i`. -/
theorem pid_eq (d : Inst) (i : Nat) (hi : i < d.B) :
    tl.program_id ((launch d).ctx i) 0 = (IntV.ofNat i : I32) := by
  simp [tl.program_id, Launch.ctx, launch, Launch.grid1, Nat.mod_eq_of_lt hi]

/-- The launch is valid. -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  Launch.valid_grid1 hd.grid_x hd.blocks

/-- The loop's bounds are within `tl.RangeOk`, and it runs `numTrips d` times. -/
theorem range_ok {d : Inst} (hd : d.ok) :
    tl.RangeOk (0 : I32) (IntV.ofNat d.V) (IntV.ofNat d.BLOCK : I32) ∧
    tl.tripCount (0 : I32).toInt (IntV.ofNat d.V : I32).toInt (IntV.ofNat d.BLOCK : I32).toInt
      = numTrips d := by
  have hB := blk_pos hd
  have h2 := hd.V_blk
  have h3 := (blocks_facts hd).2
  have hV : (IntV.ofNat d.V : I32).toInt = (d.V : Int) := IntV.I32.toInt_ofNat (by omega)
  have hBv : (IntV.ofNat d.BLOCK : I32).toInt = (d.BLOCK : Int) :=
    IntV.I32.toInt_ofNat (by have := (blocks_facts hd).2; omega)
  refine ⟨?_, ?_⟩
  · refine ⟨?_, ?_, ?_, ?_⟩
    · rw [hBv]; exact_mod_cast hB
    · rw [hV, hBv, intRange_32]; omega
    · rw [toInt_zero_i32, intRange_32]; norm_num
    · rw [hBv, intRange_32]; omega
  · unfold tl.tripCount
    rw [toInt_zero_i32, hV, hBv, numTrips]
    rw [show (d.V : Int) - 0 + d.BLOCK - 1 = ((d.V + d.BLOCK - 1 : Nat) : Int) by omega]
    rw [← Int.natCast_ediv, Int.toNat_natCast]

/-- **One program** (row `r`) is safe: it reads the row's token id and logits, writes element
`r` of the output, and ends with the rank there. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hvl : d.logits.Valid init)
    (hvt : d.tok.Valid init) (hvo : d.out.Valid init) (vs : Vals d) (hL : d.logits.Holds init vs.L)
    (hT : ∀ i0, i0 < d.B → init.read .i64 (d.tok.ptr (tokIdx d i0)).addr = some (vs.T i0))
    (hA : ∀ r, r < d.B → 0 ≤ (vs.T r).toInt ∧ (vs.T r).toInt < d.V) (E : Env)
    {r : Nat} (hr : r < d.B) :
    Safe E (Rp d r) (Wp d r) (fun _ m => Qp vs init r m) init (bodyP d (IntV.ofNat r)) := by
  unfold bodyP
  have hr31 : r < 2 ^ 31 := lt_trans hr hd.grid_x
  refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun r1 hr1 => ?_
  have h1 : r1.item.toInt = (r : Int) :=
    (ConvRel.toInt_i32_i64 (hr1 ())).trans (IntV.I32.toInt_ofNat hr31)
  refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun r2 hr2 => ?_
  have h2 : r2.item.toInt = (d.stride : Int) :=
    (ConvRel.toInt_i32_i64 (hr2 ())).trans (IntV.I32.toInt_ofNat hd.stride_int32)
  -- the token id
  have hpt : d.tok.ptr 0 + r1.item = d.tok.ptr (r : Int) := by
    rw [Ptr.add_int, Buf.ptr_offset, h1, Int.zero_add]
  rw [hpt]
  refine safe_load1_buf d.tok (lt_of_lt_of_le hr (tok_len hd)) hvt
    (fun z hz => Or.inl (Buf.span_sub_elems d.tok (S := {r}) (j := r) rfl hz)) fun tk htk => ?_
  have htk' : tk = vs.T r := by
    have : init.read .i64 (d.tok.ptr (r : Int)).addr = some (vs.T r) := hT r hr
    rw [this] at htk
    exact (Option.some.inj htk).symm
  subst htk'
  obtain ⟨ht0, htV⟩ := hA r hr
  have htok : (vs.T r).toInt = (tokOf vs r : Int) := by
    rw [tokOf, Int.toNat_of_nonneg ht0]
  -- the row pointer and the token's logit
  have hmul : (r1.item * r2.item).toInt = ((r * d.stride : Nat) : Int) := by
    have := IntV.I64.mul_nat h1 h2 (by
      have : r * d.stride < 2 ^ 31 * 2 ^ 31 := Nat.mul_lt_mul'' hr31 hd.stride_int32
      omega)
    simpa using this
  have hrow : d.logits.ptr 0 + r1.item * r2.item = d.logits.ptr ((r * d.stride : Nat) : Int) := by
    rw [Ptr.add_int, Buf.ptr_offset, hmul, Int.zero_add]
  rw [hrow]
  have htV' : tokOf vs r < d.V := by
    have : (tokOf vs r : Int) < d.V := htok ▸ htV
    exact_mod_cast this
  have hlen : r * d.stride + d.V ≤ d.logits.len := by
    have := hd.logits_fits r (d.V - 1) hr (by omega)
    simp only [logitsIdx] at this
    omega
  have hpx : d.logits.ptr ((r * d.stride : Nat) : Int) + vs.T r =
      d.logits.ptr ((r * d.stride + tokOf vs r : Nat) : Int) := by
    rw [Ptr.add_int, Buf.ptr_offset, htok]
    push_cast; ring_nf
  rw [hpx]
  refine safe_load1_buf d.logits (by omega) hvl
    (fun z hz => Or.inr (Buf.span_sub_elems d.logits (S := rowSet d r) (j := r * d.stride + tokOf vs r)
      ⟨tokOf vs r, htV', rfl⟩ hz)) fun x hx => ?_
  have hx' : x = xOf vs r := by
    have := hL (r * d.stride + tokOf vs r) (by omega)
    rw [this] at hx
    exact (Option.some.inj hx).symm
  subst hx'
  -- the loop
  obtain ⟨hrange, htrips⟩ := range_ok hd
  have hloop : Safe E (Rp d r)
      (iterW (fun _ => ∅) (tl.tripCount (0 : I32).toInt (IntV.ofNat d.V : I32).toInt
        (IntV.ofNat d.BLOCK : I32).toInt) ∪ Wp d r) (fun _ m => Qp vs init r m) init
      (tl.forRange (0 : I32) (IntV.ofNat d.V) (IntV.ofNat d.BLOCK : I32) (0 : I32)
        (tripBody d (d.logits.ptr ((r * d.stride : Nat) : Int)) (xOf vs r)) >>= fun n =>
        tl.convert .i32 .i64 (Tensor.scalar n) >>= fun r3 =>
        tl.store1 (d.out.ptr 0 + r1.item) r3.item) := by
    have h0 : init = init ∧ (0 : I32).toInt = (cnt vs r 0 : Int) :=
      ⟨rfl, by rw [toInt_zero_i32, cnt_zero]; rfl⟩
    refine safe_forRange (I := fun t n m => m = init ∧ n.toInt = (cnt vs r t : Int))
      (Wt := fun _ => ∅) (Wk := Wp d r) hrange ?_ ?_ h0 ?_ ?_
    · intro t u _ _; exact Set.empty_disjoint _
    · rw [iterW_empty]; exact Set.empty_disjoint _
    · intro t ht n m₁ hI
      rw [htrips] at ht
      obtain ⟨rfl, hn⟩ := hI
      have hBv : (IntV.ofNat d.BLOCK : I32).toInt = (d.BLOCK : Int) :=
        IntV.I32.toInt_ofNat (by have := (blocks_facts hd).2; omega)
      have hi : (IntV.ofInt ((0 : I32).toInt + (t : Int) * (IntV.ofNat d.BLOCK : I32).toInt) : I32).toInt
          = ((t * d.BLOCK : Nat) : Int) := by
        rw [toInt_zero_i32, hBv, Int.zero_add]
        have := trip_lt hd ht
        have := hd.V_blk
        rw [show (t : Int) * d.BLOCK = ((t * d.BLOCK : Nat) : Int) by push_cast; ring]
        exact IntV.I32.toInt_ofInt ⟨by omega, by omega⟩
      exact safe_trip hd hvl vs hL E hr ht hi hn
    · intro n m₁ hI
      rw [htrips] at hI
      obtain ⟨rfl, hn⟩ := hI
      refine safe_convert (fun _ => ConvRel.exists_i32_i64 _) fun r3 hr3 => ?_
      have h3 : r3.item.toInt = (cnt vs r (numTrips d) : Int) := (ConvRel.toInt_i32_i64 (hr3 ())).trans hn
      have hpo : d.out.ptr 0 + r1.item = d.out.ptr (r : Int) := by
        rw [Ptr.add_int, Buf.ptr_offset, h1, Int.zero_add]
      rw [hpo]
      refine safe_last ?_
      refine safe_store1 (Buf.writable d.out hvo (lt_of_lt_of_le hr (out_len hd)))
        (Buf.span_sub_elems d.out (S := {r}) (j := r) rfl) fun m' hread hframe => ?_
      exact safe_ret ⟨r3.item, h3, hread, hframe⟩
  rw [iterW_empty, Set.empty_union] at hloop
  exact hloop

/-! ## Footprints -/

/-- A program's write footprint lies in the output's elements. -/
theorem Wp_sub {d : Inst} {i : Nat} (hi : i < d.B) : Wp d i ⊆ d.out.elems (outElems d) :=
  d.out.elems_mono (by intro k hk; rw [Set.mem_singleton_iff.mp hk]; exact ⟨i, hi, rfl⟩)

/-- Distinct programs write distinct elements. -/
theorem disjoint_Wp_Wp {d : Inst} {i j : Nat} (hij : i ≠ j) : Disjoint (Wp d i) (Wp d j) := by
  have hcast : (i : Int) ≠ (j : Int) := by exact_mod_cast hij
  rw [Set.disjoint_left]
  rintro x ⟨k, hk, hx⟩ ⟨k', hk', hx'⟩
  rw [Set.mem_singleton_iff] at hk hk'
  rw [hk] at hx
  rw [hk'] at hx'
  exact Set.disjoint_left.mp (Buf.span_disjoint d.out hcast) hx hx'

/-- No program writes what any program reads (`out_tok_disj`, `out_logits_disj`: the footprints lie in
the elements of the tensors). -/
theorem disjoint_Wp_Rp {d : Inst} (hd : d.ok) {i j : Nat} (hi : i < d.B) (hj : j < d.B) :
    Disjoint (Wp d i) (Rp d j) := by
  have hW : Wp d i ⊆ d.out.elems (outElems d) := Wp_sub hi
  rw [Set.disjoint_left]
  intro x hxW hxR
  rcases hxR with hxt | hxl
  · have hT : d.tok.elems {j} ⊆ d.tok.elems (tokElems d) :=
      d.tok.elems_mono (by intro k hk; rw [Set.mem_singleton_iff.mp hk]; exact ⟨j, hj, rfl⟩)
    exact Set.disjoint_left.mp hd.out_tok_disj (hW hxW) (hT hxt)
  · have hLg : d.logits.elems (rowSet d j) ⊆ d.logits.elems (logitsElems d) :=
      d.logits.elems_mono (by rintro k ⟨q, hq, rfl⟩; exact ⟨j, q, hj, hq, rfl⟩)
    exact Set.disjoint_left.mp hd.out_logits_disj (hW hxW) (hLg hxl)

/-! ## The claim -/

/-- A program index of the launch is a row. -/
theorem idx_lt {d : Inst} (i : Fin (launch d).size) : (i : Nat) < d.B :=
  lt_of_lt_of_eq i.isLt (Launch.size_grid1 _ _ _)

/-- **The claim.** Program `r` is safe on its own (`safe_program`) with the footprints `Rp d r`
and `Wp d r`; distinct programs write distinct elements of the output, which no program reads. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  obtain ⟨hvl, hvt, hvo, T, hT, hA⟩ := hpre
  let vs : Vals d := ⟨d.logits.val init, T⟩
  have hL : d.logits.Holds init vs.L := fun _ hj => d.logits.read_val hvl hj
  have hA' : ∀ r, r < d.B → 0 ≤ (vs.T r).toInt ∧ (vs.T r).toInt < d.V := hA.tokens
  refine correct_of_safe (fun i => Rp d i.val) (fun i => Wp d i.val)
    (fun i m => Qp vs init i.val m) (launch_valid hd) (fun i => ?_) ?_ ?_ ?_
  · have hi := idx_lt i
    show Safe _ _ _ _ _ ((model d).body _)
    rw [body_eq d hd, pid_eq d i hi]
    exact safe_program hd hvl hvt hvo vs hL hT hA' ((launch d).env P) hi
  · intro i j hij
    have hne : (i : Nat) ≠ (j : Nat) := fun h => hij (Fin.ext h)
    rw [Set.disjoint_union_right]
    exact ⟨disjoint_Wp_Rp hd (idx_lt i) (idx_lt j), disjoint_Wp_Wp hne⟩
  · intro i
    exact (disjoint_Wp_Rp hd (idx_lt i) (idx_lt i)).symm
  · intro fin hloc hfr
    -- the output's value at row `r`: the `int64` the program stored
    have hout : ∀ r, r < d.B → ∃ w : I64, w.toInt = (cnt vs r (numTrips d) : Int) ∧
        fin.read .i64 (d.out.ptr r).addr = some w := by
      intro r hr
      obtain ⟨m, ⟨w, hw, hread, -⟩, hframe⟩ :=
        hloc ⟨r, (Launch.size_grid1 d.B (blockShapes d) true).symm ▸ hr⟩
      refine ⟨w, hw, ?_⟩
      rw [Mem.read_congr (m₂ := m)
        (fun x hx => hframe x (Or.inr (Buf.span_sub_elems d.out (S := {r}) (j := r) rfl hx)))]
      exact hread
    let outV : Nat → I64 := fun r => (fin.read .i64 (d.out.ptr r).addr).getD default
    have hoV : ∀ r, r < d.B → ∀ w : I64, fin.read .i64 (d.out.ptr r).addr = some w → outV r = w := by
      intro r _ w hw; simp only [outV, hw, Option.getD_some]
    refine ⟨fun i0 i1 => vs.L (logitsIdx d i0 i1), vs.T, outV, ?_, hT, ?_, ⟨?_⟩, ?_⟩
    · intro i0 i1 hi0 hi1
      exact hL _ (hd.logits_fits i0 i1 hi0 hi1)
    · intro i0 hi0
      obtain ⟨w, -, hw⟩ := hout i0 hi0
      show fin.read .i64 (d.out.ptr (i0 : Int)).addr = some (outV i0)
      rw [hw, hoV i0 hi0 w hw]
    · intro r hr
      obtain ⟨w, hw, hwr⟩ := hout r hr
      rw [hoV r hr w hwr, hw, cnt_final hd r]
      have hpad : ((padLanes d : ℕ) : ℤ) =
          (((d.V + d.BLOCK - 1) / d.BLOCK * d.BLOCK : ℕ) : ℤ) - (d.V : ℤ) := by
        unfold padLanes numTrips
        exact Nat.cast_sub (V_le_trips hd)
      have htok : Int.toNat (vs.T r).toInt = tokOf vs r := rfl
      rw [htok, hpad]
      simp only [logitsIdx]
      have hcond := dtLe_negInf_iff (dt := d.dt) hd.dt_dtype (vs.L (r * d.stride + tokOf vs r))
      by_cases hc : dtLe (vs.L (r * d.stride + tokOf vs r)) (dtInf d.dt true) = true
      · have hb := hcond.mp hc
        simp only [hc, hb, ite_true]
        rfl
      · have hb : ¬ dtBits (vs.L (r * d.stride + tokOf vs r)) =
            (if d.dt = DType.f32 then 4286578688 else if d.dt = DType.bf16 then 65408 else 64512) :=
          fun h => hc (hcond.mpr h)
        simp only [hc, hb, ite_false]
        rfl
    · intro z hz
      refine hfr z ?_
      intro i hzi
      exact hz (Wp_sub (idx_lt i) hzi)

end Claims.LogprobRanks
