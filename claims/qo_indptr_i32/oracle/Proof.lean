import Claim
import TVA.Proof

/-!
# The proof of `qo_indptr_i32`

The launch is one program. It reads `verify_lens` (`R`) and writes every element of `qo_indptr`
and of `extend_start_loc` (`W`), so `correct_of_safe` applies with a single program:

1. `blocks_facts`, `*_len`: the generated conditions turned into facts;
2. `list_sum_eq`, `toInt_ofInt32`, `sum_range_list`: a wrapping `int32` sum of a list is the
   integer `IntV.ofInt` of the exact sum, whose value is the sum's low 32 bits (`Int.bmod`);
3. `safe_program`: the walk of the generated `gen_qo_indptr_kernel`, one rule per line (the load,
   `tl.cumsum` by `safe_icumsum`, the scalar store of `0` and the two masked stores); each element
   ends holding `IntV.ofInt (cum j)` (`Q`);
4. `main`: the footprints are disjoint (the generated `*_disj`), and `Q` gives `Post`.
-/

namespace Claims.QoIndptr

open TVA

/-! ## Facts from the conditions -/

/-- The generated `blocks` condition at the one block shape: `BLOCK` is a power of two at most
`2^20`. -/
theorem blocks_facts {d : Inst} (hd : d.ok) : (∃ e, d.BLOCK = 2 ^ e) ∧ d.BLOCK ≤ 2 ^ 20 := by
  have hb := hd.blocks [d.BLOCK] (by simp [blockShapes])
  simpa [Shape.TritonOk] using hb

/-- A storage that holds every element `i < n` (`*_fits`, `idx` the identity) has at least `n`
elements. -/
theorem len_of_fits {n len : Nat} (idx : Nat → Nat) (hid : ∀ i, idx i = i)
    (h : ∀ i, i < n → idx i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); rw [hid] at this; omega

theorem vl_len {d : Inst} (hd : d.ok) : d.bs ≤ d.verify_lens.len :=
  len_of_fits (verify_lensIdx d) (fun _ => rfl) hd.verify_lens_fits
theorem qo_len {d : Inst} (hd : d.ok) : d.bs + 1 ≤ d.qo_indptr.len :=
  len_of_fits (qo_indptrIdx d) (fun _ => rfl) hd.qo_indptr_fits
theorem esl_len {d : Inst} (hd : d.ok) : d.bs ≤ d.extend_start_loc.len :=
  len_of_fits (extend_start_locIdx d) (fun _ => rfl) hd.extend_start_loc_fits

/-! ## Wrapping sums -/

/-- The `int32` zero is the constant `IntV.ofInt 0`. -/
theorem zero_eq_ofInt : (0 : I32) = IntV.ofInt 0 := by
  apply IntV.ext; rfl

/-- **A wrapping sum** of `int32` values is the constant of the exact sum of their values. -/
theorem list_sum_eq (L : List I32) : L.sum = IntV.ofInt (L.map IntV.toInt).sum := by
  induction L with
  | nil => exact zero_eq_ofInt
  | cons a L ih =>
    rw [List.sum_cons, List.map_cons, List.sum_cons, ih, ← IntV.ofInt_add_ofInt, IntV.ofInt_toInt]

/-- The value of an `int32` constant is the low 32 bits of the integer, two's complement. -/
theorem toInt_ofInt32 (x : ℤ) : (IntV.ofInt x : I32).toInt = Int.bmod x (2 ^ 32) := by
  simp [IntV.toInt, IntV.ofInt, BitVec.toInt_ofInt]

/-- A sum over `List.range` is the `Finset.range` sum. -/
theorem sum_range_list (f : Nat → ℤ) (n : Nat) :
    ((List.range n).map f).sum = ∑ k ∈ Finset.range n, f k := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]
    simp

/-! ## Memory -/

/-- The bytes a successful `readBytes` reads are present. -/
theorem readBytes_present {m : Mem} : ∀ {n : Nat} {a : Int} {bs : List Bytes.Byte},
    m.readBytes a n = some bs → ∀ i : Nat, i < n → m (a + i) ≠ none := by
  intro n
  induction n with
  | zero => intro a bs _ i hi; omega
  | succ n ih =>
    intro a bs h i hi
    simp only [Mem.readBytes] at h
    rcases hma : m a with _ | b
    · simp [hma] at h
    rcases hr : m.readBytes (a + 1) n with _ | bs'
    · simp [hma, hr] at h
    rcases i with _ | i
    · simp [hma]
    · have := ih hr i (by omega)
      rwa [show a + 1 + (i : ℤ) = a + ((i + 1 : Nat) : ℤ) by push_cast; ring] at this

/-- The bytes of an element that can be read are present. -/
theorem read_present {m : Mem} {d : DType} {a : Int} {v : d.Val} (h : m.read d a = some v) :
    ∀ x ∈ Mem.span d a, m x ≠ none := by
  intro x hx
  unfold Mem.read at h
  split_ifs at h
  obtain ⟨bs, hbs, -⟩ := Option.map_eq_some_iff.mp h
  simp only [Mem.span, Set.mem_ofPred_eq] at hx
  have := readBytes_present hbs (x - a).toNat (by omega)
  rwa [show a + ((x - a).toNat : ℤ) = x by omega] at this

/-! ## Footprints and the program's result -/

/-- The initial lengths, as the claim's `Post` names them. -/
noncomputable def vlv (d : Inst) (init : Mem) (j : Nat) : I32 :=
  (init.read .i32 (d.verify_lens.ptr j).addr).getD default

/-- The program reads `verify_lens`. -/
def R (d : Inst) : Set Int := d.verify_lens.elems (verify_lensElems d)

/-- The program writes `qo_indptr` and `extend_start_loc`. -/
def W (d : Inst) : Set Int :=
  d.qo_indptr.elems (qo_indptrElems d) ∪ d.extend_start_loc.elems (extend_start_locElems d)

/-- After the program, `qo_indptr[j]` and `extend_start_loc[j]` hold the `int32` of `cum j`. -/
def Q (d : Inst) (init m : Mem) : Prop :=
  (∀ j, j < d.bs + 1 →
    m.read .i32 (d.qo_indptr.ptr j).addr = some (IntV.ofInt (cum d (vlv d init) j))) ∧
  (∀ j, j < d.bs →
    m.read .i32 (d.extend_start_loc.ptr j).addr = some (IntV.ofInt (cum d (vlv d init) j)))

/-! ## The walk -/

/-- Lane `k` of the block. -/
def lane (d : Inst) (k : Nat) (hk : k < d.BLOCK) : Idx [d.BLOCK] := (⟨k, hk⟩, ())

/-- Every lane is `lane d k`. -/
theorem lane_eta {d : Inst} (i : Idx [d.BLOCK]) : i = lane d i.1.val i.1.isLt := by
  rcases i with ⟨i, ⟨⟩⟩; rfl

/-- **The program** is safe from `init`: it reads `R`, writes `W`, and ends with `Q`. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env) (c : Ctx) :
    Safe E (R d) (W d) (fun _ m => Q d init m) init ((model d).body c) := by
  obtain ⟨hvv, hvq, hve⟩ := hpre
  obtain ⟨-, hB20⟩ := blocks_facts hd
  have hfit := hd.fits
  have hbs := hd.bs_int32
  have hlv := vl_len hd
  have hlq := qo_len hd
  have hle := esl_len hd
  let en : Idx [d.BLOCK] → Bool := fun i => decide (i.1.val < d.bs)
  have hen : ∀ i : Idx [d.BLOCK], en i = true ↔ i.1.val < d.bs := fun i => by simp [en]
  have hidx : ∀ i : Idx [d.BLOCK],
      ((tl.arange 0 d.BLOCK : Tensor [d.BLOCK] I32).get i).toInt = ((i.1.val : Nat) : ℤ) := by
    rintro ⟨i, ⟨⟩⟩; exact IntV.I32.toInt_tl_arange (n := d.BLOCK) (by omega) i
  have hmask : ∀ i, ((tl.arange 0 d.BLOCK : Tensor [d.BLOCK] I32).lt
      (bc (IntV.ofNat d.bs : I32))).get i = en i := by
    intro i
    rw [Tensor.get_lt, IntV.lt_eq, hidx]
    show decide (_ < (IntV.ofNat d.bs : I32).toInt) = _
    rw [IntV.I32.toInt_ofNat hbs]
    simp [en]
  have hptr : ∀ (b : Buf .i32) (k : Nat) (i : Idx [d.BLOCK]),
      (b.ptr (k : ℤ) + (tl.arange 0 d.BLOCK : Tensor [d.BLOCK] I32)).get i =
        b.ptr ((k + i.1.val : Nat) : ℤ) := by
    intro b k i
    rw [Tensor.get_ptrAdd, hidx, Buf.ptr_offset]
    push_cast; rfl
  have hq1 : d.qo_indptr.ptr 0 + (IntV.ofInt 1 : I32) = d.qo_indptr.ptr ((1 : Nat) : ℤ) := by
    rw [Ptr.add_int, IntV.toInt_ofInt_one (by norm_num), Buf.ptr_offset]
    norm_num
  have hp0 : ∀ b : Buf .i32, b.ptr 0 = b.ptr ((0 : Nat) : ℤ) := fun b => rfl
  simp only [model, Translated.Claims.QoIndptr.qo_indptr_kernel,
    Translated.Claims.QoIndptr.gen_qo_indptr_kernel]
  -- line 74: the load
  refine safe_load_buf d.verify_lens (s := [d.BLOCK]) (g := fun i : Idx [d.BLOCK] => i.1.val) (en := en)
    (Buf.addrs_of_get _ hmask (fun i _ => by rw [hp0, hptr]; simp))
    (fun i hi => by have := (hen i).1 hi; omega) hvv
    (by
      rintro z ⟨_, ⟨i, hi, rfl⟩, hz⟩
      exact ⟨i.1.val, ⟨i.1.val, (hen i).1 hi, rfl⟩, hz⟩)
    fun v hv1 hv0 => ?_
  have hvl : ∀ k (hk : k < d.BLOCK), k < d.bs → v.get (lane d k hk) = vlv d init k := by
    intro k hk hkb
    have := hv1 (lane d k hk) ((hen _).2 hkb)
    change init.read .i32 (d.verify_lens.ptr (k : ℤ)).addr = _ at this
    simp only [vlv, this]; rfl
  -- line 75: the scan
  refine safe_icumsum (by simp) fun r hr => ?_
  have hinc : ∀ k (hk : k < d.BLOCK), k < d.bs →
      r.get (lane d k hk) = IntV.ofInt (cum d (vlv d init) (k + 1)) := by
    intro k hk hkb
    rw [hr (lane d k hk), list_sum_eq, List.map_map]
    simp only [Bool.false_eq_true, ite_false]
    congr 1
    show ((List.range (k + 1)).map _).sum = _
    rw [sum_range_list]
    unfold cum
    refine Finset.sum_congr rfl fun j hj => ?_
    have hj' : j < k + 1 := Finset.mem_range.mp hj
    have hjB : j < d.BLOCK := by omega
    show (v.get (if h : j < d.BLOCK then ⟨j, h⟩ else ⟨k, hk⟩, ())).toInt = _
    simp only [hjB, ↓reduceDIte]
    exact congrArg IntV.toInt (hvl j hjB (by omega))
  -- line 76-77: the scalar store of `0`
  refine safe_store1 (d.qo_indptr.writable hvq (i := 0) (by omega))
    (fun x hx => Or.inl (d.qo_indptr.span_sub_elems (S := qo_indptrElems d) (j := 0) ⟨0, by omega, rfl⟩ hx))
    fun m1 hm1 hfr1 => ?_
  have hpres1 : ∀ x, init x ≠ none → m1 x ≠ none := by
    intro x hx
    by_cases hs : x ∈ Mem.span .i32 (d.qo_indptr.ptr 0).addr
    · exact read_present hm1 x hs
    · rw [hfr1 x hs]; exact hx
  have hvq1 : d.qo_indptr.Valid m1 := Buf.valid_of_agree hvq fun x hx => hpres1 x (hvq.2.2.2 x hx)
  have hEQ := hd.qo_indptr_extend_start_loc_disj
  have hqo_in : ∀ j, j < d.bs + 1 →
      Mem.span .i32 (d.qo_indptr.ptr (j : ℤ)).addr ⊆ d.qo_indptr.elems (qo_indptrElems d) :=
    fun j hj => d.qo_indptr.span_sub_elems ⟨j, hj, rfl⟩
  have himg2 : Buf.img (fun i : Idx [d.BLOCK] => 1 + i.1.val) en ⊆ qo_indptrElems d := by
    rintro _ ⟨i, hi, rfl⟩; exact ⟨1 + i.1.val, by have := (hen i).1 hi; omega, rfl⟩
  have himg3 : Buf.img (fun i : Idx [d.BLOCK] => i.1.val) en ⊆ extend_start_locElems d := by
    rintro _ ⟨i, hi, rfl⟩; exact ⟨i.1.val, (hen i).1 hi, rfl⟩
  have hno0 : ∀ x ∈ Mem.span .i32 (d.qo_indptr.ptr ((0 : Nat) : ℤ)).addr,
      x ∉ d.qo_indptr.elems (Buf.img (fun i : Idx [d.BLOCK] => 1 + i.1.val) en) := by
    rintro x hx ⟨_, ⟨i, -, rfl⟩, hx'⟩
    exact Set.disjoint_left.mp
      (d.qo_indptr.span_disjoint (i := ((0 : Nat) : ℤ)) (j := ((1 + i.1.val : Nat) : ℤ)) (by omega)) hx hx'
  -- line 78: `qo_indptr[1 + idx] = incl`
  rw [hq1]
  refine safe_store_buf d.qo_indptr (s := [d.BLOCK]) (g := fun i : Idx [d.BLOCK] => 1 + i.1.val)
    (en := en) (Buf.addrs_of_get _ hmask (fun i _ => hptr _ 1 i))
    (fun i hi => by have := (hen i).1 hi; omega)
    (fun i j _ _ h => by
      rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩
      have h' : 1 + i.val = 1 + j.val := h
      exact Prod.ext (Fin.ext (by omega)) rfl)
    hvq1 ?_ fun m2 hm2 hfr2 hpres2 => ?_
  · intro x hx
    refine ⟨Or.inl (d.qo_indptr.elems_mono himg2 hx), fun h0 => hno0 x h0 hx⟩
  have hve2 : d.extend_start_loc.Valid m2 :=
    Buf.valid_of_agree hve fun x hx => hpres2 x (hpres1 x (hve.2.2.2 x hx))
  -- line 79: `extend_start_loc[idx] = incl - vl`
  refine safe_last ?_
  refine safe_store_buf d.extend_start_loc (s := [d.BLOCK]) (g := fun i : Idx [d.BLOCK] => i.1.val)
    (en := en) (Buf.addrs_of_get _ hmask (fun i _ => by rw [hp0, hptr]; simp))
    (fun i hi => by have := (hen i).1 hi; omega)
    (fun i j _ _ h => by
      rcases i with ⟨i, ⟨⟩⟩; rcases j with ⟨j, ⟨⟩⟩
      have h' : i.val = j.val := h
      exact Prod.ext (Fin.ext h') rfl)
    hve2 ?_ fun m3 hm3 hfr3 _ => safe_ret ?_
  · intro x hx
    have hxE := d.extend_start_loc.elems_mono himg3 hx
    refine ⟨⟨Or.inr hxE, fun h0 => ?_⟩, fun h2 => ?_⟩
    · exact Set.disjoint_left.mp hEQ (hqo_in 0 (by omega) h0) hxE
    · exact Set.disjoint_left.mp hEQ (d.qo_indptr.elems_mono himg2 h2) hxE
  -- the result
  have hnot3 : ∀ j, j < d.bs + 1 → ∀ x ∈ Mem.span .i32 (d.qo_indptr.ptr (j : ℤ)).addr,
      x ∉ d.extend_start_loc.elems (Buf.img (fun i : Idx [d.BLOCK] => i.1.val) en) :=
    fun j hj x hx hx' =>
      Set.disjoint_left.mp hEQ (hqo_in j hj hx) (d.extend_start_loc.elems_mono himg3 hx')
  refine ⟨fun j hj => ?_, fun j hj => ?_⟩
  · rw [Mem.read_congr (m₂ := m2) fun x hx => hfr3 x (hnot3 j hj x hx)]
    rcases j with _ | j
    · rw [Mem.read_congr (m₂ := m1) fun x hx => hfr2 x (hno0 x hx)]
      simpa [cum] using hm1
    · have hjB : j < d.BLOCK := by omega
      have := hm2 (lane d j hjB) ((hen (lane d j hjB)).2 (show j < d.bs by omega))
      change m2.read .i32 (d.qo_indptr.ptr ((1 + j : Nat) : ℤ)).addr = some (r.get (lane d j hjB)) at this
      rw [Nat.add_comm 1 j] at this
      rw [this, hinc j hjB (by omega)]
  · have hjB : j < d.BLOCK := by omega
    have := hm3 (lane d j hjB) ((hen _).2 hj)
    change m3.read .i32 (d.extend_start_loc.ptr (j : ℤ)).addr = some ((r - v).get (lane d j hjB)) at this
    rw [this, Tensor.get_sub, hinc j hjB hj, hvl j hjB hj, ← IntV.ofInt_toInt (vlv d init j),
      IntV.ofInt_sub_ofInt]
    congr 2
    unfold cum
    rw [Finset.sum_range_succ]
    ring

/-! ## The launch -/

/-- **The claim.** The one program is safe (`safe_program`) with the footprints `R` and `W`, which
are disjoint; its memory gives `Post`. -/
theorem main : claim.Holds := by
  intro P _ d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hsize : (launch d).size = 1 := by simp [launch]
  have hlv := vl_len hd
  refine correct_of_safe (fun _ => R d) (fun _ => W d) (fun _ m => Q d init m) ?_
    (fun _ => safe_program hd hpre _ _) ?_ (fun _ => ?_) ?_
  · exact Launch.valid_grid1 hd.grid_x hd.blocks
  · intro i j hij
    exact absurd (Fin.ext (by have := i.isLt; have := j.isLt; omega)) hij
  · exact Disjoint.union_right hd.qo_indptr_verify_lens_disj.symm
      hd.extend_start_loc_verify_lens_disj.symm
  · intro fin hloc hfr
    obtain ⟨m, ⟨hq, he⟩, hagree⟩ := hloc ⟨0, by rw [hsize]; norm_num⟩
    refine ⟨vlv d init, fun j => IntV.ofInt (cum d (vlv d init) j),
      fun j => IntV.ofInt (cum d (vlv d init) j), ?_, ?_, ?_, ⟨?_, ?_, ?_⟩, ?_⟩
    · intro j hj
      obtain ⟨v, hv⟩ := d.verify_lens.read_some hpre.1 (i := j) (by omega)
      simp only [verify_lensIdx, vlv, hv, Option.getD_some]
    · intro j hj
      rw [Mem.read_congr (m₂ := m) fun x hx => hagree x (Or.inr (Or.inl
        (d.qo_indptr.span_sub_elems (S := qo_indptrElems d) ⟨j, hj, rfl⟩ hx)))]
      exact hq j hj
    · intro j hj
      rw [Mem.read_congr (m₂ := m) fun x hx => hagree x (Or.inr (Or.inr
        (d.extend_start_loc.span_sub_elems (S := extend_start_locElems d) ⟨j, hj, rfl⟩ hx)))]
      exact he j hj
    · simp [cum, toInt_ofInt32]
    · intro j _; exact toInt_ofInt32 _
    · intro j _; exact toInt_ofInt32 _
    · intro z hz
      exact hfr z fun _ hzW => hz hzW

end Claims.QoIndptr
