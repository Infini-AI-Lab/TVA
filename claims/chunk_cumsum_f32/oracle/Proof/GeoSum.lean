import Claim
import TVA.Proof
import Proof.Geo
import Proof.GeoBound

/-!
# The leaves of a lane's scan, as the claim's reference sum

Lane `l` of program `i` scans the lanes `0 … l` (forward) or `l … BT-1` (reverse) of its chunk.
The enabled ones are exactly the positions of `rng`, so the sum of the values the scan combines is
`refSum`, and the sum of their magnitudes is `absSum`. The number of leaves is `depth + 1`.
-/

namespace Claims.ChunkCumsum

open TVA

/-- The leaf lane `j` contributes to the scan: the gate value at its position, or `+0` when masked. -/
def sLeaf (d : Inst) (cuf : Nat → d.idx_t.Val) (cif : Nat → Nat → d.idx_t.Val) (s : Nat → Nat → F32)
    (i h j : Nat) : F32 :=
  if en d cuf cif i j then s (pos d cuf cif i j) h else FloatV.ofPat 0

section Sums

variable {d : Inst} {cuf : Nat → d.idx_t.Val} {cif : Nat → Nat → d.idx_t.Val} {s : Nat → Nat → F32}

/-- A lane's flat position is its sequence's start plus its offset in the sequence. -/
theorem pos_eq_base {i l : Nat} :
    pos d cuf cif i l = lo d cuf (nOf d cif i) + (chkOf d cif i * d.BT + l) := by
  unfold pos baseOf
  rw [Nat.add_assoc]

/-- `BT` is positive. -/
theorem BT_pos (hd : d.ok) : 0 < d.BT := by
  obtain ⟨e, he⟩ := hd.bt_pow2
  rw [he]
  exact pow_pos (by norm_num) e

/-- The start of a lane's chunk is the sequence start plus `chunk·BT`. -/
theorem chunkStart_pos (hd : d.ok) {i l : Nat} (hl : l < d.BT) :
    cstart d cuf (nOf d cif i) (pos d cuf cif i l) = lo d cuf (nOf d cif i) + chkOf d cif i * d.BT := by
  unfold cstart
  rw [pos_eq_base]
  have h0 : Int.toNat (((lo d cuf (nOf d cif i) + (chkOf d cif i * d.BT + l) : Nat) : ℤ)
      - (lo d cuf (nOf d cif i) : ℤ)) = chkOf d cif i * d.BT + l := by omega
  rw [h0]
  congr 1
  have hdiv : (chkOf d cif i * d.BT + l) / d.BT = chkOf d cif i := by
    rw [Nat.mul_comm (chkOf d cif i) d.BT, Nat.mul_add_div (BT_pos hd),
      Nat.div_eq_of_lt hl, Nat.add_zero]
  rw [hdiv]

/-- The same, with the program's base. -/
theorem chunkStart_eq_base (hd : d.ok) {i l : Nat} (hl : l < d.BT) :
    cstart d cuf (nOf d cif i) (pos d cuf cif i l) = baseOf d cuf cif i + chkOf d cif i * d.BT := by
  rw [chunkStart_pos hd hl]; rfl

/-- The chunk starts at or before the lane. -/
theorem chunkStart_le_pos (hd : d.ok) {i l : Nat} (hl : l < d.BT) :
    cstart d cuf (nOf d cif i) (pos d cuf cif i l) ≤ pos d cuf cif i l := by
  rw [chunkStart_pos hd hl, pos_eq_base]
  omega

/-- A lane is `l` positions past its chunk's start. -/
theorem pos_sub_chunkStart (hd : d.ok) {i l : Nat} (hl : l < d.BT) :
    pos d cuf cif i l - cstart d cuf (nOf d cif i) (pos d cuf cif i l) = l := by
  rw [chunkStart_pos hd hl, pos_eq_base]
  omega

/-- A lane's position is its chunk start plus `l`. -/
theorem pos_eq_chunkStart_add (hd : d.ok) {i l j : Nat} (hl : l < d.BT) :
    pos d cuf cif i j = cstart d cuf (nOf d cif i) (pos d cuf cif i l) + j := by
  rw [chunkStart_eq_base hd hl, pos_eq_base]
  unfold baseOf
  omega

/-- The depth of a lane's scan: `l` forward, `BT - 1 - l` reverse. -/
theorem depth_eq (hd : d.ok) {i l : Nat} (hl : l < d.BT) :
    depth d cuf (nOf d cif i) (pos d cuf cif i l) = if d.reverse then (d.BT : ℤ) - 1 - l else (l : ℤ) := by
  unfold depth
  have h1 := pos_sub_chunkStart (cuf := cuf) (cif := cif) (i := i) hd hl
  have h2 := chunkStart_le_pos (cuf := cuf) (cif := cif) (i := i) hd hl
  cases hrv : d.reverse <;> simp only [ite_true, ite_false, Bool.false_eq_true] <;> omega

/-- Forward, the positions summed for `p` run from the chunk start to `p`. -/
theorem rng_false (h : d.reverse = false) (n p : Nat) :
    rng d cuf n p = Finset.Icc (cstart d cuf n p) p := by
  ext x
  simp only [rng, rlo, rhi, h, Bool.false_eq_true, ite_false, Finset.mem_Ico, Finset.mem_Icc]
  omega

/-- Reverse, the positions summed for `p` run from `p` to the chunk end. -/
theorem rng_true (h : d.reverse = true) (n p : Nat) :
    rng d cuf n p = Finset.Ico p (min (cstart d cuf n p + d.BT) (hi d cuf n)) := by
  simp [rng, rlo, rhi, h]

/-- The enabled lanes of a forward chunk are exactly the positions of `rng`. -/
theorem mem_rng_fwd (hA : Assumes d cuf cif) (hd : d.ok) {i l j : Nat}
    (hn : nOf d cif i < nseq d) (hl : l < d.BT) (hj : j ≤ l) (he : en d cuf cif i l = true)
    (hr : d.reverse = false) :
    pos d cuf cif i j ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l) ↔ en d cuf cif i j = true := by
  rw [rng_false hr, Finset.mem_Icc]
  have hbl := baseOf_add_len hA i hn
  have hcb := chunkStart_eq_base (cuf := cuf) (cif := cif) (i := i) hd hl
  have hbase : baseOf d cuf cif i = lo d cuf (nOf d cif i) := rfl
  have hlen : lenOf d cuf cif i = hi d cuf (nOf d cif i) - lo d cuf (nOf d cif i) := rfl
  have hpj := pos_eq_base (cuf := cuf) (cif := cif) (d := d) (i := i) (l := j)
  have hpl := pos_eq_base (cuf := cuf) (cif := cif) (d := d) (i := i) (l := l)
  have hhi := pos_lt_hi hA hn he
  constructor
  · rintro ⟨-, h2⟩
    rw [en_iff]
    omega
  · intro hlt
    rw [en_iff] at hlt
    constructor
    · omega
    · omega

/-- The enabled lanes of a reverse chunk are exactly the positions of `rng`. -/
theorem mem_rng_rev (hA : Assumes d cuf cif) (hd : d.ok) {i l j : Nat}
    (hn : nOf d cif i < nseq d) (hl : l < d.BT) (hj : l ≤ j) (hj' : j < d.BT)
    (hr : d.reverse = true) :
    pos d cuf cif i j ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l) ↔ en d cuf cif i j = true := by
  rw [rng_true hr, Finset.mem_Ico, Nat.lt_min]
  have hbl := baseOf_add_len hA i hn
  have hpos := pos_eq_chunkStart_add (cuf := cuf) (cif := cif) (i := i) (j := j) hd hl
  have hpl := pos_eq_chunkStart_add (cuf := cuf) (cif := cif) (d := d) (i := i) (l := l) (j := l) hd hl
  have hcb := chunkStart_eq_base (cuf := cuf) (cif := cif) (i := i) hd hl
  have hbase : baseOf d cuf cif i = lo d cuf (nOf d cif i) := rfl
  have hlen : lenOf d cuf cif i = hi d cuf (nOf d cif i) - lo d cuf (nOf d cif i) := rfl
  constructor
  · rintro ⟨-, h2, h3⟩
    rw [en_iff]
    omega
  · intro hlt
    rw [en_iff] at hlt
    refine ⟨?_, ?_, ?_⟩
    · rw [hpl, hpos]; omega
    · rw [hpos]; omega
    · exact pos_lt_hi hA hn (by rw [en_iff]; exact hlt)

/-- A lane of a lane's leaf list is enabled iff its position is in range. -/
theorem leaves_mem_rng (hA : Assumes d cuf cif) (hd : d.ok) {i l j : Nat}
    (hn : nOf d cif i < nseq d) (hl : l < d.BT)
    (hj : j ∈ leavesOf d.reverse d.BT l) (hen : en d cuf cif i j = true) :
    pos d cuf cif i j ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l) := by
  unfold leavesOf at hj
  have hpos : pos d cuf cif i j = cstart d cuf (nOf d cif i) (pos d cuf cif i l) + j := pos_eq_chunkStart_add hd hl
  have hpl : pos d cuf cif i l = cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l :=
    pos_eq_chunkStart_add (cuf := cuf) (cif := cif) (d := d) (i := i) (l := l) (j := l) hd hl
  by_cases hb : d.reverse
  · have hrv : d.reverse = true := hb
    rw [hrv] at hj
    simp only [ite_true] at hj
    rw [rng_true hrv, Finset.mem_Ico, Nat.lt_min]
    rw [List.mem_range'] at hj
    obtain ⟨x, hx, rfl⟩ := hj
    constructor
    · rw [hpl, hpos]
      omega
    · constructor
      · rw [hpos]
        omega
      · exact pos_lt_hi hA hn hen
  · have hrv : d.reverse = false := by simpa using hb
    rw [hrv] at hj
    simp only [Bool.false_eq_true, ite_false] at hj
    rw [rng_false hrv, Finset.mem_Icc]
    rw [List.mem_range] at hj
    constructor
    · rw [chunkStart_eq_base (cuf := cuf) (cif := cif) (i := i) hd hl, pos_eq_base]
      have hbase : baseOf d cuf cif i = lo d cuf (nOf d cif i) := rfl
      omega
    · calc pos d cuf cif i j = cstart d cuf (nOf d cif i) (pos d cuf cif i l) + j := hpos
        _ ≤ cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l := by omega
        _ = pos d cuf cif i l := hpl.symm

/-- Every leaf's value is finite when the element is in range. -/
theorem leaves_finite (hA : Assumes d cuf cif) (hd : d.ok) {i h l j : Nat}
    (hn : nOf d cif i < nseq d) (hl : l < d.BT) (hj : j ∈ leavesOf d.reverse d.BT l)
    (hin : inrange d s cuf (nOf d cif i) (pos d cuf cif i l) h) : (sLeaf d cuf cif s i h j).isFinite = true := by
  unfold sLeaf
  by_cases hc : en d cuf cif i j
  · simp only [hc, ite_true]
    have hm := Finset.mem_Ico.mp (leaves_mem_rng hA hd hn hl hj hc)
    exact hin.1.1 (pos d cuf cif i j) hm.1 hm.2
  · simp only [hc]
    exact FloatV.isFinite_zero_f32

/-- The list of leaves has no repeats. -/
theorem leaves_nodup (rev : Bool) (BT l : Nat) : (leavesOf rev BT l).Nodup := by
  unfold leavesOf
  by_cases hr : rev
  · rw [ite_eq_left hr]
    exact List.nodup_range' 1
  · rw [ite_eq_right hr]
    exact List.nodup_range

/-- The number of leaves of a lane is its depth plus one. -/
theorem leaves_length (hd : d.ok) {i l : Nat} (hl : l < d.BT) :
    ((leavesOf d.reverse d.BT l).length : ℤ) = depth d cuf (nOf d cif i) (pos d cuf cif i l) + 1 := by
  rw [depth_eq hd hl]
  unfold leavesOf
  by_cases hr : d.reverse = true
  · simp only [hr, ite_true, List.length_range']
    omega
  · have hf : d.reverse = false := by
      cases h : d.reverse <;> simp_all
    simp only [hf, Bool.false_eq_true, ite_false, List.length_range]
    push_cast
    rfl

/-- The depth bound of the claim. -/
theorem leaves_length_le (hd : d.ok) (rev : Bool) {l : Nat} (hl : l < d.BT) :
    (leavesOf rev d.BT l).length - 1 ≤ 2 ^ 20 := by
  have hbt := hd.bt_le
  unfold leavesOf
  by_cases hr : rev
  · rw [ite_eq_left hr, List.length_range']
    omega
  · rw [ite_eq_right hr, List.length_range]
    omega

/-! ## The two sums -/

/-- Generic sum: the leaves' `F`-images are the reference sum's `F`-images. -/
theorem leaves_map_sum (hA : Assumes d cuf cif) (hd : d.ok) {i h : Nat}
    (hn : nOf d cif i < nseq d) {l : Nat} (hl : l < d.BT) (he : en d cuf cif i l = true)
    (F : ℚ → ℚ) (hF0 : F 0 = 0) :
    ((leavesOf d.reverse d.BT l).map (fun j => F ((sLeaf d cuf cif s i h j).toRat))).sum =
      ∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), F ((s q h).toRat) := by
  have hposl : pos d cuf cif i l = cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l :=
    pos_eq_chunkStart_add (cuf := cuf) (cif := cif) (d := d) (i := i) (l := l) (j := l) hd hl
  have hpos : ∀ j, pos d cuf cif i j = cstart d cuf (nOf d cif i) (pos d cuf cif i l) + j :=
    fun j => pos_eq_chunkStart_add (cuf := cuf) (cif := cif) (i := i) (j := j) hd hl
  cases hrv : d.reverse
  · -- forward
    have hleaves : leavesOf false d.BT l = List.range (l + 1) := by
      simp [leavesOf]
    rw [hleaves, rng_false hrv]
    rw [← List.sum_toFinset (fun j => F ((sLeaf d cuf cif s i h j).toRat)) List.nodup_range,
      List.toFinset_range]
    have hcongr : ∀ j ∈ Finset.range (l + 1),
        F ((sLeaf d cuf cif s i h j).toRat) =
          F ((s (cstart d cuf (nOf d cif i) (pos d cuf cif i l) + j) h).toRat) := by
      intro j hj
      rw [Finset.mem_range] at hj
      have hjle : j ≤ l := by omega
      have henj : en d cuf cif i j = true := by
        rw [en_iff] at he ⊢
        omega
      rw [sLeaf, ite_eq_left henj, hpos j]
    rw [Finset.sum_congr rfl hcongr]
    apply Finset.sum_bij (fun x _ => cstart d cuf (nOf d cif i) (pos d cuf cif i l) + x)
    · intro x hx
      rw [Finset.mem_range] at hx
      rw [Finset.mem_Icc]
      constructor
      · omega
      · have hxl : x ≤ l := by omega
        omega
    · intro a _ b _ hab
      omega
    · intro b hb
      rw [Finset.mem_Icc] at hb
      refine ⟨b - cstart d cuf (nOf d cif i) (pos d cuf cif i l), ?_, ?_⟩
      · rw [Finset.mem_range]; omega
      · omega
    · intro x _; rfl
  · -- reverse
    have hleaves : leavesOf true d.BT l = List.range' l (d.BT - l) := by
      simp [leavesOf]
    rw [hleaves, List.range'_eq_map_range, rng_true hrv]
    have hmap : (List.map (fun j => F ((sLeaf d cuf cif s i h j).toRat))
        (List.map (fun x => l + x) (List.range (d.BT - l)))) =
        List.map (fun x => F ((sLeaf d cuf cif s i h (l + x)).toRat)) (List.range (d.BT - l)) := by
      rw [List.map_map]; rfl
    rw [hmap]
    rw [← List.sum_toFinset (fun x => F ((sLeaf d cuf cif s i h (l + x)).toRat)) List.nodup_range,
      List.toFinset_range]
    have htofilter : ∑ x ∈ Finset.range (d.BT - l), F ((sLeaf d cuf cif s i h (l + x)).toRat) =
        ∑ x ∈ (Finset.range (d.BT - l)).filter (fun x => en d cuf cif i (l + x) = true),
          F ((s (pos d cuf cif i (l + x)) h).toRat) := by
      rw [Finset.sum_filter]
      apply Finset.sum_congr rfl
      intro x _
      by_cases hc : en d cuf cif i (l + x) = true
      · simp [sLeaf, hc]
      · simp [sLeaf, hc, hF0]
    rw [htofilter]
    apply Finset.sum_bij (fun x _ => pos d cuf cif i (l + x))
    · intro x hx
      rw [Finset.mem_filter, Finset.mem_range] at hx
      obtain ⟨hxr, hxe⟩ := hx
      rw [Finset.mem_Ico, Nat.lt_min]
      have hxlt : l + x < d.BT := by omega
      constructor
      · calc pos d cuf cif i l = cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l := hposl
          _ ≤ cstart d cuf (nOf d cif i) (pos d cuf cif i l) + (l + x) := by omega
          _ = pos d cuf cif i (l + x) := (hpos (l + x)).symm
      · constructor
        · rw [hpos]
          omega
        · exact pos_lt_hi hA hn hxe
    · intro a _ b _ hab
      rw [hpos (l + a), hpos (l + b)] at hab
      omega
    · intro b hb
      rw [Finset.mem_Ico, Nat.lt_min] at hb
      obtain ⟨hb1, hb2, hb3⟩ := hb
      have hcl : cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l ≤ b := by rw [← hposl]; exact hb1
      refine ⟨b - (cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l), ?_, ?_⟩
      · rw [Finset.mem_filter, Finset.mem_range]
        have hxsum : cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l +
            (b - (cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l)) = b := by omega
        constructor
        · omega
        · rw [en_iff]
          have hbl := baseOf_add_len hA i hn
          have hbase : baseOf d cuf cif i = lo d cuf (nOf d cif i) := rfl
          have hlen : lenOf d cuf cif i = hi d cuf (nOf d cif i) - lo d cuf (nOf d cif i) := rfl
          have hpj := hpos (l + (b - (cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l)))
          have hpb := pos_eq_base (cuf := cuf) (cif := cif) (d := d) (i := i)
            (l := l + (b - (cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l)))
          have hcb := chunkStart_eq_base (cuf := cuf) (cif := cif) (i := i) hd hl
          omega
      · have hxsum : cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l +
            (b - (cstart d cuf (nOf d cif i) (pos d cuf cif i l) + l)) = b := by omega
        rw [hpos]
        omega
    · intro x _; rfl

/-- The sum of the leaves' values is the claim's reference sum. -/
theorem leaves_sum (hA : Assumes d cuf cif) (hd : d.ok) {i h : Nat}
    (hn : nOf d cif i < nseq d) {l : Nat} (hl : l < d.BT) (he : en d cuf cif i l = true) :
    ((leavesOf d.reverse d.BT l).map (fun j => (sLeaf d cuf cif s i h j).toRat)).sum =
      ∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), (s q h).toRat := by
  exact leaves_map_sum hA hd hn hl he (fun x => x) rfl

/-- The sum of the leaves' magnitudes is the claim's absolute sum. -/
theorem leaves_absSum (hA : Assumes d cuf cif) (hd : d.ok) {i h : Nat}
    (hn : nOf d cif i < nseq d) {l : Nat} (hl : l < d.BT) (he : en d cuf cif i l = true) :
    ((leavesOf d.reverse d.BT l).map (fun j => |(sLeaf d cuf cif s i h j).toRat|)).sum =
      ∑ q ∈ rng d cuf (nOf d cif i) (pos d cuf cif i l), |(s q h).toRat| := by
  exact leaves_map_sum hA hd hn hl he (fun x => |x|) (by simp)

/-- The unit tensor's lane access. -/
theorem get_set0 {α : Type} {BT : Nat} (x : Tensor [BT] α) {l : Nat} (hl : l < BT) {j : Nat}
    (hj : j < BT) : x.get (Idx.set (⟨l, hl⟩, ()) 0 j) = x.get (⟨j, hj⟩, ()) := by
  simp [Idx.set, hj]

end Sums

end Claims.ChunkCumsum
