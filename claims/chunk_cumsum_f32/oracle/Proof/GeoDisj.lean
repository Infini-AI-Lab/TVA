import Claim
import TVA.Proof
import Proof.Geo
import Proof.GeoBound

/-!
# The footprints of the programs are disjoint

The element index `elem d cuf cif i l` determines the program `i` and the lane `l`: it gives the head
(`% H`) and the flat position (`/ H`), the position gives the sequence (the sequences' position
intervals are disjoint), then the chunk, then the (batch row, head) pair — and in a variable-length
launch the batch row is `0` because `B = 1`. So two programs write different elements of `o`.

A program's reads are from `s` (and, on a variable-length launch, the int tables), which share no
byte with the fresh `o`.
-/

namespace Claims.ChunkCumsum

open TVA

/-! ## The element index determines the program -/

section Disj

variable {d : Inst} {cuf : Nat → d.idx_t.Val} {cif : Nat → Nat → d.idx_t.Val}

/-- Two lanes with the same element have the same head. -/
theorem headOf_eq_of_elem_eq (hd : d.ok) {i j l l' : Nat}
    (h : elem d cuf cif i l = elem d cuf cif j l') : headOf d i = headOf d j := by
  rw [← elem_mod hd i l, ← elem_mod hd j l', h]

/-- Two lanes with the same element have the same flat position. -/
theorem pos_eq_of_elem_eq (hd : d.ok) {i j l l' : Nat}
    (h : elem d cuf cif i l = elem d cuf cif j l') : pos d cuf cif i l = pos d cuf cif j l' := by
  rw [← elem_div hd i l, ← elem_div hd j l', h]

/-- `i` is its (row, batch row, head) triple. -/
theorem row_BH_add (i : Nat) :
    row d i * BH d + batchOf d i * d.H + headOf d i = i := by
  unfold row batchOf headOf lin BH
  have h1 := Nat.div_add_mod i (d.B * d.H)
  have h2 := Nat.div_add_mod (i % (d.B * d.H)) d.H
  calc (i / (d.B * d.H)) * (d.B * d.H) + (i % (d.B * d.H) / d.H) * d.H
        + (i % (d.B * d.H)) % d.H
      = (d.B * d.H) * (i / (d.B * d.H))
          + (d.H * (i % (d.B * d.H) / d.H) + (i % (d.B * d.H)) % d.H) := by ring
    _ = (d.B * d.H) * (i / (d.B * d.H)) + i % (d.B * d.H) := by rw [h2]
    _ = i := h1

/-- On a variable-length launch the batch row is `0`. -/
theorem batchOf_eq_zero (hd : d.ok) (h : d.varlen = true) (i : Nat) :
    batchOf d i = 0 := by
  have hb := batchOf_lt hd i
  have h1 := hd.varlen_B h
  omega

/-- The sequence of a program is determined by its lane's flat position. -/
theorem nOf_eq_of_pos_eq (hd : d.ok) (hA : Assumes d cuf cif)
    {i j l l' : Nat} (hi : i < gridSize d) (hj : j < gridSize d)
    (hei : en d cuf cif i l = true) (hej : en d cuf cif j l' = true) (h : pos d cuf cif i l = pos d cuf cif j l') :
    nOf d cif i = nOf d cif j := by
  have hni : nOf d cif i < nseq d := nOf_lt hd hA hi
  have hnj : nOf d cif j < nseq d := nOf_lt hd hA hj
  have hli : lo d cuf (nOf d cif i) ≤ pos d cuf cif i l := by unfold pos baseOf; omega
  have hlj : lo d cuf (nOf d cif j) ≤ pos d cuf cif j l' := by unfold pos baseOf; omega
  have hhi : pos d cuf cif i l < Claims.ChunkCumsum.hi d cuf (nOf d cif i) := pos_lt_hi hA hni hei
  have hhj : pos d cuf cif j l' < Claims.ChunkCumsum.hi d cuf (nOf d cif j) := pos_lt_hi hA hnj hej
  cases hvv : d.varlen
  · simp only [lo_false cuf hvv, hi_false cuf hvv, nOf_false cif hvv] at hli hhi hlj hhj ⊢
    by_contra hne
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have h1 : (batchOf d i + 1) * d.T ≤ batchOf d j * d.T :=
        Nat.mul_le_mul_right _ (by omega)
      have h2 : (batchOf d i + 1) * d.T = batchOf d i * d.T + d.T := by ring
      omega
    · have h1 : (batchOf d j + 1) * d.T ≤ batchOf d i * d.T :=
        Nat.mul_le_mul_right _ (by omega)
      have h2 : (batchOf d j + 1) * d.T = batchOf d j * d.T + d.T := by ring
      omega
  · by_contra hne
    have hNi : nOf d cif i < d.N := by simpa [nSeq_true hvv] using hni
    have hNj : nOf d cif j < d.N := by simpa [nSeq_true hvv] using hnj
    rw [hi_true cuf hvv (nOf d cif i)] at hhi
    rw [hi_true cuf hvv (nOf d cif j)] at hhj
    rw [lo_true cuf hvv (nOf d cif i)] at hli
    rw [lo_true cuf hvv (nOf d cif j)] at hlj
    rcases Nat.lt_or_gt_of_ne hne with hlt | hgt
    · have hm : nOf d cif i + 1 ≤ nOf d cif j := by omega
      have hmono := cu_mono_le hA hvv hm (by omega : nOf d cif j ≤ d.N)
      have hle : (cu d cuf (nOf d cif i + 1)).toNat ≤ (cu d cuf (nOf d cif j)).toNat :=
        Int.toNat_le_toNat hmono
      omega
    · have hm : nOf d cif j + 1 ≤ nOf d cif i := by omega
      have hmono := cu_mono_le hA hvv hm (by omega : nOf d cif i ≤ d.N)
      have hle : (cu d cuf (nOf d cif j + 1)).toNat ≤ (cu d cuf (nOf d cif i)).toNat :=
        Int.toNat_le_toNat hmono
      omega

/-- The chunk of a program is determined by its lane's flat position and its sequence, provided
the lanes are inside the block (`l, l' < d.BT`). -/
theorem chkOf_eq_of_pos_eq_of_lt (hd : d.ok) {i j l l' : Nat} (hn : nOf d cif i = nOf d cif j)
    (h : pos d cuf cif i l = pos d cuf cif j l') (hl : l < d.BT) (hl' : l' < d.BT) :
    chkOf d cif i = chkOf d cif j := by
  have hBT : 0 < d.BT := by
    obtain ⟨e, he⟩ := hd.bt_pow2
    rw [he]; positivity
  have h1 : chkOf d cif i * d.BT + l = chkOf d cif j * d.BT + l' := by
    unfold pos baseOf at h
    rw [hn] at h
    omega
  have h2 : (chkOf d cif i * d.BT + l) / d.BT = chkOf d cif i := by
    rw [Nat.mul_comm, Nat.mul_add_div hBT, Nat.div_eq_of_lt hl, Nat.add_zero]
  have h3 : (chkOf d cif j * d.BT + l') / d.BT = chkOf d cif j := by
    rw [Nat.mul_comm, Nat.mul_add_div hBT, Nat.div_eq_of_lt hl', Nat.add_zero]
  rw [h1, h3] at h2
  exact h2.symm

/-- Two enabled lanes touching the same element belong to the same program (they need not be the
same lane: `elem_unique` is false as stated). This is the form used by `img_disjoint`. -/
private theorem same_prog (hd : d.ok) (hA : Assumes d cuf cif)
    {i j l l' : Nat} (hi : i < gridSize d) (hj : j < gridSize d)
    (hei : en d cuf cif i l = true) (hej : en d cuf cif j l' = true) (hl : l < d.BT) (hl' : l' < d.BT)
    (h : elem d cuf cif i l = elem d cuf cif j l') : i = j := by
  have hpos : pos d cuf cif i l = pos d cuf cif j l' := pos_eq_of_elem_eq hd h
  have hn : nOf d cif i = nOf d cif j := nOf_eq_of_pos_eq hd hA hi hj hei hej hpos
  have hrow : row d i = row d j := by
    have hc : chkOf d cif i = chkOf d cif j :=
      chkOf_eq_of_pos_eq_of_lt hd hn hpos hl hl'
    cases hvv : d.varlen
    · rw [chkOf_false cif hvv i] at hc
      rw [chkOf_false cif hvv j] at hc
      exact hc
    · have hri : row d i < d.NT := row_lt_NT hd hvv hi
      have hrj : row d j < d.NT := row_lt_NT hd hvv hj
      obtain ⟨hni, -, hci, -⟩ := hA.rows hvv hri
      obtain ⟨hnj, -, hcj, -⟩ := hA.rows hvv hrj
      have hn1 : nOf d cif i = (seqat d cif (row d i)).toNat := nOf_true cif hvv i
      have hn2 : nOf d cif j = (seqat d cif (row d j)).toNat := nOf_true cif hvv j
      have hc1 : chkOf d cif i = (chkat d cif (row d i)).toNat := chkOf_true cif hvv i
      have hc2 : chkOf d cif j = (chkat d cif (row d j)).toNat := chkOf_true cif hvv j
      have hseqeq : seqat d cif (row d i) = seqat d cif (row d j) := by
        have hnat : (seqat d cif (row d i)).toNat = (seqat d cif (row d j)).toNat := by
          rw [← hn1, ← hn2]; exact hn
        omega
      have hchkeq : chkat d cif (row d i) = chkat d cif (row d j) := by
        have hnat : (chkat d cif (row d i)).toNat = (chkat d cif (row d j)).toNat := by
          rw [← hc1, ← hc2]; exact hc
        omega
      by_contra hne
      exact hA.distinct hvv hri hrj hne ⟨hseqeq, hchkeq⟩
  have hbatch : batchOf d i = batchOf d j := by
    cases hvv : d.varlen
    · rw [nOf_false cif hvv i] at hn
      rw [nOf_false cif hvv j] at hn
      exact hn
    · rw [batchOf_eq_zero hd hvv i, batchOf_eq_zero hd hvv j]
  have hhead : headOf d i = headOf d j := headOf_eq_of_elem_eq hd h
  have h1 : row d i * BH d + batchOf d i * d.H + headOf d i = i := row_BH_add i
  have h2 : row d j * BH d + batchOf d j * d.H + headOf d j = j := row_BH_add j
  rw [hrow, hbatch, hhead] at h1
  omega

/-- Two enabled lanes of the block touching the same element are the same lane of the same
program. -/
theorem elem_unique_of_lt (hd : d.ok) (hA : Assumes d cuf cif)
    {i j l l' : Nat} (hi : i < gridSize d) (hj : j < gridSize d)
    (hei : en d cuf cif i l = true) (hej : en d cuf cif j l' = true) (hl : l < d.BT) (hl' : l' < d.BT)
    (h : elem d cuf cif i l = elem d cuf cif j l') : i = j ∧ l = l' := by
  have hij : i = j := same_prog hd hA hi hj hei hej hl hl' h
  refine ⟨hij, ?_⟩
  rw [hij] at h
  exact elem_inj hd h

/-! ## Disjointness of the element sets -/

/-- The elements enabled lanes of distinct programs touch are distinct. -/
theorem img_disjoint (hd : d.ok) (hA : Assumes d cuf cif)
    {i j : Nat} (hi : i < gridSize d) (hj : j < gridSize d) (hij : i ≠ j) :
    Disjoint (Buf.img (elemF d cuf cif i) (enF d cuf cif i)) (Buf.img (elemF d cuf cif j) (enF d cuf cif j)) := by
  rw [Set.disjoint_left]
  rintro x hx hy
  unfold Buf.img elemF enF at hx hy
  obtain ⟨a, hae, rfl⟩ := hx
  obtain ⟨b, hbe, hba⟩ := hy
  exact hij (same_prog hd hA hi hj hae hbe a.1.isLt b.1.isLt hba.symm)

/-- The elements of `o` a program's lanes touch are elements of the tensor `o`. -/
theorem img_sub_oElems (hd : d.ok) (hA : Assumes d cuf cif) {i : Nat} (hi : i < gridSize d) :
    Buf.img (elemF d cuf cif i) (enF d cuf cif i) ⊆ oElems d := by
  intro j hj
  unfold Buf.img elemF enF at hj
  obtain ⟨a, hae, rfl⟩ := hj
  have hn := nOf_lt hd hA hi
  have hp := pos_lt_hi hA hn hae
  have hBT := hi_le_BT hd hA hn
  exact ⟨pos d cuf cif i a.1.val, headOf d i, by omega, headOf_lt d hd i, rfl⟩

/-- The elements of `s` a program's lanes touch are elements of the tensor `s`. -/
theorem img_sub_sElems (hd : d.ok) (hA : Assumes d cuf cif) {i : Nat} (hi : i < gridSize d) :
    Buf.img (elemF d cuf cif i) (enF d cuf cif i) ⊆ sElems d := by
  intro j hj
  unfold Buf.img elemF enF at hj
  obtain ⟨a, hae, rfl⟩ := hj
  have hn := nOf_lt hd hA hi
  have hp := pos_lt_hi hA hn hae
  have hBT := hi_le_BT hd hA hn
  exact ⟨pos d cuf cif i a.1.val, headOf d i, by omega, headOf_lt d hd i, rfl⟩

/-- The written elements of a program are inside the sequence's positions. -/
theorem W_subset_written (hd : d.ok) (hA : Assumes d cuf cif)
    {i : Nat} (hi : i < gridSize d) : W d cuf cif i ⊆ d.o.elems (oWrites d cuf) := by
  have hsub : d.o.elems (Buf.img (elemF d cuf cif i) (enF d cuf cif i)) ⊆ d.o.elems (oWrites d cuf) := by
    refine Buf.elems_mono d.o ?_
    intro j hj
    unfold Buf.img elemF enF at hj
    obtain ⟨a, hae, rfl⟩ := hj
    have hn := nOf_lt hd hA hi
    have hp := pos_lt_hi hA hn hae
    have hlen := hi_sub_lo_le_T hA hn
    have hlo : lo d cuf (nOf d cif i) ≤ pos d cuf cif i a.1.val := by unfold pos baseOf; omega
    refine ⟨nOf d cif i, pos d cuf cif i a.1.val - lo d cuf (nOf d cif i), headOf d i, hn,
      by omega, headOf_lt d hd i, by omega, ?_⟩
    have : lo d cuf (nOf d cif i) + (pos d cuf cif i a.1.val - lo d cuf (nOf d cif i))
        = pos d cuf cif i a.1.val := by omega
    unfold elem oIdx
    rw [this]
  intro x hx
  unfold W at hx
  exact hsub hx

/-- A program's reads of the int tables are elements of those tensors. -/
theorem extraReads_sub (hd : d.ok) (hA : Assumes d cuf cif) {i : Nat} (hi : i < gridSize d)
    (hv : d.varlen = true) :
    extraReads d cif i ⊆ d.chunk_indices.elems (chunk_indicesElems d) ∪
      d.cu_seqlens.elems (cu_seqlensElems d) := by
  have hri : row d i < d.NT := row_lt_NT hd hv hi
  obtain ⟨h0, hN, -, -⟩ := hA.rows hv hri
  have hsN : (seqat d cif (row d i)).toNat < d.N := by omega
  unfold extraReads
  simp only [hv, ite_true]
  intro x hx
  simp only [Set.mem_union] at hx
  have m0 : chunk_indicesIdx d (row d i) 0 ∈ chunk_indicesElems d := ⟨row d i, 0, hri, by omega, rfl⟩
  have m1 : chunk_indicesIdx d (row d i) 1 ∈ chunk_indicesElems d := ⟨row d i, 1, hri, by omega, rfl⟩
  have m2 : cu_seqlensIdx d (seqat d cif (row d i)).toNat ∈ cu_seqlensElems d :=
    ⟨(seqat d cif (row d i)).toNat, by omega, rfl⟩
  have m3 : cu_seqlensIdx d ((seqat d cif (row d i)).toNat + 1) ∈ cu_seqlensElems d :=
    ⟨(seqat d cif (row d i)).toNat + 1, by omega, rfl⟩
  rcases hx with ((hx | hx) | hx) | hx
  · exact Or.inl (Buf.span_sub_elems _ m0 hx)
  · exact Or.inl (Buf.span_sub_elems _ m1 hx)
  · exact Or.inr (Buf.span_sub_elems _ m2 hx)
  · exact Or.inr (Buf.span_sub_elems _ m3 hx)

/-! ## The three disjointness facts -/

/-- Distinct programs write disjoint bytes. -/
theorem W_disjoint (hd : d.ok) (hA : Assumes d cuf cif)
    {i j : Nat} (hi : i < gridSize d) (hj : j < gridSize d) (hij : i ≠ j) :
    Disjoint (W d cuf cif i) (W d cuf cif j) := by
  have himg := img_disjoint hd hA hi hj hij
  unfold W
  exact Buf.elems_disjoint d.o himg

/-- No program writes a byte any program reads: `o` shares no byte with `s` or the tables
(the generated `o_s_disj`, `o_cu_seqlens_disj`, `o_chunk_indices_disj`). -/
theorem W_disjoint_R (hd : d.ok) (hA : Assumes d cuf cif)
    {i j : Nat} (hi : i < gridSize d) (hj : j < gridSize d) :
    Disjoint (W d cuf cif i) (R d cuf cif j) := by
  have hW : W d cuf cif i ⊆ d.o.elems (oElems d) :=
    Buf.elems_mono d.o (img_sub_oElems hd hA hi)
  have hS : d.s.elems (Buf.img (elemF d cuf cif j) (enF d cuf cif j)) ⊆ d.s.elems (sElems d) :=
    Buf.elems_mono d.s (img_sub_sElems hd hA hj)
  unfold R
  refine Disjoint.union_right (hd.o_s_disj.mono hW hS) ?_
  cases hvv : d.varlen
  · simp [extraReads, hvv]
  · have hE := extraReads_sub hd hA hj hvv
    have h1 := hd.o_chunk_indices_disj hvv
    have h2 := hd.o_cu_seqlens_disj hvv
    exact (Disjoint.union_right (h1.mono hW (fun x hx => hx)) (h2.mono hW (fun x hx => hx))).mono_right hE

/-- No program reads a byte it writes. -/
theorem R_disjoint_W (hd : d.ok) (hA : Assumes d cuf cif)
    {i : Nat} (hi : i < gridSize d) : Disjoint (R d cuf cif i) (W d cuf cif i) :=
  (W_disjoint_R hd hA hi hi).symm

/-- A program's writes are disjoint from what any other program reads or writes. -/
theorem hdisj_all (hd : d.ok) (hA : Assumes d cuf cif)
    {i j : Nat} (hi : i < gridSize d) (hj : j < gridSize d) (hij : i ≠ j) :
    Disjoint (W d cuf cif i) (R d cuf cif j ∪ W d cuf cif j) :=
  Disjoint.union_right (W_disjoint_R hd hA hi hj) (W_disjoint hd hA hi hj hij)

end Disj

end Claims.ChunkCumsum
