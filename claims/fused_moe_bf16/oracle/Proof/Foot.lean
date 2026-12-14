import TVA.Proof
import Claim
import Proof.Reads
import Proof.Out
import Proof.Pid

/-!
# Footprints and the assembly of `Post`

Program `i` owns the tile `(pidM i, pidN i)`: the lanes `l < BM` of block `pidM i`, whose flat
index `entryOf (pidM i * BM + l)` is routed, and the columns `pidN i * BN + j < N`. It reads the
elements of the input tensors (`Rfp`), writes its tile of `C` (`Wfp`) and leaves `OutEl` in every
element of it (`Qfp`). The tiles are disjoint (distinct flat indices, distinct column tiles), `C` shares no byte
with the inputs, and every `(f, c)` is covered by the tile of the position that holds `f`; the tiles'
results are the claim's `Post` (`post_of_tiles`).
-/

namespace Claims.FusedMoe

open TVA

/-- The bytes every program may read: the elements of the input tensors (`topk_weights` with
`MUL_ROUTED_WEIGHT`, `sorted_token_ids` without `naive`). -/
def Rfp (d : Inst) : Set Int :=
  d.A.elems (AElems d) ∪ d.B.elems (BElems d) ∪ {x | d.rw = true ∧ x ∈ d.W.elems (WElems d)} ∪
    {x | d.naive = false ∧ x ∈ d.S.elems (SElems d)} ∪ d.EID.elems (EIDElems d) ∪ d.NTP.elems (NTPElems d)

/-- The elements of `C` that block `pm`, column tile `pn` write: lane `l`, column `j`, when the
position is below the padded total, its flat index is routed and the column is inside `N`. -/
def Wset (d : Inst) (init : Mem) (pm pn : Nat) : Set Nat :=
  {x | ∃ l j, l < d.BM ∧ j < d.BN ∧ pm * d.BM + l < ntpOf d init ∧
    entryOf d init (pm * d.BM + l) < (d.nv : Int) ∧ pn * d.BN + j < d.N ∧
    x = (entryOf d init (pm * d.BM + l)).toNat * d.N + (pn * d.BN + j)}

/-- The write footprint of program `i`. -/
def Wfp (d : Inst) (init : Mem) (i : Fin (launch d).size) : Set Int :=
  d.C.elems (Wset d init (pidM d i) (pidN d i))

/-- What a final memory `m` holds at `C[f, c]`, the element of position `pos`: a value `cv`, which
satisfies the clause of `Ensures.out`. -/
def QE (d : Inst) (init m : Mem) (pos f c : Nat) : Prop :=
  ∃ cv : BF16, m.read .bf16 (d.C.ptr (CIdx d f c)).addr = some cv ∧
    OutEl d (Av d init) (Bv d init) (Wv d init) (EIDv d init) f c pos cv

/-- The post-condition of the program of tile `(pm, pn)`: every element of its tile satisfies `QE`. -/
def QT (d : Inst) (init : Mem) (pm pn : Nat) (m : Mem) : Prop :=
  ∀ l j, l < d.BM → j < d.BN → pm * d.BM + l < ntpOf d init →
    entryOf d init (pm * d.BM + l) < (d.nv : Int) → pn * d.BN + j < d.N →
    QE d init m (pm * d.BM + l) (entryOf d init (pm * d.BM + l)).toNat (pn * d.BN + j)

/-- The post-condition of program `i`. -/
def Qfp (d : Inst) (init : Mem) (i : Fin (launch d).size) (m : Mem) : Prop :=
  QT d init (pidM d i) (pidN d i) m

/-- The tile's elements are elements of the tensor `C`. -/
theorem Wset_sub_CElems {d : Inst} {init : Mem} (hpre : Pre d init) (pm pn : Nat) :
    Wset d init pm pn ⊆ CElems d := by
  rintro x ⟨l, j, hl, hj, hpos, hent, hc, rfl⟩
  have h0 := pre_s1 hpre hpos
  refine ⟨(entryOf d init (pm * d.BM + l)).toNat, pn * d.BN + j, ?_, hc, rfl⟩
  omega

/-- The tile's elements are among those the claim says the launch writes. -/
theorem Wset_sub_writes {d : Inst} {init : Mem} (hpre : Pre d init) (pm pn : Nat) :
    Wset d init pm pn ⊆ CWrites d (NTPv d init) (Sv d init) := by
  rintro x ⟨l, j, hl, hj, hpos, hent, hc, rfl⟩
  have h0 := pre_s1 hpre hpos
  have e : entryOf d init (pm * d.BM + l) = (((entryOf d init (pm * d.BM + l)).toNat : Nat) : Int) := by omega
  refine ⟨(entryOf d init (pm * d.BM + l)).toNat, pn * d.BN + j, by omega, hc,
    ⟨pm * d.BM + l, hpos, e⟩, rfl⟩

/-- The tile of program `i` is inside the tensor `C`. -/
theorem Wfp_sub {d : Inst} {init : Mem} (hpre : Pre d init) (i : Fin (launch d).size) :
    Wfp d init i ⊆ d.C.elems (CElems d) :=
  d.C.elems_mono (Wset_sub_CElems hpre _ _)

/-- No program reads what it writes. -/
theorem R_W_disjoint {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (i : Fin (launch d).size) : Disjoint (Rfp d) (Wfp d init i) := by
  have h := Wfp_sub hpre i
  unfold Rfp
  refine Disjoint.union_left (Disjoint.union_left (Disjoint.union_left (Disjoint.union_left
    (Disjoint.union_left ?_ ?_) ?_) ?_) ?_) ?_
  · exact (hd.C_A_disj.mono h le_rfl).symm
  · exact (hd.C_B_disj.mono h le_rfl).symm
  · rw [Set.disjoint_left]
    rintro x ⟨hrw, hx⟩ hxw
    exact Set.disjoint_left.mp (hd.C_W_disj hrw) (h hxw) hx
  · rw [Set.disjoint_left]
    rintro x ⟨hn, hx⟩ hxw
    exact Set.disjoint_left.mp (hd.C_S_disj (by simp [hn])) (h hxw) hx
  · exact (hd.C_EID_disj.mono h le_rfl).symm
  · exact (hd.C_NTP_disj.mono h le_rfl).symm

/-- Two elements of `C` with overlapping bytes are the same element. -/
theorem mem_elems_single {b : Buf .bf16} {S : Set Nat} {x : Nat} {z : Int}
    (h1 : z ∈ b.elems {x}) (h2 : z ∈ b.elems S) : x ∈ S := by
  by_contra hx
  have hdis : Disjoint ({x} : Set Nat) S := Set.disjoint_singleton_left.mpr hx
  exact Set.disjoint_left.mp (b.elems_disjoint hdis) h1 h2

/-- A row-major index `f * N + c` with `c < N` determines `f` and `c`. -/
theorem mul_add_inj {f c f' c' N : Nat} (hc : c < N) (hc' : c' < N) (h : f * N + c = f' * N + c') :
    f = f' ∧ c = c' := by
  have hN : 0 < N := by omega
  have d1 : (c + f * N) / N = f := by
    rw [Nat.add_mul_div_right _ _ hN, Nat.div_eq_of_lt hc, Nat.zero_add]
  have d2 : (c' + f' * N) / N = f' := by
    rw [Nat.add_mul_div_right _ _ hN, Nat.div_eq_of_lt hc', Nat.zero_add]
  have m1 : (c + f * N) % N = c := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc]
  have m2 : (c' + f' * N) % N = c' := by
    rw [Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hc']
  have e : c + f * N = c' + f' * N := by omega
  constructor
  · rw [← d1, ← d2, e]
  · rw [← m1, ← m2, e]

/-- The bytes of an element in a set of elements. -/
theorem mem_elems_of_span {d : DType} (b : Buf d) {S : Set Nat} {x : Nat} {z : Int}
    (hx : x ∈ S) (hz : z ∈ Mem.span d (b.ptr (x : Int)).addr) : z ∈ b.elems S := ⟨x, hx, hz⟩

/-- The tiles of two programs are disjoint. -/
theorem W_disjoint_W {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    {i j : Fin (launch d).size} (hij : i ≠ j) : Disjoint (Wfp d init i) (Wfp d init j) := by
  have hi : (i : Nat) < grid d := lt_of_lt_of_eq i.isLt (launch_size d)
  have hj : (j : Nat) < grid d := lt_of_lt_of_eq j.isLt (launch_size d)
  rw [Wfp, Wfp]
  refine d.C.elems_disjoint ?_
  rw [Set.disjoint_left]
  rintro x ⟨l, k, hl, hk, hpos, hent, hc, rfl⟩ ⟨l', k', hl', hk', hpos', hent', hc', hx⟩
  have h0 := pre_s1 hpre hpos
  have h0' := pre_s1 hpre hpos'
  obtain ⟨hf, hcc⟩ := mul_add_inj hc hc' hx
  have hff : entryOf d init (pidM d i * d.BM + l) = entryOf d init (pidM d j * d.BM + l') := by omega
  have hpp := pre_s2 hpre hpos hpos' hent hff.symm
  have hBM := (cfg_facts hd).1
  have hBN := (cfg_facts hd).2.1
  have hm : pidM d i = pidM d j := by
    have h1 : (pidM d j * d.BM + l') / d.BM = (pidM d i * d.BM + l) / d.BM := by rw [hpp]
    have e1 : (pidM d j * d.BM + l') / d.BM = pidM d j := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hl', Nat.zero_add]
    have e2 : (pidM d i * d.BM + l) / d.BM = pidM d i := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hl, Nat.zero_add]
    omega
  have hn : pidN d i = pidN d j := by
    have e1 : (pidN d j * d.BN + k') / d.BN = pidN d j := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hk', Nat.zero_add]
    have e2 : (pidN d i * d.BN + k) / d.BN = pidN d i := by
      rw [Nat.add_comm, Nat.add_mul_div_right _ _ (by omega), Nat.div_eq_of_lt hk, Nat.zero_add]
    have : (pidN d i * d.BN + k) / d.BN = (pidN d j * d.BN + k') / d.BN := by rw [hcc]
    omega
  exact hij (Fin.ext (pid_inj hd hi hj hm hn))

/-- An index below `n` lies in one of the `cdiv(n, b)` tiles of size `b`. -/
theorem div_lt_cdiv {x n b : Nat} (hb : 0 < b) (hx : x < n) : x / b < (n + b - 1) / b := by
  have h1 : x / b * b ≤ x := Nat.div_mul_le_self x b
  have : x / b + 1 ≤ (n + b - 1) / b := by
    rw [Nat.le_div_iff_mul_le hb, Nat.add_mul, Nat.one_mul]
    omega
  omega

/-- **The element of a routed position** holds a value that satisfies its clause: the tile of the
position's block and of the column's tile has left it. -/
theorem QE_of_tiles {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hQ : ∀ i : Fin (launch d).size, ∃ m, Qfp d init i m ∧ ∀ x ∈ Rfp d ∪ Wfp d init i, fin x = m x)
    {pos f c : Nat} (hpos : pos < ntpOf d init) (hent : entryOf d init pos = (f : Int))
    (hf : f < d.nv) (hc : c < d.N) : QE d init fin pos f c := by
  have hBM := (cfg_facts hd).1
  have hBN := (cfg_facts hd).2.1
  have hpos' := pre_ntpEM hpre
  obtain ⟨p, hp, hpm, hpn⟩ := pid_surj hd (a := pos / d.BM) (b := c / d.BN)
    (div_lt_cdiv (by omega) (by have := hd.EM_le; omega)) (div_lt_cdiv (by omega) hc)
  obtain ⟨m, hQm, hagree⟩ := hQ ⟨p, (launch_size d).symm ▸ hp⟩
  have hl : pos % d.BM < d.BM := Nat.mod_lt _ (by omega)
  have hj : c % d.BN < d.BN := Nat.mod_lt _ (by omega)
  have hposE : pidM d p * d.BM + pos % d.BM = pos := by
    rw [hpm, Nat.mul_comm]; exact Nat.div_add_mod pos d.BM
  have hcE : pidN d p * d.BN + c % d.BN = c := by
    rw [hpn, Nat.mul_comm]; exact Nat.div_add_mod c d.BN
  have h0 := pre_s1 hpre hpos
  have hfE : (entryOf d init pos).toNat = f := by omega
  have hQ' := hQm (pos % d.BM) (c % d.BN) hl hj (by rw [hposE]; exact hpos)
    (by rw [hposE, hent]; exact_mod_cast hf) (by rw [hcE]; exact hc)
  rw [hposE, hcE, hfE] at hQ'
  obtain ⟨cv, hr, hout⟩ := hQ'
  refine ⟨cv, ?_, hout⟩
  have hagree' : ∀ x ∈ Mem.span .bf16 (d.C.ptr (CIdx d f c)).addr, fin x = m x := by
    intro x hx
    refine hagree x (Or.inr ?_)
    refine mem_elems_of_span (d.C) ?_ hx
    show _ ∈ Wset d init (pidM d p) (pidN d p)
    refine ⟨pos % d.BM, c % d.BN, hl, hj, by rw [hposE]; exact hpos,
      by rw [hposE, hent]; exact_mod_cast hf, by rw [hcE]; exact hc, ?_⟩
    rw [hposE, hcE, hfE]; rfl
  rw [Mem.read_congr hagree']; exact hr

/-- An element of `C` that no position holds is unchanged. -/
theorem unrouted_unchanged {d : Inst} {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hfr : ∀ x, (∀ i, x ∉ Wfp d init i) → fin x = init x) {f c : Nat} (hc : c < d.N)
    (hno : ∀ pos, pos < ntpOf d init → entryOf d init pos ≠ (f : Int)) :
    ∀ z ∈ Mem.span .bf16 (d.C.ptr (CIdx d f c)).addr, fin z = init z := by
  intro z hz
  refine hfr z fun i hzi => ?_
  obtain ⟨l, j, hl, hj, hp, he, hcj, hx⟩ :=
    mem_elems_single (b := d.C) (S := Wset d init (pidM d i) (pidN d i)) (x := CIdx d f c)
      (mem_elems_of_span d.C (S := {CIdx d f c}) rfl hz) hzi
  obtain ⟨h1, _⟩ := mul_add_inj hc hcj hx
  have h0 := pre_s1 hpre hp
  exact hno _ hp (by omega)

/-- **The programs' results assemble into the claim's `Post`.** -/
theorem post_of_tiles {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (fin : Mem)
    (hQ : ∀ i : Fin (launch d).size, ∃ m, Qfp d init i m ∧ ∀ x ∈ Rfp d ∪ Wfp d init i, fin x = m x)
    (hfr : ∀ x, (∀ i, x ∉ Wfp d init i) → fin x = init x) : Post d init fin := by
  have hBM := (cfg_facts hd).1
  have hread : ∀ f c, f < d.nv → c < d.N → ∃ cv, fin.read .bf16 (d.C.ptr (CIdx d f c)).addr = some cv := by
    intro f c hf hc
    by_cases hr : ∃ pos, pos < ntpOf d init ∧ entryOf d init pos = (f : Int)
    · obtain ⟨pos, hpos, hent⟩ := hr
      obtain ⟨cv, h, -⟩ := QE_of_tiles hd hpre fin hQ hpos hent hf hc
      exact ⟨cv, h⟩
    · have hno : ∀ pos, pos < ntpOf d init → entryOf d init pos ≠ (f : Int) :=
        fun pos hp he => hr ⟨pos, hp, he⟩
      obtain ⟨v, hv⟩ := Buf.read_some d.C (pre_vc hpre) (hd.C_fits f c hf hc)
      refine ⟨v, ?_⟩
      rw [Mem.read_congr (unrouted_unchanged hpre fin hfr hc hno)]
      exact hv
  refine ⟨Av d init, Bv d init, fun f c => (fin.read .bf16 (d.C.ptr (CIdx d f c)).addr).getD default,
    Wv d init, Sv d init, EIDv d init, NTPv d init, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ⟨?_⟩, ?_⟩
  · intro i0 i1 h0 h1; exact Av_read hd (pre_va hpre) h0 h1
  · intro i0 i1 i2 h0 h1 h2; exact Bv_read hd (pre_vb hpre) h0 h1 h2
  · intro f c hf hc
    obtain ⟨cv, h⟩ := hread f c hf hc
    show _ = some ((fin.read .bf16 (d.C.ptr (CIdx d f c)).addr).getD default)
    rw [h]; rfl
  · intro hrw f hf
    obtain ⟨v, hv⟩ := Buf.read_some d.W (pre_vw hpre hrw) (hd.W_fits hrw f hf)
    show _ = some ((init.read .f32 (d.W.ptr (WIdx d f)).addr).getD default)
    rw [hv]; rfl
  · intro hn f hf
    obtain ⟨v, hv⟩ := Buf.read_some d.S (pre_vs hpre (by simpa using hn)) (hd.S_fits hn f hf)
    show _ = some ((init.read .i32 (d.S.ptr (SIdx d f)).addr).getD default)
    rw [hv]; rfl
  · intro f hf
    obtain ⟨v, hv⟩ := Buf.read_some d.EID (pre_ve hpre) (hd.EID_fits f hf)
    show _ = some ((init.read .i32 (d.EID.ptr (EIDIdx d f)).addr).getD default)
    rw [hv]; rfl
  · intro f hf
    obtain ⟨v, hv⟩ := Buf.read_some d.NTP (pre_vn hpre) (hd.NTP_fits f hf)
    show _ = some ((init.read .i32 (d.NTP.ptr (NTPIdx d f)).addr).getD default)
    rw [hv]; rfl
  · intro f hf c hc pos hpos hent
    obtain ⟨cv, hr, hout⟩ := QE_of_tiles hd hpre fin hQ hpos hent hf hc
    have : (fin.read .bf16 (d.C.ptr (CIdx d f c)).addr).getD default = cv := by rw [hr]; rfl
    rw [this]; exact hout
  · intro z hz
    exact hfr z fun i hzi => hz (d.C.elems_mono (Wset_sub_writes hpre _ _) hzi)

end Claims.FusedMoe
