import Claim
import TVA.Proof
import Proof.Basic
import Proof.Facts
import Proof.Geo
import Proof.GeoBound
import Proof.GeoCover
import Proof.GeoDisj

/-!
# The programs' results give the postcondition

Every position of every sequence and every head is some program's lane (`cover_exists`), so the
program's `Q` gives the value `o` holds there; the other elements of `o` are unchanged (the frame
clause), so they still hold a value. The generated `Post` is proved from these directly: the
value functions are read off the memories (`sVal`, `oVal`).
-/

namespace Claims.ChunkCumsum

open TVA

/-- The value of `s[i0, i1]` in `init` (the memory holds one: `s` is valid). -/
def sVal (d : Inst) (init : Mem) (i0 i1 : Nat) : F32 :=
  (init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr).getD default

/-- The value of `o[i0, i1]` in `fin`. -/
def oVal (d : Inst) (fin : Mem) (i0 i1 : Nat) : F32 :=
  (fin.read .f32 (d.o.ptr (oIdx d i0 i1)).addr).getD default

/-- Each element of a valid `s` holds its value. -/
theorem sVal_read {d : Inst} (hd : d.ok) {init : Mem} (hvs : d.s.Valid init) {i0 i1 : Nat}
    (h0 : i0 < d.B * d.T) (h1 : i1 < d.H) :
    init.read .f32 (d.s.ptr (sIdx d i0 i1)).addr = some (sVal d init i0 i1) := by
  obtain ⟨v, hv⟩ := Buf.read_some d.s hvs (hd.s_fits i0 i1 h0 h1)
  simp only [sVal, hv, Option.getD_some]

/-- A `Nat` index `a * H + b` with `b < H` determines `a` and `b`. -/
theorem idx_inj {H a b c e : Nat} (hH : 0 < H) (hb : b < H) (he : e < H)
    (h : a * H + b = c * H + e) : a = c ∧ b = e := by
  have h1 : (a * H + b) / H = a := by
    rw [Nat.mul_comm, Nat.mul_add_div hH, Nat.div_eq_of_lt hb, Nat.add_zero]
  have h2 : (c * H + e) / H = c := by
    rw [Nat.mul_comm, Nat.mul_add_div hH, Nat.div_eq_of_lt he, Nat.add_zero]
  have hac : a = c := by rw [← h1, ← h2, h]
  subst hac
  exact ⟨rfl, by omega⟩

section Post

variable {d : Inst} {cuf : Nat → d.idx_t.Val} {cif : Nat → Nat → d.idx_t.Val}

/-- **The programs' results give `Post`**: each lane's program left its value, every other byte is
unchanged, and the coverage lemmas say every position is some lane. -/
theorem main_post (hd : d.ok) (hA : Assumes d cuf cif) {init fin : Mem}
    (hvs : d.s.Valid init) (hvo : d.o.Valid init)
    (hcu : d.varlen = true → ∀ i0, i0 < (d.N + 1) →
      init.read d.idx_t (d.cu_seqlens.ptr (cu_seqlensIdx d i0)).addr = some (cuf i0))
    (hloc : ∀ i : Fin (launch d).size, ∃ m : Mem,
      Q d (sVal d init) cuf cif (i : Nat) m ∧
        ∀ x ∈ R d cuf cif (i : Nat) ∪ W d cuf cif (i : Nat), fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d cuf cif (i : Nat)) → fin x = init x) :
    Post d init fin := by
  -- a covered element: the program whose lane touches it left its value
  have lane : ∀ n, n < nseq d → ∀ p, lo d cuf n ≤ p → p < hi d cuf n → ∀ h, h < d.H →
      ∃ v : F32, fin.read .f32 (d.o.ptr (oIdx d p h)).addr = some v ∧
        (inrange d (sVal d init) cuf n p h →
          v.isFinite = true ∧ (v.isFinite = true ∧ sig_ok d ∧ refsum_ok d (sVal d init) cuf n p h ∧
            tol_ok d (sVal d init) cuf n p h ∧
            |v.toReal - sig d * refsum d (sVal d init) cuf n p h| ≤ tol d (sVal d init) cuf n p h)) := by
    intro n hn p hp1 hp2 h hh
    obtain ⟨i, l, hig, hl, he, hn', hp', hh'⟩ := cover_exists hd hA hn hp1 hp2 hh
    have hfin : i < (launch d).size := by rw [launch_size]; exact hig
    obtain ⟨m, hQ, hagree⟩ := hloc ⟨i, hfin⟩
    simp only [] at hQ hagree
    obtain ⟨v, hread, hprop⟩ := hQ l hl he
    have helem : elem d cuf cif i l = oIdx d p h := by
      unfold elem oIdx
      rw [hp', hh']
    have hmem : elem d cuf cif i l ∈ Buf.img (elemF d cuf cif i) (enF d cuf cif i) := by
      refine ⟨(⟨l, hl⟩, ()), ?_, rfl⟩
      simp only [enF]
      exact he
    refine ⟨v, ?_, ?_⟩
    · rw [← helem]
      refine (Mem.read_congr (m₁ := fin) (m₂ := m) ?_).trans hread
      intro x hx
      exact hagree x (Or.inr (Buf.span_sub_elems d.o hmem hx))
    · intro hIR
      rw [← hn', ← hp', ← hh'] at hIR
      have := hprop hIR
      rwa [hn', hp', hh'] at this
  -- every element of `o` still holds a value
  have oread : ∀ i0 i1, i0 < d.B * d.T → i1 < d.H →
      fin.read .f32 (d.o.ptr (oIdx d i0 i1)).addr = some (oVal d fin i0 i1) := by
    intro i0 i1 h0 h1
    by_cases hcov : ∃ n, n < nseq d ∧ lo d cuf n ≤ i0 ∧ i0 < hi d cuf n
    · obtain ⟨n, hn, hp1, hp2⟩ := hcov
      obtain ⟨v, hv, -⟩ := lane n hn i0 hp1 hp2 i1 h1
      simp only [oVal, hv, Option.getD_some]
    · have hfr' : ∀ x ∈ Mem.span .f32 (d.o.ptr (oIdx d i0 i1)).addr, fin x = init x := by
        intro x hx
        refine hfr x (fun i hxi => ?_)
        have hW := W_subset_written hd hA (i := (i : Nat)) (lt_of_lt_of_eq i.isLt (launch_size d)) hxi
        obtain ⟨e, he, hxe⟩ := hW
        have hee : (e : Int) = (oIdx d i0 i1 : Int) := by
          by_contra hne
          exact Set.disjoint_left.mp (d.o.span_disjoint hne) hxe hx
        have hee' : e = oIdx d i0 i1 := by exact_mod_cast hee
        subst hee'
        obtain ⟨n, q, h', hn, hq, hh', hq2, heq⟩ := he
        obtain ⟨h3, -⟩ := idx_inj hd.H_pos hh' h1 heq.symm
        exact hcov ⟨n, hn, by omega, by omega⟩
      rw [Mem.read_congr hfr']
      obtain ⟨v, hv⟩ := Buf.read_some d.o hvo (hd.o_fits i0 i1 h0 h1)
      rw [hv]
      simp only [oVal]
      rw [Mem.read_congr hfr', hv, Option.getD_some]
  refine ⟨sVal d init, oVal d fin, cuf, fun i0 i1 h0 h1 => sVal_read hd hvs h0 h1, oread, hcu,
    ⟨?_⟩, fun z hz => hfr z fun i hzi =>
      hz (W_subset_written hd hA (lt_of_lt_of_eq i.isLt (launch_size d)) hzi)⟩
  intro n hn p hp1 hp2 h hh hin
  obtain ⟨v, hv, hprop⟩ := lane n hn p hp1 hp2 h hh
  have : oVal d fin p h = v := by simp only [oVal, hv, Option.getD_some]
  rw [this]
  exact hprop hin

end Post

end Claims.ChunkCumsum
