import Proof.Consts
import TVA.Proof
import Proof.Foot

/-!
# The claim's `Post` from the programs' results

`post_of_Q`: if every program's final memory satisfies `Qg` on its tile, and bytes no program
writes are unchanged, then the generated `Post` holds. The value functions it names are the ones
read from the initial memory (`V.q`, …), and `o` read from the final memory.
-/

open TVA
namespace Claims.ChunkFwdO

/-- A column lies in a value block. -/
theorem div_lt_nVB {d : Inst} (hd : d.ok) {e : Nat} (he : e < d.V) : e / d.bk < nVB d := by
  have hb := bk_pos hd
  unfold nVB
  have h1 : e / d.bk * d.bk ≤ e := Nat.div_mul_le_self _ _
  have h2 : (e / d.bk).succ * d.bk = e / d.bk * d.bk + d.bk := Nat.succ_mul _ _
  exact (Nat.le_div_iff_mul_le hb).mpr (by omega)

section Ok
variable {d : Inst} {V : Vv d} {r t j e : Nat}

/-- Finite state entries, in the two forms the generated conditions use. -/
theorem hh_ok_of {x : Nat} (h : hhfin d V.h r j x e) : hh_ok d V.h r j x e := by
  unfold hhfin at h
  unfold hh_ok
  split at h
  · exact ⟨fun _ => h, fun hn => absurd ‹_› hn⟩
  · exact ⟨fun hs => absurd hs ‹_›, fun _ => h⟩

theorem lhh_ok_of {x : Nat} (h : hhfin d V.h r j x e) : lhh_ok d V.h r j x e := by
  unfold hhfin at h
  unfold lhh_ok
  split at h
  · exact ⟨fun _ => h, fun hn => absurd ‹_› hn⟩
  · exact ⟨fun hs => absurd hs ‹_›, fun _ => h⟩

/-- `InRange` gives every finiteness guard the generated `ref` and `tol` need. -/
theorem InRange.guards (h : V.InRange r t j e) (ht : t < V.rowHi r) :
    ref_ok d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e ∧
      tol_ok d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e := by
  obtain ⟨c1, c2, c3, c4, c5, c6, c7, c8, c9, c10⟩ := h.parts
  have hAq : ∀ s, V.rowLo r ≤ s → s < t + 1 → Aqk_ok d V.q V.k t s j := fun s h1 h2 x hx =>
    ⟨(c1 x hx).1, c2 s h1 h2 x hx⟩
  have hPA : ∀ s, V.rowLo r ≤ s → s < t + 1 → PA_ok d V.q V.k t s j := fun s h1 h2 x hx =>
    ⟨(c1 x hx).1, c2 s h1 h2 x hx⟩
  have hgam : (d.useGamma = true → gam_ok d V.gg j) := fun hG => (c4 hG).1.2.1
  have hwok : ∀ s, V.rowLo r ≤ s → s < t + 1 → wgt_ok d V.g V.gg r t s j := fun s h1 h2 =>
    ⟨fun hG => ⟨((c5 hG).2 s h1 h2).2.1, ((c5 hG).2 s h1 h2).2.2.1⟩,
      fun _ hGm => hgam hGm⟩
  have hq : QS_ok d V.q V.h r t j e := fun x hx => ⟨(c1 x hx).1, hh_ok_of (c1 x hx).2⟩
  have hpq : PQS_ok d V.q V.h r t j e := fun x hx => ⟨(c1 x hx).1, lhh_ok_of (c1 x hx).2⟩
  have hv : ∀ s, V.rowLo r ≤ s → s < t + 1 → (V.v s j e).isFinite = true := fun s h1 h2 =>
    c3 s h1 (by omega)
  have hgate : gate_ok d V.g V.gg V.cu V.ci r t j := c7.1
  have hsig : sig_ok d := c10.1
  have href : ref_ok d V.q V.k V.v V.h V.g V.gg V.cu V.ci r t j e :=
    ⟨hsig, hgate, hq, fun s h1 h2 => ⟨hAq s h1 h2, hwok s h1 h2, hv s h1 h2⟩⟩
  refine ⟨href, href, hsig, fun s h1 h2 => ⟨hAq s h1 h2, hwok s h1 h2, hv s h1 h2⟩, hgam,
    ⟨hgate, hpq, fun s h1 h2 => ⟨hwok s h1 h2, hPA s h1 h2, hv s h1 h2⟩⟩,
    ⟨hgate, hpq, fun s h1 h2 => ⟨hwok s h1 h2, hPA s h1 h2, hv s h1 h2⟩⟩⟩

end Ok

/-- **`Post`** from the programs' post-conditions. -/
theorem post_of_Q {d : Inst} (hd : d.ok) (V : Vv d) (hpre : Pre d V.m0) {fin : Mem}
    (hloc : ∀ i : Nat, i < grid0 d * (d.B * d.HV) → ∃ m : Mem,
      Qg V (geoOf V i) (geoOf V i).itg m ∧ ∀ x ∈ Rs d ∪ Wg d (geoOf V i), fin x = m x)
    (hfr : ∀ x, (∀ i : Nat, i < grid0 d * (d.B * d.HV) → x ∉ Wg d (geoOf V i)) → fin x = V.m0 x) :
    Post d V.m0 fin := by
  have hb := bk_pos hd
  -- the elements of the chunks' tokens are the elements some program writes
  have hprog : ∀ r t j e : Nat, r < nrows d → V.rowLo r ≤ t → t < V.rowHi r → j < d.HV → e < d.V →
      ∃ cv : BF16, fin.read .bf16 (d.o.ptr (oIdx d t j e)).addr = some cv ∧
        (V.InRange r t j e → cv.isFinite = true ∧ |cv.toReal - V.ref r t j e| ≤ V.tol r t j e) := by
    intro r t j e hr ht1 ht2 hj he
    have hv : e / d.bk < nVB d := div_lt_nVB hd he
    obtain ⟨hlt, -, -⟩ := progOf_lt hd hr hj hv
    obtain ⟨hiv, hih, hitg⟩ := geoOf_progOf hd V hr hj hv
    set i := progOf d r j (e / d.bk) with hi
    obtain ⟨m, hQ, hagree⟩ := hloc i hlt
    have hg := geoOf_ok hd V hlt
    set g := geoOf V i with hgdef
    rw [hitg] at hg hQ
    have hlo := hg.lo_eq
    have hhi := hg.hi_eq
    have hk : t - g.lo < BT := by
      simp only [BT] at *; omega
    have hrow : g.rowOk (t - g.lo) := by
      unfold Geo.rowOk; unfold Geo.lo at *; simp only [BT] at *; omega
    have hc : e % d.bk < d.bk := Nat.mod_lt _ hb
    have hcol : g.colOk d (e % d.bk) := by
      unfold Geo.colOk; rw [hiv]; have := Nat.div_add_mod' e d.bk; omega
    obtain ⟨cv, hread, hrange⟩ := hQ (t - g.lo) (e % d.bk) hk hc hrow hcol
    have ht' : g.lo + (t - g.lo) = t := by omega
    have he' : g.iv * d.bk + e % d.bk = e := by
      rw [hiv]; exact Nat.div_add_mod' e d.bk
    rw [ht', hih, he'] at hread
    rw [ht', hih, he'] at hrange
    refine ⟨cv, ?_, hrange⟩
    rw [← hread]
    refine Mem.read_congr fun x hx => hagree x (Or.inr ?_)
    refine d.o.span_sub_elems (S := tileS d g) ?_ hx
    exact ⟨t - g.lo, e % d.bk, hk, hc, hrow, hcol, by rw [ht', hih, he']⟩
  have hfrW : ∀ z, z ∉ d.o.elems (oWrites d V.cu V.ci) → fin z = V.m0 z := by
    intro z hz
    refine hfr z fun i hi hzW => hz ?_
    have hg := geoOf_ok hd V hi
    exact d.o.elems_mono (tileS_written hg) hzW
  -- every element of `o` can be read from the final memory
  have horead : ∀ i0 i1 i2 : Nat, i0 < d.B * d.T → i1 < d.HV → i2 < d.V →
      ∃ cv : BF16, fin.read .bf16 (d.o.ptr (oIdx d i0 i1 i2)).addr = some cv := by
    intro i0 i1 i2 h0 h1 h2
    by_cases hw : ∃ r, r < nrows d ∧ V.rowLo r ≤ i0 ∧ i0 < V.rowHi r
    · obtain ⟨r, hr, h3, h4⟩ := hw
      obtain ⟨cv, hrd, -⟩ := hprog r i0 i1 i2 hr h3 h4 h1 h2
      exact ⟨cv, hrd⟩
    · push Not at hw
      have hlt : oIdx d i0 i1 i2 < d.o.len := by
        have := hd.o_fits i0 i1 i2 h0 h1 h2; exact this
      obtain ⟨c, hc⟩ := d.o.read_some hpre.o_valid hlt
      refine ⟨c, ?_⟩
      rw [← hc]
      refine Mem.read_congr fun x hx => hfrW x fun hxW => ?_
      obtain ⟨jj, hjj, hxx⟩ := hxW
      obtain ⟨r, q2, j2, c2, hr, hq2, hj2, hc2, hlt2, rfl⟩ := hjj
      have hspan := d.o.span_disjoint (i := (oIdx d i0 i1 i2 : Nat)) (j := (oIdx d (V.rowLo r + q2) j2 c2 : Nat))
      by_cases heq : oIdx d i0 i1 i2 = oIdx d (V.rowLo r + q2) j2 c2
      · obtain ⟨hteq, -, -⟩ := oIdx_inj h1 hj2 h2 hc2 heq
        have hteq' : i0 = V.rowLo r + q2 := hteq
        have hlt2' : V.rowLo r + q2 < V.rowHi r := hlt2
        have := hw r hr (by omega)
        omega
      · exact Set.disjoint_left.mp (hspan (by exact_mod_cast heq)) hx hxx
  -- choose the final values of `o`
  refine ⟨V.q, V.k, V.v, V.h, V.g, V.gg,
    fun i0 i1 i2 => (fin.read .bf16 (d.o.ptr (oIdx d i0 i1 i2)).addr).getD default,
    V.cu, V.ci, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i0 i1 i2 h0 h1 h2
    exact flatBF_holds V hpre.q_valid _ (hd.q_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 h0 h1 h2
    exact flatBF_holds V hpre.k_valid _ (hd.k_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 h0 h1 h2
    exact flatBF_holds V hpre.v_valid _ (hd.v_fits i0 i1 i2 h0 h1 h2)
  · intro i0 i1 i2 i3 h0 h1 h2 h3
    exact flatBF_holds V hpre.h_valid _ (hd.h_fits i0 i1 i2 i3 h0 h1 h2 h3)
  · intro hG i0 i1 h0 h1
    exact flatF32_holds V (hpre.g_valid hG) _ (hd.g_fits hG i0 i1 h0 h1)
  · intro hGm i0 h0
    exact flatF32_holds V (hpre.gg_valid hGm) _ (hd.gg_fits hGm i0 h0)
  · intro i0 i1 i2 h0 h1 h2
    obtain ⟨cv, hcv⟩ := horead i0 i1 i2 h0 h1 h2
    simp only [hcv, Option.getD_some]
  · exact V.hcu
  · exact V.hci
  · refine ⟨fun r hr t h1 h2 j hj e he hin => ?_⟩
    obtain ⟨cv, hcv, hrange⟩ := hprog r t j e hr h1 h2 hj he
    obtain ⟨hf, hb⟩ := hrange hin
    have hov : (fin.read .bf16 (d.o.ptr (oIdx d t j e)).addr).getD default = cv := by
      simp only [hcv, Option.getD_some]
    obtain ⟨hr1, hr2⟩ := hin.guards h2
    refine ⟨?_, ?_⟩
    · show ((fin.read .bf16 (d.o.ptr (oIdx d t j e)).addr).getD default).isFinite = true
      rw [hov]; exact hf
    · refine ⟨?_, hr1, hr2, ?_⟩
      · show ((fin.read .bf16 (d.o.ptr (oIdx d t j e)).addr).getD default).isFinite = true
        rw [hov]; exact hf
      · show |((fin.read .bf16 (d.o.ptr (oIdx d t j e)).addr).getD default).toReal - V.ref r t j e| ≤ V.tol r t j e
        rw [hov]; exact hb
  · exact hfrW

end Claims.ChunkFwdO
