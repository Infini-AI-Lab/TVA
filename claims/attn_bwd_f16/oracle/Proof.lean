import Claim
import TVA.Proof
import Proof.Footprint
import Proof.Bridge

/-!
# `attn_bwd_f16`: the claim

Program `i` of the grid `(N_CTX/128, 1, BATCH·N_HEAD)` is the block of `128` key (and query) rows
`128·pidX` of head `head`: it reads inputs (`inBytes`), writes its rows of `dq`, `dk`, `dv` (`Wp`)
and leaves the clauses of the claim in them (`Qp`: `DvQ`, `DkQ`, `DqQ`).

1. `Defs`, `Numeric`, `Pair`: the numbers. A computed `float16` `P` and `dS` of one pair are within
   the claim's bounds (`pair_good`); an accumulator lane over the rows processed so far is within
   `accB` of the exact sum (`AccInv`, one step by `AccInv.step`, the whole by `AccInv.final`).
2. `Lanes`, `Scalars`, `Basic`: the index arithmetic: pointer tiles, loads and stores of a head's
   rows, the `int32` head offsets, the launch is valid.
3. `Dkdv`, `Dq`: the two loops (`_attn_bwd_dkdv`, `_attn_bwd_dq`), each walked once for the masked
   and the unmasked call (`dkdv_safe`, `dq_safe`), one trip at a time (`dkdv_good`, `dq_good`).
4. `Stages`, `Outputs`, `Program`: the stages of the two loops, the stored values (`dv_spec`,
   `dk_spec`, `dq_spec`), and `safe_program`, the walk of the kernel body.
5. `Head`, `Facts`, `Bridge`: the values of one head (`HeadV`), what one program leaves in one element
   (`ElemOut`: the clause of the generated `Ensures`, `DvQ`, `DkQ`, `DqQ`), the generated `Inst.ok`
   fields in the form the walk uses (`hd.q_len`, `hd.out_in`, ...), and the finiteness guards of the
   claim's numbers on a covered head. All numbers are the claim's own (`pBound`, `dvTol`, ...).
6. `Footprint`, here: distinct programs write disjoint tiles, the outputs share no byte with the
   inputs, `post_of_programs` proves the generated `Post` from the programs' elements, and
   `correct_of_safe` gives `main`.
-/

namespace Claims.AttnBwd

open TVA

/-- A program's tile is inside the tensor. -/
theorem tile_sub {d : Inst} (hd : d.ok) {i : Nat} (hi : i < gx d * 1 * G d) :
    tileSet d i ⊆ tSet d := by
  have hp := pidX_lt hi
  have hg := mul_gx hd
  exact tileEl_sub d (head_lt hi) (by nlinarith)

/-- A program writes only output bytes. -/
theorem Wp_sub_out {d : Inst} (hd : d.ok) {i : Nat} (hi : i < gx d * 1 * G d) :
    Wp d i ⊆ outBytes d := by
  have h := tile_sub hd hi
  exact Set.union_subset_union (Set.union_subset_union (d.DQ.elems_mono h) (d.DK.elems_mono h))
    (d.DV.elems_mono h)

/-- Distinct programs write disjoint bytes. -/
theorem Wp_disjoint {d : Inst} (hd : d.ok) {i j : Nat} (hi : i < gx d * 1 * G d)
    (hj : j < gx d * 1 * G d) (hij : i ≠ j) : Disjoint (Wp d i) (Wp d j) := by
  have hs := tileSet_disjoint hd hi hj hij
  have ti := tile_sub hd hi
  have tj := tile_sub hd hj
  unfold Wp
  refine Disjoint.union_left (Disjoint.union_left ?_ ?_) ?_ <;>
    refine Disjoint.union_right (Disjoint.union_right ?_ ?_) ?_
  · exact d.DQ.elems_disjoint hs
  · exact hd.dq_dk.mono (d.DQ.elems_mono ti) (d.DK.elems_mono tj)
  · exact hd.dq_dv.mono (d.DQ.elems_mono ti) (d.DV.elems_mono tj)
  · exact hd.dq_dk.symm.mono (d.DK.elems_mono ti) (d.DQ.elems_mono tj)
  · exact d.DK.elems_disjoint hs
  · exact hd.dk_dv.mono (d.DK.elems_mono ti) (d.DV.elems_mono tj)
  · exact hd.dq_dv.symm.mono (d.DV.elems_mono ti) (d.DQ.elems_mono tj)
  · exact hd.dk_dv.symm.mono (d.DV.elems_mono ti) (d.DK.elems_mono tj)
  · exact d.DV.elems_disjoint hs

/-- A memory that agrees with `m` on an element's bytes leaves the same clause in that element. -/
theorem elemOut_transfer {d : Inst} {init fin m : Mem} {B : Buf .f16} {b r j : Nat}
    {cl : HeadV d → F16 → Prop} (h : ElemOut d init m B b r j cl)
    (hag : ∀ x ∈ Mem.span .f16 (B.ptr ((eIdx d b r j : Nat) : Int)).addr, fin x = m x) :
    ElemOut d init fin B b r j cl := by
  obtain ⟨c, hc, hs⟩ := h
  exact ⟨c, by rw [← hc]; exact Mem.read_congr hag, hs⟩

/-- A value read back from memory (`default` where the read fails, which it does not on a valid buffer). -/
def pickV {dt : DType} (m : Mem) (B : Buf dt) (k : Int) : DType.Val dt :=
  (m.read dt (B.ptr k).addr).getD default

/-- **One element of the three outputs** `(b, r, j)`: its program leaves the clauses of the claim in the final
memory. -/
theorem elem_out {d : Inst} (hd : d.ok) {init fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Qp d init i m ∧ ∀ x ∈ inBytes d ∪ Wp d i, fin x = m x)
    {b r j : Nat} (hb : b < G d) (hr : r < d.N_CTX) (hj : j < d.HEAD_DIM) :
    ElemOut d init fin d.DV b r j (fun hv c => DvQ d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b r j c) ∧
    ElemOut d init fin d.DK b r j (fun hv c => DkQ d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b r j c) ∧
    ElemOut d init fin d.DQ b r j (fun hv c => DqQ d hv.Q hv.K hv.V hv.DO hv.M hv.D hv.b r j c) := by
  have hgx := mul_gx hd
  have hpos : 0 < gx d := by
    have : 0 < d.N_CTX := by omega
    omega
  have hi0 : b * gx d + r / 128 < (launch d).size := by
    rw [launch_size]
    have : r / 128 < gx d := by omega
    calc b * gx d + r / 128 < b * gx d + gx d := by omega
      _ = (b + 1) * gx d := by ring
      _ ≤ G d * gx d := Nat.mul_le_mul_right _ hb
      _ = gx d * 1 * G d := by ring
  obtain ⟨m, hQ, hagree⟩ := hloc ⟨b * gx d + r / 128, hi0⟩
  have hhead : head d (b * gx d + r / 128) = b := by
    unfold head; rw [Nat.add_comm, Nat.add_mul_div_right _ _ hpos, Nat.div_eq_of_lt (by omega)]
    simp
  have hpid : pidX d (b * gx d + r / 128) = r / 128 := by
    unfold pidX; rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt (by omega)]
  have hr128 : 128 * (r / 128) + r % 128 = r := Nat.div_add_mod r 128 |>.symm ▸ rfl
  obtain ⟨h1, h2, h3⟩ := hQ (r % 128) j (Nat.mod_lt _ (by norm_num)) hj
  simp only [hhead, hpid, hr128] at h1 h2 h3
  have hmem : eIdx d b r j ∈ tileSet d (b * gx d + r / 128) :=
    ⟨r % 128, j, Nat.mod_lt _ (by norm_num), hj, by rw [hhead, hpid, hr128]⟩
  refine ⟨elemOut_transfer h1 fun x hx => hagree x (Or.inr ?_),
    elemOut_transfer h2 fun x hx => hagree x (Or.inr ?_),
    elemOut_transfer h3 fun x hx => hagree x (Or.inr ?_)⟩
  · exact Or.inr (d.DV.span_sub_elems hmem hx)
  · exact Or.inl (Or.inr (d.DK.span_sub_elems hmem hx))
  · exact Or.inl (Or.inl (d.DQ.span_sub_elems hmem hx))

/-- **Every program's rows and the frame give `Post`**: the values the claim speaks of are those
read back from the initial memory (inputs) and the final memory (outputs); element `(b, r, j)` of an
output is the clause of the claim that its program leaves (`ElemOut`), at the values of head `b`. -/
theorem post_of_programs {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Qp d init i m ∧ ∀ x ∈ inBytes d ∪ Wp d i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ Wp d i) → fin x = init x) : Post d init fin := by
  obtain ⟨hQv, hKv, hVv, hDOv, hDQv, hDKv, hDVv, hMv, hDv⟩ := hpre
  have hN := hd.n_mod
  have hD := hd.hD
  -- the values read back
  let pk : (m : Mem) → (B : Buf .f16) → Nat → Nat → F16 :=
    fun m B i0 i1 => pickV m B ((i0 * d.HEAD_DIM + i1 : Nat) : Int)
  let pm : (m : Mem) → (B : Buf .f32) → Nat → F32 := fun m B i0 => pickV m B ((i0 : Nat) : Int)
  have rd16 : ∀ (B : Buf .f16), B.Valid init → ∀ i0 i1, i0 * d.HEAD_DIM + i1 < B.len →
      init.read .f16 (B.ptr ((i0 * d.HEAD_DIM + i1 : Nat) : Int)).addr = some (pk init B i0 i1) := by
    intro B hB i0 i1 h
    obtain ⟨v, hv⟩ := Buf.read_some B hB h
    simp only [pk, pickV, hv, Option.getD_some]
  have rd32 : ∀ (B : Buf .f32), B.Valid init → ∀ i0, i0 < B.len →
      init.read .f32 (B.ptr ((i0 : Nat) : Int)).addr = some (pm init B i0) := by
    intro B hB i0 h
    obtain ⟨v, hv⟩ := Buf.read_some B hB h
    simp only [pm, pickV, hv, Option.getD_some]
  -- every output element is read
  have outs : ∀ i0 j, i0 < d.Z * d.H * d.N_CTX → j < d.HEAD_DIM →
      (∃ c, fin.read .f16 (d.DV.ptr ((i0 * d.HEAD_DIM + j : Nat) : Int)).addr = some c) ∧
      (∃ c, fin.read .f16 (d.DK.ptr ((i0 * d.HEAD_DIM + j : Nat) : Int)).addr = some c) ∧
      (∃ c, fin.read .f16 (d.DQ.ptr ((i0 * d.HEAD_DIM + j : Nat) : Int)).addr = some c) := by
    intro i0 j h0 hj
    have hNpos : 0 < d.N_CTX := by
      rcases Nat.eq_zero_or_pos d.N_CTX with h | h
      · simp [h] at h0
      · exact h
    have hb : i0 / d.N_CTX < G d := by
      rw [Nat.div_lt_iff_lt_mul hNpos]; simpa [G, mul_comm, mul_assoc] using h0
    have hr := Nat.mod_lt i0 hNpos
    obtain ⟨⟨c1, hc1, -⟩, ⟨c2, hc2, -⟩, ⟨c3, hc3, -⟩⟩ := elem_out hd hloc hb hr hj
    have hi : (i0 / d.N_CTX * d.N_CTX + i0 % d.N_CTX) = i0 := by
      rw [Nat.mul_comm]; exact Nat.div_add_mod i0 d.N_CTX
    unfold eIdx at hc1 hc2 hc3
    rw [hi] at hc1 hc2 hc3
    exact ⟨⟨c1, hc1⟩, ⟨c2, hc2⟩, ⟨c3, hc3⟩⟩
  have holds : ∀ b, b < G d →
      (⟨pk init d.Q, pk init d.K, pk init d.V, pk init d.DO, pm init d.M, pm init d.D, b⟩ : HeadV d).Holds
        d init b := by
    intro b hb
    have hi : ∀ r, r < d.N_CTX → b * d.N_CTX + r < d.Z * d.H * d.N_CTX := by
      intro r hr
      have : (b + 1) * d.N_CTX ≤ G d * d.N_CTX := Nat.mul_le_mul_right _ hb
      simp only [G] at this ⊢; nlinarith
    refine ⟨rfl, fun r hr => ?_⟩
    have hi := hi r hr
    refine ⟨fun c hc => ⟨?_, ?_, ?_, ?_⟩, ?_, ?_⟩
    · exact rd16 d.Q hQv (b * d.N_CTX + r) c (hd.Q_fits _ c hi hc)
    · exact rd16 d.K hKv (b * d.N_CTX + r) c (hd.K_fits _ c hi hc)
    · exact rd16 d.V hVv (b * d.N_CTX + r) c (hd.V_fits _ c hi hc)
    · exact rd16 d.DO hDOv (b * d.N_CTX + r) c (hd.DO_fits _ c hi hc)
    · exact rd32 d.M hMv (b * d.N_CTX + r) (hd.M_fits _ hi)
    · exact rd32 d.D hDv (b * d.N_CTX + r) (hd.D_fits _ hi)
  refine ⟨pk init d.Q, pk init d.K, pk init d.V, pk init d.DO, pk fin d.DQ, pk fin d.DK, pk fin d.DV,
    pm init d.M, pm init d.D, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ⟨?_, ?_, ?_⟩, ?_⟩
  · intro i0 i1 h0 h1; exact rd16 d.Q hQv i0 i1 (hd.Q_fits i0 i1 h0 h1)
  · intro i0 i1 h0 h1; exact rd16 d.K hKv i0 i1 (hd.K_fits i0 i1 h0 h1)
  · intro i0 i1 h0 h1; exact rd16 d.V hVv i0 i1 (hd.V_fits i0 i1 h0 h1)
  · intro i0 i1 h0 h1; exact rd16 d.DO hDOv i0 i1 (hd.DO_fits i0 i1 h0 h1)
  · intro i0 i1 h0 h1
    obtain ⟨c, hc⟩ := (outs i0 i1 h0 h1).2.2
    simp only [DQIdx, pk, pickV, hc, Option.getD_some]
  · intro i0 i1 h0 h1
    obtain ⟨c, hc⟩ := (outs i0 i1 h0 h1).2.1
    simp only [DKIdx, pk, pickV, hc, Option.getD_some]
  · intro i0 i1 h0 h1
    obtain ⟨c, hc⟩ := (outs i0 i1 h0 h1).1
    simp only [DVIdx, pk, pickV, hc, Option.getD_some]
  · intro i0 h0; exact rd32 d.M hMv i0 (hd.M_fits i0 h0)
  · intro i0 h0; exact rd32 d.D hDv i0 (hd.D_fits i0 h0)
  · intro b hb r hr j hj hH
    have hbG : b < G d := hb
    obtain ⟨c, hc, hspec⟩ := (elem_out hd hloc hbG hr hj).1
    have hcc : pk fin d.DV (b * d.N_CTX + r) j = c := by
      simp only [pk, pickV] at hc ⊢
      rw [show (b * d.N_CTX + r) * d.HEAD_DIM + j = eIdx d b r j from rfl, hc, Option.getD_some]
    rw [hcc]
    have h0 := hspec (⟨pk init d.Q, pk init d.K, pk init d.V, pk init d.DO, pm init d.M, pm init d.D, b⟩ :
      HeadV d) (holds b hbG)
    exact h0 hH
  · intro b hb r hr j hj hH
    have hbG : b < G d := hb
    obtain ⟨c, hc, hspec⟩ := (elem_out hd hloc hbG hr hj).2.1
    have hcc : pk fin d.DK (b * d.N_CTX + r) j = c := by
      simp only [pk, pickV] at hc ⊢
      rw [show (b * d.N_CTX + r) * d.HEAD_DIM + j = eIdx d b r j from rfl, hc, Option.getD_some]
    rw [hcc]
    have h0 := hspec (⟨pk init d.Q, pk init d.K, pk init d.V, pk init d.DO, pm init d.M, pm init d.D, b⟩ :
      HeadV d) (holds b hbG)
    exact h0 hH
  · intro b hb r hr j hj hH
    have hbG : b < G d := hb
    obtain ⟨c, hc, hspec⟩ := (elem_out hd hloc hbG hr hj).2.2
    have hcc : pk fin d.DQ (b * d.N_CTX + r) j = c := by
      simp only [pk, pickV] at hc ⊢
      rw [show (b * d.N_CTX + r) * d.HEAD_DIM + j = eIdx d b r j from rfl, hc, Option.getD_some]
    rw [hcc]
    have h0 := hspec (⟨pk init d.Q, pk init d.K, pk init d.V, pk init d.DO, pm init d.M, pm init d.D, b⟩ :
      HeadV d) (holds b hbG)
    exact h0 hH
  · intro z hz
    exact hfr z fun i hzi => hz (by
      have := Wp_sub_out hd (lt_of_lt_of_eq i.isLt (launch_size d)) hzi
      simp only [outBytes] at this
      rw [DQElems_eq d hD, DKElems_eq d hD, DVElems_eq d hD]
      exact this)

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP (d : Inst) hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  refine correct_of_safe (fun _ => inBytes d) (fun i => Wp d i) (fun i m => Qp d init i m)
    (launch_valid hd) (fun i => safe_program (E := (launch d).env P) hP hd hpre i) ?_ ?_ ?_
  · intro i j hij
    have hi : (i : Nat) < gx d * 1 * G d := lt_of_lt_of_eq i.isLt (launch_size d)
    have hj : (j : Nat) < gx d * 1 * G d := lt_of_lt_of_eq j.isLt (launch_size d)
    refine Disjoint.union_right ?_ (Wp_disjoint hd hi hj (fun h => hij (Fin.ext h)))
    exact hd.out_in.symm.symm.mono (Wp_sub_out hd hi) le_rfl
  · intro i
    have hi : (i : Nat) < gx d * 1 * G d := lt_of_lt_of_eq i.isLt (launch_size d)
    exact hd.out_in.symm.mono le_rfl (Wp_sub_out hd hi)
  · intro fin hloc hfr
    exact post_of_programs hd hpre hloc hfr

end Claims.AttnBwd
