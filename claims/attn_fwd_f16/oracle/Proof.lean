import Proof.Helpers
import TVA.Proof
import Proof.Walk

/-!
# The proof of `attn_fwd_f16`

One program computes one `128`-row query tile of one head: it loops over the keys in blocks of
`64` with an online softmax and stores the tile of `o` and of `M`.

0. `Proof.Vals`: the generated claim's data as the walk uses it (the value functions `qf`, `kf`, `vf`
   read from the initial memory, the attended keys, the host descriptors, and the facts taken from
   `Inst.ok` and `HeadOk`: lengths, disjointness, scale, the finiteness guards).
1. `Proof.Online`, `Proof.Step`, `Proof.Row`, `Proof.Final`: the error analysis of a row, as pure
   real arithmetic. A row's state after `t` blocks is within a closed form of the exact one
   (`InvM`, `InvL`, `InvA`); each block preserves it (`trip_m`, `trip_l`, `trip_a`); at the end,
   `acc / l`, the rounding to `float16` and `m + log₂ l` are within the claim's tolerances
   (`ratio_facts`, `out_bound`, `lse_bound`, using `Proof.Relax`: the fine bound is below `epsO`
   and `epsM`).
2. `Proof.Lane`, `Proof.Trip`, `Proof.Trips`, `Proof.Plain`, `Proof.Mask`: one trip of the key loop.
   Float operations become real-number statements (`Proof.Lane`); a row's trip, masked or not,
   turns the exponents and the rest of the operations into the next invariants (`trip_core`);
   all rows give the next `StateOK` (`trip_state`); the unmasked and the masked (causal) bodies
   are walked (`safe_plain_trip`, `safe_masked_trip`; masked lanes get weight `0`).
3. `Proof.Loop`, `Proof.Walk`: the `tl.range` loop is walked by trips (`safe_keyloop`), and one
   program line by line (`safe_program`): it reads `q`, `k`, `v`, writes its tile of `o` and `M`,
   and leaves `Qpost` (`Proof.Post`, `Proof.Tile`, `Proof.Link` connect tiles and rows to the claim).
4. `Proof.Outer`: the launch is valid and the programs' footprints are disjoint.
5. `main`: `correct_of_safe` composes the programs; the tiles cover `o` and `M`, and the generated
   `Post` is read off the programs' results (the values of `o` and `M` are read from the final memory).
-/

namespace Claims.AttnFwd

open TVA

/-- **The claim.** -/
theorem main : claim.Holds := by
  intro P hP d hd init hpre
  show Correct ((launch d).env P) (model d) (launch d) init (Post d init)
  have hG := G_pos hd
  have hsize := launch_size d
  have hbh : ∀ i : Fin (launch d).size, (i : Nat) / G d < d.Z * d.H := fun i =>
    (Nat.div_lt_iff_lt_mul hG).mpr (by
      have := lt_of_lt_of_eq i.isLt hsize; rwa [Nat.mul_comm] at this)
  have hsm : ∀ i : Fin (launch d).size, (i : Nat) % G d < G d := fun i => Nat.mod_lt _ hG
  refine correct_of_safe (fun _ => Rset d) (fun i => Wset d (i / G d) (i % G d))
    (fun i m => Qpost d init (i / G d) (i % G d) m) (launch_valid hd)
    (fun i => safe_program hd hP hpre i) ?_ ?_ ?_
  · intro i j hij
    refine Disjoint.union_right (Wset_disjoint_R hd (hbh i) (hsm i)) (Wset_disjoint hd (hbh i) (hsm i)
      (hbh j) (hsm j) fun ⟨h1, h2⟩ => hij (Fin.ext ?_))
    have := Nat.div_add_mod (i : Nat) (G d)
    have := Nat.div_add_mod (j : Nat) (G d)
    rw [h1, h2] at *
    omega
  · intro i
    exact (Wset_disjoint_R hd (hbh i) (hsm i)).symm
  · intro fin hloc hfr
    have hindex : ∀ bh n, bh < d.Z * d.H → n < d.N_CTX →
        ∃ i : Fin (launch d).size, (i : Nat) / G d = bh ∧ (i : Nat) % G d = n / 128 := by
      intro bh n hbh hn
      have hsm : n / 128 < G d := by
        have := G_mul hd; omega
      refine ⟨⟨n / 128 + G d * bh, ?_⟩, ?_, ?_⟩
      · rw [hsize]; nlinarith
      · show (n / 128 + G d * bh) / G d = bh
        rw [Nat.add_mul_div_left _ _ hG, Nat.div_eq_of_lt hsm, zero_add]
      · show (n / 128 + G d * bh) % G d = n / 128
        rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hsm]
    -- each element of `o` and of `M`: the value its program wrote, with the program's bounds
    have hO : ∀ bh n e, bh < d.Z * d.H → n < d.N_CTX → e < d.HEAD_DIM →
        ∃ c : F16, fin.read .f16 (d.o.ptr (idx d bh n e : Int)).addr = some c ∧
          (HeadOkAt d init bh → c.isFinite = true ∧ ∀ X : ℝ, X ≤ 2 ^ 10 →
            (∀ j ∈ keys d n, sigma d * scoreMag d (qf d init) (kf d init) bh n j ≤ X) →
            |c.toReal - attnRef d (qf d init) (kf d init) (vf d init) bh n e| ≤
              epsO d X * attnMag d (qf d init) (kf d init) (vf d init) bh n e + 2 ^ (-24 : ℤ)) := by
      intro bh n e hbh hn he
      obtain ⟨i, h1, h2⟩ := hindex bh n hbh hn
      obtain ⟨m, hQ, hagree⟩ := hloc i
      rw [h1, h2] at hQ
      have hnr : n / 128 * 128 + n % 128 = n := by omega
      obtain ⟨c, hc, hspec⟩ := (hQ (n % 128) (Nat.mod_lt _ (by norm_num))).1 e he
      rw [hnr] at hc hspec
      refine ⟨c, ?_, hspec⟩
      have hmem : idx d bh n e ∈ oTile d bh (n / 128) :=
        ⟨n % 128, Nat.mod_lt _ (by norm_num), e, he, by rw [hnr]⟩
      rw [Mem.read_congr (m₂ := m) (fun x hx => hagree x (Or.inr (by
        rw [h1, h2]; exact Or.inl (d.o.span_sub_elems hmem hx))))]
      exact hc
    have hM : ∀ bh n, bh < d.Z * d.H → n < d.N_CTX →
        ∃ c : F32, fin.read .f32 (d.M.ptr ((bh * d.N_CTX + n : Nat) : Int)).addr = some c ∧
          (HeadOkAt d init bh → c.isFinite = true ∧ ∀ X : ℝ, X ≤ 2 ^ 10 →
            (∀ j ∈ keys d n, sigma d * scoreMag d (qf d init) (kf d init) bh n j ≤ X) →
            |c.toReal - lseRef d (qf d init) (kf d init) bh n| ≤ epsM d X) := by
      intro bh n hbh hn
      obtain ⟨i, h1, h2⟩ := hindex bh n hbh hn
      obtain ⟨m, hQ, hagree⟩ := hloc i
      rw [h1, h2] at hQ
      have hnr : n / 128 * 128 + n % 128 = n := by omega
      obtain ⟨c, hc, hspec⟩ := (hQ (n % 128) (Nat.mod_lt _ (by norm_num))).2
      rw [hnr] at hc hspec
      refine ⟨c, ?_, hspec⟩
      have hmem : bh * d.N_CTX + n ∈ mTile d bh (n / 128) :=
        ⟨n % 128, Nat.mod_lt _ (by norm_num), by rw [hnr]⟩
      rw [Mem.read_congr (m₂ := m) (fun x hx => hagree x (Or.inr (by
        rw [h1, h2]; exact Or.inr (d.M.span_sub_elems hmem hx))))]
      exact hc
    -- the tensors' values: the initial `q`, `k`, `v`, the final `o` and `M`
    have hrow : ∀ i0, i0 < d.Z * d.H * d.N_CTX → i0 / d.N_CTX < d.Z * d.H ∧ i0 % d.N_CTX < d.N_CTX ∧
        i0 = i0 / d.N_CTX * d.N_CTX + i0 % d.N_CTX := fun i0 hi0 => by
      have hN := hd.n_mul.1
      refine ⟨(Nat.div_lt_iff_lt_mul hN).mpr hi0, Nat.mod_lt _ hN, ?_⟩
      have := Nat.div_add_mod i0 d.N_CTX
      rw [Nat.mul_comm] at this; exact this.symm
    refine ⟨qf d init, kf d init, vf d init, fun i0 i1 => rd16 fin d.o (oIdx d i0 i1),
      fun i0 => (fin.read .f32 (d.M.ptr (MIdx d i0)).addr).getD default, ?_, ?_, ?_, ?_, ?_, ⟨?_, ?_⟩, ?_⟩
    · intro i0 i1 h0 h1
      obtain ⟨x, hx⟩ := Buf.read_some d.q hpre.1 (hd.q_fits i0 i1 h0 h1)
      rw [show qf d init i0 i1 = x from rd16_of_read hx]; exact hx
    · intro i0 i1 h0 h1
      obtain ⟨x, hx⟩ := Buf.read_some d.k hpre.2.1 (hd.k_fits i0 i1 h0 h1)
      rw [show kf d init i0 i1 = x from rd16_of_read hx]; exact hx
    · intro i0 i1 h0 h1
      obtain ⟨x, hx⟩ := Buf.read_some d.v hpre.2.2.1 (hd.v_fits i0 i1 h0 h1)
      rw [show vf d init i0 i1 = x from rd16_of_read hx]; exact hx
    · intro i0 i1 h0 h1
      obtain ⟨hb, hn, hi⟩ := hrow i0 h0
      obtain ⟨c, hc, -⟩ := hO (i0 / d.N_CTX) (i0 % d.N_CTX) i1 hb hn h1
      have hc' : fin.read .f16 (d.o.ptr (oIdx d i0 i1 : Nat)).addr = some c := by
        rw [show oIdx d i0 i1 = idx d (i0 / d.N_CTX) (i0 % d.N_CTX) i1 by unfold oIdx idx; rw [← hi]]
        exact hc
      show fin.read .f16 (d.o.ptr (oIdx d i0 i1 : Nat)).addr = some (rd16 fin d.o (oIdx d i0 i1))
      rw [rd16_of_read hc']; exact hc'
    · intro i0 h0
      obtain ⟨hb, hn, hi⟩ := hrow i0 h0
      obtain ⟨c, hc, -⟩ := hM (i0 / d.N_CTX) (i0 % d.N_CTX) hb hn
      have hc' : fin.read .f32 (d.M.ptr (MIdx d i0 : Nat)).addr = some c := by
        rw [show i0 / d.N_CTX * d.N_CTX + i0 % d.N_CTX = i0 from hi.symm] at hc
        exact hc
      show fin.read .f32 (d.M.ptr (MIdx d i0 : Nat)).addr = some ((fin.read .f32 (d.M.ptr (MIdx d i0)).addr).getD default)
      rw [hc']; rfl
    · intro bh hbh n hn e he hH
      obtain ⟨c, hc, hspec⟩ := hO bh n e hbh hn he
      have hcv : rd16 fin d.o (oIdx d (bh * d.N_CTX + n) e) = c := rd16_of_read hc
      obtain ⟨hf, hb⟩ := hspec hH
      beta_reduce
      rw [hcv]
      exact ⟨hf, fun X hX hk => ⟨hf, hH.attnRef_ok' hd hn e he, hH.attnMag_ok' hd hn e he,
        hb X (by exact_mod_cast hX) (fun j hj => (hk j (mem_keys.mp hj).1 (mem_keys.mp hj).2).2.2)⟩⟩
    · intro bh hbh n hn hH
      obtain ⟨c, hc, hspec⟩ := hM bh n hbh hn
      have hcv : (fin.read .f32 (d.M.ptr ((bh * d.N_CTX + n : Nat) : Int)).addr).getD default = c := by
        rw [hc]; rfl
      obtain ⟨hf, hb⟩ := hspec hH
      simp only [MIdx]
      rw [hcv]
      exact ⟨hf, fun X hX hk => ⟨hf, hH.lseRef_ok' hd hn,
        hb X (by exact_mod_cast hX) (fun j hj => (hk j (mem_keys.mp hj).1 (mem_keys.mp hj).2).2.2)⟩⟩
    · intro z hz
      rw [(elems_eq hd).2.2.2.1, (elems_eq hd).2.2.2.2] at hz
      refine hfr z fun i hzi => hz ?_
      have hbhi := hbh i
      have hsmi := hsm i
      unfold Wset at hzi
      rcases hzi with hzi | hzi
      · exact Or.inl (d.o.elems_mono (oTile_sub hd hbhi hsmi) hzi)
      · exact Or.inr (d.M.elems_mono (mTile_sub hd hbhi hsmi) hzi)

end Claims.AttnFwd
