import Proof.Basic

/-!
# `dcp_local_seq_lens_i32`: one program

The generated `gen_dcp_local_seq_lens_kernel`, walked line by line: the block load of `seq_lens`
(masked by `num_reqs`, no `other`: the disabled lanes hold any value), `//` and `%` by the positive
`dcp_size * cp_interleave` (defined on every lane, whatever it holds), the exact `int32`
arithmetic, `tl.where`, and the block store (masked by `max_num_reqs`).
-/

namespace Claims.DcpLocalSeqLens

open TVA Block

theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    {p : Nat} (hp : p < G d) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d p) (W d p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hfit := fits hd hp
  have hM := hd.M_int32
  have hN := hd.N_int32
  have hlo := out_len hd
  have hls := sl_len hd
  have hD1 := hd.d_pos
  have hI1 := hd.i_pos
  have hDI := hd.di_le
  have hRD := hd.r_lt
  obtain ⟨hvo, hvs, slf, hslr, hA⟩ := hpre
  have hsl : ∀ j, j < d.N → 0 ≤ (d.seq_lens.val init j).toInt := fun j hj => by
    have h := hslr j hj; simp only [seq_lensIdx] at h; rw [Buf.val_of_read h]; exact hA.lens j hj
  have howned := fun {s : ℤ} (hs : 0 ≤ s) => owned_eq d hI1 hRD hs
  obtain ⟨M, N, D, R_, I, out, sl⟩ := d
  dsimp only at hM hN hlo hls hD1 hI1 hDI hRD hvo hvs hsl howned
  simp only [model, Translated.Claims.DcpLocalSeqLens.dcp_local_seq_lens_kernel,
    Translated.Claims.DcpLocalSeqLens.gen_dcp_local_seq_lens_kernel, offs_eq, mask_eq, hc]
  set d : Inst := ⟨M, N, D, R_, I, out, sl⟩ with hdd
  -- the scalars
  have hIle : I ≤ D * I := Nat.le_mul_of_pos_left I (by omega)
  have hDle : D ≤ D * I := Nat.le_mul_of_pos_right D (by omega)
  have hIv : (IntV.ofNat I : I32).toInt = (I : ℤ) := IntV.I32.toInt_ofNat (by omega)
  have hRI : R_ * I < D * I := Nat.mul_lt_mul_of_pos_right hRD (by omega)
  have hDIv : (IntV.ofNat D * IntV.ofNat I : I32).toInt = ((D * I : ℕ) : ℤ) :=
    IntV.mul_nat (IntV.I32.toInt_ofNat (by omega)) hIv hDI
  have hRIv : (IntV.ofNat R_ * IntV.ofNat I : I32).toInt = ((R_ * I : ℕ) : ℤ) :=
    IntV.mul_nat (IntV.I32.toInt_ofNat (by omega)) hIv (by have := hRI; omega)
  have hDIpos : (0 : ℤ) < (IntV.ofNat D * IntV.ofNat I : I32).toInt := by
    rw [hDIv]; have : 0 < D * I := Nat.mul_pos (by omega) (by omega); omega
  -- line 54: the masked block load (no `other`: the lanes past `num_reqs` hold any value)
  refine safe_load_block sl hfit hN hls hvs (fun z hz => hz) (other := none) fun v hv _ => ?_
  -- lines 57-58: `//` and `%` by `dcp_size * cp_interleave > 0`, defined on every lane
  refine safe_idiv (fun i => div?_some hDIpos) fun rd hrd => ?_
  refine safe_irem (fun i => rem?_some hDIpos) fun rm hrm => ?_
  have hbc : ∀ i, (bc (IntV.ofNat D * IntV.ofNat I) : Tensor [128] I32).get i =
      IntV.ofNat D * IntV.ofNat I := fun _ => rfl
  simp only [hbc] at hrd hrm
  -- line 65: the block store, masked by `max_num_reqs`
  refine safe_last ?_
  refine safe_store_block out hfit hM hlo hvo (fun z hz => hz) fun m' hm' _ _ => safe_ret ?_
  intro j hj
  obtain ⟨l, rfl⟩ := tile_lane' hj
  refine ⟨_, hm' l hj.2.2, ?_⟩
  have hml := Block.mask_lane hfit hN l
  show (if (mask p 128 N).get1 l then _ else _ : I32).toInt = val d init (p * 128 + l)
  rw [hml]
  by_cases hl : p * 128 + l < N
  · -- a request: the lane read its length `s ≥ 0`
    simp only [hl, decide_true, ↓reduceIte, val, show (p * 128 + l < d.N) = (p * 128 + l < N) from rfl]
    have hs0 := hsl _ hl
    have hpk : sl.val init (p * 128 + l) = v.get1 l := Buf.val_of_read (hv l hl)
    rw [hpk] at hs0 ⊢
    generalize hs : (v.get1 l).toInt = s at hs0
    have hq : (rd.get1 l).toInt = s / ((D * I : ℕ) : ℤ) := by
      show (rd.get (l, ())).toInt = _
      rw [IntV.toInt_of_div? (hrd (l, ())) (by rw [← hs] at hs0; exact hs0) hDIpos, hDIv]; rw [← hs]; rfl
    have hr : (rm.get1 l).toInt = s % ((D * I : ℕ) : ℤ) := by
      show (rm.get (l, ())).toInt = _
      rw [IntV.toInt_of_rem? (hrm (l, ())) (by rw [← hs] at hs0; exact hs0) hDIpos, hDIv]; rw [← hs]; rfl
    rw [howned hs0]
    -- the lane's arithmetic, exact in `int32`
    have hDI0 : (0 : ℤ) < ((D * I : ℕ) : ℤ) := by have := Nat.mul_pos (by omega : 0 < D) (by omega : 0 < I); omega
    have hsb : s < 2 ^ 31 := by
      have := IntV.sfits_toInt (v.get1 l); rw [IntV.I32.sfits_iff, hs] at this; exact this.2
    generalize hqd : s / ((D * I : ℕ) : ℤ) = q at hq
    generalize hrd' : s % ((D * I : ℕ) : ℤ) = r at hr
    have hdm : ((D * I : ℕ) : ℤ) * q + r = s := by rw [← hqd, ← hrd']; exact Int.mul_ediv_add_emod s _
    have hr0 : 0 ≤ r := by rw [← hrd']; exact Int.emod_nonneg _ (by omega)
    have hrlt : r < ((D * I : ℕ) : ℤ) := by rw [← hrd']; exact Int.emod_lt_of_pos _ hDI0
    have hq0 : 0 ≤ q := by rw [← hqd]; exact Int.ediv_nonneg hs0 (by omega)
    have hqI : q * (I : ℤ) ≤ ((D * I : ℕ) : ℤ) * q := by
      push_cast
      have : (I : ℤ) ≤ (D : ℤ) * I := by exact_mod_cast hIle
      nlinarith
    have hRIc : ((R_ * I : ℕ) : ℤ) < ((D * I : ℕ) : ℤ) := by exact_mod_cast hRI
    have hDIc : ((D * I : ℕ) : ℤ) < 2 ^ 31 := by exact_mod_cast hDI
    have hIc : (I : ℤ) ≤ ((D * I : ℕ) : ℤ) := by exact_mod_cast hIle
    have e1 : (rm.get1 l - IntV.ofNat R_ * IntV.ofNat I : I32).toInt = r - ((R_ * I : ℕ) : ℤ) :=
      IntV.toInt_sub hr hRIv (IntV.I32.sfits (by omega) (by omega))
    have e2 : ((rm.get1 l - IntV.ofNat R_ * IntV.ofNat I).max (IntV.ofInt 0) : I32).toInt =
        max (r - ((R_ * I : ℕ) : ℤ)) 0 := by
      rw [IntV.toInt_max, e1, IntV.toInt_ofInt_zero]
    have e3 : (((rm.get1 l - IntV.ofNat R_ * IntV.ofNat I).max (IntV.ofInt 0)).min (IntV.ofNat I) : I32).toInt =
        min (max (r - ((R_ * I : ℕ) : ℤ)) 0) (I : ℤ) := by
      rw [IntV.toInt_min, e2, hIv]
    have hqI0 : 0 ≤ q * (I : ℤ) := mul_nonneg hq0 (by positivity)
    have hqIs : q * (I : ℤ) ≤ s := by linarith
    have e4 : (rd.get1 l * IntV.ofNat I : I32).toInt = q * (I : ℤ) :=
      IntV.toInt_mul hq hIv (IntV.I32.sfits (by omega) (by omega))
    have hmn : min (max (r - ((R_ * I : ℕ) : ℤ)) 0) (I : ℤ) ≤ r := by omega
    have hmn0 : 0 ≤ min (max (r - ((R_ * I : ℕ) : ℤ)) 0) (I : ℤ) := by omega
    show (rd.get1 l * IntV.ofNat I +
      ((rm.get1 l - IntV.ofNat R_ * IntV.ofNat I).max (IntV.ofInt 0)).min (IntV.ofNat I) : I32).toInt = _
    have hsum : q * (I : ℤ) + min (max (r - ((R_ * I : ℕ) : ℤ)) 0) (I : ℤ) ≤ s := by linarith
    exact IntV.toInt_add e4 e3 (IntV.I32.sfits (by omega) (by omega))
  · simp only [hl, decide_false, Bool.false_eq_true, ↓reduceIte, val,
      show (p * 128 + l < d.N) = (p * 128 + l < N) from rfl]
    exact IntV.toInt_ofInt_zero

end Claims.DcpLocalSeqLens
