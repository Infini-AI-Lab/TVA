import Proof.Body

/-!
# The launch, the footprints, and `Post`

The launch is valid; the programs' tiles of `p` are disjoint (`pIdx` is injective on the tensor,
and a program is determined by its part, group and tile); no program reads `p`; and the
programs' results, assembled, give `Post` (`post_of_Q`).
-/

namespace Claims.WoAPartial

open TVA

set_option maxHeartbeats 1600000

/-- **The launch is valid.** -/
theorem launch_valid {d : Inst} (hd : d.ok) : (launch d).Valid :=
  ⟨by simp [launch], by simp [launch], by simp [launch],
    by rw [launch_size]; norm_num, rfl, rfl, rfl, hd.blocks⟩

/-- `(s·K + a) / K = s` and `(s·K + a) % K = a` for `a < K`. -/
theorem mixed_eq {K s1 s2 a1 a2 : Nat} (h1 : a1 < K) (h2 : a2 < K) (h : s1 * K + a1 = s2 * K + a2) :
    s1 = s2 ∧ a1 = a2 := by
  have hK : 0 < K := by omega
  have e1 : (s1 * K + a1) / K = s1 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hK, Nat.div_eq_of_lt h1, Nat.zero_add]
  have e2 : (s2 * K + a2) / K = s2 := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ hK, Nat.div_eq_of_lt h2, Nat.zero_add]
  have hs : s1 = s2 := by rw [← e1, ← e2, h]
  subst hs
  exact ⟨rfl, by omega⟩

/-- `pIdx` is injective on the elements of `p`. -/
theorem pIdx_inj_full {d : Inst} {s1 r1 g1 n1 s2 r2 g2 n2 : Nat} (hr1 : r1 < d.M) (hr2 : r2 < d.M)
    (hg1 : g1 < 2) (hg2 : g2 < 2) (hn1 : n1 < 1024) (hn2 : n2 < 1024)
    (h : pIdx d s1 r1 g1 n1 = pIdx d s2 r2 g2 n2) : s1 = s2 ∧ r1 = r2 ∧ g1 = g2 ∧ n1 = n2 := by
  unfold pIdx at h
  have hK1 : r1 * (2 * 1024) + g1 * 1024 + n1 < d.M * 2 * 1024 := by nlinarith
  have hK2 : r2 * (2 * 1024) + g2 * 1024 + n2 < d.M * 2 * 1024 := by nlinarith
  obtain ⟨hs, ha⟩ := mixed_eq (s1 := s1) (s2 := s2) hK1 hK2 (by linarith)
  exact ⟨hs, by omega, by omega, by omega⟩

/-- A program's tile is part of `p`. -/
theorem W_sub {d : Inst} (i : Fin (launch d).size) : W d i ⊆ d.p.elems (pElems d) := by
  have hi : (i : Nat) < 256 := lt_of_lt_of_eq i.isLt (launch_size d)
  have hs := sOf_lt hi
  refine d.p.elems_mono ?_
  rintro e ⟨r, j, hr, hj, rfl⟩
  exact ⟨sOf i, r, gOf i, tOf i * 64 + j, hs, hr, gOf_lt i,
    by have := tOf_lt i; omega, rfl⟩

/-- No program reads what it (or any program) writes. -/
theorem rw_disjoint {d : Inst} (hd : d.ok) (i : Fin (launch d).size) : Disjoint (R d) (W d i) :=
  Disjoint.union_left (hd.p_x_disj.symm.mono_right (W_sub i))
    (hd.p_w_disj.symm.mono_right (W_sub i))

/-- A program is its tile, group and part: `i = tOf i + 16·gOf i + 32·sOf i`. -/
theorem prog_eq (i : Nat) : i = tOf i + 16 * gOf i + 32 * sOf i := by
  unfold tOf gOf sOf; omega

/-- **The tiles of distinct programs are disjoint**, and none meets the inputs. -/
theorem w_disjoint {d : Inst} (hd : d.ok) {i j : Fin (launch d).size} (hij : i ≠ j) :
    Disjoint (W d i) (R d ∪ W d j) := by
  refine Disjoint.union_right (rw_disjoint hd i).symm ?_
  refine d.p.elems_disjoint (Set.disjoint_left.mpr ?_)
  rintro e ⟨r1, j1, hr1, hj1, rfl⟩ ⟨r2, j2, hr2, hj2, he⟩
  have ht1 := tOf_lt i
  have ht2 := tOf_lt j
  obtain ⟨hs, -, hg, hn⟩ := pIdx_inj_full hr1 hr2 (gOf_lt i) (gOf_lt j) (by omega) (by omega) he
  apply hij
  apply Fin.ext
  rw [prog_eq i, prog_eq j, hs, hg]
  have : tOf i = tOf j := by omega
  rw [this]

/-- **Every element of `p` holds what its program left.** -/
theorem lane_of_Q {d : Inst} {init fin : Mem}
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init i m ∧ ∀ x ∈ R d ∪ W d i, fin x = m x)
    {s r g n : Nat} (hs : s < 8) (hr : r < d.M) (hg : g < 2) (hn : n < 1024) :
    LaneOut d init fin s r g n := by
  have hlt : n / 64 + 16 * g + 32 * s < (launch d).size := by rw [launch_size]; omega
  set i : Fin (launch d).size := ⟨n / 64 + 16 * g + 32 * s, hlt⟩ with hi_def
  have hiv : (i : Nat) = n / 64 + 16 * g + 32 * s := rfl
  obtain ⟨m₀, hQ, hagree⟩ := hloc i
  have hti : tOf i = n / 64 := by rw [hiv]; unfold tOf; omega
  have hgi : gOf i = g := by rw [hiv]; unfold gOf; omega
  have hsi : sOf i = s := by rw [hiv]; unfold sOf; omega
  have hnn : n / 64 * 64 + n % 64 = n := by omega
  have h := hQ r (n % 64) hr (Nat.mod_lt _ (by norm_num))
  rw [hti, hgi, hsi, hnn] at h
  obtain ⟨v, hread, hkeep⟩ := h
  refine ⟨v, ?_, hkeep⟩
  have hmem : pIdx d s r g n ∈ tileElems d (sOf i) (gOf i) (tOf i) :=
    ⟨r, n % 64, hr, Nat.mod_lt _ (by norm_num), by rw [hti, hgi, hsi, hnn]⟩
  rw [← hread]
  exact Mem.read_congr fun x hx => hagree x (Or.inr (d.p.span_sub_elems hmem hx))

/-- **The frame**: a byte outside `p`'s tensor is written by no program. -/
theorem frame_of_hfr {d : Inst} {init fin : Mem}
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d i) → fin x = init x) :
    ∀ z, z ∉ d.p.elems (pElems d) → fin z = init z :=
  fun z hz => hfr z fun i hzi => hz (W_sub i hzi)

/-- **The assembly**: the programs' results and the frame give `Post`. The value functions are
the values the memories hold (every read is `some`). -/
theorem post_of_Q {d : Inst} (hd : d.ok) {init fin : Mem} (hpre : Pre d init)
    (hloc : ∀ i : Fin (launch d).size, ∃ m, Q d init i m ∧ ∀ x ∈ R d ∪ W d i, fin x = m x)
    (hfr : ∀ x, (∀ i : Fin (launch d).size, x ∉ W d i) → fin x = init x) :
    Post d init fin := by
  obtain ⟨hvx, hvw, -⟩ := hpre
  let pick : (m : Mem) → (dt : DType) → (b : Buf dt) → Nat → dt.Val :=
    fun m dt b j => (m.read dt (b.ptr (j : Int)).addr).getD default
  have hxr : ∀ i0 i1 i2, i0 < d.M → i1 < 2 → i2 < 4096 →
      init.read .bf16 (d.x.ptr (xIdx d i0 i1 i2)).addr = some (pick init .bf16 d.x (xIdx d i0 i1 i2)) := by
    intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.x hvx (hd.x_fits i0 i1 i2 h0 h1 h2)
    simp only [pick, hv, Option.getD_some]
  have hwr : ∀ i0 i1 i2, i0 < 2 → i1 < 1024 → i2 < 4096 →
      init.read .bf16 (d.w.ptr (wIdx d i0 i1 i2)).addr = some (pick init .bf16 d.w (wIdx d i0 i1 i2)) := by
    intro i0 i1 i2 h0 h1 h2
    obtain ⟨v, hv⟩ := Buf.read_some d.w hvw (hd.w_fits i0 i1 i2 h0 h1 h2)
    simp only [pick, hv, Option.getD_some]
  have hpr : ∀ i0 i1 i2 i3, i0 < 8 → i1 < d.M → i2 < 2 → i3 < 1024 →
      fin.read .f32 (d.p.ptr (pIdx d i0 i1 i2 i3)).addr = some (pick fin .f32 d.p (pIdx d i0 i1 i2 i3)) := by
    intro i0 i1 i2 i3 h0 h1 h2 h3
    obtain ⟨v, hv, -⟩ := lane_of_Q hloc h0 h1 h2 h3
    have hv' : fin.read .f32 (d.p.ptr (pIdx d i0 i1 i2 i3)).addr = some v := hv
    simp only [pick, hv', Option.getD_some]
  refine ⟨fun i0 i1 i2 => pick init .bf16 d.x (xIdx d i0 i1 i2),
    fun i0 i1 i2 => pick init .bf16 d.w (wIdx d i0 i1 i2),
    fun i0 i1 i2 i3 => pick fin .f32 d.p (pIdx d i0 i1 i2 i3), hxr, hwr, hpr, ⟨?_⟩, frame_of_hfr hfr⟩
  rintro s hs m hm g hg n hn ⟨hfin, -, hmag⟩
  obtain ⟨v, hread, hkeep⟩ := lane_of_Q hloc hs hm hg hn
  have hov : pick fin .f32 d.p (pIdx d s m g n) = v := by
    have hv' : fin.read .f32 (d.p.ptr (pIdx d s m g n)).addr = some v := hread
    simp only [pick, hv', Option.getD_some]
  simp only [hov]
  let va : Nat → BF16 := fun k => pick init .bf16 d.x (xIdx d m g (512 * s + k))
  let vb : Nat → BF16 := fun k => pick init .bf16 d.w (wIdx d g n (512 * s + k))
  have hdm : mag d (fun i0 i1 i2 => pick init .bf16 d.x (xIdx d i0 i1 i2))
      (fun i0 i1 i2 => pick init .bf16 d.w (wIdx d i0 i1 i2)) s m g n = ((dotMag va vb 512 : ℚ) : ℝ) := by
    simp only [mag, dotMag, va, vb]
    push_cast
    rfl
  have hds : S d (fun i0 i1 i2 => pick init .bf16 d.x (xIdx d i0 i1 i2))
      (fun i0 i1 i2 => pick init .bf16 d.w (wIdx d i0 i1 i2)) s m g n = ((dotSum va vb 512 : ℚ) : ℝ) := by
    simp only [S, dotSum, va, vb, FloatV.toReal_eq]
    push_cast
    rfl
  have hth : tol d (fun i0 i1 i2 => pick init .bf16 d.x (xIdx d i0 i1 i2))
      (fun i0 i1 i2 => pick init .bf16 d.w (wIdx d i0 i1 i2)) s m g n = ((tolQ va vb : ℚ) : ℝ) := by
    simp only [tol, tolQ, hdm]
    push_cast
    norm_num
  have hmag' : dotMag va vb 512 ≤ 2 ^ 120 := by
    rw [hdm] at hmag
    exact_mod_cast hmag
  have hk512 : ∀ k, k < 512 → 512 * s + k < 4096 := fun k hk => by omega
  obtain ⟨hvf, hbd⟩ := hkeep va vb
    (fun k hk => ⟨hxr _ _ _ hm hg (hk512 k hk), (hfin k hk).1⟩)
    (fun k hk => ⟨hwr _ _ _ hg hn (hk512 k hk), (hfin k hk).2⟩) hmag'
  refine ⟨hvf, hvf, fun k hk => hfin k hk, fun k hk => hfin k hk, ?_⟩
  rw [hds, hth]
  have h2 : ((v.toRat - dotSum va vb 512 : ℚ) : ℝ) = v.toReal - ((dotSum va vb 512 : ℚ) : ℝ) := by
    rw [FloatV.toReal_eq]; push_cast; rfl
  rw [← h2]
  exact_mod_cast hbd

end Claims.WoAPartial
