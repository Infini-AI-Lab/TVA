import Proof.Loop

/-!
# The body of one program

Program `i` (`tile = i % 16`, `group = i / 16 % 2`, `split = i / 32`): the `tl.arange` vectors of
lines 52–54, the loop (`Proof.Loop`), and the masked store of line 63 of the rows `m < M` of the
accumulator into its tile of `p`. With the invariant after 4 trips and `bound4_le`, every stored
element is a `KeptLane` value (`body_safe`).
-/

namespace Claims.WoAPartial

open TVA

set_option maxHeartbeats 1600000

/-- Program `i`'s ids: `(i % 16, i / 16 % 2, i / 32)`. -/
theorem launch_pid0 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 0 = tOf i := by
  simp [Launch.ctx, launch, tOf]

theorem launch_pid1 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 1 = gOf i := by
  simp [Launch.ctx, launch, gOf]

theorem launch_pid2 (d : Inst) (i : Nat) : ((launch d).ctx i).pid 2 = sOf i := by
  simp [Launch.ctx, launch, sOf]

/-- The launch has `16 · 2 · 8 = 256` programs. -/
theorem launch_size (d : Inst) : (launch d).size = 256 := by simp [Launch.size, launch]

/-- The coordinates of a program are in range. -/
theorem tOf_lt (i : Nat) : tOf i < 16 := Nat.mod_lt _ (by norm_num)
theorem gOf_lt (i : Nat) : gOf i < 2 := Nat.mod_lt _ (by norm_num)
theorem sOf_lt {i : Nat} (h : i < 256) : sOf i < 8 := by unfold sOf; omega

/-- The rule for `tl.forRange` with a body that writes nothing. -/
theorem safe_forRange_ne {σ : Type} {α : Type} {sg : Bool} {w : Nat} {lo hi step : IntV sg w}
    {init : σ} {body : IntV sg w → σ → Prog σ} {k : σ → Prog α} {E : Env} {R : Set Int}
    {Q : α → Mem → Prop} {m : Mem} (hrange : tl.RangeOk lo hi step)
    (I : Nat → σ → Mem → Prop) {Wk : Set Int} (h0 : I 0 init m)
    (hstep : ∀ t, t < tl.tripCount lo.toInt hi.toInt step.toInt → ∀ st m₁, I t st m₁ →
      Safe E R ∅ (fun st' m₂ => I (t + 1) st' m₂) m₁
        (body (IntV.ofInt (lo.toInt + t * step.toInt)) st))
    (hk : ∀ st m₁, I (tl.tripCount lo.toInt hi.toInt step.toInt) st m₁ → Safe E R Wk Q m₁ (k st)) :
    Safe E R Wk Q m (tl.forRange lo hi step init body >>= k) := by
  have h := safe_forRange (E := E) (R := R) (Q := Q) (m := m) hrange I (fun _ => ∅) (Wk := Wk)
    (fun _ _ _ _ => by simp) (by rw [iterW_empty]; exact Set.empty_disjoint Wk) h0 hstep hk
  rw [iterW_empty, Set.empty_union] at h
  exact h

/-- `pIdx` is injective in the row and column, at fixed part and group. -/
theorem pIdx_inj {d : Inst} {s g r1 r2 n1 n2 : Nat} (hn1 : n1 < 1024) (hn2 : n2 < 1024)
    (h : pIdx d s r1 g n1 = pIdx d s r2 g n2) : r1 = r2 ∧ n1 = n2 := by
  unfold pIdx at h
  generalize s * (d.M * 2 * 1024) = A at h
  omega

/-- **Program `i` is safe**: it reads only `x` and `w`, writes only its tile of `p`, and leaves
`Q` there. -/
theorem body_safe {P : Platform} {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
    (hP : Device P) (i : Fin (launch d).size) :
    Safe ((launch d).env P) (R d) (W d i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  have hi : (i : Nat) < 256 := lt_of_lt_of_eq i.isLt (launch_size d)
  have ht16 := tOf_lt i
  have hg2 := gOf_lt i
  have hs8 := sOf_lt hi
  have hM := hd.M_range
  simp only [model, Translated.Claims.WoAPartial.wo_a_partial,
    Translated.Claims.WoAPartial.gen_wo_a_partial]
  have hp0 : (tl.program_id ((launch d).ctx i) 0).toInt = (tOf i : Int) := by
    rw [pid_toInt _ _ (by rw [launch_pid0]; omega), launch_pid0]
  have hp1 : (tl.program_id ((launch d).ctx i) 1).toInt = (gOf i : Int) := by
    rw [pid_toInt _ _ (by rw [launch_pid1]; omega), launch_pid1]
  have hp2 : (tl.program_id ((launch d).ctx i) 2).toInt = (sOf i : Int) := by
    rw [pid_toInt _ _ (by rw [launch_pid2]; omega), launch_pid2]
  have hn : ∀ j : Fin 64, ((bc (tl.program_id ((launch d).ctx i) 0 * (IntV.ofInt 64 : I32)) +
      tl.arange 0 64 : Tensor [64] I32).get1 j).toInt = ((tOf i * 64 + j.val : Nat) : Int) :=
    sadd_arange (pid_mul (B := 64) hp0 (by norm_num) (by omega)) (by omega)
  have hk : ∀ q : Fin 128, ((bc (tl.program_id ((launch d).ctx i) 2 * (IntV.ofInt 512 : I32)) +
      tl.arange 0 128 : Tensor [128] I32).get1 q).toInt = ((512 * sOf i + q.val : Nat) : Int) := by
    intro q
    have h := sadd_arange (n := 128) (c := tl.program_id ((launch d).ctx i) 2 * (IntV.ofInt 512 : I32))
      (pid_mul (B := 512) hp2 (by norm_num) (by omega)) (by omega) q
    exact h.trans (by congr 1; ring)
  have h4 : tl.tripCount (IntV.ofInt 0 : I32).toInt (IntV.ofInt 4 : I32).toInt
      (IntV.ofInt 1 : I32).toInt = 4 := by decide
  refine safe_forRange_ne (by decide) (inv d init (gOf i) (sOf i) (tOf i)) (inv_zero d init _ _ _)
    (fun t ht acc m₁ hinv => step_safe hd hpre hP hp1 hg2 hn ht16 hk hs8 t (by omega) hinv) ?_
  intro acc m₁ hinv
  rw [h4] at hinv
  obtain ⟨rfl, hnum⟩ := hinv
  refine safe_last ?_
  refine safe_store_buf d.p
    (g := fun idx : Idx [16, 64] => pIdx d (sOf i) idx.1 (gOf i) (tOf i * 64 + idx.2.1.val))
    (en := fun idx : Idx [16, 64] => decide (idx.1.val < d.M))
    (Buf.addrs_of_get d.p (fun idx => xmask_get hd idx.1 idx.2.1)
      (fun idx hen => pptr_get hd hp1 hg2 hp2 hs8 hn idx.1 idx.2.1 (by simpa using hen)))
    (fun idx hen => hd.p_fits _ _ _ _ hs8 (by simpa using hen) hg2 (by have := idx.2.1.isLt; omega))
    ?_ hpre.2.2 ?_ fun m' hm' _ _ => ?_
  · intro a b ha hb hab
    have hj1 := a.2.1.isLt
    have hj2 := b.2.1.isLt
    obtain ⟨h1, h2⟩ := pIdx_inj (by omega) (by omega) hab
    obtain ⟨a1, a2, ⟨⟩⟩ := a
    obtain ⟨b1, b2, ⟨⟩⟩ := b
    simp only at h1 h2
    have e1 : a1 = b1 := Fin.ext h1
    have e2 : a2 = b2 := Fin.ext (by omega)
    rw [e1, e2]
  · refine d.p.elems_mono ?_
    rintro e ⟨idx, hen, rfl⟩
    exact ⟨idx.1, idx.2.1, by simpa using hen, idx.2.1.isLt, rfl⟩
  refine Safe.ret fun r j hr hj => ⟨acc.get (⟨r, by omega⟩, ⟨j, hj⟩, ()), ?_, ?_⟩
  · exact hm' (⟨r, by omega⟩, ⟨j, hj⟩, ()) (by simpa using hr)
  · intro va vb hva hvb hmag
    obtain ⟨hfin, herr, -⟩ := hnum ⟨r, by omega⟩ ⟨j, hj⟩ hr va vb hva hvb hmag
    refine ⟨hfin, ?_⟩
    have hb := bound4_le (dotMag_nonneg va vb 512)
    unfold tolQ
    exact herr.trans hb

end Claims.WoAPartial
