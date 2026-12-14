import Proof.Consts
import TVA.Proof
import Proof.Trip
import Proof.Peel

/-!
# The loop over `K`

`loop_safe`: `for i_k in range(tl.cdiv(K, BK))` (line 135) runs `nK d` trips from zero accumulators
and ends with `OInv`, `AInv` at `nK d`.
-/

open TVA
namespace Claims.ChunkFwdO

variable {E : Env} {R W : Set Int} {α : Type} {Q : α → Mem → Prop} {m : Mem}
variable {d : Inst} {V : Vv d} {g : Geo} {r : Nat}

/-- A loop whose trips write nothing. -/
theorem safe_forRange_ne {σ : Type} {sg : Bool} {w : Nat} {lo hi step : IntV sg w} {init : σ}
    {body : IntV sg w → σ → Prog σ} {k : σ → Prog α}
    (hrange : tl.RangeOk lo hi step) (I : Nat → σ → Mem → Prop) {Wk : Set Int}
    (h0 : I 0 init m)
    (hstep : ∀ t, t < tl.tripCount lo.toInt hi.toInt step.toInt → ∀ st m₁, I t st m₁ →
      Safe E R ∅ (fun st' m₂ => I (t + 1) st' m₂) m₁
        (body (IntV.ofInt (lo.toInt + t * step.toInt)) st))
    (hk : ∀ st m₁, I (tl.tripCount lo.toInt hi.toInt step.toInt) st m₁ →
      Safe E R Wk Q m₁ (k st)) :
    Safe E R Wk Q m (tl.forRange lo hi step init body >>= k) := by
  have h := safe_forRange (E := E) (R := R) (Q := Q) (m := m) hrange I (fun _ => ∅) (Wk := Wk)
    (fun _ _ _ _ => Set.disjoint_empty _) (by rw [iterW_empty]; exact Set.empty_disjoint Wk) h0
    hstep hk
  rw [iterW_empty, Set.empty_union] at h
  exact h

/-- **The loop over `K`** (lines 135–158) from zero accumulators, for any body whose trips keep the
invariants (`trip_svf`, `trip_nosvf`). -/
theorem loop_safe (hd : d.ok)
    {body : I32 → Tensor [BT, d.bk] F32 × Tensor [BT, BT] F32 →
      Prog (Tensor [BT, d.bk] F32 × Tensor [BT, BT] F32)}
    (htrip : ∀ t, t < nK d → ∀ i_k : I32, i_k.toInt = (t : Int) → ∀ bo bA, OInv V g r t bo →
      AInv V g t bA →
      Safe E (Rs d) ∅ (fun st m' => m' = V.m0 ∧ OInv V g r (t + 1) st.1 ∧ AInv V g (t + 1) st.2)
        V.m0 (body i_k (bo, bA)))
    {K' : Tensor [BT, d.bk] F32 × Tensor [BT, BT] F32 → Prog α}
    (hK : ∀ st : Tensor [BT, d.bk] F32 × Tensor [BT, BT] F32,
      OInv V g r (nK d) st.1 → AInv V g (nK d) st.2 → Safe E (Rs d) W Q V.m0 (K' st)) :
    Safe E (Rs d) W Q V.m0 (tl.forRange (IntV.ofInt 0 : I32)
      (IntV.ofNat ((d.K + (d.bk - 1)) / d.bk) : I32) (IntV.ofInt 1 : I32)
      (tl.zeros [BT, d.bk] .f32, tl.zeros [BT, BT] .f32) body >>= K') := by
  have hn := nK_le hd
  have hlo : (IntV.ofInt 0 : I32).toInt = 0 := by decide
  have hst : (IntV.ofInt 1 : I32).toInt = 1 := by decide
  have hhi : (IntV.ofNat ((d.K + (d.bk - 1)) / d.bk) : I32).toInt = (nK d : Int) :=
    IntV.I32.toInt_ofNat (by unfold nK at hn; omega)
  have hrange : tl.RangeOk (IntV.ofInt 0 : I32) (IntV.ofNat ((d.K + (d.bk - 1)) / d.bk) : I32)
      (IntV.ofInt 1 : I32) := by
    unfold tl.RangeOk IntV.maxInt
    rw [hlo, hst, hhi]
    refine ⟨by norm_num, ?_, by norm_num, by norm_num⟩
    norm_num; omega
  have htripc : tl.tripCount (IntV.ofInt 0 : I32).toInt
      (IntV.ofNat ((d.K + (d.bk - 1)) / d.bk) : I32).toInt (IntV.ofInt 1 : I32).toInt = nK d := by
    rw [hlo, hst, hhi]; simp [tl.tripCount]
  refine safe_forRange_ne hrange
    (fun t st m' => m' = V.m0 ∧ OInv V g r t st.1 ∧ AInv V g t st.2) ?_ ?_ ?_
  · obtain ⟨h1, h2⟩ := inv_zero V g r
    exact ⟨rfl, h1, h2⟩
  · intro t ht st m₁ ⟨hm, hO, hA⟩
    rw [htripc] at ht
    subst hm
    refine htrip t ht _ ?_ _ _ hO hA
    rw [hlo, hst]
    simp only [zero_add, mul_one]
    exact IntV.toInt_ofInt (w := 32) (by norm_num) (sfits_nat (by norm_num) (by norm_num; omega))
  · intro st m₁ ⟨hm, hO, hA⟩
    rw [htripc] at hO hA
    subst hm
    exact hK st hO hA

end Claims.ChunkFwdO
