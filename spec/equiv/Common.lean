import TVA

/-! Two claims that cover corresponding instances and memories, run the same model with the same
launch, and ask for equivalent final memories are equivalent. -/

namespace TVA.Claim

theorem holds_iff_of_equiv (c₁ c₂ : TVA.Claim) (e : c₁.Inst ≃ c₂.Inst)
    (hok : ∀ d, c₁.ok d ↔ c₂.ok (e d))
    (hk : ∀ d, c₁.kernel d = c₂.kernel (e d))
    (hl : ∀ d, c₁.launch d = c₂.launch (e d))
    (hpre : ∀ d, c₁.ok d → ∀ m, c₁.Pre d m ↔ c₂.Pre (e d) m)
    (hpost : ∀ d, c₁.ok d → ∀ m, c₁.Pre d m → ∀ m', c₁.Post d m m' ↔ c₂.Post (e d) m m') :
    c₁.Holds ↔ c₂.Holds := by
  constructor
  · intro h P hP d₂ hok₂ init hpre₂
    obtain ⟨d, rfl⟩ := e.surjective d₂
    have hok₁ := (hok d).2 hok₂
    have hpre₁ := (hpre d hok₁ init).2 hpre₂
    have := h P hP d hok₁ init hpre₁
    rw [hk, hl] at this
    have hP' : c₁.Post d init = c₂.Post (e d) init := funext fun m' => propext (hpost d hok₁ init hpre₁ m')
    rwa [hP'] at this
  · intro h P hP d hok₁ init hpre₁
    have := h P hP (e d) ((hok d).1 hok₁) init ((hpre d hok₁ init).1 hpre₁)
    rw [hk, hl]
    have hP' : c₁.Post d init = c₂.Post (e d) init := funext fun m' => propext (hpost d hok₁ init hpre₁ m')
    rwa [hP']

/-- `∀ i < n, i < L` says `n ≤ L`. -/
theorem forall_lt_iff_le {n L : Nat} : (∀ i, i < n → i < L) ↔ n ≤ L := by
  constructor
  · intro h
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · exact Nat.zero_le _
    · have := h (n - 1) (by omega); omega
  · intro h i hi; omega

end TVA.Claim
