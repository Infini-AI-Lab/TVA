import Claim
import TVA.Proof

/-!
# `dcp_local_seq_lens_i32`: the round-robin count in closed form

`owned d s` counts the tokens `p < s` with `(p / I) % D = R`. With `s = q · (D · I) + m`
(`m < D · I`), every full round of `D · I` tokens gives this rank `I` tokens, and the last partial
round gives it `min(max(m - R · I, 0), I)`: the kernel's formula (`owned_eq`). The proof is by
induction on `s`: adding token `s` adds `1` to both sides exactly when `(s / I) % D = R`
(`cnt_succ`, `F_succ`).
-/

namespace Claims.DcpLocalSeqLens

/-- The count over `ℕ`. -/
def cnt (D R I n : ℕ) : ℕ := ((Finset.range n).filter (fun p => p / I % D = R)).card

/-- The kernel's formula over `ℕ` (`max(x, 0)` is `ℕ`'s truncated subtraction). -/
def F (D R I n : ℕ) : ℕ := n / (D * I) * I + min (n % (D * I) - R * I) I

theorem cnt_succ (D R I n : ℕ) :
    cnt D R I (n + 1) = cnt D R I n + if n / I % D = R then 1 else 0 := by
  unfold cnt
  rw [Finset.range_add_one, Finset.filter_insert]
  split_ifs with h
  · rw [Finset.card_insert_of_notMem (by simp)]
  · rfl

theorem F_succ {D R I n : ℕ} (hI : 0 < I) (hR : R < D) :
    F D R I (n + 1) = F D R I n + if n / I % D = R then 1 else 0 := by
  have hD : 0 < D := by omega
  have hk : 0 < D * I := Nat.mul_pos hD hI
  have hnm := Nat.div_add_mod n (D * I)
  have hmk := Nat.mod_lt n hk
  generalize hq : n / (D * I) = q at hnm
  generalize hm : n % (D * I) = m at hnm hmk
  subst hnm
  -- the token's run on its round
  have hdivI : (D * I * q + m) / I = m / I + D * q := by
    rw [show D * I * q + m = m + I * (D * q) by ring, Nat.add_mul_div_left _ _ hI]
  have hmI : m / I < D := (Nat.div_lt_iff_lt_mul hI).2 hmk
  have hrun : (D * I * q + m) / I % D = m / I := by
    rw [hdivI, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hmI]
  have hiff : m / I = R ↔ R * I ≤ m ∧ m < R * I + I := by
    constructor
    · rintro rfl
      exact ⟨Nat.div_mul_le_self m I, by
        have := Nat.lt_div_mul_add (a := m) hI; linarith⟩
    · rintro ⟨h1, h2⟩
      have a1 : R ≤ m / I := (Nat.le_div_iff_mul_le hI).2 h1
      have a2 : m / I < R + 1 := (Nat.div_lt_iff_lt_mul hI).2 (by rw [Nat.succ_mul]; exact h2)
      omega
  have hRI : R * I + I ≤ D * I := by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right I hR
  unfold F
  rw [hrun]
  rw [show D * I * q + m = m + D * I * q by ring, Nat.add_mul_div_left _ _ hk,
    Nat.add_mul_mod_self_left, Nat.div_eq_of_lt hmk, Nat.mod_eq_of_lt hmk]
  rcases Nat.lt_or_ge (m + 1) (D * I) with h | h
  · rw [show m + D * I * q + 1 = (m + 1) + D * I * q by ring, Nat.add_mul_div_left _ _ hk,
      Nat.add_mul_mod_self_left, Nat.div_eq_of_lt h, Nat.mod_eq_of_lt h]
    by_cases hc : m / I = R
    · simp only [hc, ↓reduceIte]; have := hiff.1 hc; omega
    · simp only [hc, ↓reduceIte]
      have : ¬ (R * I ≤ m ∧ m < R * I + I) := fun h' => hc (hiff.2 h')
      omega
  · have hm1 : m + 1 = D * I := by omega
    rw [show m + D * I * q + 1 = 0 + D * I * (q + 1) by rw [← hm1]; ring,
      Nat.add_mul_div_left _ _ hk, Nat.add_mul_mod_self_left, Nat.zero_div, Nat.zero_mod,
      Nat.zero_add, Nat.zero_add, Nat.add_mul, Nat.one_mul]
    by_cases hc : R * I + I = D * I
    · have hcR : m / I = R := hiff.2 ⟨by omega, by omega⟩
      simp only [hcR, ↓reduceIte]; omega
    · have hR1 : R + 1 < D := by
        have : (R + 1) * I < D * I := by rw [Nat.succ_mul]; omega
        exact Nat.lt_of_mul_lt_mul_right this
      have hR2 : R * I + I + I ≤ D * I := by
        rw [← Nat.succ_mul, ← Nat.succ_mul]; exact Nat.mul_le_mul_right I hR1
      have hcR : ¬ m / I = R := fun h' => by have := hiff.1 h'; omega
      simp only [hcR, ↓reduceIte]; omega

theorem cnt_eq_F {D R I : ℕ} (hI : 0 < I) (hR : R < D) (n : ℕ) : cnt D R I n = F D R I n := by
  induction n with
  | zero => simp [cnt, F]
  | succ n ih => rw [cnt_succ, F_succ hI hR, ih]

/-- **The count in closed form**: for a length `s ≥ 0`, `owned d s` is the kernel's formula
`s // (D·I) · I + min(max(s % (D·I) - R·I, 0), I)`. -/
theorem owned_eq (d : Inst) (hI : 1 ≤ d.I) (hR : d.R < d.D) {s : ℤ} (hs : 0 ≤ s) :
    owned d s = s / ((d.D * d.I : ℕ) : ℤ) * (d.I : ℤ) +
      min (max (s % ((d.D * d.I : ℕ) : ℤ) - ((d.R * d.I : ℕ) : ℤ)) 0) (d.I : ℤ) := by
  obtain ⟨n, rfl⟩ := Int.eq_ofNat_of_zero_le hs
  have hc : owned d (n : ℤ) = (cnt d.D d.R d.I n : ℤ) := by
    simp [owned, cnt, Finset.sum_const]
  rw [hc, cnt_eq_F (by omega) hR]
  unfold F
  have e1 : (n : ℤ) % ((d.D : ℤ) * d.I) = ((n % (d.D * d.I) : ℕ) : ℤ) := by norm_cast
  have e2 : ((d.R : ℤ) * d.I) = ((d.R * d.I : ℕ) : ℤ) := by norm_cast
  push_cast
  rw [e1, e2]
  generalize n % (d.D * d.I) = a
  generalize d.R * d.I = b
  rcases Nat.le_total b a with h | h
  · rw [Nat.cast_sub h]; omega
  · rw [Nat.sub_eq_zero_of_le h]; push_cast; omega

end Claims.DcpLocalSeqLens
