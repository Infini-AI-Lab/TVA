import Proof.Defs

/-!
# What the float `atomic_max`s leave in the cell, in any order

A float `tl.atomic_max` of `v` on a cell holding `o` leaves one of the two, not below either when
neither is NaN (`tl.fBound`). Replayed in any order from a finite initial value `x`, steps that
each carry a finite operand (`MaxStep`, paired along the log as `Paired` gives it) leave a finite
value that is at least `x` and every operand, and is `x` or one of the operands (`replay_fmax`):
the largest, by value.
-/

namespace Claims.QuantMlaFp8Stage1

open TVA

/-- A finite value's `toReal` order is its `FloatV.le` order. -/
theorem toReal_le_of_le {x y : F32} (hx : x.isFinite = true) (hy : y.isFinite = true)
    (h : FloatV.le x y = true) : x.toReal ≤ y.toReal := by
  have := (FloatV.le_iff (Format.not_isNaN_of_isFinite hx) (Format.not_isNaN_of_isFinite hy)).mp h
  unfold FloatV.toReal
  exact_mod_cast this

/-- **The cell after a replay of float `atomic_max`s.** -/
theorem replay_fmax {a : Int} :
    ∀ {L : List (AtomicStep × Option F32)} {m m' : Mem} {x : F32},
      Replay m (L.map Prod.fst) m' → (∀ q ∈ L, MaxStep a q.1 q.2) → m.read DType.f32 a = some x →
      x.isFinite = true → (∀ v ∈ L.filterMap Prod.snd, v.isFinite = true) →
      ∃ y, m'.read DType.f32 a = some y ∧ y.isFinite = true ∧ x.toReal ≤ y.toReal ∧
        (∀ v ∈ L.filterMap Prod.snd, v.toReal ≤ y.toReal) ∧
        (y = x ∨ y ∈ L.filterMap Prod.snd)
  | [], m, m', x, hrep, _, h0, hx, _ => by
    cases hrep
    exact ⟨x, h0, hx, le_rfl, by simp, Or.inl rfl⟩
  | (s, none) :: L, m, m', x, hrep, hl, h0, hx, hops => by
    cases hrep with
    | cons hr hrest =>
      have h1 : (m.write s.d s.a s.new).read DType.f32 a = some x :=
        (hl (s, none) List.mem_cons_self : MapsCell DType.f32 a id s) m x h0 hr
      have hops' : ∀ v ∈ L.filterMap Prod.snd, v.isFinite = true := by
        intro v hv; exact hops v (by simpa using hv)
      obtain ⟨y, hy, hyf, hxy, hvy, hmem⟩ := replay_fmax hrest
        (fun q hq => hl q (List.mem_cons_of_mem _ hq)) h1 hx hops'
      refine ⟨y, hy, hyf, hxy, fun v hv => hvy v (by simpa using hv), ?_⟩
      rcases hmem with h | h
      · exact Or.inl h
      · exact Or.inr (by simpa using h)
  | (s, some v) :: L, m, m', x, hrep, hl, h0, hx, hops => by
    cases hrep with
    | cons hr hrest =>
      obtain ⟨y1, h1, hb⟩ := (hl (s, some v) List.mem_cons_self :
        StepRel DType.f32 a (fun o n => tl.fBound true o v n) s) m x h0 hr
      have hvf : v.isFinite = true := hops v (by simp)
      have hy1f : y1.isFinite = true := by
        rcases hb.1 with h | h <;> rw [h] <;> assumption
      obtain ⟨hxle, hvle⟩ := hb.2 (Format.not_isNaN_of_isFinite hx)
        (Format.not_isNaN_of_isFinite hvf)
      have hxy1 := toReal_le_of_le hx hy1f hxle
      have hvy1 := toReal_le_of_le hvf hy1f hvle
      have hops' : ∀ w ∈ L.filterMap Prod.snd, w.isFinite = true := by
        intro w hw; exact hops w (by simp [hw])
      obtain ⟨y, hy, hyf, hy1y, hwy, hmem⟩ := replay_fmax hrest
        (fun q hq => hl q (List.mem_cons_of_mem _ hq)) h1 hy1f hops'
      have hc : ((s, some v) :: L).filterMap Prod.snd = v :: L.filterMap Prod.snd := rfl
      rw [hc]
      refine ⟨y, hy, hyf, le_trans hxy1 hy1y, fun w hw => ?_, ?_⟩
      · rcases List.mem_cons.mp hw with rfl | hw
        · exact le_trans hvy1 hy1y
        · exact hwy w hw
      · rcases hmem with h | h
        · rcases hb.1 with h' | h'
          · exact Or.inl (h.trans h')
          · exact Or.inr (by rw [h, h']; exact List.mem_cons_self)
        · exact Or.inr (List.mem_cons_of_mem _ h)

end Claims.QuantMlaFp8Stage1
