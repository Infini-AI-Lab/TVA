import TVA.Proof.Basic
import TVA.Proof.Int.Cast
import TVA.Claim

/-!
# Refuting a claim: running the model

A claim is false when some covered launch is not `Correct`. The proof of `¬ claim.Holds` picks an
instance `bad` with `bad_ok`, an initial memory with `Pre bad mem`, and shows one of:

* the launch reaches undefined behaviour (`Claim.not_holds_of_ub`);
* the launch has a race between programs (`Claim.not_holds_of_interRace`);
* the launch ends normally in a memory that breaks `Post` (`Claim.not_holds_of_ok`);
* the launch is not valid (`Claim.not_holds_of_invalid`);
* more generally, the launch is not well behaved (`Claim.not_holds_of_not_wellBehaved`).

The run itself is built step by step:

* `Walk E st i m p`: some trace from `st` reaches a state with memory `m` in which program `i`
  has `p` left. `Walk.start`, then `Walk.step` with one `Step` at a time (`Step.env`,
  `Step.pick v hv`, `Step.load v hok`, …); `Walk.ub` ends at a step that is undefined behaviour.
  When the values of some steps do not matter, assume the launch has no reachable undefined
  behaviour (`hn`, what `WellBehaved.noUB` gives) and let `Walk.pick`, `Walk.load`, `Walk.store`
  take some allowed value.
* When the trace matters (a race), keep it: `Reach.step` (a step of program `i` from the end of a
  trace), `Reach.step_update` (a further step, the configuration kept as
  `⟨m, Function.update ps i p⟩`), `Reach.trans`; `InterRace.of_steps` reads the race on the trace.
* Conversions between integer dtypes are a `pick` with one allowed value:
  `Step.convert_i32_i64`, `Step.convert_i32_i32`, `Step.convert_i64_i64`, `Step.convert_i64_i32`.

A typical refutation through undefined behaviour:
```
theorem bad_ub (P : Platform) (hn : ∀ tr c, Reach ((launch bad).env P)
    (Config.start (model bad) (launch bad) mem) tr c → ¬ c.StuckUB ((launch bad).env P)) : False := by
  have h := Walk.start (E := (launch bad).env P)
    (st := Config.start (model bad) (launch bad) mem) (i := ⟨0, by decide⟩)
  replace h := h.step Step.env
  obtain ⟨_, h⟩ := h.pick hn
  …
  obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.loadUB …)
  exact hn tr c hr hu

theorem refute : ¬ claim.Holds :=
  Claim.not_holds_of_not_wellBehaved claim Device.ref_ok bad_ok bad_pre
    fun hwb => bad_ub _ hwb.noUB
```
-/
namespace TVA

/-! ## Traces -/

section Traces
variable {E : Env} {N : Nat}

/-- Two traces one after the other make a trace. -/
theorem Reach.trans {c c' c'' : Config N} {tr tr' : List (Fin N × Event)}
    (h₁ : Reach E c tr c') (h₂ : Reach E c' tr' c'') : Reach E c (tr ++ tr') c'' := by
  induction h₂ with
  | refl => simpa using h₁
  | tail _ hs ih => rw [← List.append_assoc]; exact ih.tail hs

/-- A step of program `i` at the end of a trace extends the trace. -/
theorem Reach.step {c c' : Config N} {tr : List (Fin N × Event)} (h : Reach E c tr c') (i : Fin N)
    {m' : Mem} {p' : Prog Unit} {e : Event} (hs : Step E c'.mem (c'.progs i) (.next m' p' e)) :
    Reach E c (tr ++ [(i, e)]) ⟨m', Function.update c'.progs i p'⟩ :=
  h.tail (LStep.step i hs)

/-- A further step of program `i`, the configuration kept as `⟨m, Function.update ps i p⟩` so that
the terms stay small along a long run. -/
theorem Reach.step_update {c : Config N} {tr : List (Fin N × Event)} {m m' : Mem}
    {ps : Fin N → Prog Unit} {i : Fin N} {p p' : Prog Unit} {e : Event}
    (h : Reach E c tr ⟨m, Function.update ps i p⟩) (hs : Step E m p (.next m' p' e)) :
    Reach E c (tr ++ [(i, e)]) ⟨m', Function.update ps i p'⟩ := by
  have h2 := h.step i (m' := m') (p' := p') (e := e) (by simpa using hs)
  simpa [Function.update_idem] using h2

/-- Happens-before relates only steps of one program. -/
theorem HB.same {tr : List (Fin N × Event)} {a b : Nat} (h : HB tr a b) :
    ∃ x y, tr[a]? = some x ∧ tr[b]? = some y ∧ x.1 = y.1 := by
  induction h with
  | single h => exact h.2
  | tail _ hbc ih =>
    obtain ⟨x, y, hx, hy, hxy⟩ := ih
    obtain ⟨-, y', z, hy', hz, hyz⟩ := hbc
    rw [hy] at hy'
    cases hy'
    exact ⟨x, z, hx, hz, hxy.trans hyz⟩

/-- **A race on a trace**: a step `x` of one program followed, later, by a conflicting step `y` of
another program, the two not `Event.Strong` atomics. -/
theorem InterRace.of_steps {L M : List (Fin N × Event)} {x y : Fin N × Event} (hne : x.1 ≠ y.1)
    (hc : x.2.Conflict y.2) (hs : ¬ Event.Strong x.2 y.2) :
    InterRace ((L ++ [x]) ++ (M ++ [y])) := by
  have ha : ((L ++ [x]) ++ (M ++ [y]))[L.length]? = some x := by simp
  have hb : ((L ++ [x]) ++ (M ++ [y]))[L.length + 1 + M.length]? = some y := by
    rw [List.getElem?_append_right (by simp)]
    simp
  refine ⟨L.length, L.length + 1 + M.length, x, y, by omega, ha, hb, hne, hc, hs, fun h => ?_⟩
  obtain ⟨x', y', hx', hy', he⟩ := HB.same h
  rw [ha] at hx'; rw [hb] at hy'
  cases hx'; cases hy'
  exact hne he

end Traces

/-! ## Walking one program -/

/-- Some trace from `st` reaches a state with memory `m` in which program `i` has `p` left. -/
def Walk (E : Env) {N : Nat} (st : Config N) (i : Fin N) (m : Mem) (p : Prog Unit) : Prop :=
  ∃ tr c, Reach E st tr c ∧ c.mem = m ∧ c.progs i = p

namespace Walk

variable {E : Env} {N : Nat} {st : Config N} {i : Fin N}

/-- A walk starts at the start: program `i` has its whole program left. -/
theorem start : Walk E st i st.mem (st.progs i) := ⟨[], st, .refl _, rfl, rfl⟩

/-- A walk takes one step of program `i`. -/
theorem step {m m' : Mem} {p p' : Prog Unit} {e : Event} (h : Walk E st i m p)
    (hs : Step E m p (.next m' p' e)) : Walk E st i m' p' := by
  obtain ⟨tr, c, hr, rfl, hp⟩ := h
  exact ⟨_, _, hr.tail (LStep.step i (by rw [hp]; exact hs)), rfl, by simp⟩

/-- **A walk to a step that is undefined behaviour**: the launch reaches undefined behaviour. -/
theorem ub {m : Mem} {p : Prog Unit} (h : Walk E st i m p) (hs : Step E m p .ub) :
    ∃ tr c, Reach E st tr c ∧ c.StuckUB E := by
  obtain ⟨tr, c, hr, rfl, hp⟩ := h
  exact ⟨tr, c, hr, i, by rw [hp]; exact hs⟩

/-- In a launch with no reachable undefined behaviour, a `pick` has some allowed value. -/
theorem pick (hn : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) {m : Mem} {s : Sig.Site}
    {k : Sig.Out s → Prog Unit} (h : Walk E st i m (.pick s k)) : ∃ b, Walk E st i m (k b) := by
  by_cases hb : ∃ b, Sig.Allows s b
  · obtain ⟨b, hb⟩ := hb
    exact ⟨b, h.step (Step.pick b hb)⟩
  · obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.pickUB fun b hb' => hb ⟨b, hb'⟩)
    exact absurd hu (hn tr c hr)

/-- In a launch with no reachable undefined behaviour, a load reads some value. -/
theorem load (hn : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) {m : Mem} {d : DType}
    {s : Shape} {addrs : Idx s → Option Int} {k : Tensor s d.Val → Prog Unit}
    (h : Walk E st i m (.load d s addrs k)) : ∃ v, Walk E st i m (k v) := by
  by_cases hb : LoadBad m d addrs
  · obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.loadUB hb)
    exact absurd hu (hn tr c hr)
  · refine ⟨⟨fun j => match addrs j with
      | some a => (m.read d a).getD (d.ofBits 0)
      | none => d.ofBits 0⟩, h.step (Step.load _ ?_)⟩
    intro j a ha
    have hr : m.read d a ≠ none := fun h' => hb ⟨j, a, ha, h'⟩
    obtain ⟨v, hv⟩ := Option.ne_none_iff_exists'.mp hr
    simp [ha, hv]

/-- In a launch with no reachable undefined behaviour, a store is performed. -/
theorem store (hn : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) {m : Mem} {d : DType} {s : Shape}
    {addrs : Idx s → Option Int} {vals : Tensor s d.Val} {k : Prog Unit}
    (h : Walk E st i m (.store d s addrs vals k)) :
    Walk E st i (writeAll m d addrs vals (enabled addrs)) k := by
  by_cases hok : StoreOk m d addrs
  · exact h.step (Step.store _ hok (List.Perm.refl _))
  · obtain ⟨tr, c, hr, hu⟩ := h.ub (Step.storeUB hok)
    exact absurd hu (hn tr c hr)

end Walk

/-! ## Single steps -/

section Steps
variable {E : Env} {m : Mem} {α : Type} {P : Platform} {s : Shape}

/-- The `pick` of `x.to(tl.int64)` for an `int32` tensor steps to the sign extension. -/
theorem Step.convert_i32_i64 {x : Tensor s I32} {k : Tensor s I64 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .i64 x) k) (.next m (k x.castInt) .silent) :=
  Step.pick _ fun _ => ConvRel.iff_cast_i32_i64.mpr rfl

/-- The `pick` of `x.to(tl.int32)` for an `int32` tensor steps to the same values. -/
theorem Step.convert_i32_i32 {x : Tensor s I32} {k : Tensor s I32 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .i32 x) k) (.next m (k x.castInt) .silent) :=
  Step.pick _ fun _ => ConvRel.iff_cast_i32_i32.mpr rfl

/-- The `pick` of `x.to(tl.int64)` for an `int64` tensor steps to the same values. -/
theorem Step.convert_i64_i64 {x : Tensor s I64} {k : Tensor s I64 → Prog α} :
    Step E m (.pick (Site.convert P s .i64 .i64 x) k) (.next m (k x.castInt) .silent) :=
  Step.pick _ fun _ => ConvRel.iff_cast_i64_i64.mpr rfl

/-- The `pick` of `x.to(tl.int32)` for an `int64` tensor steps to the truncation. -/
theorem Step.convert_i64_i32 {x : Tensor s I64} {k : Tensor s I32 → Prog α} :
    Step E m (.pick (Site.convert P s .i64 .i32 x) k) (.next m (k x.castInt) .silent) :=
  Step.pick _ fun _ => ConvRel.iff_cast_i64_i32.mpr rfl

end Steps

/-! ## The claim is false -/

namespace Claim

variable (c : Claim) {P : Platform} (hP : Device P) {d : c.Inst} (hd : c.ok d) {init : Mem}
  (hpre : c.Pre d init)
include hP hd hpre

/-- **A covered launch that is not well behaved refutes the claim.** -/
theorem not_holds_of_not_wellBehaved
    (h : ¬ WellBehaved ((c.launch d).env P) (c.kernel d) (c.launch d) init) : ¬ c.Holds :=
  fun hc => h (hc P hP d hd init hpre).2.1

/-- **A covered launch that reaches undefined behaviour refutes the claim** (`Walk.ub` gives the
hypothesis; it is also the outcome `Outcomes … .ub`). -/
theorem not_holds_of_ub
    (h : ∃ tr cfg, Reach ((c.launch d).env P) (Config.start (c.kernel d) (c.launch d) init) tr cfg ∧
      cfg.StuckUB ((c.launch d).env P)) : ¬ c.Holds := by
  obtain ⟨tr, cfg, hr, hu⟩ := h
  exact c.not_holds_of_not_wellBehaved hP hd hpre fun hwb => hwb.noUB tr cfg hr hu

/-- **A covered launch with a race between programs refutes the claim.** -/
theorem not_holds_of_interRace
    (h : ∃ tr cfg, Reach ((c.launch d).env P) (Config.start (c.kernel d) (c.launch d) init) tr cfg ∧
      InterRace tr) : ¬ c.Holds := by
  obtain ⟨tr, cfg, hr, hrace⟩ := h
  exact c.not_holds_of_not_wellBehaved hP hd hpre fun hwb => hwb.noInterRace tr cfg hr hrace

/-- **A covered launch that ends normally in a memory breaking `Post` refutes the claim.** -/
theorem not_holds_of_ok
    (h : ∃ tr cfg, Reach ((c.launch d).env P) (Config.start (c.kernel d) (c.launch d) init) tr cfg ∧
      cfg.Done ∧ ¬ c.Post d init cfg.mem) : ¬ c.Holds := by
  intro hc
  obtain ⟨tr, cfg, hr, hdone, hpost⟩ := h
  obtain ⟨-, -, hout⟩ := hc P hP d hd init hpre
  obtain ⟨fin, hfin, hQ⟩ := hout (.ok cfg.mem) ⟨tr, cfg, hr, hdone, rfl⟩
  cases hfin
  exact hpost hQ

/-- **A covered launch that is not valid refutes the claim.** -/
theorem not_holds_of_invalid (h : ¬ (c.launch d).Valid) : ¬ c.Holds :=
  fun hc => h (hc P hP d hd init hpre).1

end Claim

end TVA
