import TVA.Proof.Basic
import TVA.Proof.Int.Cast
import TVA.Proof.Float.Widen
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
* With the trace kept and no reachable undefined behaviour (`hnub`): `Reach.pick`, `Reach.load`,
  `Reach.store` (the `Walk` steps on a kept trace), `Reach.noUB_from` (no undefined behaviour from
  a reachable configuration on), `Reach.here` (start a second trace where one ends).
* Forward runs: `Reach.head` (a step, then a trace) and `run_step` (step program `i`, then go on
  from where it leaves); `Silent`, `Silent.reach` (a run of silent steps of one program).
* One step at common sites: `Step.of_eq`, `Step.guard`, `Step.upToNaN`, `Step.addc` (the IEEE
  sum), `Step.fsum_one`, `Step.fsum1_one`, `Step.lanes`, `Step.lanes_scalar`, `Step.idiv_const`,
  `Step.irem_const`, `Step.load1`; conversions `Step.convert_f32_f16`, `Step.convert_f32_bf16`,
  `Step.convert_f16_f32`, `Step.convert_bf16_f32`, `Step.convert_i32_u32`; concrete loads and
  stores checked by `decide`: `LoadOk.of_decide`, `StoreOk.of_decide`, `Step.load_of_decide`,
  `Step.store_of_decide`; `Idx.forall_one`, `Idx.forall_one_one` (every index of a `[1]`,
  `[1, 1]` tile). A memory of zeros: `Mem.read_of_allZero`, `Buf.valid_of_present`; loops:
  `tl.forN_peel`, `tl.forRange_peel`.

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

/-! ## Traces that keep every step

A race refutation needs the trace, so `Walk` (which forgets it) does not do. These are the
`Walk.pick`, `Walk.load`, `Walk.store` steps on a trace kept as `⟨m, Function.update ps i p⟩`
(`Reach.step_update`): in a launch with no reachable undefined behaviour (`hnub`, what
`WellBehaved.noUB` gives), a `pick`, load or store of program `i` takes some allowed step. -/

section KeptTraces
variable {E : Env} {N : Nat}

/-- The empty trace at the end of a trace (to start a second trace there: `Reach.trans r q`). -/
theorem Reach.here {c c' : Config N} {tr : List (Fin N × Event)} (_ : Reach E c tr c') :
    Reach E c' [] c' := .refl _

/-- **A forward run**: a step, then a trace from where it leaves, is a trace. -/
theorem Reach.head {c c' c'' : Config N} {ev : Fin N × Event} {tr : List (Fin N × Event)}
    (s : LStep E c ev c') (h : Reach E c' tr c'') : Reach E c (ev :: tr) c'' := by
  induction h with
  | refl => exact Reach.tail (Reach.refl _) s
  | tail _ s' ih => exact Reach.tail ih s'

/-- **No undefined behaviour from a reachable configuration on**: from `hnub` at the start and
a trace `r` to `c1`, no configuration reachable from `c1` is stuck on undefined behaviour. -/
theorem Reach.noUB_from {st c1 : Config N} {tr1 : List (Fin N × Event)}
    (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) (r : Reach E st tr1 c1) :
    ∀ tr c, Reach E c1 tr c → ¬ c.StuckUB E :=
  fun _ _ h => hnub _ _ (Reach.trans r h)

/-- **A `pick` without undefined behaviour, on a kept trace**: some allowed value `b`. -/
theorem Reach.pick {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {s : Sig.Site} {k : Sig.Out s → Prog Unit}
    (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.pick s k)⟩) :
    ∃ b, Reach E st (tr ++ [(i, .silent)]) ⟨m, Function.update ps i (k b)⟩ := by
  by_cases hne : ∃ b, Sig.Allows s b
  · obtain ⟨b, hb⟩ := hne
    exact ⟨b, Reach.step_update h (Step.pick b hb)⟩
  · refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.pickUB fun b hb => hne ⟨b, hb⟩

/-- **A load without undefined behaviour, on a kept trace**: it reads some value `v`. -/
theorem Reach.load {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {d : DType} {s : Shape} {addrs : Idx s → Option Int}
    {k : Tensor s d.Val → Prog Unit} (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.load d s addrs k)⟩) :
    ∃ v, Reach E st (tr ++ [(i, { reads := accBytes d addrs })])
      ⟨m, Function.update ps i (k v)⟩ := by
  by_cases hb : LoadBad m d addrs
  · refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.loadUB hb
  · refine ⟨⟨fun j => ((addrs j).bind (m.read d)).getD (d.ofBits 0)⟩,
      Reach.step_update h (Step.load _ ?_)⟩
    intro j a hj
    have hn : m.read d a ≠ none := fun hn => hb ⟨j, a, hj, hn⟩
    obtain ⟨w, hw⟩ := Option.ne_none_iff_exists'.mp hn
    simp [hj, hw]

/-- **A store without undefined behaviour, on a kept trace**: it writes its enabled lanes (in
index order). -/
theorem Reach.store {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {d : DType} {s : Shape} {addrs : Idx s → Option Int} {vals : Tensor s d.Val}
    {k : Prog Unit} (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.store d s addrs vals k)⟩) :
    Reach E st (tr ++ [(i, { writes := accBytes d addrs })])
      ⟨writeAll m d addrs vals (enabled addrs), Function.update ps i k⟩ := by
  by_cases hok : StoreOk m d addrs
  · exact Reach.step_update h (Step.store _ hok (List.Perm.refl _))
  · refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.storeUB hok

/-- **Run one step of program `i`, then go on** from the configuration it leaves (a refutation
written top to bottom: `refine run_step i hs ?_` for each step, the goal some trace from the
current configuration to one satisfying `Q`, e.g. `Config.Done ∧ ¬ Post` or `StuckUB`). -/
theorem run_step {c : Config N} {Q : Config N → Prop} (i : Fin N) {m' : Mem} {p' : Prog Unit}
    {e : Event} (hs : Step E c.mem (c.progs i) (.next m' p' e))
    (h : ∃ tr c'', Reach E ⟨m', Function.update c.progs i p'⟩ tr c'' ∧ Q c'') :
    ∃ tr c'', Reach E c tr c'' ∧ Q c'' := by
  obtain ⟨tr, c'', hr, hq⟩ := h
  exact ⟨_, c'', Reach.head (LStep.step i hs) hr, hq⟩

/-- `Silent E m p q`: program `p` reaches `q` by steps that touch no memory (`pick`, `env`,
`loop`), memory `m` unchanged. -/
inductive Silent (E : Env) (m : Mem) : Prog Unit → Prog Unit → Prop where
  /-- No step. -/
  | refl (p : Prog Unit) : Silent E m p p
  /-- A silent step, then more. -/
  | step {p q r : Prog Unit} : Step E m p (.next m q .silent) → Silent E m q r → Silent E m p r

/-- **A run of silent steps of one program is one trace** of the launch, the program's slot
updated to where the run ends. -/
theorem Silent.reach {m : Mem} {p q : Prog Unit} (h : Silent E m p q) :
    ∀ (progs : Fin N → Prog Unit) (i : Fin N), progs i = p →
      ∃ tr, Reach E ⟨m, progs⟩ tr ⟨m, Function.update progs i q⟩ := by
  induction h with
  | refl p =>
    intro progs i hi
    exact ⟨[], by rw [← hi, Function.update_eq_self]; exact .refl _⟩
  | @step p q r hs _ ih =>
    intro progs i hi
    obtain ⟨tr, htr⟩ := ih (Function.update progs i q) i (by simp)
    rw [Function.update_idem] at htr
    refine ⟨[(i, .silent)] ++ tr, Reach.trans ?_ htr⟩
    have hs' : Step E (⟨m, progs⟩ : Config N).mem ((⟨m, progs⟩ : Config N).progs i)
        (.next m q .silent) := by
      simp only; rw [hi]; exact hs
    exact .tail (.refl _) (LStep.step i hs')

end KeptTraces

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

/-! ## One step at common sites -/

section MoreSteps
variable {E : Env} {m : Mem} {α : Type} {P : Platform} {s : Shape}

/-- A step of a program equal to one that steps (rewrite the program first, e.g. after unfolding
the model). -/
theorem Step.of_eq {p q : Prog α} {r : Out α} (h : p = q) (hs : Step E m q r) : Step E m p r :=
  h ▸ hs

/-- A guard whose condition holds steps silently to the rest. -/
theorem Step.guard {c : Prop} [dec : Decidable c] {k : Unit → Prog α} (h : c) :
    Step E m (.pick (@Site.guard c dec) k) (.next m (k ()) .silent) :=
  Step.pick (s := @Site.guard c dec) () h

/-- An exact float operation (`Site.upToNaN`) steps to its IEEE value. -/
theorem Step.upToNaN {f : Format} {v : Tensor s (FloatV f)} {k : Tensor s (FloatV f) → Prog α} :
    Step E m (.pick (Site.upToNaN s f v) k) (.next m (k v) .silent) :=
  Step.pick (s := Site.upToNaN s f v) v (fun _ => FloatV.NaNEq.refl _)

/-- An addition a product may feed (`Site.addc`) steps to the IEEE sum (`AddRel.ieee`). -/
theorem Step.addc {f : Format} {fusion : Bool} {x y : Tensor s (FloatV f)}
    {k : Tensor s (FloatV f) → Prog α} :
    Step E m (.pick (Site.addc s f fusion x y) k)
      (.next m (k (Tensor.map2 FloatV.add x y)) .silent) :=
  Step.pick (s := Site.addc s f fusion x y) _ (fun _ => AddRel.ieee _ _ _)

/-- The float sum of a one-element tensor (`tl.sum` of `[1]`) steps to that element. -/
theorem Step.fsum_one {f : Format} {fusion : Bool} {depth : Nat} {x : Tensor [1] (FloatV f)}
    {k : FloatV f → Prog α} :
    Step E m (.pick (Site.fsum f fusion depth 1 x) k) (.next m (k (x.get1 0)) .silent) :=
  Step.pick (s := Site.fsum f fusion depth 1 x) _
    ⟨.leaf 0, List.Perm.refl _, Nat.zero_le _, Tree.Eval.leaf 0⟩

/-- The row sums of a one-column tile (`tl.sum(x, axis=1)` of `[m, 1]`) step to the column. -/
theorem Step.fsum1_one {f : Format} {fusion : Bool} {depth mm : Nat} {x : Tensor [mm, 1] (FloatV f)}
    {k : Tensor [mm] (FloatV f) → Prog α} :
    Step E m (.pick (Site.fsum1 f fusion depth mm 1 x) k)
      (.next m (k (Tensor.of1 fun i => x.get2 i 0)) .silent) :=
  Step.pick (s := Site.fsum1 f fusion depth mm 1 x) _
    (fun _ => ⟨.leaf 0, List.Perm.refl _, Nat.zero_le _, Tree.Eval.leaf 0⟩)

/-- A partial lanewise computation (`Site.lanes`: `//`, `%`, shifts) whose every lane is defined
steps to the tensor of the lanes. -/
theorem Step.lanes {β : Type} {g : Idx s → Option β} {k : Tensor s β → Prog α}
    (h : ∀ i, (g i).isSome) :
    Step E m (.pick (Site.lanes s β g) k) (.next m (k ⟨fun i => (g i).get (h i)⟩) .silent) :=
  Step.pick _ (fun i => by simp)

/-- A scalar partial computation (`Site.lanes` at shape `[]`) with the value `r` steps to it. -/
theorem Step.lanes_scalar {β : Type} {g : Idx [] → Option β} (r : β) {k : Tensor [] β → Prog α}
    (h : g () = some r) :
    Step E m (.pick (Site.lanes [] β g) k) (.next m (k (Tensor.scalar r)) .silent) :=
  Step.pick _ (fun i => by cases i; exact h)

/-- `x // y` of signed integers, `y` the constant `c ≠ 0, −1` in every lane, steps to the lanes'
`sdiv`. -/
theorem Step.idiv_const {w : Nat} (x y : Tensor s (IntV true w)) (c : IntV true w)
    (hy : ∀ i, y.get i = c) (h0 : c.bits ≠ 0) (h1 : c.bits ≠ -1)
    {k : Tensor s (IntV true w) → Prog α} :
    Step E m (.pick (Site.lanes s _ fun i => (x.get i).div? (y.get i)) k)
      (.next m (k ⟨fun i => ⟨(x.get i).bits.sdiv c.bits⟩⟩) .silent) :=
  Step.pick _ (fun i => by
    simp only [hy i, IntV.div?]
    rw [ite_eq_right h0, ite_eq_left trivial, ite_eq_right (fun h => h1 h.2)])

/-- `x % y` of signed integers, `y` the constant `c ≠ 0, −1` in every lane, steps to the lanes'
`srem`. -/
theorem Step.irem_const {w : Nat} (x y : Tensor s (IntV true w)) (c : IntV true w)
    (hy : ∀ i, y.get i = c) (h0 : c.bits ≠ 0) (h1 : c.bits ≠ -1)
    {k : Tensor s (IntV true w) → Prog α} :
    Step E m (.pick (Site.lanes s _ fun i => (x.get i).rem? (y.get i)) k)
      (.next m (k ⟨fun i => ⟨(x.get i).bits.srem c.bits⟩⟩) .silent) :=
  Step.pick _ (fun i => by
    simp only [hy i, IntV.rem?]
    rw [ite_eq_right h0, ite_eq_left trivial, ite_eq_right (fun h => h1 h.2)])

/-- The `pick` of `x.to(tl.uint32)` for an `int32` tensor steps to the reinterpretation. -/
theorem Step.convert_i32_u32 {x : Tensor s I32} {k : Tensor s U32 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .u32 x) k) (.next m (k x.castInt) .silent) :=
  Step.pick _ fun _ => ConvRel.iff_cast_i32_u32.mpr rfl

/-- The `pick` of `x.to(tl.float16)` for a `float32` tensor steps to the rounding
`FloatV.cvt`. -/
theorem Step.convert_f32_f16 {x : Tensor s F32} {k : Tensor s F16 → Prog α} :
    Step E m (.pick (Site.convert P s .f32 .f16 x) k)
      (.next m (k (x.map fun v => (FloatV.cvt v : F16))) .silent) :=
  Step.pick _ fun i => ConvRel.cvt_f32_f16 (x.get i)

/-- The `pick` of `x.to(tl.bfloat16)` for a `float32` tensor steps to the rounding
`FloatV.cvt`. -/
theorem Step.convert_f32_bf16 {x : Tensor s F32} {k : Tensor s BF16 → Prog α} :
    Step E m (.pick (Site.convert P s .f32 .bf16 x) k)
      (.next m (k (x.map fun v => (FloatV.cvt v : BF16))) .silent) :=
  Step.pick _ fun i => ConvRel.cvt_f32_bf16 (x.get i)

/-- The `pick` of `x.to(tl.float32)` for a `float16` tensor steps to `FloatV.cvt` (exact). -/
theorem Step.convert_f16_f32 {x : Tensor s F16} {k : Tensor s F32 → Prog α} :
    Step E m (.pick (Site.convert P s .f16 .f32 x) k)
      (.next m (k (x.map fun v => (FloatV.cvt v : F32))) .silent) :=
  Step.pick _ fun i => ConvRel.cvt_f16_f32 (x.get i)

/-- The `pick` of `x.to(tl.float32)` for a `bfloat16` tensor steps to `FloatV.cvt` (exact). -/
theorem Step.convert_bf16_f32 {x : Tensor s BF16} {k : Tensor s F32 → Prog α} :
    Step E m (.pick (Site.convert P s .bf16 .f32 x) k)
      (.next m (k (x.map fun v => (FloatV.cvt v : F32))) .silent) :=
  Step.pick _ fun i => ConvRel.cvt_bf16_f32 (x.get i)

/-- **A decidable `LoadOk`**: every lane's address, when enabled, reads the lane of `v`
(`LoadOk.of_decide (by decide)` on a concrete memory). -/
theorem LoadOk.of_decide {d : DType} {addrs : Idx s → Option Int} {v : Tensor s d.Val}
    (h : ∀ i, (addrs i).all (fun a => decide (m.read d a = some (v.get i))) = true) :
    LoadOk m d addrs v := by
  intro i a ha
  have := h i
  rw [ha] at this
  simpa using this

/-- **A decidable `StoreOk`**: every enabled lane's address is aligned and its bytes present
(`StoreOk.of_decide (by decide)` on a concrete memory). -/
theorem StoreOk.of_decide {d : DType} {addrs : Idx s → Option Int}
    (h : ∀ i, (addrs i).all (fun a =>
      decide (Mem.Aligned d a ∧ ∀ j : Nat, j < d.bytes → m (a + j) ≠ none)) = true) :
    StoreOk m d addrs := by
  intro i a ha
  have := h i
  rw [ha] at this
  simpa [Mem.Writable] using this

/-- A load whose lanes read `v` (checked by `decide`) steps to `v`. -/
theorem Step.load_of_decide {d : DType} {addrs : Idx s → Option Int}
    {k : Tensor s d.Val → Prog α} (v : Tensor s d.Val)
    (h : ∀ i, (addrs i).all (fun a => decide (m.read d a = some (v.get i))) = true) :
    Step E m (.load d s addrs k) (.next m (k v) { reads := accBytes d addrs }) :=
  Step.load v (LoadOk.of_decide h)

/-- A store whose lanes can write (checked by `decide`) steps, writing the lanes in index
order. -/
theorem Step.store_of_decide {d : DType} {addrs : Idx s → Option Int} {vals : Tensor s d.Val}
    {k : Prog α}
    (h : ∀ i, (addrs i).all (fun a =>
      decide (Mem.Aligned d a ∧ ∀ j : Nat, j < d.bytes → m (a + j) ≠ none)) = true) :
    Step E m (.store d s addrs vals k)
      (.next (writeAll m d addrs vals (enabled addrs)) k { writes := accBytes d addrs }) :=
  Step.store _ (StoreOk.of_decide h) (List.Perm.refl _)

/-- A scalar load `tl.load(p)` of an element that reads as `v` steps to the rest with `v`. -/
theorem Step.load1 {d : DType} {β : Type} (p : Ptr d) (v : d.Val)
    (h : m.read d p.addr = some v) (f : d.Val → Prog β) :
    Step E m ((tl.load1 p).bind f)
      (.next m (f v) { reads := accBytes d (s := []) (fun _ => some p.addr) }) := by
  show Step E m (Prog.load d [] (fun _ => some p.addr) (fun v => (Prog.ret v.item).bind f)) _
  exact Step.load (Tensor.scalar v) (fun _ a ha => by cases ha; exact h)

/-- Every index of a `[1]` tile is `(0, ())`: a statement about index `(0, ())` holds at every
index. -/
theorem Idx.forall_one {Pr : Idx [1] → Prop} (h : Pr ((0 : Fin 1), ())) : ∀ i, Pr i := by
  rintro ⟨a, ⟨⟩⟩
  obtain rfl := Subsingleton.elim a 0
  exact h

/-- Every index of a `[1, 1]` tile is `(0, 0, ())`. -/
theorem Idx.forall_one_one {Pr : Idx [1, 1] → Prop} (h : Pr ((0 : Fin 1), (0 : Fin 1), ())) :
    ∀ i, Pr i := by
  rintro ⟨a, b, ⟨⟩⟩
  obtain rfl := Subsingleton.elim a 0
  obtain rfl := Subsingleton.elim b 0
  exact h

end MoreSteps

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
