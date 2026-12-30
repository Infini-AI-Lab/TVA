import Claim
import TVA.Proof

/-!
# A refutation: `theorem refute : ¬ claim.Holds`

The assumption `ids` bounds an id of the added range only from above (`id - added_offset <
weight_rows`). With an empty original range written as `org_vocab_start_index = 1 >
org_vocab_end_index = 0` (no `require` orders them), `added_offset = added_vocab_start_index + 1`,
so the id `added_vocab_start_index` names the local row `-1`: the weight's row `-1`, the
`weight_stride0` elements before the weight.

The counterexample: two tokens (`int64` ids, both `0`), `hidden_dim = BLOCK_H = 128` (grid
`(2, 1)`), one weight row of stride `128`, the added range `[0, 1)`; `output` (two rows) at `2^34`,
`weight` right after it at `2^34 + 512`, so the weight's row `-1` is `output`'s row `1`. Every byte
present and `0` (`testMem`). It is a **race between programs** (`WellBehaved.noInterRace`):

* program `0` (row `0`) runs up to and including its load of the weight's row `-1`: its event reads
  the bytes of `output`'s row `1`, from `2^34 + 256`;
* then program `1` (row `1`) runs to its store of `output`'s row `1`, which writes those bytes.

The integer steps (`program_id`, the id, the `int32` constants) are taken with their exact values;
the conversion of `other`, the two weight loads and the store are not computed: a configuration
whose next step allowed none would be stuck on undefined behaviour, which `WellBehaved.noUB`
excludes (`advP`, `advL`, `advS`). The two steps conflict, belong to different programs and are no
atomics: an `InterRace` on a trace of the launch.
-/

namespace Claims.VocabEmbeddingV2

open TVA

/-! ## Traces -/

/-- Happens-before only relates steps of one program. -/
theorem HB.same {N : Nat} {tr : List (Fin N × Event)} {a b : Nat} (h : HB tr a b) :
    ∃ x y, tr[a]? = some x ∧ tr[b]? = some y ∧ x.1 = y.1 := by
  induction h with
  | single h => exact h.2
  | tail _ hbc ih =>
    obtain ⟨x, y, hx, hy, hxy⟩ := ih
    obtain ⟨-, y', z, hy', hz, hyz⟩ := hbc
    rw [hy] at hy'
    cases hy'
    exact ⟨x, z, hx, hz, hxy.trans hyz⟩

section Traces
variable [Sig] {E : Env} {N : Nat}

/-- Two traces one after the other. -/
theorem reach_trans {c c' c'' : Config N} {tr tr' : List (Fin N × Event)}
    (h1 : Reach E c tr c') (h2 : Reach E c' tr' c'') : Reach E c (tr ++ tr') c'' := by
  induction h2 with
  | refl => simpa using h1
  | tail _ hs ih => rw [← List.append_assoc]; exact ih.tail hs

/-- The empty trace at the end of a trace. -/
theorem Reach.here {c c' : Config N} {tr : List (Fin N × Event)} (_ : Reach E c tr c') :
    Reach E c' [] c' := .refl _

/-- A first step of program `i`. -/
theorem adv0 {c : Config N} {tr : List (Fin N × Event)} {m m' : Mem} {ps : Fin N → Prog Unit}
    {p' : Prog Unit} {e : Event} (h : Reach E c tr ⟨m, ps⟩) (i : Fin N)
    (hs : Step E m (ps i) (.next m' p' e)) :
    Reach E c (tr ++ [(i, e)]) ⟨m', Function.update ps i p'⟩ :=
  h.tail (.step (c := ⟨m, ps⟩) i hs)

/-- A further step of program `i`, the configuration kept small. -/
theorem adv {c : Config N} {tr : List (Fin N × Event)} {m m' : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {p p' : Prog Unit} {e : Event} (h : Reach E c tr ⟨m, Function.update ps i p⟩)
    (hs : Step E m p (.next m' p' e)) :
    Reach E c (tr ++ [(i, e)]) ⟨m', Function.update ps i p'⟩ := by
  have hs' : Step E m (Function.update ps i p i) (.next m' p' e) := by
    rw [Function.update_self]; exact hs
  have h2 := h.tail (.step (c := ⟨m, Function.update ps i p⟩) i hs')
  have e2 : (⟨m', Function.update (Function.update ps i p) i p'⟩ : Config N) =
      ⟨m', Function.update ps i p'⟩ := by rw [Function.update_idem]
  rw [← e2]
  exact h2

/-- A step of a `pick` that is not undefined behaviour: some allowed value. -/
theorem advP {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {s : Sig.Site} {k : Sig.Out s → Prog Unit}
    (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.pick s k)⟩) :
    ∃ b, Reach E st (tr ++ [(i, .silent)]) ⟨m, Function.update ps i (k b)⟩ := by
  by_cases hne : ∃ b, Sig.Allows s b
  · obtain ⟨b, hb⟩ := hne
    exact ⟨b, adv h (Step.pick b hb)⟩
  · push Not at hne
    refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.pickUB hne

/-- A step of a `load` that is not undefined behaviour: some value it may give. -/
theorem advL {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {d : DType} {s : Shape} {addrs : Idx s → Option Int} {k : Tensor s d.Val → Prog Unit}
    (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.load d s addrs k)⟩) :
    ∃ v, Reach E st (tr ++ [(i, { reads := accBytes d addrs })]) ⟨m, Function.update ps i (k v)⟩ := by
  by_cases hb : LoadBad m d addrs
  · refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.loadUB hb
  · refine ⟨⟨fun j => ((addrs j).bind (m.read d)).getD (d.ofBits 0)⟩, adv h (Step.load _ ?_)⟩
    intro j a hj
    have hn : m.read d a ≠ none := fun hn => hb ⟨j, a, hj, hn⟩
    obtain ⟨w, hw⟩ := Option.ne_none_iff_exists'.mp hn
    simp [hj, hw]

/-- A step of a `store` that is not undefined behaviour. -/
theorem advS {st : Config N} {tr : List (Fin N × Event)} {m : Mem} {ps : Fin N → Prog Unit}
    {i : Fin N} {d : DType} {s : Shape} {addrs : Idx s → Option Int} {vals : Tensor s d.Val}
    {k : Prog Unit} (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E)
    (h : Reach E st tr ⟨m, Function.update ps i (.store d s addrs vals k)⟩) :
    Reach E st (tr ++ [(i, { writes := accBytes d addrs })])
      ⟨writeAll m d addrs vals (enabled addrs), Function.update ps i k⟩ := by
  by_cases hok : StoreOk m d addrs
  · exact adv h (Step.store _ hok (List.Perm.refl _))
  · refine absurd ⟨i, ?_⟩ (hnub _ _ h)
    show Step E m (Function.update ps i _ i) .ub
    rw [Function.update_self]; exact Step.storeUB hok

/-- No undefined behaviour from a reachable configuration on. -/
theorem nub_from {st c1 : Config N} {tr1 : List (Fin N × Event)}
    (hnub : ∀ tr c, Reach E st tr c → ¬ c.StuckUB E) (r : Reach E st tr1 c1) :
    ∀ tr c, Reach E c1 tr c → ¬ c.StuckUB E :=
  fun _ _ h => hnub _ _ (reach_trans r h)

/-- A step `x` of one program followed, later, by a conflicting step `y` of another: a race. -/
theorem race {L M : List (Fin N × Event)} {x y : Fin N × Event} (hne : x.1 ≠ y.1)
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

/-- A conversion from `int32` to `int64`. -/
theorem conv_i32_i64 {E : Env} {m : Mem} {α : Type} {P : Platform} {s : Shape} {x : Tensor s I32}
    {k : Tensor s I64 → Prog α} :
    Step E m (.pick (Site.convert P s .i32 .i64 x) k)
      (.next m (k (x.map fun v => (IntV.ofInt v.toInt : I64))) .silent) :=
  Step.pick _ (fun _ => rfl)

/-- A conversion from `int64` to `int64`. -/
theorem conv_i64_i64 {E : Env} {m : Mem} {α : Type} {P : Platform} {s : Shape} {x : Tensor s I64}
    {k : Tensor s I64 → Prog α} :
    Step E m (.pick (Site.convert P s .i64 .i64 x) k)
      (.next m (k (x.map fun v => (IntV.ofInt v.toInt : I64))) .silent) :=
  Step.pick _ (fun _ => rfl)

/-! ## The counterexample -/

/-- The counterexample: an empty original range `[1, 0)`, the added range `[0, 1)`, two ids `0`;
the weight right after the output, so its row `-1` is the output's row `1`. -/
def bad : Inst where
  idx_t := .i64
  n_tokens := 2
  hidden_dim := 128
  BLOCK_H := 128
  weight_stride0 := 128
  weight_rows := 1
  org_vocab_start_index := 1
  org_vocab_end_index := 0
  num_org_vocab_padding := 0
  added_vocab_start_index := 0
  added_vocab_end_index := 1
  input_ := ⟨2 ^ 35, 2⟩
  weight := ⟨2 ^ 34 + 512, 128⟩
  output := ⟨2 ^ 34, 256⟩

/-- It is covered. -/
theorem bad_ok : bad.ok where
  idx_t_dtype := by decide
  block_le := by norm_num [bad, added_offset]
  hidden_lt := by norm_num [bad, added_offset]
  hidden_dim_ok := by norm_num [bad, added_offset]
  tokens_le := by norm_num [bad, added_offset]
  vocab_range := by norm_num [bad, added_offset]
  offset_range := by norm_num [bad, added_offset]
  stride_lt := by norm_num [bad, added_offset]
  rows_lt := by norm_num [bad, added_offset]
  translated := by
    norm_num [bad, Translated.Claims.VocabEmbeddingV2.vocab_parallel_embedding_kernel_ok,
      Translated.Claims.VocabEmbeddingV2.gen_vocab_parallel_embedding_kernel_i64_ok]
    dsimp only [bad]
  input__fits := by intros; simp only [input_Idx, bad] at *; omega
  weight_fits := by intros; simp only [weightIdx, bad] at *; omega
  output_fits := by intros; simp only [outputIdx, bad] at *; omega
  output_input__disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [outputIdx, bad] at *; omega)
    (by rintro _ ⟨i0, h0, rfl⟩; simp only [input_Idx, bad] at *; omega)
  output_weight_disj := Buf.elems_disjoint_of _ _ (by rw [Set.disjoint_left]; intro z hz hz'; simp only [Buf.bytes, bad, Set.mem_ofPred_eq, DType.bytes] at hz hz'; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [outputIdx, bad] at *; omega)
    (by rintro _ ⟨i0, i1, h0, h1, rfl⟩; simp only [weightIdx, bad] at *; omega)
  grid_x := by norm_num [bad]
  grid_y := by norm_num [bad]
  grid_size := by norm_num [bad]
  blocks := by
    intro s hs
    simp only [blockShapes, List.mem_cons, List.mem_nil_iff, or_false] at hs
    subst hs
    exact tritonOk_of (by decide) (by decide)

/-- The all-zero memory is covered: the ids `0` are in the added range, and `0 - 1 < 1`. -/
theorem bad_pre : Pre bad testMem := by
  have hv_input_ : bad.input_.Valid testMem := ⟨by dsimp only [bad]; norm_num [DType.bytes],
    by dsimp only [bad]; norm_num [DType.bytes], by dsimp only [bad]; norm_num [DType.bytes], fun _ _ => by simp [testMem]⟩
  have hv_weight : bad.weight.Valid testMem := ⟨by dsimp only [bad]; norm_num [DType.bytes],
    by dsimp only [bad]; norm_num [DType.bytes], by dsimp only [bad]; norm_num [DType.bytes], fun _ _ => by simp [testMem]⟩
  have hv_output : bad.output.Valid testMem := ⟨by dsimp only [bad]; norm_num [DType.bytes],
    by dsimp only [bad]; norm_num [DType.bytes], by dsimp only [bad]; norm_num [DType.bytes], fun _ _ => by simp [testMem]⟩
  refine ⟨hv_input_, hv_weight, hv_output, fun _ => DType.ofBits bad.idx_t 0,
    fun i0 h0 => testMem_read (Buf.aligned _ hv_input_ (bad_ok.input__fits i0 h0)), ⟨?_⟩⟩
  intro r hr
  have h0 : idx_tInt (DType.ofBits bad.idx_t 0) = 0 := by decide
  rw [h0]
  norm_num [in_org, in_added, added_offset, bad]

/-- The two programs (rows `0` and `1`). -/
def i0 : Fin (launch bad).size := ⟨0, by decide⟩
def i1 : Fin (launch bad).size := ⟨1, by decide⟩

/-- In a launch without undefined behaviour, some trace has a race: program `0`'s load of the
weight's row `-1` (the output's row `1`), then program `1`'s steps up to its store of that row. -/
theorem bad_race (P : Platform) (hnub : ∀ tr c, Reach ((launch bad).env P)
      (Config.start (model bad) (launch bad) testMem) tr c → ¬ c.StuckUB ((launch bad).env P)) :
    ∃ tr c, Reach ((launch bad).env P) (Config.start (model bad) (launch bad) testMem) tr c ∧
      InterRace tr := by
  have r := adv0 (Reach.refl (E := (launch bad).env P) (Config.start (model bad) (launch bad) testMem)) i0 Step.env
  have r := adv r conv_i32_i64
  have r := adv r (Step.load (Tensor.full (DType.ofBits .i64 0 : I64)) (by
    intro i a h
    cases i
    obtain rfl : a = 2 ^ 35 :=
      Option.some.inj (h.symm.trans (by decide : _ = some ((2 : Int) ^ 35)))
    exact testMem_read (by decide)))
  have r := adv r Step.env
  have r := adv r conv_i64_i64
  have r := adv r Step.env
  have r := adv r conv_i32_i64
  have r := adv r Step.env
  have r := adv r conv_i32_i64
  have r := adv r Step.env
  have r := adv r conv_i32_i64
  have r := adv r Step.env
  have r := adv r conv_i32_i64
  have r := adv r Step.env
  have r := adv r conv_i32_i64
  have r := adv r Step.env
  obtain ⟨_, r⟩ := advP hnub r
  obtain ⟨_, r⟩ := advL hnub r
  have hnub1 := nub_from hnub r
  have q := adv0 (Reach.here r) i1 Step.env
  have q := adv q conv_i32_i64
  have q := adv q (Step.load (Tensor.full (DType.ofBits .i64 0 : I64)) (by
    intro i a h
    cases i
    obtain rfl : a = 2 ^ 35 + 8 :=
      Option.some.inj (h.symm.trans (by decide : _ = some ((2 : Int) ^ 35 + 8)))
    exact testMem_read (by decide)))
  have q := adv q Step.env
  have q := adv q conv_i64_i64
  have q := adv q Step.env
  have q := adv q conv_i32_i64
  have q := adv q Step.env
  have q := adv q conv_i32_i64
  have q := adv q Step.env
  have q := adv q conv_i32_i64
  have q := adv q Step.env
  have q := adv q conv_i32_i64
  have q := adv q Step.env
  have q := adv q conv_i32_i64
  have q := adv q Step.env
  obtain ⟨_, q⟩ := advP hnub1 q
  obtain ⟨_, q⟩ := advL hnub1 q
  have q := advS hnub1 q
  refine ⟨_, _, reach_trans r q, race (by decide) (Or.inr ⟨2 ^ 34 + 256, ?_, ?_⟩) ?_⟩
  · exact ⟨((0 : Fin 128), ()), 2 ^ 34 + 256, by decide, le_refl _, by norm_num [DType.bytes]⟩
  · exact ⟨((0 : Fin 128), ()), 2 ^ 34 + 256, by decide, le_refl _, by norm_num [DType.bytes]⟩
  · rintro ⟨⟨sc, hsc, -⟩, -⟩
    simp at hsc

/-- **The claim is false.** -/
theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, hwb, -⟩ := h Device.refPlatform Device.ref_ok bad bad_ok testMem bad_pre
  obtain ⟨tr, c, hr, hrace⟩ := bad_race _ hwb.noUB
  exact hwb.noInterRace tr c hr hrace

end Claims.VocabEmbeddingV2
