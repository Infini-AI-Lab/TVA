import Claim
import TVA.Proof
import Proof.Defs
import Proof.Foot
import Proof.Walk

/-!
# `dequant_group_fp8_bf16`: the copies of the loop body, and one program

`safe_chain`: the copies for the starts `2048·t, …, 2048·(t + n)` (each below `HIDDEN`), by
induction on `n` from `safe_piece`: they write the columns `[2048·t, 2048·(t + n + 1))` of row `r`,
each of them `ElemOK`, and nothing else. `safe_program`: program `r` is the widened
`program_id(0)` and the copies for `HIDDEN`'s starts.
-/

namespace Claims.DequantGroupFp8

open TVA

/-- What the copies for the columns `[a, b)` leave, from memory `m`. -/
def ChainQ (d : Inst) (init : Mem) (r a b : Nat) (m m'' : Mem) : Prop :=
  (∀ c, a ≤ c → c < b → c < d.HIDDEN → ElemOK d init m'' r c) ∧
    (∀ x, x ∉ d.out.elems (cols d r a b) → m'' x = m x) ∧ (∀ x, m x ≠ none → m'' x ≠ none)

/-- An `ElemOK` element stays so in a memory that agrees on its bytes of `out`. -/
theorem elemOK_congr {d : Inst} {init m m' : Mem} {r c : Nat}
    (h : ∀ x ∈ Mem.span .bf16 (d.out.ptr (outIdx d r c : Int)).addr, m' x = m x)
    (he : ElemOK d init m r c) : ElemOK d init m' r c := by
  obtain ⟨a, b, o, ha, hb, ho, hab⟩ := he
  exact ⟨a, b, o, ha, hb, by rw [Mem.read_congr h]; exact ho, hab⟩

/-- **The copies for the starts `2048·t, …, 2048·(t + n)`** of program `r`. -/
theorem safe_chain {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r : Nat} (hr : r < d.rows) {row : I64} (hrow : row.toInt = r) :
    ∀ (n t : Nat), 2048 * (t + n) < d.HIDDEN → ∀ {m : Mem},
      (∀ x, x ∉ W d r → m x = init x) → (∀ x, init x ≠ none → m x ≠ none) →
      Safe ((launch d).env P) (R d r) (d.out.elems (cols d r (2048 * t) (2048 * (t + n + 1))))
        (fun _ m'' => ChainQ d init r (2048 * t) (2048 * (t + n + 1)) m m'') m
        (chain (d.q.ptr 0) (d.s.ptr 0) (d.out.ptr 0) d.NGROUPS row (d.HIDDEN : Int) t n) := by
  intro n
  induction n with
  | zero =>
    intro t ht m hag hpres
    refine safe_last ?_
    show Safe _ _ _ _ m (piece (d.q.ptr 0) (d.s.ptr 0) (d.out.ptr 0) d.NGROUPS row
      ((2048 * t : Nat) : Int) (d.HIDDEN : Int) >>= fun _ => pure ())
    have he : 2048 * (t + 0 + 1) = 2048 * t + 2048 := by ring
    refine Safe.mono (safe_piece hP hd hpre hr hrow (st := 2048 * t) (by omega) hag hpres
      (Wk := ∅) (Set.disjoint_empty _) fun m' h1 h2 h3 => safe_ret
        ⟨fun c hc1 hc2 hc3 => h1 c hc1 (by omega) hc3, fun x hx => h2 x (by rwa [he] at hx), h3⟩)
      (fun _ _ h => h) ?_
    rw [Set.union_empty, he]
  | succ n ih =>
    intro t ht m hag hpres
    have hsub : d.out.elems (cols d r (2048 * t) (2048 * t + 2048)) ⊆ W d r :=
      d.out.elems_mono cols_sub_row
    have hdj : Disjoint (d.out.elems (cols d r (2048 * t) (2048 * t + 2048)))
        (d.out.elems (cols d r (2048 * (t + 1)) (2048 * (t + 1 + n + 1)))) :=
      d.out.elems_disjoint (cols_disjoint (by omega))
    show Safe _ _ _ _ m (piece (d.q.ptr 0) (d.s.ptr 0) (d.out.ptr 0) d.NGROUPS row
      ((2048 * t : Nat) : Int) (d.HIDDEN : Int) >>= fun _ =>
        chain (d.q.ptr 0) (d.s.ptr 0) (d.out.ptr 0) d.NGROUPS row (d.HIDDEN : Int) (t + 1) n)
    refine Safe.mono (safe_piece hP hd hpre hr hrow (st := 2048 * t) (by omega) hag hpres hdj
      fun m' h1 h2 h3 => ?_) (fun _ _ h => h) ?_
    · -- the later copies, from `m'`
      have hag' : ∀ x, x ∉ W d r → m' x = init x := fun x hx =>
        (h2 x fun h => hx (hsub h)).trans (hag x hx)
      have hpres' : ∀ x, init x ≠ none → m' x ≠ none := fun x hx => h3 x (hpres x hx)
      refine Safe.mono (ih (t + 1) (by omega) hag' hpres') (fun _ m'' h => ?_) le_rfl
      obtain ⟨e1, e2, e3⟩ := h
      refine ⟨fun c hc1 hc2 hc3 => ?_, fun x hx => ?_, fun x hx => e3 x (h3 x hx)⟩
      · by_cases hc : c < 2048 * t + 2048
        · refine elemOK_congr (fun x hx => e2 x fun h' => ?_) (h1 c hc1 hc hc3)
          have hx' : x ∈ d.out.elems (cols d r (2048 * t) (2048 * t + 2048)) :=
            d.out.span_sub_elems (show outIdx d r c ∈ cols d r (2048 * t) (2048 * t + 2048) from
              ⟨c, hc1, hc, hc3, rfl⟩) hx
          exact Set.disjoint_left.mp hdj hx' h'
        · exact e1 c (by omega) (by omega) hc3
      · have hx1 : x ∉ d.out.elems (cols d r (2048 * (t + 1)) (2048 * (t + 1 + n + 1))) :=
          fun h => hx (d.out.elems_mono (cols_mono (by omega) (by omega)) h)
        have hx2 : x ∉ d.out.elems (cols d r (2048 * t) (2048 * t + 2048)) :=
          fun h => hx (d.out.elems_mono (cols_mono le_rfl (by omega)) h)
        exact (e2 x hx1).trans (h2 x hx2)
    · rintro x (hx | hx)
      · exact d.out.elems_mono (cols_mono le_rfl (by omega)) hx
      · exact d.out.elems_mono (cols_mono (by omega) (by omega)) hx

/-- **One program** of the launch, the one with `program_id(0) = r`, is safe from `init`: it reads
row `r` of `q` and `s`, writes row `r` of `out`, and ends with `Q`. -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) {r : Nat} (hr : r < d.rows) (c : Ctx) (hc : c.pid 0 = r) :
    Safe ((launch d).env P) (R d r) (W d r) (fun _ m => Q d init r m) init ((model d).body c) := by
  obtain ⟨hH1, hH2, -⟩ := sizes hd
  have hrows := hd.rows_ctx
  rw [model_body hd c]
  simp only [body]
  rw [safe_convert_iff (y := Tensor.scalar (IntV.cast (tl.program_id c 0) : I64))
    (fun _ _ => ConvRel.iff_cast_i32_i64)]
  have hrow : (Tensor.scalar (IntV.cast (tl.program_id c 0) : I64)).item.toInt = (r : Int) := by
    show (IntV.cast (tl.program_id c 0) : I64).toInt = _
    rw [IntV.toInt_cast _ (by norm_num), tl.program_id, hc]
    exact IntV.I32.toInt_ofNat (by omega)
  refine Safe.mono (safe_chain hP hd hpre hr hrow ((d.HIDDEN - 1) / 2048) 0 (by omega)
    (fun _ _ => rfl) fun _ h => h) (fun _ m h c hc => h.1 c (Nat.zero_le _) (by omega) hc)
    (d.out.elems_mono cols_sub_row)

end Claims.DequantGroupFp8
