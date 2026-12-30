import Proof.Body

/-!
# One program is `SafeA`

Program `(h, s)` computes its row's offset `h·x_stride_h + s·x_stride_s` in `int32` (no wrap: the
claim's `offsets`), loads the row (lane `l < D` reads `x[h, s, l]`, the others hold `+0`), widens,
takes `tl.abs`, `tl.max`, `tl.maximum` with `eps` and divides by `fp8_max` (`Proof.Num`): the
private part `pre`, a `Safe` segment (`safe_pre`) lifted by `SafeA.of_safe`. Its one
`tl.atomic_max` on `x_s[0]` (`post`) is a shared step (`SafeA.atomic1`), paired with its quotient
(`Qp`).
-/

set_option maxHeartbeats 1000000

namespace Claims.QuantMlaFp8Stage1

open TVA

/-- The row offset of token `s`, head `h` fits `int32` (the claim's `offsets`). -/
theorem off_lt {d : Inst} (hd : d.ok) {h s : Nat} (hh : h < d.H) (hs : s < d.S) :
    h * d.sh + s * d.ss < 2 ^ 31 := by
  have hpos : d.H * d.S > 0 := Nat.mul_pos (by omega) (by omega)
  have h1 := hd.offsets hpos
  have e1 : ((h * d.sh : Nat) : Int) ≤ ((d.H : Int) - 1) * (d.sh : Int) := by
    push_cast
    exact mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have e2 : ((s * d.ss : Nat) : Int) ≤ ((d.S : Int) - 1) * (d.ss : Int) := by
    push_cast
    exact mul_le_mul_of_nonneg_right (by omega) (by positivity)
  have : ((h * d.sh + s * d.ss : Nat) : Int) < 2 ^ 31 := by
    push_cast at h1 e1 e2 ⊢
    linarith
  exact_mod_cast this

/-- Every old value of a float cell has a new value `tl.atomic_max` of `v` allows. -/
theorem fBound_total (v o : F32) : ∃ n, tl.fBound true o v n := by
  by_cases ho : o.isNaN = false
  · by_cases hv : v.isNaN = false
    · by_cases hle : o.toRat ≤ v.toRat
      · refine ⟨v, Or.inr rfl, fun _ _ => ?_⟩
        simp only [ite_true]
        exact ⟨(FloatV.le_iff ho hv).mpr hle, FloatV.le_refl' hv⟩
      · refine ⟨o, Or.inl rfl, fun _ _ => ?_⟩
        simp only [ite_true]
        exact ⟨FloatV.le_refl' ho, (FloatV.le_iff hv ho).mpr (le_of_not_ge hle)⟩
    · exact ⟨o, Or.inl rfl, fun _ h => absurd h hv⟩
  · exact ⟨o, Or.inl rfl, fun h _ => absurd h ho⟩

/-- **The private part of program `p`**: `Safe`, with no write, reading its row; it ends with a
good quotient. -/
theorem safe_pre {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (x : Nat → Nat → Nat → BF16) (hxv : d.x.Valid init)
    (hxr : ∀ h s j, h < d.H → s < d.S → j < d.D →
      init.read .bf16 (d.x.ptr (xIdx d h s j)).addr = some (x h s j))
    (hxf : ∀ h s j, h < d.H → s < d.S → j < d.D → (x h s j).isFinite = true)
    {p : Nat} (hp : p < d.S * d.H) {Q : Tensor [] F32 → Mem → Prop}
    (hQ : ∀ t6 : Tensor [] F32, Good d x (ph d p) (ps d p) t6.item → Q t6 init) :
    Safe ((launch d).env P) (Rf d (ph d p) (ps d p)) ∅ Q init (pre d ((launch d).ctx p)) := by
  have hh : ph d p < d.H := ph_lt hp
  have hs : ps d p < d.S := ps_lt hp
  have hoff := off_lt hd hh hs
  have hBle := (block_ok hd).2
  have hDB := hd.block
  have hpid1 : (tl.program_id ((launch d).ctx p) 1).toInt = ((ph d p : Nat) : Int) := by
    simp only [tl.program_id, launch_pid1]
    exact IntV.I32.toInt_ofNat (by have := hd.grid_y; omega)
  have hpid0 : (tl.program_id ((launch d).ctx p) 0).toInt = ((ps d p : Nat) : Int) := by
    simp only [tl.program_id, launch_pid0]
    exact IntV.I32.toInt_ofNat (by have := hd.grid_x; omega)
  have hsh : (IntV.ofNat d.sh : I32).toInt = (d.sh : Int) := IntV.I32.toInt_ofNat hd.sh_int32
  have hss : (IntV.ofNat d.ss : I32).toInt = (d.ss : Int) := IntV.I32.toInt_ofNat hd.ss_int32
  have hm1 := IntV.I32.mul_nat hpid1 hsh (by omega)
  have hm2 := IntV.I32.mul_nat hpid0 hss (by omega)
  have hofs := IntV.I32.add_nat hm1 hm2 hoff
  have hlane : ∀ l : Idx [d.BLOCK],
      ((tl.arange 0 d.BLOCK : Tensor [d.BLOCK] I32).get l).toInt = (l.1.val : Int) := by
    rintro ⟨l, u⟩
    cases u
    exact IntV.I32.toInt_tl_arange (n := d.BLOCK) (by omega) l
  have hDv : (IntV.ofNat d.D : I32).toInt = (d.D : Int) := IntV.I32.toInt_ofNat hd.D_int32
  simp only [pre]
  refine safe_load_buf d.x (g := fun (l : Idx [d.BLOCK]) => xIdx d (ph d p) (ps d p) l.1.val)
    (en := fun (l : Idx [d.BLOCK]) => decide (l.1.val < d.D)) ?_ ?_ hxv ?_ fun v hv hother => ?_
  · refine Buf.addrs_of_get d.x (fun l => ?_) (fun l _ => ?_)
    · rw [Tensor.get_lt, IntV.lt_eq, hlane l]
      show decide ((l.1.val : Int) < (IntV.ofNat d.D : I32).toInt) = _
      rw [hDv]
      exact decide_eq_decide.mpr Nat.cast_lt
    · rw [Tensor.get_ptrAdd, Ptr.add_int, hofs, hlane l, Buf.ptr_offset, Buf.ptr_offset]
      congr 1
      simp only [xIdx]
      push_cast
      ring
  · intro l hl
    exact hd.x_fits _ _ _ hh hs (of_decide_eq_true hl)
  · refine Buf.elems_mono _ ?_
    rintro k ⟨l, hl, rfl⟩
    exact ⟨l.1.val, of_decide_eq_true hl, rfl⟩
  -- the loaded lanes
  have hvl : ∀ (l : Nat) (hl : l < d.BLOCK), (v.get1 ⟨l, hl⟩).isFinite = true ∧
      (v.get1 ⟨l, hl⟩).toReal = if l < d.D then (x (ph d p) (ps d p) l).toReal else 0 := by
    intro l hl
    by_cases hlD : l < d.D
    · have h1 := hv (⟨l, hl⟩, ()) (decide_eq_true hlD)
      rw [hxr _ _ _ hh hs hlD] at h1
      have h2 : v.get1 ⟨l, hl⟩ = x (ph d p) (ps d p) l := (Option.some.inj h1).symm
      rw [h2, ite_eq_left hlD]
      exact ⟨hxf _ _ _ hh hs hlD, rfl⟩
    · have h1 := hother (⟨l, hl⟩, ()) (decide_eq_false hlD) _ rfl
      have h2 : v.get1 ⟨l, hl⟩ = FloatV.litBF16 (FloatV.ofPat 0) := h1
      rw [h2, ite_eq_right hlD, FloatV.litBF16_ofPat_zero]
      exact ⟨FloatV.isFinite_zero_bf16, FloatV.toReal_ofPat_zero⟩
  refine safe_cvt (by decide) fun xx hxx => ?_
  refine safe_abs fun t3 ht3 => ?_
  refine safe_maxAll (block_pos hd) true fun t4 ht4 => ?_
  refine safe_maximum fun t5 ht5 => ?_
  refine safe_last (safe_div (fun _ => hP.divTotal _ _ _) fun t6 ht6 => safe_ret (hQ t6 ?_))
  -- the numerics
  have ht3l : ∀ (l : Nat) (hl : l < d.BLOCK), (t3.get1 ⟨l, hl⟩).isFinite = true ∧
      (t3.get1 ⟨l, hl⟩).toReal = if l < d.D then |(x (ph d p) (ps d p) l).toReal| else 0 := by
    intro l hl
    obtain ⟨hvf, hvr⟩ := hvl l hl
    obtain ⟨hxf', hxr'⟩ := (hxx (⟨l, hl⟩, ())).widen_bf16_f32 hvf
    obtain ⟨htf, htr⟩ := (ht3 (⟨l, hl⟩, ())).abs_exact hxf'
    refine ⟨htf, ?_⟩
    show (t3.get (⟨l, hl⟩, ())).toReal = _
    rw [htr]
    show |(xx.get (⟨l, hl⟩, ())).toReal| = _
    rw [hxr']
    show |(v.get1 ⟨l, hl⟩).toReal| = _
    rw [hvr]
    split_ifs <;> simp
  obtain ⟨ht4f, ht4r⟩ := maxAll_row hDB (y := fun j => (x (ph d p) (ps d p) j).toReal)
    (fun l hl hlD => by have := ht3l l hl; rw [ite_eq_left hlD] at this; exact this)
    (fun l hl hlD => by have := ht3l l hl; rw [ite_eq_right hlD] at this; exact this) ht4
  have hepsf := hd.eps_pos.1
  have hepsp := hd.eps_pos.2
  have h5 := ht5 ()
  simp only [Tensor.scalar] at h5
  have ht5r := FloatV.MaxRel.toReal_eq_max h5 (Format.not_isNaN_of_isFinite ht4f) (Format.not_isNaN_of_isFinite hepsf)
  have ht5f : (t5.item).isFinite = true := by
    rcases FloatV.MaxRel.mem h5 (Format.not_isNaN_of_isFinite ht4f) (Format.not_isNaN_of_isFinite hepsf) with he | he
    · show (t5.get ()).isFinite = true
      rw [he]; exact ht4f
    · show (t5.get ()).isFinite = true
      rw [he]; exact hepsf
  have ht5r' : t5.item.toReal = max (rowMax d x (ph d p) (ps d p)) (epsR d) := by
    rw [show t5.item = t5.get () from rfl, ht5r, ht4r]
    rfl
  have h6 := ht6 ()
  simp only [Tensor.scalar] at h6
  obtain ⟨hqf, hqb⟩ := div_q hP ht5f hd.fmax_range.1 hd.fmax_range.2
    (by rw [ht5r']; exact le_trans hepsp.le (le_max_right _ _)) h6
  refine ⟨hqf, ?_⟩
  have e : t5.item.toReal / (FloatV.hostF32 d.fmax).toReal = rowQ d x (ph d p) (ps d p) := by
    rw [ht5r']; rfl
  rw [e] at hqb
  exact hqb

/-- **The atomic of program `(h, s)`**: one shared step on `x_s[0]`, paired with its quotient. -/
theorem safe_post {E : Env} {R : Set Int} {d : Inst} {m : Mem} {x : Nat → Nat → Nat → BF16}
    {h s : Nat} {t6 : Tensor [] F32} (hal : Mem.Aligned DType.f32 (d.xs.ptr 0).addr)
    (hg : Good d x h s t6.item) :
    SafeA E R ∅ (cell d) (fun (_ : Unit) (log : List AtomicStep) (_ : Mem) => Qp d x h s log) [] m
      (post d t6) := by
  simp only [post, tl.atomic_max_unused, tl.atomic_max, Prog.bind_eq]
  refine SafeA.atomic1 (C := cell d) (k := Prog.ret ()) hal rfl rfl (by decide)
    (fun old => fBound_total _ old) fun old new hon => ?_
  refine .ret ⟨t6.item, hg, ⟨[(⟨DType.f32, (d.xs.ptr 0).addr, old, new⟩, some t6.item)], rfl, rfl, ?_⟩⟩
  intro q hq
  rw [List.mem_singleton] at hq
  subst hq
  exact stepRel_self hon

/-- **One program is `SafeA`**: its private part, then its atomic. -/
theorem safeA_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (x : Nat → Nat → Nat → BF16) (hxv : d.x.Valid init) (hxsv : d.xs.Valid init)
    (hxr : ∀ h s j, h < d.H → s < d.S → j < d.D →
      init.read .bf16 (d.x.ptr (xIdx d h s j)).addr = some (x h s j))
    (hxf : ∀ h s j, h < d.H → s < d.S → j < d.D → (x h s j).isFinite = true)
    (p : Fin (launch d).size) :
    SafeA ((launch d).env P) (Rf d (ph d p) (ps d p)) ∅ (cell d)
      (fun (_ : Unit) (log : List AtomicStep) (_ : Mem) => Qp d x (ph d p) (ps d p) log) [] init
      ((model d).body ((launch d).ctx p)) := by
  have hp : (p : Nat) < d.S * d.H := lt_of_lt_of_eq p.isLt (launch_size d)
  have hal : Mem.Aligned DType.f32 (d.xs.ptr 0).addr := by
    have := d.xs.aligned hxsv (j := 0) (hd.xs_fits 0 Nat.zero_lt_one)
    simpa using this
  rw [body_eq]
  have h := SafeA.of_safe (W₁ := ∅) (W₂ := ∅) (f := post d)
    (safe_pre hP hd x hxv hxr hxf hp (Q := fun t6 m => SafeA ((launch d).env P)
      (Rf d (ph d p) (ps d p)) ∅ (cell d)
      (fun (_ : Unit) (log : List AtomicStep) (_ : Mem) => Qp d x (ph d p) (ps d p) log) [] m
      (post d t6)) fun t6 hg => safe_post hal hg) (Set.disjoint_empty ∅)
  simpa using h

end Claims.QuantMlaFp8Stage1
