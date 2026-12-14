import Claim
import TVA.Proof

/-!
# `theorem refute : ¬ claim.Holds`

Nothing bounds `num_heads * head_size` below `2^31`, yet the tile positions
`tile_i * TILE_SIZE + arange(TILE_SIZE)` are `int32`. Counterexample: one token, 2 heads of
`2^30 + 1` (so `n = 2^31 + 2`), `TILE_SIZE = 2^16`
(`2^15 + 1` tiles; Triton types the constant `n` by its value, here `uint32`, and compares the
`int32` tile positions converted to `uint32`). In program `(0, 2^15, 0)` the tile positions `2^31 + k` wrap to `-2^31 + k`;
lanes `0` and `1` pass the mask (`2^31 + k < 2^31 + 2` unsigned), and lane 0's load of `key` reads the
element `-2^31`, at the negative address `2^20 - 2^32`: undefined behaviour.

Before that load the program takes 19 steps: the load of its slot (`0`, in the all-zero memory),
the slot's conversion, the conversion of the constant `0` for the comparison, `//` and `%` by `block_size`, the two conversions of `token_idx`, `//` and
`%` of the tile positions by `head_size`, and their two conversions, then the conversion of the tile positions to `uint32` for the mask. The step lemmas are stated on
`bind`s so that the kernel matches each step syntactically.
-/

namespace Claims.KvCacheWriteV2

open TVA

/-- `num_heads * head_size = 2^31 + 2`. -/
def n : Nat := 2 * (2 ^ 30 + 1)

/-- The counterexample: one token, 2 heads of `2^30 + 1`, one block of one slot, tiles of `2^16`. -/
def bad : Inst where
  mode := .bf16
  num_tokens := 1
  num_heads := 2
  head_size := 2 ^ 30 + 1
  block_size := 1
  num_blocks := 1
  TILE_SIZE := 2 ^ 16
  key_stride := n
  value_stride := n
  block_stride := n
  page_stride := n
  head_stride := 2 ^ 30 + 1
  key := ⟨2 ^ 20, n⟩
  value := ⟨2 ^ 40, n⟩
  key_cache := ⟨2 ^ 41, n⟩
  value_cache := ⟨2 ^ 42, n⟩
  slot_mapping := ⟨2 ^ 43, 1⟩
  k_scale := ⟨2 ^ 44, 1⟩
  v_scale := ⟨2 ^ 44 + 4, 1⟩

theorem bad_ok : bad.ok := by
  have hb : (DType.bf16.bytes : Int) = 2 := rfl
  refine ⟨⟨16, rfl⟩, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_⟩
  all_goals try (simp only [bad, numTiles, numVals, n]; norm_num; done)
  · intro t p ht hp
    simp only [bad, keyIdx, numVals, n] at ht hp ⊢
    omega
  · intro t p ht hp
    simp only [bad, valueIdx, numVals, n] at ht hp ⊢
    omega
  · intro b r h e hb hr hh he
    simp only [bad, kvIdx, n] at hb hr hh he ⊢
    omega
  · intro b r h e b' r' h' e' hb hr hh he hb' hr' hh' he' heq
    simp only [bad, kvIdx, n] at hb hr hh he hb' hr' hh' he' heq
    omega
  all_goals try (first
    | (refine bytes_disjoint_of_ge ?_; simp only [bad, n, DType.bytes]; omega)
    | (refine bytes_disjoint_of_le ?_; simp only [bad, n, DType.bytes]; omega))
  · intro b r h e b' r' h' e' hb hr hh he hb' hr' hh' he'
    refine Set.disjoint_left.mpr fun x hx hx' => ?_
    simp only [bad, kvIdx, n, Mem.span, Buf.ptr_addr, DType.bytes, Set.mem_ofPred_eq] at hx hx' hb hr hh he hb' hr' hh' he'
    push_cast at hx hx'
    omega

theorem bad_pre : Pre bad zeroMem := by
  refine ⟨⟨?_, ?_, ?_, fun _ _ => by simp [zeroMem]⟩, ⟨?_, ?_, ?_, fun _ _ => by simp [zeroMem]⟩,
    ⟨?_, ?_, ?_, fun _ _ => by simp [zeroMem]⟩, ⟨?_, ?_, ?_, fun _ _ => by simp [zeroMem]⟩,
    ⟨?_, ?_, ?_, fun _ _ => by simp [zeroMem]⟩, ?_, ?_, ?_⟩
  rotate_left 15
  · intro t _
    rw [slotAt_zeroMem]
    simp [numSlots, bad]
  · intro t t' ht ht' _ _
    simp only [bad] at ht ht'
    omega
  · intro h
    exact absurd h (by decide)
  all_goals (simp only [bad, n, DType.bytes]; norm_num)

theorem reach_snoc {E : Env} {N : Nat} {c₀ : Config N} {tr : List (Fin N × Event)} {m : Mem}
    {ps : Fin N → Prog Unit} {i : Fin N} {p p' : Prog Unit} {e : Event}
    (hr : Reach E c₀ tr ⟨m, Function.update ps i p⟩) (hs : Step E m p (.next m p' e)) :
    Reach E c₀ (tr ++ [(i, e)]) ⟨m, Function.update ps i p'⟩ := by
  have h := Reach.tail hr (LStep.step (c := ⟨m, Function.update ps i p⟩) i
    (by simpa using hs))
  simpa [Function.update_idem] using h

/-- A scalar load that a program runs first, at a valid address. -/
theorem step_load1 {E : Env} {m : Mem} {d : DType} {β : Type} (p : Ptr d) (v : d.Val)
    (h : m.read d p.addr = some v) (f : d.Val → Prog β) :
    Step E m ((tl.load1 p).bind f)
      (.next m (f v) { reads := accBytes d (s := []) (fun _ => some p.addr) }) := by
  show Step E m (Prog.load d [] (fun _ => some p.addr) (fun v => (Prog.ret v.item).bind f)) _
  exact Step.load (Tensor.scalar v) (fun _ a ha => by cases ha; exact h)

/-- The `env` step of a conversion that a program runs first. -/
theorem step_cvt_env {E : Env} {m : Mem} {s : Shape} {d d' : DType} {β : Type} (x : Tensor s d.Val)
    (f : Tensor s d'.Val → Prog β) :
    Step E m ((tl.convert d d' x).bind f)
      (.next m ((Prog.pick (Site.convert E.P s d d' x) Prog.ret).bind f) .silent) :=
  Step.env

/-- The `pick` step of a conversion `int32 → int64`: the sign extension of each lane. -/
theorem step_cvt_i32 {E : Env} {m : Mem} {s : Shape} {β : Type} (x : Tensor s DType.i32.Val)
    (f : Tensor s DType.i64.Val → Prog β) :
    Step E m ((Prog.pick (Site.convert E.P s .i32 .i64 x) Prog.ret).bind f)
      (.next m (f (x.map fun (v : I32) => (IntV.ofInt v.toInt : I64))) .silent) := by
  show Step E m (Prog.pick (Site.convert E.P s .i32 .i64 x) (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.convert E.P s .i32 .i64 x) (k := fun b => (Prog.ret b).bind f)
    (x.map fun (v : I32) => (IntV.ofInt v.toInt : I64)) (fun _ => rfl)

/-- The `pick` step of a conversion `int32 → uint32`: the same bits, read unsigned. -/
theorem step_cvt_u32 {E : Env} {m : Mem} {s : Shape} {β : Type} (x : Tensor s DType.i32.Val)
    (f : Tensor s DType.u32.Val → Prog β) :
    Step E m ((Prog.pick (Site.convert E.P s .i32 .u32 x) Prog.ret).bind f)
      (.next m (f (x.map fun (v : I32) => (IntV.ofInt v.toInt : U32))) .silent) := by
  show Step E m (Prog.pick (Site.convert E.P s .i32 .u32 x) (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.convert E.P s .i32 .u32 x) (k := fun b => (Prog.ret b).bind f)
    (x.map fun (v : I32) => (IntV.ofInt v.toInt : U32)) (fun _ => rfl)

/-- The `pick` step of a conversion `int64 → int64`. -/
theorem step_cvt_i64 {E : Env} {m : Mem} {s : Shape} {β : Type} (x : Tensor s DType.i64.Val)
    (f : Tensor s DType.i64.Val → Prog β) :
    Step E m ((Prog.pick (Site.convert E.P s .i64 .i64 x) Prog.ret).bind f)
      (.next m (f (x.map fun (v : I64) => (IntV.ofInt v.toInt : I64))) .silent) := by
  show Step E m (Prog.pick (Site.convert E.P s .i64 .i64 x) (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.convert E.P s .i64 .i64 x) (k := fun b => (Prog.ret b).bind f)
    (x.map fun (v : I64) => (IntV.ofInt v.toInt : I64)) (fun _ => rfl)

/-- `x // y` by a constant divisor `c` other than `0` and `-1`. -/
theorem step_idiv {E : Env} {m : Mem} {s : Shape} {w : Nat} {β : Type} (x y : Tensor s (IntV true w))
    (c : IntV true w) (hy : ∀ i, y.get i = c) (h0 : c.bits ≠ 0) (h1 : c.bits ≠ -1)
    (f : Tensor s (IntV true w) → Prog β) :
    Step E m ((tl.idiv x y).bind f)
      (.next m (f ⟨fun i => ⟨(x.get i).bits.sdiv c.bits⟩⟩) .silent) := by
  show Step E m (Prog.pick (Site.lanes s _ fun i => (x.get i).div? (y.get i))
    (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.lanes s _ fun i => (x.get i).div? (y.get i))
    (k := fun b => (Prog.ret b).bind f) ⟨fun i => ⟨(x.get i).bits.sdiv c.bits⟩⟩
    (fun i => by
      simp only [hy i, IntV.div?]; rw [if_neg h0, if_pos trivial, if_neg (fun h => h1 h.2)])

/-- `x % y` by a constant divisor `c` other than `0` and `-1`. -/
theorem step_irem {E : Env} {m : Mem} {s : Shape} {w : Nat} {β : Type} (x y : Tensor s (IntV true w))
    (c : IntV true w) (hy : ∀ i, y.get i = c) (h0 : c.bits ≠ 0) (h1 : c.bits ≠ -1)
    (f : Tensor s (IntV true w) → Prog β) :
    Step E m ((tl.irem x y).bind f)
      (.next m (f ⟨fun i => ⟨(x.get i).bits.srem c.bits⟩⟩) .silent) := by
  show Step E m (Prog.pick (Site.lanes s _ fun i => (x.get i).rem? (y.get i))
    (fun b => (Prog.ret b).bind f)) _
  exact Step.pick (s := Site.lanes s _ fun i => (x.get i).rem? (y.get i))
    (k := fun b => (Prog.ret b).bind f) ⟨fun i => ⟨(x.get i).bits.srem c.bits⟩⟩
    (fun i => by
      simp only [hy i, IntV.rem?]; rw [if_neg h0, if_pos trivial, if_neg (fun h => h1 h.2)])

/-- A load with an enabled lane at an invalid address is undefined behaviour. -/
theorem step_load_ub {E : Env} {m : Mem} {s : Shape} {d : DType} {β : Type}
    (ptrs : Tensor s (Ptr d)) (mask : Option (Tensor s Bool)) (other : Option (Tensor s d.Val))
    (f : Tensor s d.Val → Prog β) (h : LoadBad m d (tl.addrs ptrs mask)) :
    Step E m ((tl.load ptrs mask other).bind f) .ub :=
  Step.loadUB h

theorem bad_ub (P : Platform) :
    Outcomes ((launch bad).env P) (model bad) (launch bad) zeroMem .ub := by
  have r0 : Reach ((launch bad).env P) (Config.start (model bad) (launch bad) zeroMem) []
      ⟨zeroMem, Function.update (Config.start (model bad) (launch bad) zeroMem).progs
        ⟨2 ^ 15, by decide⟩
        ((Config.start (model bad) (launch bad) zeroMem).progs ⟨2 ^ 15, by decide⟩)⟩ := by
    rw [Function.update_eq_self]; exact .refl _
  have r1 := reach_snoc r0 (step_load1 _ (DType.ofBits .i64 0) (zeroMem_read (by decide)) _)
  have r2 := reach_snoc r1 (step_cvt_env _ _)
  have r3 := reach_snoc r2 (step_cvt_i64 _ _)
  have r3a := reach_snoc r3 (step_cvt_env _ _)
  have r3b := reach_snoc r3a (step_cvt_i32 _ _)
  have r4 := reach_snoc r3b (step_idiv _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r5 := reach_snoc r4 (step_irem _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r6 := reach_snoc r5 (step_cvt_env _ _)
  have r7 := reach_snoc r6 (step_cvt_i32 _ _)
  have r8 := reach_snoc r7 (step_cvt_env _ _)
  have r9 := reach_snoc r8 (step_cvt_i32 _ _)
  have r10 := reach_snoc r9 (step_idiv _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r11 := reach_snoc r10 (step_irem _ _ _ (fun _ => rfl) (by decide) (by decide) _)
  have r12 := reach_snoc r11 (step_cvt_env _ _)
  have r13 := reach_snoc r12 (step_cvt_i32 _ _)
  have r14 := reach_snoc r13 (step_cvt_env _ _)
  have r15 := reach_snoc r14 (step_cvt_i32 _ _)
  -- `n < 2 ^ 31` is false and `n < 2 ^ 32` true: the mask's constant is a `uint32`
  have r16 := reach_snoc r15 (step_cvt_env _ _)
  have r17 := reach_snoc r16 (step_cvt_u32 _ _)
  refine ⟨_, _, r17, ⟨2 ^ 15, by decide⟩, ?_⟩
  simp only [Function.update_self]
  exact step_load_ub _ _ _ _ ⟨((0 : Fin (2 ^ 16)), ()), 2 ^ 20 - 2 ^ 32, by decide, by decide⟩

theorem refute : ¬ claim.Holds := by
  intro h
  obtain ⟨-, -, hout⟩ := h Device.refPlatform Device.ref_ok bad bad_ok zeroMem bad_pre
  obtain ⟨fin, hfin, -⟩ := hout .ub (bad_ub _)
  cases hfin

end Claims.KvCacheWriteV2
