import Proof.Basic

/-!
# `write_req_to_token_pool_i32`: one trip of a copy loop

Both write loops of the kernel (the generated `..._L77` and `..._L93`) have the same shape: the
offsets `tl.arange(0, 512) + i * 512` in `int64`, masked by `offset < lim`, a load from a source
pointer plus the offsets, the `int32` cast, and a store to a table pointer plus the offsets.
This file holds what the two walks share: the lanes of a trip (`tEn`, `tG`), facts about them,
the frame facts, and `trip_post`, the post-condition of a trip from its load and store. The two
walks, `safe_trip_prefix` and `safe_trip_new`, follow the generated loop bodies.
-/

namespace Claims.WriteReqToTokenPool

open TVA

/-- Lane `l` of a `[512]` block. -/
abbrev lane (l : Nat) (hl : l < 512) : Idx [512] := (⟨l, hl⟩, ())

/-- The lanes of trip `t` over `L` elements that are enabled: offset `t·512 + l < L`. -/
def tEn (L : Int) (t : Nat) : Idx [512] → Bool :=
  fun l => decide ((t : Int) * 512 + ((l.1 : Nat) : Int) < L)

/-- The element lane `l` of trip `t` addresses in a window starting at element `a`. -/
def tG (a : Int) (t : Nat) : Idx [512] → Nat :=
  fun l => (a + ((t : Int) * 512 + ((l.1 : Nat) : Int))).toNat

/-- `x.to(tl.int64)` of `tl.arange(0, 512)`: lane `l` is `l`. -/
theorem arange_toInt {P : Platform} {a64 : Tensor [512] I64}
    (ha64 : ∀ l, ConvRel P .i32 .i64 ((tl.arange 0 512).get l) (a64.get l)) (l : Idx [512]) :
    (a64.get l).toInt = ((l.1 : Nat) : Int) := by
  have h := ConvRel.toInt_i32_i64 (ha64 l)
  rw [h]
  show (IntV.ofInt ((0 : Nat) + ((l.1 : Nat) : Int)) : I32).toInt = _
  have hl := l.1.isLt
  rw [IntV.I32.toInt_ofInt ⟨by omega, by omega⟩]
  simp

/-- The offsets of trip `t`: lane `l` is `t·512 + l`. -/
theorem trip_off {a64 : Tensor [512] I64} (ha : ∀ l, (a64.get l).toInt = ((l.1 : Nat) : Int))
    {i : I64} {t : Nat} (hi : i.toInt = t) (ht : (t : Int) * 512 < 2 ^ 22) (l : Idx [512]) :
    ((a64 + (bc (i * (IntV.ofInt 512 : I64)) : Tensor [512] I64)).get l).toInt =
      (t : Int) * 512 + ((l.1 : Nat) : Int) := by
  have ht0 : (0 : Int) ≤ t := by positivity
  have h512 : (IntV.ofInt 512 : I64).toInt = 512 := IntV.I64.toInt_ofInt ⟨by norm_num, by norm_num⟩
  have hiB : (i * (IntV.ofInt 512 : I64)).toInt = (t : Int) * 512 := by
    rw [IntV.toInt_mul hi h512 (IntV.I64.sfits (by nlinarith) (by nlinarith))]
  have hl : ((l.1 : Nat) : Int) < 512 := by exact_mod_cast l.1.isLt
  have hl0 : (0 : Int) ≤ ((l.1 : Nat) : Int) := by positivity
  rw [Tensor.get_add, bc, Tensor.get_full,
    IntV.toInt_add (ha l) hiB (IntV.I64.sfits (by nlinarith) (by nlinarith))]
  ring

/-- The mask of trip `t`: `offset < lim` is `tEn`. -/
theorem trip_mask {off : Tensor [512] I64} {t : Nat} {lim : I64} {L : Int} (hlim : lim.toInt = L)
    (hoff : ∀ l, (off.get l).toInt = (t : Int) * 512 + ((l.1 : Nat) : Int)) (l : Idx [512]) :
    (Tensor.lt off (bc lim : Tensor [512] I64)).get l = tEn L t l := by
  rw [Tensor.get_lt, bc, Tensor.get_full, IntV.lt_eq, hoff l, hlim]
  rfl

theorem tEn_lt {L : Int} {t : Nat} {l : Idx [512]} (h : tEn L t l = true) :
    (t : Int) * 512 + ((l.1 : Nat) : Int) < L := of_decide_eq_true h

/-- Enabled lane `l` addresses element `a + t·512 + l` of a window with `o < L` in range. -/
theorem tG_eq {a L : Int} {n : Nat} {t : Nat} (hS : ∀ o : Nat, (o : Int) < L → 0 ≤ a + o ∧ a + o < n)
    {l : Idx [512]} (h : tEn L t l = true) :
    (tG a t l : Int) = a + ((t : Int) * 512 + ((l.1 : Nat) : Int)) ∧ tG a t l < n := by
  have hlt := tEn_lt h
  have := hS (t * 512 + (l.1 : Nat)) (by push_cast; exact hlt)
  push_cast at this
  have e : (tG a t l : Int) = a + ((t : Int) * 512 + ((l.1 : Nat) : Int)) :=
    Int.toNat_of_nonneg this.1
  exact ⟨e, by omega⟩

/-- The lanes of a trip address distinct elements. -/
theorem tG_inj {a L : Int} {n : Nat} {t : Nat}
    (hS : ∀ o : Nat, (o : Int) < L → 0 ≤ a + o ∧ a + o < n) :
    ∀ l l' : Idx [512], tEn L t l = true → tEn L t l' = true → tG a t l = tG a t l' → l = l' := by
  intro l l' h h' he
  have h1 := (tG_eq hS h).1
  have h2 := (tG_eq hS h').1
  have h3 : ((l.1 : Nat) : Int) = ((l'.1 : Nat) : Int) := by
    have : (tG a t l : Int) = (tG a t l' : Int) := by rw [he]
    linarith
  have h5 : (l.1 : Nat) = (l'.1 : Nat) := by exact_mod_cast h3
  have : Subsingleton (Idx []) := ⟨fun a b => by cases a; cases b; rfl⟩
  exact Prod.ext (Fin.ext h5) (Subsingleton.elim _ _)

/-- The elements of the enabled lanes of a trip are those of `tripWin`. -/
theorem tG_img {a L : Int} {n : Nat} {t : Nat}
    (hS : ∀ o : Nat, (o : Int) < L → 0 ≤ a + o ∧ a + o < n) :
    Buf.img (tG a t) (tEn L t) = tripWin a L t := by
  ext e
  constructor
  · rintro ⟨l, h, rfl⟩
    exact ⟨(l.1 : Nat), l.1.isLt, tEn_lt h, (tG_eq hS h).1⟩
  · rintro ⟨l, hl, hlt, he⟩
    have h : tEn L t (lane l hl) = true := decide_eq_true hlt
    refine ⟨lane l hl, h, ?_⟩
    have := (tG_eq hS h).1
    have : (tG a t (lane l hl) : Int) = (e : Int) := by rw [this, he]
    exact_mod_cast this

/-- The elements of a trip's enabled lanes lie in the whole window. -/
theorem tG_img_sub {a L : Int} {n : Nat} {t : Nat}
    (hS : ∀ o : Nat, (o : Int) < L → 0 ≤ a + o ∧ a + o < n) :
    Buf.img (tG a t) (tEn L t) ⊆ win a L := by
  rw [tG_img hS]; exact tripWin_sub a L t

/-- What a trip leaves: its enabled lanes of the window copied; the rest unchanged; the table
still valid. -/
def TripQ (d : Inst) (init m : Mem) (S : Buf .i64) (s0 t0 L : Int) (t : Nat) (m' : Mem) : Prop :=
  (∀ l : Nat, l < 512 → (t : Int) * 512 + l < L → Copied d init m' S s0 t0 (t * 512 + l)) ∧
    (∀ z, z ∉ d.req_to_token.elems (tripWin t0 L t) → m' z = m z) ∧ d.req_to_token.Valid m'

/-- A read from `S` outside the table's tensor is the same in a memory that agrees with `init`
outside it. -/
theorem read_init {d : Inst} {m init : Mem} (S : Buf .i64) {s0 L : Int}
    (hTS : Disjoint (tbl d) (S.elems (win s0 L)))
    (hfr : ∀ z, z ∉ tbl d → m z = init z) {o : Nat} (ho : (o : Int) < L) (h0 : 0 ≤ s0 + o)
    (h1 : s0 + o < S.len) :
    m.read .i64 (S.ptr (s0 + o)).addr = init.read .i64 (S.ptr (s0 + o)).addr := by
  refine Mem.read_congr fun x hx => hfr x fun hx' => ?_
  have e : s0 + o = (((s0 + o).toNat : Nat) : Int) := (Int.toNat_of_nonneg h0).symm
  rw [e] at hx
  exact Set.disjoint_left.mp hTS hx' (S.span_sub_elems (S := win s0 L) (j := (s0 + o).toNat)
    ⟨o, ho, by rw [Int.toNat_of_nonneg h0]⟩ hx)

/-- A source buffer that is valid initially and whose window misses the table's tensor is valid in
a memory that agrees with `init` outside the tensor and in which the table is valid. -/
theorem valid_src {d : Inst} {m init : Mem} (S : Buf .i64) (hSv : S.Valid init)
    (hTb : tbl d ⊆ d.req_to_token.bytes) (hfr : ∀ z, z ∉ tbl d → m z = init z)
    (hTv : d.req_to_token.Valid m) : S.Valid m :=
  Buf.valid_of_agree hSv fun x hx => by
    by_cases h : x ∈ tbl d
    · exact hTv.2.2.2 x (hTb h)
    · rw [hfr x h]; exact hSv.2.2.2 x hx

/-- **The post-condition of a trip**, from what its load and store established. -/
theorem trip_post {d : Inst} {init m m' : Mem} (S : Buf .i64) {s0 t0 L : Int} {t : Nat}
    (hS : ∀ o : Nat, (o : Int) < L → 0 ≤ s0 + o ∧ s0 + o < S.len)
    (hT : ∀ o : Nat, (o : Int) < L → 0 ≤ t0 + o ∧ t0 + o < d.req_to_token.len)
    (hTS : Disjoint (tbl d) (S.elems (win s0 L)))
    (hfr : ∀ z, z ∉ tbl d → m z = init z) (value : Tensor [512] I64) (v32 : Tensor [512] I32)
    (hval : ∀ l, tEn L t l = true → m.read .i64 (S.ptr (tG s0 t l : Int)).addr = some (value.get l))
    (hv32 : ∀ l, v32.get l = IntV.cast (value.get l))
    (hread : ∀ l, tEn L t l = true →
      m'.read .i32 (d.req_to_token.ptr (tG t0 t l : Int)).addr = some (v32.get l)) :
    ∀ l : Nat, l < 512 → (t : Int) * 512 + l < L → Copied d init m' S s0 t0 (t * 512 + l) := by
  intro l hl hlt
  have h : tEn L t (lane l hl) = true := decide_eq_true hlt
  have e : (((t * 512 + l : Nat)) : Int) = (t : Int) * 512 + (l : Int) := by push_cast; ring
  have hg := tG_eq hS h
  have hg' := tG_eq hT h
  refine ⟨value.get (lane l hl), ?_, ?_⟩
  · have h1 := hval (lane l hl) h
    rw [hg.1] at h1
    have h2 := hS (t * 512 + l) (by rw [e]; exact hlt)
    rw [e] at h2
    have h1' : m.read .i64 (S.ptr (s0 + (((t * 512 + l : Nat)) : Int))).addr =
        some (value.get (lane l hl)) := by rw [e]; exact h1
    rw [← read_init (d := d) S hTS hfr (o := t * 512 + l) (by rw [e]; exact hlt) (by rw [e]; exact h2.1)
      (by rw [e]; exact h2.2)]
    exact h1'
  · have h1 := hread (lane l hl) h
    rw [hg'.1, hv32] at h1
    rw [e]
    exact h1

open Translated.Claims.WriteReqToTokenPool in
/-- **One trip of the prefix loop** (the generated `..._L77`): request `b`'s prefix tensor `S`,
read from its element `0`, copied to the table from element `t0`. -/
theorem safe_trip_prefix {d : Inst} {E : Env} {R : Set Int} {init m : Mem} (S : Buf .i64)
    {t0 L : Int} {vr vp : I64} {vq : U64} {i : I64} {t : Nat}
    (hq : ((vq.bits.toNat : Nat) : Int) = S.base) (hlim : vp.toInt = L)
    (hrb : (vr * (IntV.ofNat d.max_context_len : I64)).toInt = t0) (hi : i.toInt = t)
    (hL : L ≤ 2 ^ 22) (ht : (t : Int) * 512 < L)
    (hS : ∀ o : Nat, (o : Int) < L → 0 ≤ (0 : Int) + o ∧ (0 : Int) + o < S.len)
    (hT : ∀ o : Nat, (o : Int) < L → 0 ≤ t0 + o ∧ t0 + o < d.req_to_token.len)
    (hTS : Disjoint (tbl d) (S.elems (win 0 L))) (hSv : S.Valid init)
    (hR : S.elems (win 0 L) ⊆ R) (hTb : tbl d ⊆ d.req_to_token.bytes)
    (hfr : ∀ z, z ∉ tbl d → m z = init z) (hTv : d.req_to_token.Valid m) :
    Safe E R (d.req_to_token.elems (tripWin t0 L t)) (fun _ m' => TripQ d init m S 0 t0 L t m') m
      (gen_write_req_to_token_pool_triton_L77 (d.req_to_token.ptr 0) d.max_context_len vr vp
        (tl.intToPtr .i64 vq) i ()) := by
  simp only [gen_write_req_to_token_pool_triton_L77]
  refine safe_convert (d := .i32) (d' := .i64) (x := tl.arange 0 512) (fun _ => ⟨_, rfl⟩) ?_
  intro a64 ha64
  have hoff := trip_off (arange_toInt ha64) hi (by linarith)
  have hmask := trip_mask hlim hoff
  have hSv' := valid_src S hSv hTb hfr hTv
  refine safe_load_buf S (Buf.addrs_of_get S hmask (fun l h => ?_)) (fun l h => (tG_eq hS h).2)
    hSv' ((S.elems_mono (tG_img_sub hS)).trans hR) ?_
  · have hg := (tG_eq hS h).1
    simp only [Tensor.get_ptrAdd, tl.intToPtr, Ptr.offset, Buf.ptr, hoff, hq, hg, zero_add]
  intro value hval _
  refine safe_convert (d := .i64) (d' := .i32) (x := value)
    (fun _ => ⟨_, ConvRel.iff_cast_i64_i32.mpr rfl⟩) ?_
  intro v32 hv32
  have hv32' : ∀ l, v32.get l = IntV.cast (value.get l) :=
    fun l => ConvRel.iff_cast_i64_i32.mp (hv32 l)
  refine safe_last ?_
  refine safe_store_buf d.req_to_token (Buf.addrs_of_get d.req_to_token hmask (fun l h => ?_))
    (fun l h => (tG_eq hT h).2) (tG_inj hT) hTv (by rw [tG_img hT]) ?_
  · have hg := (tG_eq hT h).1
    simp only [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, hrb, hoff, zero_add]
    rw [hg]
  intro m' hread hframe hpres
  rw [tG_img hT] at hframe
  exact safe_ret ⟨trip_post S hS hT hTS hfr value v32 hval hv32' hread, hframe,
    Buf.valid_of_agree hTv fun x hx => hpres x (hTv.2.2.2 x hx)⟩

open Translated.Claims.WriteReqToTokenPool in
/-- **One trip of the loop of the new locations** (the generated `..._L93`): `out_cache_loc` from
element `s0`, copied to the table from element `t0 = r0 + p0`. -/
theorem safe_trip_new {d : Inst} {E : Env} {R : Set Int} {init m : Mem}
    {s0 r0 p0 t0 L : Int} {vr vp vs cs : I64} {i : I64} {t : Nat}
    (hcs : cs.toInt = s0) (hlim : (vs - vp).toInt = L)
    (hrb : (vr * (IntV.ofNat d.max_context_len : I64)).toInt = r0) (hp : vp.toInt = p0)
    (ht0 : r0 + p0 = t0) (hi : i.toInt = t)
    (hL : L ≤ 2 ^ 22) (ht : (t : Int) * 512 < L)
    (hS : ∀ o : Nat, (o : Int) < L → 0 ≤ s0 + o ∧ s0 + o < d.out_cache_loc.len)
    (hT : ∀ o : Nat, (o : Int) < L → 0 ≤ t0 + o ∧ t0 + o < d.req_to_token.len)
    (hTS : Disjoint (tbl d) (d.out_cache_loc.elems (win s0 L))) (hSv : d.out_cache_loc.Valid init)
    (hR : d.out_cache_loc.elems (win s0 L) ⊆ R) (hTb : tbl d ⊆ d.req_to_token.bytes)
    (hfr : ∀ z, z ∉ tbl d → m z = init z) (hTv : d.req_to_token.Valid m) :
    Safe E R (d.req_to_token.elems (tripWin t0 L t))
      (fun _ m' => TripQ d init m d.out_cache_loc s0 t0 L t m') m
      (gen_write_req_to_token_pool_triton_L93 (d.req_to_token.ptr 0) (d.out_cache_loc.ptr 0)
        d.max_context_len vr vp vs cs i ()) := by
  subst ht0
  simp only [gen_write_req_to_token_pool_triton_L93]
  refine safe_convert (d := .i32) (d' := .i64) (x := tl.arange 0 512) (fun _ => ⟨_, rfl⟩) ?_
  intro a64 ha64
  have hoff := trip_off (arange_toInt ha64) hi (by linarith)
  have hmask := trip_mask hlim hoff
  have hSv' := valid_src d.out_cache_loc hSv hTb hfr hTv
  refine safe_load_buf d.out_cache_loc (Buf.addrs_of_get d.out_cache_loc hmask (fun l h => ?_))
    (fun l h => (tG_eq hS h).2) hSv' ((d.out_cache_loc.elems_mono (tG_img_sub hS)).trans hR) ?_
  · have hg := (tG_eq hS h).1
    simp only [Tensor.get_ptrAdd, Ptr.add_int, Buf.ptr_offset, hcs, hoff, zero_add]
    rw [hg]
  intro value hval _
  refine safe_convert (d := .i64) (d' := .i32) (x := value)
    (fun _ => ⟨_, ConvRel.iff_cast_i64_i32.mpr rfl⟩) ?_
  intro v32 hv32
  have hv32' : ∀ l, v32.get l = IntV.cast (value.get l) :=
    fun l => ConvRel.iff_cast_i64_i32.mp (hv32 l)
  refine safe_last ?_
  refine safe_store_buf d.req_to_token (Buf.addrs_of_get d.req_to_token hmask (fun l h => ?_))
    (fun l h => (tG_eq hT h).2) (tG_inj hT) hTv (by rw [tG_img hT]) ?_
  · have hg := (tG_eq hT h).1
    simp only [Tensor.get_ptrAdd, Tensor.get_ptrAddT, Ptr.add_int, Buf.ptr_offset, hrb, hoff, zero_add,
      bc, Tensor.get_full, hp]
    rw [hg]
    congr 1
    ring
  intro m' hread hframe hpres
  rw [tG_img hT] at hframe
  exact safe_ret ⟨trip_post d.out_cache_loc hS hT hTS hfr value v32 hval hv32' hread, hframe,
    Buf.valid_of_agree hTv fun x hx => hpres x (hTv.2.2.2 x hx)⟩

end Claims.WriteReqToTokenPool
