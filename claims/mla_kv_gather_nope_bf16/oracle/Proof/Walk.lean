import Proof.Basic

/-!
# `mla_kv_gather_nope_bf16`: one program

The two signatures (`int32` and `int64` slots) differ only in how the slot becomes an `int64`
(a `tl.convert` for `int32`, nothing for `int64`). From there the program is the same: the load
of the pool row (`loc * buffer_stride + tl.arange(0, nope_dim)`) and the store to the output row
(`pid_loc * nope_stride + tl.arange(0, nope_dim)`), walked once in `safe_tail`.
-/

namespace Claims.MlaKvGatherNope

open TVA

/-- Lane `i` of `tl.arange(0, nope_dim)` has value `i`. -/
theorem arange_lane {d : Inst} (hd : d.ok) (i : Idx [d.nope_dim]) :
    ((tl.arange 0 d.nope_dim : Tensor [d.nope_dim] I32).get i).toInt = (i.1.val : Int) := by
  obtain ⟨l, ⟨⟩⟩ := i
  have h := hd.dim_le
  exact IntV.I32.toInt_tl_arange (n := d.nope_dim) (by omega) l

/-- **The load and the store**, common to both signatures: with the slot `loc` (an `int64` of the
value `rowv d init p`) and `pid` (the `int32` `p`), the program reads the pool row and writes the
output row, and ends with `Q`. -/
theorem safe_tail {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    {p : Nat} (hp : p < d.n_loc) (loc : I64) (hloc : loc.toInt = rowv d init p)
    (pid : I32) (hpid : pid.toInt = (p : Int)) :
    Safe E (R d init p) (W d p) (fun _ m => Q d init p m) init
      (tl.load ((d.kv_buffer.ptr 0 + (loc * (IntV.ofNat d.buffer_stride : I64))) +
          (tl.arange 0 d.nope_dim : Tensor [d.nope_dim] I32)) >>=
        fun (v : Tensor [d.nope_dim] BF16) =>
          tl.store ((d.cache_k_nope.ptr 0 + (pid * (IntV.ofNat d.nope_stride : I32))) +
            (tl.arange 0 d.nope_dim : Tensor [d.nope_dim] I32)) v) := by
  obtain ⟨-, hbs, hns⟩ := tr hd
  have hrow := row_ok hpre hp
  obtain ⟨hvkv, hvout, -, -⟩ := hpre
  set r := rowv d init p with hr
  -- the `int64` row offset `loc * buffer_stride`
  have hoff : (loc * (IntV.ofNat d.buffer_stride : I64)).toInt = r * d.buffer_stride := by
    have hb : (IntV.ofNat d.buffer_stride : I64).toInt = (d.buffer_stride : Int) :=
      IntV.I64.toInt_ofNat hbs
    have hk := hd.kv_off
    have h1 : r * (d.buffer_stride : ℤ) ≤ ((d.kv_rows : ℤ) - 1) * d.buffer_stride :=
      Int.mul_le_mul_of_nonneg_right (by omega) (by positivity)
    have h2 : 0 ≤ r * (d.buffer_stride : ℤ) := mul_nonneg hrow.1 (by positivity)
    have h3 : (1 : ℤ) ≤ d.nope_dim := by exact_mod_cast (tr hd).1
    push_cast at hk
    exact IntV.toInt_mul hloc hb (IntV.I64.sfits (by omega) (by omega))
  -- the `int32` row offset `pid_loc * nope_stride`
  have hout : (pid * (IntV.ofNat d.nope_stride : I32)).toInt = ((p * d.nope_stride : Nat) : Int) := by
    have hn : (IntV.ofNat d.nope_stride : I32).toInt = (d.nope_stride : Int) :=
      IntV.I32.toInt_ofNat hns
    have ho := hd.out_off
    have h1 : p * d.nope_stride ≤ (d.n_loc - 1) * d.nope_stride :=
      Nat.mul_le_mul_right _ (by omega)
    have h2 : (d.n_loc - 1) * d.nope_stride < 2 ^ 31 := by
      have : ((d.n_loc - 1 : Nat) : ℤ) = (d.n_loc : ℤ) - 1 := by omega
      have h4 : (((d.n_loc - 1) * d.nope_stride : Nat) : ℤ) < ((2 ^ 31 : Nat) : ℤ) := by
        push_cast; rw [this]; exact_mod_cast ho
      exact_mod_cast h4
    exact IntV.I32.mul_nat hpid hn (by omega)
  -- the lanes of the load: lane `i` reads pool element `(r, i)`
  let g : Idx [d.nope_dim] → Nat := fun i => kv_bufferIdx d r.toNat i.1.val
  have hptr : ∀ i, (fun _ => true) i = true →
      ((d.kv_buffer.ptr 0 + (loc * (IntV.ofNat d.buffer_stride : I64))) +
        (tl.arange 0 d.nope_dim : Tensor [d.nope_dim] I32)).get i = d.kv_buffer.ptr (g i : Int) := by
    intro i _
    show ((d.kv_buffer.ptr 0).offset (loc * (IntV.ofNat d.buffer_stride : I64)).toInt).offset
      ((tl.arange 0 d.nope_dim : Tensor [d.nope_dim] I32).get i).toInt = _
    rw [Buf.ptr_offset, Buf.ptr_offset, hoff, arange_lane hd i]
    congr 1
    simp only [g, kv_bufferIdx]
    push_cast
    rw [Int.toNat_of_nonneg hrow.1]
    ring
  have hinkv : ∀ i, (fun _ => true) i = true → g i < d.kv_buffer.len :=
    fun i _ => kvSet_lt hd hrow _ ⟨i.1.val, i.1.isLt, rfl⟩
  have himg : d.kv_buffer.elems (Buf.img g (fun _ => true)) ⊆ R d init p := by
    refine fun z hz => Or.inr (d.kv_buffer.elems_mono ?_ hz)
    rintro _ ⟨i, -, rfl⟩
    exact ⟨i.1.val, i.1.isLt, rfl⟩
  refine safe_load_buf d.kv_buffer (Buf.addrs_of_get_all d.kv_buffer (hptr · rfl)) hinkv hvkv himg
    fun v hv _ => ?_
  -- the lanes of the store: lane `i` writes output element `(p, i)`
  let h : Idx [d.nope_dim] → Nat := fun i => cache_k_nopeIdx d p i.1.val
  have hptr' : ∀ i,
      ((d.cache_k_nope.ptr 0 + (pid * (IntV.ofNat d.nope_stride : I32))) +
        (tl.arange 0 d.nope_dim : Tensor [d.nope_dim] I32)).get i = d.cache_k_nope.ptr (h i : Int) := by
    intro i
    show ((d.cache_k_nope.ptr 0).offset (pid * (IntV.ofNat d.nope_stride : I32)).toInt).offset
      ((tl.arange 0 d.nope_dim : Tensor [d.nope_dim] I32).get i).toInt = _
    rw [Buf.ptr_offset, Buf.ptr_offset, hout, arange_lane hd i]
    congr 1
    simp only [h, cache_k_nopeIdx]
    push_cast
    ring
  have hinout : ∀ i, (fun _ => true) i = true → h i < d.cache_k_nope.len :=
    fun i _ => outSet_lt hd hp _ ⟨i.1.val, i.1.isLt, rfl⟩
  have hinj : ∀ i j, (fun _ => true) i = true → (fun _ => true) j = true → h i = h j → i = j := by
    rintro ⟨i, ⟨⟩⟩ ⟨j, ⟨⟩⟩ - - he
    simp only [h, cache_k_nopeIdx] at he
    have : i = j := Fin.ext (by omega)
    rw [this]
  have himgW : d.cache_k_nope.elems (Buf.img h (fun _ => true)) ⊆ W d p := by
    refine d.cache_k_nope.elems_mono ?_
    rintro _ ⟨i, -, rfl⟩
    exact ⟨i.1.val, i.1.isLt, rfl⟩
  refine safe_last ?_
  refine safe_store_buf d.cache_k_nope (Buf.addrs_of_get_all d.cache_k_nope hptr') hinout hinj
    hvout himgW fun m' hm' _ _ => safe_ret ?_
  intro c hc
  exact ⟨v.get (⟨c, hc⟩, ()), hv (⟨c, hc⟩, ()) rfl, hm' (⟨c, hc⟩, ()) rfl⟩

end Claims.MlaKvGatherNope
