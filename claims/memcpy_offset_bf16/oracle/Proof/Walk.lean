import Proof.Tail

/-!
# `memcpy_offset_bf16`: one program at each signature

Each of the eight signatures (`offset` and `sz` each `int64` or `int32`, `offset_src` true or false)
starts the same way: `pid` widened to `int64`, the scalar loads of `offset[0]` and `sz[0]` (an
`int32` widened to `int64`), each multiplied by `chunk_size` (widened to `int64`). Then it ends
with `tail_src` or `tail_dst`.
-/

namespace Claims.MemcpyOffset

open TVA Block

/-- What the head of every signature gives the tail. -/
theorem head_facts {d : Inst} (hd : d.ok) {p : Nat} (hp : p < G d)
    {P : Platform} {c : Ctx} (hc : c.pid 0 = p) {r1 : Tensor [] I64}
    (hr1 : ∀ i, ConvRel P .i32 .i64 ((Tensor.scalar (tl.program_id c 0)).get i) (r1.get i))
    {rc : Tensor [] I64}
    (hrc : ∀ i, ConvRel P .i32 .i64 ((Tensor.scalar (IntV.ofNat d.chunk_size : I32)).get i) (rc.get i)) :
    r1.item.toInt = p ∧ rc.item.toInt = d.chunk_size := by
  constructor
  · rw [Tensor.item, ConvRel.toInt_i32_i64 (hr1 ())]
    show (tl.program_id c 0).toInt = p
    rw [tl.program_id, hc]
    exact IntV.I32.toInt_ofNat (p_lt hd hp)
  · rw [Tensor.item, ConvRel.toInt_i32_i64 (hrc ())]
    exact IntV.I32.toInt_ofNat hd.chunk_size_int32

/-- The loaded offset times `chunk_size`: its value is `O` on a nonempty copy. -/
theorem off_val {d : Inst} (hd : d.ok) {init : Mem} (hv : Vals d init) {vo rc : I64}
    (hvo : vo.toInt = offV d init) (hrc : rc.toInt = d.chunk_size) :
    0 < N d init → (vo * rc).toInt = O d init := by
  intro hN
  obtain ⟨h1, h2⟩ := O_lt hd hv hN
  exact mul_val hvo hrc (by omega) (by simp only [O] at h1; omega)

/-- The loaded size times `chunk_size`: its value is `N`. -/
theorem sz_val {d : Inst} (hd : d.ok) {init : Mem} (hv : Vals d init) {vs rc : I64}
    (hvs : vs.toInt = szV d init) (hrc : rc.toInt = d.chunk_size) :
    (vs * rc).toInt = N d init :=
  mul_val hvs hrc hv.sz_nonneg (by have := N_lt hd hv; simp only [N] at this; omega)

theorem off_R {d : Inst} {init : Mem} {p : Nat} :
    Mem.span d.odt (d.offset.ptr ((0 : Nat) : Int)).addr ⊆ R d init p :=
  fun _ hx => Or.inl (Or.inl (d.offset.span_sub_elems (Set.mem_singleton 0) hx))

theorem sz_R {d : Inst} {init : Mem} {p : Nat} :
    Mem.span d.sdt (d.sz.ptr ((0 : Nat) : Int)).addr ⊆ R d init p :=
  fun _ hx => Or.inl (Or.inr (d.sz.span_sub_elems (Set.mem_singleton 0) hx))

theorem off_len {d : Inst} (hd : d.ok) : 0 < d.offset.len := hd.offset_fits 0 (by norm_num)
theorem sz_len {d : Inst} (hd : d.ok) : 0 < d.sz.len := hd.sz_fits 0 (by norm_num)

/-- A scalar `int32` widened to `int64` keeps its value. -/
theorem cvt_val {P : Platform} {x : I32} {r : Tensor [] I64}
    (h : ∀ i, ConvRel P .i32 .i64 ((Tensor.scalar x).get i) (r.get i)) : r.item.toInt = x.toInt := by
  rw [Tensor.item, ConvRel.toInt_i32_i64 (h ())]
  rfl

/-- **One program** at the signatures with an `int64` offset and an `int64` size (both values of `offset_src`). -/
theorem safe_i64_i64 {d : Inst} (ho : d.odt = .i64) (hs : d.sdt = .i64)
    (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env) {p : Nat} (hp : p < G d) (c : Ctx)
    (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d init p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hv := vals hpre
  obtain ⟨hvd, hvs, hvsz, hvoff, -⟩ := hpre
  have hol := off_len hd
  have hsl := sz_len hd
  have hoR : Mem.span d.odt (d.offset.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := off_R
  have hsR : Mem.span d.sdt (d.sz.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := sz_R
  have hts := tail_src hd hv hvs hvd E hp
  have htd := tail_dst hd hv hvs hvd E hp
  obtain ⟨osrc, sr, dr, cs, odt, sdt, dst, src, sz, off⟩ := d
  dsimp only at ho hs hol hsl hoR hsR hts htd
  subst ho hs
  cases osrc
  all_goals
    simp only [model, Translated.Claims.MemcpyOffset.memcpy_triton_kernel,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i64_i64_offset_src,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i64_i64_no_offset_src]
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r1 hr1 => ?_
    refine safe_load1_buf off (i := 0) hol hvoff hoR fun vo hvo => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r3 hr3 => ?_
    refine safe_load1_buf sz (i := 0) hsl hvsz hsR fun vs hvs' => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r5 hr5 => ?_
    obtain ⟨hpid, hcs⟩ := head_facts hd hp hc hr1 hr3
    obtain ⟨-, hcs5⟩ := head_facts hd hp hc hr1 hr5
    have hov := off_val hd hv (vo := vo) (by simp only [offV, Buf.val_of_read hvo]; rfl) hcs
    have hsv := sz_val hd hv (vs := vs) (by simp only [szV, Buf.val_of_read hvs']; rfl) hcs5
    first
      | exact hts rfl r1.item (vo * r3.item) (vs * r5.item) hpid hov hsv
      | exact htd rfl r1.item (vo * r3.item) (vs * r5.item) hpid hov hsv

/-- **One program** at the signatures with an `int64` offset and an `int32` size (both values of `offset_src`). -/
theorem safe_i64_i32 {d : Inst} (ho : d.odt = .i64) (hs : d.sdt = .i32)
    (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env) {p : Nat} (hp : p < G d) (c : Ctx)
    (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d init p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hv := vals hpre
  obtain ⟨hvd, hvs, hvsz, hvoff, -⟩ := hpre
  have hol := off_len hd
  have hsl := sz_len hd
  have hoR : Mem.span d.odt (d.offset.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := off_R
  have hsR : Mem.span d.sdt (d.sz.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := sz_R
  have hts := tail_src hd hv hvs hvd E hp
  have htd := tail_dst hd hv hvs hvd E hp
  obtain ⟨osrc, sr, dr, cs, odt, sdt, dst, src, sz, off⟩ := d
  dsimp only at ho hs hol hsl hoR hsR hts htd
  subst ho hs
  cases osrc
  all_goals
    simp only [model, Translated.Claims.MemcpyOffset.memcpy_triton_kernel,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i64_i32_offset_src,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i64_i32_no_offset_src]
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r1 hr1 => ?_
    refine safe_load1_buf off (i := 0) hol hvoff hoR fun vo hvo => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r3 hr3 => ?_
    refine safe_load1_buf sz (i := 0) hsl hvsz hsR fun vs hvs' => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun rs hrs => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r5 hr5 => ?_
    obtain ⟨hpid, hcs⟩ := head_facts hd hp hc hr1 hr3
    obtain ⟨-, hcs5⟩ := head_facts hd hp hc hr1 hr5
    have hov := off_val hd hv (vo := vo) (by simp only [offV, Buf.val_of_read hvo]; rfl) hcs
    have hsv := sz_val hd hv (vs := rs.item) (by rw [cvt_val hrs]; simp only [szV, Buf.val_of_read hvs']; rfl) hcs5
    first
      | exact hts rfl r1.item (vo * r3.item) (rs.item * r5.item) hpid hov hsv
      | exact htd rfl r1.item (vo * r3.item) (rs.item * r5.item) hpid hov hsv

/-- **One program** at the signatures with an `int32` offset and an `int64` size (both values of `offset_src`). -/
theorem safe_i32_i64 {d : Inst} (ho : d.odt = .i32) (hs : d.sdt = .i64)
    (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env) {p : Nat} (hp : p < G d) (c : Ctx)
    (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d init p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hv := vals hpre
  obtain ⟨hvd, hvs, hvsz, hvoff, -⟩ := hpre
  have hol := off_len hd
  have hsl := sz_len hd
  have hoR : Mem.span d.odt (d.offset.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := off_R
  have hsR : Mem.span d.sdt (d.sz.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := sz_R
  have hts := tail_src hd hv hvs hvd E hp
  have htd := tail_dst hd hv hvs hvd E hp
  obtain ⟨osrc, sr, dr, cs, odt, sdt, dst, src, sz, off⟩ := d
  dsimp only at ho hs hol hsl hoR hsR hts htd
  subst ho hs
  cases osrc
  all_goals
    simp only [model, Translated.Claims.MemcpyOffset.memcpy_triton_kernel,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i32_i64_offset_src,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i32_i64_no_offset_src]
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r1 hr1 => ?_
    refine safe_load1_buf off (i := 0) hol hvoff hoR fun vo hvo => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ro hro => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r3 hr3 => ?_
    refine safe_load1_buf sz (i := 0) hsl hvsz hsR fun vs hvs' => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r5 hr5 => ?_
    obtain ⟨hpid, hcs⟩ := head_facts hd hp hc hr1 hr3
    obtain ⟨-, hcs5⟩ := head_facts hd hp hc hr1 hr5
    have hov := off_val hd hv (vo := ro.item) (by rw [cvt_val hro]; simp only [offV, Buf.val_of_read hvo]; rfl) hcs
    have hsv := sz_val hd hv (vs := vs) (by simp only [szV, Buf.val_of_read hvs']; rfl) hcs5
    first
      | exact hts rfl r1.item (ro.item * r3.item) (vs * r5.item) hpid hov hsv
      | exact htd rfl r1.item (ro.item * r3.item) (vs * r5.item) hpid hov hsv

/-- **One program** at the signatures with an `int32` offset and an `int32` size (both values of `offset_src`). -/
theorem safe_i32_i32 {d : Inst} (ho : d.odt = .i32) (hs : d.sdt = .i32)
    (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env) {p : Nat} (hp : p < G d) (c : Ctx)
    (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d init p) (fun _ m => Q d init p m) init ((model d).body c) := by
  have hv := vals hpre
  obtain ⟨hvd, hvs, hvsz, hvoff, -⟩ := hpre
  have hol := off_len hd
  have hsl := sz_len hd
  have hoR : Mem.span d.odt (d.offset.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := off_R
  have hsR : Mem.span d.sdt (d.sz.ptr ((0 : Nat) : Int)).addr ⊆ R d init p := sz_R
  have hts := tail_src hd hv hvs hvd E hp
  have htd := tail_dst hd hv hvs hvd E hp
  obtain ⟨osrc, sr, dr, cs, odt, sdt, dst, src, sz, off⟩ := d
  dsimp only at ho hs hol hsl hoR hsR hts htd
  subst ho hs
  cases osrc
  all_goals
    simp only [model, Translated.Claims.MemcpyOffset.memcpy_triton_kernel,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i32_i32_offset_src,
      Translated.Claims.MemcpyOffset.gen_memcpy_triton_kernel_i32_i32_no_offset_src]
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r1 hr1 => ?_
    refine safe_load1_buf off (i := 0) hol hvoff hoR fun vo hvo => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun ro hro => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r3 hr3 => ?_
    refine safe_load1_buf sz (i := 0) hsl hvsz hsR fun vs hvs' => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun rs hrs => ?_
    refine safe_convert (fun i => ConvRel.exists_i32_i64 _) fun r5 hr5 => ?_
    obtain ⟨hpid, hcs⟩ := head_facts hd hp hc hr1 hr3
    obtain ⟨-, hcs5⟩ := head_facts hd hp hc hr1 hr5
    have hov := off_val hd hv (vo := ro.item) (by rw [cvt_val hro]; simp only [offV, Buf.val_of_read hvo]; rfl) hcs
    have hsv := sz_val hd hv (vs := rs.item) (by rw [cvt_val hrs]; simp only [szV, Buf.val_of_read hvs']; rfl) hcs5
    first
      | exact hts rfl r1.item (ro.item * r3.item) (rs.item * r5.item) hpid hov hsv
      | exact htd rfl r1.item (ro.item * r3.item) (rs.item * r5.item) hpid hov hsv

/-- **One program** of the grid, at the instance's signature. -/
theorem safe_program {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env) {p : Nat}
    (hp : p < G d) (c : Ctx) (hc : c.pid 0 = p) :
    Safe E (R d init p) (W d init p) (fun _ m => Q d init p m) init ((model d).body c) := by
  rcases hd.odt_dtype with ho | ho <;> rcases hd.sdt_dtype with hs | hs
  · exact safe_i64_i64 ho hs hd hpre E hp c hc
  · exact safe_i64_i32 ho hs hd hpre E hp c hc
  · exact safe_i32_i64 ho hs hd hpre E hp c hc
  · exact safe_i32_i32 ho hs hd hpre E hp c hc

end Claims.MemcpyOffset
