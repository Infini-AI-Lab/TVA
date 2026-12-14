import Proof.Prog

/-!
# From what each program leaves to the claim's `Post`

The claim's `Post` speaks about value functions (`q`, `k_cache`, ..., read from the initial memory)
with the reads that pin them; each program leaves its row in terms of the memory (`Q`). Here the
value functions are picked from the memory (`pf16`, `pi32`), and the exact quantities of `Post`
(`score`, `attnRef`, ...) are shown to be the memory's (`scoreM`, `attnRefM`, ...) on the tokens of
the sequence, so that `Q` gives each `Ensures` field directly.
-/
namespace Claims.PagedAttention

open TVA

/-- The `float16` value read at element `i` (any value where nothing is stored). -/
def pf16 (m : Mem) (b : Buf .f16) (i : Nat) : F16 := (m.read .f16 (b.ptr (i : Int)).addr).getD default

/-- The `int32` value read at element `i`. -/
def pi32 (m : Mem) (b : Buf .i32) (i : Nat) : I32 := (m.read .i32 (b.ptr (i : Int)).addr).getD default

theorem read16 {m : Mem} {b : Buf .f16} {i : Nat} (h : ∃ x, m.read .f16 (b.ptr (i : Int)).addr = some x) :
    m.read .f16 (b.ptr (i : Int)).addr = some (pf16 m b i) := by
  obtain ⟨x, hx⟩ := h
  simp only [pf16, hx, Option.getD_some]

theorem read32 {m : Mem} {b : Buf .i32} {i : Nat} (h : ∃ x, m.read .i32 (b.ptr (i : Int)).addr = some x) :
    m.read .i32 (b.ptr (i : Int)).addr = some (pi32 m b i) := by
  obtain ⟨x, hx⟩ := h
  simp only [pi32, hx, Option.getD_some]

theorem val16_of_read {m : Mem} {b : Buf .f16} {i : Nat} {x : F16} (h : m.read .f16 (b.ptr (i : Int)).addr = some x) :
    val16 m b i = x.toRat := by unfold val16; rw [h]

theorem val32_of_read {m : Mem} {b : Buf .i32} {i : Nat} {x : I32} (h : m.read .i32 (b.ptr (i : Int)).addr = some x) :
    val32 m b i = x.toInt := by unfold val32; rw [h]

/-- The values of the claim's `Post`, read from the initial memory. -/
def qv (d : Inst) (init : Mem) : Nat → Nat → Nat → F16 := fun s h e => pf16 init d.q (qIdx d s h e)
def kcv (d : Inst) (init : Mem) : Nat → Nat → Nat → Nat → F16 := fun p r g e => pf16 init d.k_cache (k_cacheIdx d p r g e)
def vcv (d : Inst) (init : Mem) : Nat → Nat → Nat → Nat → F16 := fun p r g e => pf16 init d.v_cache (v_cacheIdx d p r g e)
def btv (d : Inst) (init : Mem) : Nat → Nat → I32 := fun s j => pi32 init d.block_tables (block_tablesIdx d s j)
def slv (d : Inst) (init : Mem) : Nat → I32 := fun s => pi32 init d.seq_lens (seq_lensIdx d s)

section bridge
variable {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init)
include hd hpre

theorem seqLen_eq {s : Nat} (hs : s < d.num_seqs) : seqLen d (slv d init) s = seqLenM d init s := by
  obtain ⟨n, hn, -⟩ := seqFacts_of_pre hpre hs
  have h1 : slv d init s = n := by
    simp only [slv, pi32, seq_lensIdx]
    rw [show ((s : Nat) : Int) = (s : Int) from rfl, hn, Option.getD_some]
  simp only [seqLen, seqLenM, h1, val32_of_read hn]

theorem nblocks_eq {s : Nat} (hs : s < d.num_seqs) : nblocks d (slv d init) s = nblocksM d init s := by
  simp only [nblocks, nblocksM, seqLen_eq hd hpre hs]

/-- The page of token `t` is the memory's, for a token of the sequence, and lies below `num_pages`. -/
theorem pageOf_eq {s t : Nat} (hs : s < d.num_seqs) (ht : t < seqLenM d init s) :
    pageOf d (btv d init) s t = pageOfM d init s t ∧ pageOfM d init s t < d.num_pages := by
  obtain ⟨n, hn, h0, hmax, h22, hbt⟩ := seqFacts_of_pre hpre hs
  have hnl : seqLenM d init s = n.toInt.toNat := by simp [seqLenM, val32_of_read hn]
  have hP0 : 0 < d.PAGE_SIZE := by obtain ⟨b, hb, he⟩ := hd.page_size'; rw [he]; positivity
  have htP : t / d.PAGE_SIZE * d.PAGE_SIZE < seqLenM d init s :=
    lt_of_le_of_lt (Nat.div_mul_le_self _ _) ht
  obtain ⟨b, hb, hb0, hbN⟩ := hbt (t / d.PAGE_SIZE) (by rw [hnl] at htP; omega)
  have h1 : btv d init s (t / d.PAGE_SIZE) = b := by
    unfold btv pi32
    have e : (block_tablesIdx d s (t / d.PAGE_SIZE) : Nat) = btIdx d s (t / d.PAGE_SIZE) := rfl
    rw [e, hb, Option.getD_some]
  have h2 : pageOfM d init s t = b.toInt.toNat := by
    simp only [pageOfM, val32_of_read hb]
  refine ⟨?_, ?_⟩
  · simp only [pageOf, h1, h2]
  · rw [h2]; omega

theorem hgk {h : Nat} (hh : h < d.num_heads) : h / qpk d < d.num_kv_heads := by
  have hq : 0 < qpk d := by
    rcases Nat.eq_zero_or_pos (qpk d) with h0 | h0
    · exfalso
      have := hd.kv_dvd
      have h0' : d.QUERIES_PER_KV = 0 := h0
      rw [h0'] at this
      omega
    · exact h0
  rw [Nat.div_lt_iff_lt_mul hq]
  have := hd.kv_dvd
  rw [Nat.mul_comm] at this
  have h' : qpk d = d.QUERIES_PER_KV := rfl
  rw [h']
  omega

theorem q_read {s h e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (he : e < d.HEAD_DIM) :
    init.read .f16 (d.q.ptr (qIdx d s h e : Int)).addr = some (qv d init s h e) := by
  obtain ⟨hv, -⟩ := hpre
  obtain ⟨x, hx⟩ := Buf.read_some d.q hv (hd.q_fits s h e hs hh he)
  exact read16 ⟨x, hx⟩

theorem kc_read {s h t e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (ht : t < seqLenM d init s)
    (he : e < d.HEAD_DIM) :
    init.read .f16 (d.k_cache.ptr (tokElem d init s h t e : Int)).addr =
      some (kcv d init (pageOf d (btv d init) s t) (t % d.PAGE_SIZE) (h / qpk d) e) := by
  obtain ⟨-, hk, -⟩ := id hpre
  obtain ⟨hpe, hpg⟩ := pageOf_eq hd hpre hs ht
  have hP0 : 0 < d.PAGE_SIZE := by obtain ⟨b, hb, he⟩ := hd.page_size'; rw [he]; positivity
  have hfit := hd.k_cache_fits (pageOfM d init s t) (t % d.PAGE_SIZE) (h / qpk d) e hpg
    (Nat.mod_lt _ hP0) (hgk hd hpre hh) he
  obtain ⟨x, hx⟩ := Buf.read_some d.k_cache hk hfit
  rw [hpe]
  exact read16 ⟨x, hx⟩

theorem vc_read {s h t e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (ht : t < seqLenM d init s)
    (he : e < d.HEAD_DIM) :
    init.read .f16 (d.v_cache.ptr (tokElem d init s h t e : Int)).addr =
      some (vcv d init (pageOf d (btv d init) s t) (t % d.PAGE_SIZE) (h / qpk d) e) := by
  obtain ⟨-, -, hv, -⟩ := id hpre
  obtain ⟨hpe, hpg⟩ := pageOf_eq hd hpre hs ht
  have hP0 : 0 < d.PAGE_SIZE := by obtain ⟨b, hb, he⟩ := hd.page_size'; rw [he]; positivity
  have hfit := hd.v_cache_fits (pageOfM d init s t) (t % d.PAGE_SIZE) (h / qpk d) e hpg
    (Nat.mod_lt _ hP0) (hgk hd hpre hh) he
  obtain ⟨x, hx⟩ := Buf.read_some d.v_cache hv hfit
  rw [hpe]
  exact read16 ⟨x, hx⟩

theorem q_real {s h e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (he : e < d.HEAD_DIM) :
    (qv d init s h e).toReal = (val16 init d.q (qIdx d s h e) : ℝ) := by
  rw [val16_of_read (q_read hd hpre hs hh he), FloatV.toReal_eq]

theorem k_real {s h t e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (ht : t < seqLenM d init s)
    (he : e < d.HEAD_DIM) :
    (kcv d init (pageOf d (btv d init) s t) (t % d.PAGE_SIZE) (h / qpk d) e).toReal =
      (val16 init d.k_cache (tokElem d init s h t e) : ℝ) := by
  rw [val16_of_read (kc_read hd hpre hs hh ht he), FloatV.toReal_eq]

theorem v_real {s h t e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (ht : t < seqLenM d init s)
    (he : e < d.HEAD_DIM) :
    (vcv d init (pageOf d (btv d init) s t) (t % d.PAGE_SIZE) (h / qpk d) e).toReal =
      (val16 init d.v_cache (tokElem d init s h t e) : ℝ) := by
  rw [val16_of_read (vc_read hd hpre hs hh ht he), FloatV.toReal_eq]

theorem score_eq {s h t : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (ht : t < seqLenM d init s) :
    score d (qv d init) (kcv d init) (btv d init) s h t = (scoreM d init s h t : ℝ) := by
  simp only [score, scoreM]
  push_cast
  refine Finset.sum_congr rfl fun e he => ?_
  have he' := Finset.mem_range.mp he
  rw [q_real hd hpre hs hh he']
  have := k_real hd hpre hs hh ht he'
  exact congrArg₂ _ rfl this

theorem scoreAbs_eq {s h t : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (ht : t < seqLenM d init s) :
    scoreAbs d (qv d init) (kcv d init) (btv d init) s h t = (scoreAbsM d init s h t : ℝ) := by
  simp only [scoreAbs, scoreAbsM]
  push_cast
  refine Finset.sum_congr rfl fun e he => ?_
  have he' := Finset.mem_range.mp he
  rw [q_real hd hpre hs hh he']
  have := k_real hd hpre hs hh ht he'
  rw [this]

theorem scale_real : d.scale.toReal = (sigma d : ℝ) := by
  rw [FloatV.toReal_eq]; rfl

theorem weight_eq {s h t : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (ht : t < seqLenM d init s) :
    weight d (qv d init) (kcv d init) (btv d init) s h t = weightM d init s h t := by
  simp only [weight, weightM, score_eq hd hpre hs hh ht]
  rw [scale_real hd hpre]

theorem attnRef_eq {s h e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (he : e < d.HEAD_DIM) :
    attnRef d (qv d init) (kcv d init) (vcv d init) (btv d init) (slv d init) s h e = attnRefM d init s h e := by
  simp only [attnRef, attnRefM, seqLen_eq hd hpre hs]
  congr 1
  · refine Finset.sum_congr rfl fun t ht => ?_
    have ht' := Finset.mem_range.mp ht
    rw [weight_eq hd hpre hs hh ht', v_real hd hpre hs hh ht' he]
  · refine Finset.sum_congr rfl fun t ht => ?_
    exact weight_eq hd hpre hs hh (Finset.mem_range.mp ht)

theorem attnAbs_eq {s h e : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads) (he : e < d.HEAD_DIM) :
    attnAbs d (qv d init) (kcv d init) (vcv d init) (btv d init) (slv d init) s h e = attnAbsM d init s h e := by
  simp only [attnAbs, attnAbsM, seqLen_eq hd hpre hs]
  congr 1
  · refine Finset.sum_congr rfl fun t ht => ?_
    have ht' := Finset.mem_range.mp ht
    rw [weight_eq hd hpre hs hh ht', v_real hd hpre hs hh ht' he]
  · refine Finset.sum_congr rfl fun t ht => ?_
    exact weight_eq hd hpre hs hh (Finset.mem_range.mp ht)

theorem tolA_eq {s : Nat} (hs : s < d.num_seqs) (X : ℝ) :
    tolA d (nblocks d (slv d init) s) X = tolAM (nblocksM d init s) X := by
  simp only [tolA, tolAM, nblocks_eq hd hpre hs]
  push_cast
  ring

/-- The generated `SeqVals` of the picked values is the memory's. -/
theorem seqVals_mem {s h : Nat} (hs : s < d.num_seqs) (hh : h < d.num_heads)
    (hSV : SeqVals d (qv d init) (kcv d init) (vcv d init) (btv d init) (slv d init) s h) :
    SeqValsM d init s h := by
  obtain ⟨⟨⟨h1, hq⟩, hkv⟩, hsc⟩ := hSV
  rw [seqLen_eq hd hpre hs] at h1 hkv hsc
  refine ⟨h1, fun e he => ⟨_, q_read hd hpre hs hh he, hq e he⟩, fun t e ht he => ?_, fun t ht => ?_⟩
  · obtain ⟨⟨hk, hv⟩, -, hvb⟩ := hkv t ht e he
    refine ⟨⟨_, kc_read hd hpre hs hh ht he, hk⟩, ⟨_, vc_read hd hpre hs hh ht he, hv⟩, ?_⟩
    have h2 := v_real hd hpre hs hh ht he
    have h3 : |(val16 init d.v_cache (tokElem d init s h t e) : ℝ)| ≤ ((2 ^ 15 : ℕ) : ℝ) := by
      rw [← h2]; exact hvb
    have h4 : (|val16 init d.v_cache (tokElem d init s h t e)| : ℝ) ≤ ((2 ^ 15 : ℕ) : ℝ) := by
      simpa [Rat.cast_abs] using h3
    exact_mod_cast h4
  · obtain ⟨-, -, hb⟩ := hsc t ht
    rw [scoreAbs_eq hd hpre hs hh ht, scale_real hd hpre] at hb
    exact_mod_cast hb

end bridge

end Claims.PagedAttention
