import Proof.Vals

/-!
# The generated conditions, in the shapes the walk uses

`Inst.ok`'s fields as they are (`hd.q_fits`, `hd.grid_size`, `hd.k_cache_fits`, `hd.scale_range`, ...) and
the few derived forms the walk's lemmas take: whole-range lengths, naturals instead of integer
products, `∃ a ≤ 8` for a power of two at most `256`.
-/
namespace Claims.PagedAttention

open TVA

theorem Inst.ok.kv_dvd' {d : Inst} (hd : d.ok) : d.num_kv_heads ∣ d.num_heads :=
  ⟨d.QUERIES_PER_KV, by rw [← hd.kv_dvd]; ring⟩

theorem Inst.ok.heads_lt {d : Inst} (hd : d.ok) : d.num_heads < 2 ^ 16 := hd.grid_y

theorem Inst.ok.grid_lt {d : Inst} (hd : d.ok) : d.num_seqs * d.num_heads < 2 ^ 31 := by
  simpa using hd.grid_size

theorem Inst.ok.seqs_lt {d : Inst} (hd : d.ok) : d.num_seqs < 2 ^ 31 := hd.grid_x

theorem pow2_le_256 {n : Nat} (h : (∃ e, n = 2 ^ e) ∧ n ≤ 256) : ∃ a, a ≤ 8 ∧ n = 2 ^ a := by
  obtain ⟨⟨e, rfl⟩, h2⟩ := h
  refine ⟨e, ?_, rfl⟩
  by_contra hc
  push Not at hc
  have : 2 ^ 9 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) hc
  omega

theorem Inst.ok.head_dim' {d : Inst} (hd : d.ok) : ∃ a, a ≤ 8 ∧ d.HEAD_DIM = 2 ^ a := pow2_le_256 hd.head_dim

theorem Inst.ok.page_size' {d : Inst} (hd : d.ok) : ∃ b, b ≤ 8 ∧ d.PAGE_SIZE = 2 ^ b := pow2_le_256 hd.page_size

theorem Inst.ok.strides_lt {d : Inst} (hd : d.ok) :
    d.stride_qs < 2 ^ 31 ∧ d.stride_qh < 2 ^ 31 ∧ d.stride_kp < 2 ^ 31 ∧
    d.stride_kt < 2 ^ 31 ∧ d.stride_kh < 2 ^ 31 ∧ d.stride_bs < 2 ^ 31 ∧ d.stride_os < 2 ^ 31 ∧
    d.stride_oh < 2 ^ 31 :=
  ⟨hd.stride_qs_int32, hd.stride_qh_int32, hd.stride_kp_int32, hd.stride_kt_int32, hd.stride_kh_int32,
    hd.stride_bs_int32, hd.stride_os_int32, hd.stride_oh_int32⟩

/-- An integer product with `n - 1` is the natural one. -/
theorem prod_nat {n a : Nat} (h : ((n : ℤ) - 1) * (a : ℤ) < ((2 ^ 31 : ℕ) : ℤ)) : (n - 1) * a < 2 ^ 31 := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · simp
  · have : ((n - 1 : Nat) : ℤ) = (n : ℤ) - 1 := by omega
    rw [← this] at h
    exact_mod_cast h

theorem Inst.ok.prods_lt {d : Inst} (hd : d.ok) :
    (d.num_seqs - 1) * d.stride_qs < 2 ^ 31 ∧ (d.num_heads - 1) * d.stride_qh < 2 ^ 31 ∧
    (d.num_seqs - 1) * d.stride_os < 2 ^ 31 ∧ (d.num_heads - 1) * d.stride_oh < 2 ^ 31 ∧
    (d.num_seqs - 1) * d.stride_bs < 2 ^ 31 ∧ (d.PAGE_SIZE - 1) * d.stride_kt < 2 ^ 31 ∧
    (d.num_kv_heads - 1) * d.stride_kh < 2 ^ 31 :=
  ⟨prod_nat hd.prods_qs, prod_nat hd.prods_qh, prod_nat hd.prods_os, prod_nat hd.prods_oh,
    prod_nat hd.prods_bs, prod_nat hd.prods_kt, prod_nat hd.prods_kh⟩

theorem Inst.ok.q_len {d : Inst} (hd : d.ok) : ∀ s h e, s < d.num_seqs → h < d.num_heads → e < d.HEAD_DIM →
    qIdx d s h e < d.q.len := fun s h e hs hh he => hd.q_fits s h e hs hh he

theorem Inst.ok.out_len {d : Inst} (hd : d.ok) : ∀ s h e, s < d.num_seqs → h < d.num_heads → e < d.HEAD_DIM →
    outIdx d s h e < d.out.len := fun s h e hs hh he => hd.out_fits s h e hs hh he

theorem Inst.ok.kv_len {d : Inst} (hd : d.ok) : ∀ p r g e, p < d.num_pages → r < d.PAGE_SIZE →
    g < d.num_kv_heads → e < d.HEAD_DIM →
    kvIdx d p r g e < d.k_cache.len ∧ kvIdx d p r g e < d.v_cache.len :=
  fun p r g e hp hr hg he => ⟨hd.k_cache_fits p r g e hp hr hg he, hd.v_cache_fits p r g e hp hr hg he⟩

theorem Inst.ok.bt_len {d : Inst} (hd : d.ok) : ∀ s j, s < d.num_seqs → j < d.max_pages →
    btIdx d s j < d.block_tables.len := fun s j hs hj => hd.block_tables_fits s j hs hj

theorem Inst.ok.sl_len {d : Inst} (hd : d.ok) : d.num_seqs ≤ d.seq_lens.len := by
  rcases Nat.eq_zero_or_pos d.num_seqs with h | h
  · omega
  · have := hd.seq_lens_fits (d.num_seqs - 1) (by omega)
    simp only [seq_lensIdx] at this
    omega

theorem Inst.ok.scale {d : Inst} (hd : d.ok) :
    d.scale.isFinite = true ∧ 1 / 2 ^ 64 ≤ d.scale.toRat ∧ d.scale.toRat ≤ 2 ^ 64 := by
  obtain ⟨⟨hf, hlo⟩, -, hhi⟩ := hd.scale_range 0 (by norm_num)
  refine ⟨hf, ?_, ?_⟩
  · rw [FloatV.toReal_eq] at hlo
    have : ((1 / 2 ^ 64 : ℚ) : ℝ) ≤ (d.scale.toRat : ℝ) := by
      refine le_of_eq_of_le ?_ hlo
      push_cast; rw [zpow_neg]; norm_num
    exact_mod_cast this
  · rw [FloatV.toReal_eq] at hhi
    exact_mod_cast hhi

/-- The claim's `assume` (with the reads that pin its values) gives the walk's facts about sequence `s`. -/
theorem seqFacts_of_pre {d : Inst} {init : Mem} (hpre : Pre d init) {s : Nat} (hs : s < d.num_seqs) :
    SeqFacts d init s := by
  obtain ⟨-, -, -, -, -, -, sl, bt, hrs, hrb, hass⟩ := hpre
  obtain ⟨⟨⟨h0, hmax⟩, h22⟩, hbt⟩ := hass.seq_ok s hs
  refine ⟨sl s, hrs s hs, h0, hmax, h22, fun j hj => ?_⟩
  have hjm : j < d.max_pages := by
    have h1 : j * d.PAGE_SIZE < d.max_pages * d.PAGE_SIZE := by
      have : ((j * d.PAGE_SIZE : Nat) : Int) < ((d.max_pages * d.PAGE_SIZE : Nat) : Int) :=
        lt_of_lt_of_le hj hmax
      exact_mod_cast this
    exact Nat.lt_of_mul_lt_mul_right h1
  obtain ⟨hb0, hbN⟩ := hbt j hjm hj
  exact ⟨bt s j, hrb s j hs hjm, hb0, hbN⟩

end Claims.PagedAttention
