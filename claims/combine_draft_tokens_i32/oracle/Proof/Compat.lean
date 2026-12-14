import Claim
import TVA.Proof

/-!
# `combine_draft_tokens_i32`: what the proof uses of the generated claim

The walk reads the initial memory directly (`rd32`, `rd64`: the value an element holds), so its facts about each
request (`ReqOk`) are stated on memory; `req_ok` derives them from the generated `Pre`. The generated
`Inst.ok` facts are given in the forms the walk uses (`Inst.ok.hgrid`, ...), and the sets of elements the programs
write (`logOut`, `idsOut`) as the proof's own footprints.
-/

namespace Claims.CombineDraftTokens

open TVA

/-- The `int32` value memory `m` holds at element `i` of `b`, as an `Int` (`0` when the bytes
are absent). -/
def rd32 (b : Buf .i32) (m : Mem) (i : Int) : Int :=
  match m.read .i32 (b.ptr i).addr with | some v => v.toInt | none => 0

/-- The `int64` value memory `m` holds at element `i` of `b`, as an `Int` (`0` when the bytes
are absent). -/
def rd64 (b : Buf .i64) (m : Mem) (i : Int) : Int :=
  match m.read .i64 (b.ptr i).addr with | some v => v.toInt | none => 0

/-- The `int32` truncation (two's complement, what storing an `int64` into an `int32` pointer
gives) of the `int64` value memory `m` holds at element `i` of `b`. -/
def rdt64 (b : Buf .i64) (m : Mem) (i : Int) : Int := Int.bmod (rd64 b m i) (2 ^ 32)

/-- Request `b`'s request-state row, `idx_mapping[b]`. -/
def mridx (d : Inst) (m : Mem) (b : Nat) : Int := rd64 d.idx_mapping m b

/-- `cu_num_logits[b]`. -/
def cuAt (d : Inst) (m : Mem) (b : Nat) : Int := rd32 d.cu_num_logits m b

/-- Request `b`'s number of logits, `cu_num_logits[b + 1] - cu_num_logits[b]`. -/
def nlog (d : Inst) (m : Mem) (b : Nat) : Int := cuAt d m (b + 1) - cuAt d m b

/-- Request `b`'s number of draft tokens, `nlog - N`. -/
def ndraft (d : Inst) (m : Mem) (b : Nat) : Int := nlog d m b - d.N

/-- `query_start_loc[b]`. -/
def mqsl (d : Inst) (m : Mem) (b : Nat) : Int := rd32 d.query_start_loc m b

/-- Request `b`'s query end, `query_start_loc[b + 1]`. -/
def mqend (d : Inst) (m : Mem) (b : Nat) : Int := mqsl d m (b + 1)

/-- `seq_lens[b]`. -/
def seqAt (d : Inst) (m : Mem) (b : Nat) : Int := rd32 d.seq_lens m b

/-- Request `b`'s prefill length, `prefill_len[idx_mapping[b]]`. -/
def plAt (d : Inst) (m : Mem) (b : Nat) : Int := rd32 d.prefill_len m (mridx d m b)

/-- Request `b` is past its prefill: `seq_lens[b] > prefill_len[idx_mapping[b]]` (the programs
that do not return at line 96). -/
def Decode (d : Inst) (m : Mem) (b : Nat) : Prop := plAt d m b < seqAt d m b

/-- Request `b` gets its last sampled token: past its prefill, `N = 1`, and its first logit's
position `seq_lens[b] - nlog` at least the prefill length (line 102). -/
def LastOn (d : Inst) (m : Mem) (b : Nat) : Prop :=
  Decode d m b ∧ 0 < d.N ∧ plAt d m b ≤ seqAt d m b - nlog d m b

/-- Request `b`'s entries are in range: its row lies in `prefill_len` and `last_sampled_tokens` (below `PL`, `LS`);
its `seq_lens` entry is nonnegative (a length); it has between `N` and `BLOCK_SIZE` logits; its
logits are among its query rows (`query_start_loc[b] + nlog ≤ query_start_loc[b + 1]`, the
caller's assert at `vllm/v1/worker/gpu/model_runner.py:1437`); and with drafts, its row of
`ndraft` drafts lies in `draft_tokens` (within `D`). -/
def ReqOk (d : Inst) (m : Mem) (b : Nat) : Prop :=
  0 ≤ mridx d m b ∧ mridx d m b < d.PL ∧ mridx d m b < d.LS ∧
    0 ≤ seqAt d m b ∧
    (d.N : Int) ≤ nlog d m b ∧ nlog d m b ≤ d.BLOCK ∧
    mqsl d m b + nlog d m b ≤ mqend d m b ∧
    (0 < ndraft d m b → mridx d m b * d.dstride + ndraft d m b ≤ d.D)

/-- The elements of `logits_indices` the launch writes: request `b`'s
`cu_num_logits[b] + j`, `j < nlog`. -/
def logOut (d : Inst) (init : Mem) : Set Nat :=
  {t | ∃ b, b < d.B ∧ ∃ j : Nat, (j : Int) < nlog d init b ∧ (t : Int) = cuAt d init b + j}

/-- The elements of `input_ids` the launch writes: for each request past its prefill, the last
sampled token's slot `mqend - nlog` (when `LastOn`) and the draft slots `mqend - ndraft + j`,
`j < ndraft`. -/
def idsOut (d : Inst) (init : Mem) : Set Nat :=
  {t | ∃ b, b < d.B ∧
    ((LastOn d init b ∧ (t : Int) = mqend d init b - nlog d init b) ∨
      (Decode d init b ∧ ∃ j : Nat, (j : Int) < ndraft d init b ∧
        (t : Int) = mqend d init b - ndraft d init b + j))}

/-! ## Reads -/

/-- `rd32` of an element read as `v`. -/
theorem rd32_of {b : Buf .i32} {m : Mem} {i : Int} {v : I32}
    (h : m.read .i32 (b.ptr i).addr = some v) : rd32 b m i = v.toInt := by
  simp only [rd32, h]

/-- `rd64` of an element read as `v`. -/
theorem rd64_of {b : Buf .i64} {m : Mem} {i : Int} {v : I64}
    (h : m.read .i64 (b.ptr i).addr = some v) : rd64 b m i = v.toInt := by
  simp only [rd64, h]

/-! ## The generated `Inst.ok` in the forms the walk uses -/

/-- A storage that holds every element `i < n` has at least `n` elements. -/
theorem len_of_fits1 {n len : Nat} (h : ∀ i, i < n → i < len) : n ≤ len := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · exact Nat.zero_le _
  · have := h (n - 1) (by omega); omega

namespace Inst.ok

theorem hgrid {d : Inst} (hd : d.ok) : d.B < 2 ^ 31 := hd.grid_x
theorem hN {d : Inst} (hd : d.ok) : d.N ≤ 1 := hd.N_le
theorem hstride {d : Inst} (hd : d.ok) : d.dstride < 2 ^ 31 := hd.dstride_int32

theorem hblock {d : Inst} (hd : d.ok) : ∃ e, e ≤ 20 ∧ d.BLOCK = 2 ^ e := by
  have h := hd.blocks [d.BLOCK] (by simp [blockShapes])
  obtain ⟨e, he⟩ := h.1 d.BLOCK (by simp)
  refine ⟨e, ?_, he⟩
  have h2 : d.BLOCK ≤ 2 ^ 20 := by simpa [Shape.TritonOk] using h.2
  by_contra hc
  have : 2 ^ 21 ≤ 2 ^ e := Nat.pow_le_pow_right (by norm_num) (by omega)
  omega

theorem hidx {d : Inst} (hd : d.ok) : d.B ≤ d.idx_mapping.len :=
  len_of_fits1 fun i hi => by simpa [idx_mappingIdx] using hd.idx_mapping_fits i hi
theorem hseq {d : Inst} (hd : d.ok) : d.B ≤ d.seq_lens.len :=
  len_of_fits1 fun i hi => by simpa [seq_lensIdx] using hd.seq_lens_fits i hi
theorem hcu {d : Inst} (hd : d.ok) : d.B + 1 ≤ d.cu_num_logits.len :=
  len_of_fits1 fun i hi => by simpa [cu_num_logitsIdx] using hd.cu_num_logits_fits i hi
theorem hqsl {d : Inst} (hd : d.ok) : d.B + 1 ≤ d.query_start_loc.len :=
  len_of_fits1 fun i hi => by simpa [query_start_locIdx] using hd.query_start_loc_fits i hi
theorem PL_len {d : Inst} (hd : d.ok) : d.PL ≤ d.prefill_len.len :=
  len_of_fits1 fun i hi => by simpa [prefill_lenIdx] using hd.prefill_len_fits i hi
theorem LS_len {d : Inst} (hd : d.ok) : d.LS ≤ d.last_sampled.len :=
  len_of_fits1 fun i hi => by simpa [last_sampledIdx] using hd.last_sampled_fits i hi
theorem D_len {d : Inst} (hd : d.ok) : d.D ≤ d.draft_tokens.len :=
  len_of_fits1 fun i hi => by simpa [draft_tokensIdx] using hd.draft_tokens_fits i hi
theorem T_len {d : Inst} (hd : d.ok) : d.T ≤ d.input_ids.len :=
  len_of_fits1 fun i hi => by simpa [input_idsIdx] using hd.input_ids_fits i hi
theorem L_len {d : Inst} (hd : d.ok) : d.L ≤ d.logits_indices.len :=
  len_of_fits1 fun i hi => by simpa [logits_indicesIdx] using hd.logits_indices_fits i hi

/-- `input_ids` (its tensor's elements) shares no byte with `logits_indices` or an input. -/
theorem hids {d : Inst} (hd : d.ok) :
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.logits_indices.elems (logits_indicesElems d)) ∧
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.idx_mapping.elems (idx_mappingElems d)) ∧
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.last_sampled.elems (last_sampledElems d)) ∧
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.query_start_loc.elems (query_start_locElems d)) ∧
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.seq_lens.elems (seq_lensElems d)) ∧
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.prefill_len.elems (prefill_lenElems d)) ∧
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.draft_tokens.elems (draft_tokensElems d)) ∧
    Disjoint (d.input_ids.elems (input_idsElems d)) (d.cu_num_logits.elems (cu_num_logitsElems d)) :=
  ⟨hd.input_ids_logits_indices_disj, hd.input_ids_idx_mapping_disj, hd.input_ids_last_sampled_disj,
    hd.input_ids_query_start_loc_disj, hd.input_ids_seq_lens_disj, hd.input_ids_prefill_len_disj,
    hd.input_ids_draft_tokens_disj, hd.input_ids_cu_num_logits_disj⟩

/-- `logits_indices` (its tensor's elements) shares no byte with an input. -/
theorem hlog {d : Inst} (hd : d.ok) :
    Disjoint (d.logits_indices.elems (logits_indicesElems d)) (d.idx_mapping.elems (idx_mappingElems d)) ∧
    Disjoint (d.logits_indices.elems (logits_indicesElems d)) (d.last_sampled.elems (last_sampledElems d)) ∧
    Disjoint (d.logits_indices.elems (logits_indicesElems d)) (d.query_start_loc.elems (query_start_locElems d)) ∧
    Disjoint (d.logits_indices.elems (logits_indicesElems d)) (d.seq_lens.elems (seq_lensElems d)) ∧
    Disjoint (d.logits_indices.elems (logits_indicesElems d)) (d.prefill_len.elems (prefill_lenElems d)) ∧
    Disjoint (d.logits_indices.elems (logits_indicesElems d)) (d.draft_tokens.elems (draft_tokensElems d)) ∧
    Disjoint (d.logits_indices.elems (logits_indicesElems d)) (d.cu_num_logits.elems (cu_num_logitsElems d)) :=
  ⟨hd.logits_indices_idx_mapping_disj, hd.logits_indices_last_sampled_disj,
    hd.logits_indices_query_start_loc_disj, hd.logits_indices_seq_lens_disj,
    hd.logits_indices_prefill_len_disj, hd.logits_indices_draft_tokens_disj,
    hd.logits_indices_cu_num_logits_disj⟩

end Inst.ok

/-- Element `j < n` of a tensor of `n` elements is one of its elements. -/
theorem idx_mem (d : Inst) {j : Nat} (hj : j < d.B) : j ∈ idx_mappingElems d := ⟨j, hj, rfl⟩
theorem last_mem (d : Inst) {j : Nat} (hj : j < d.LS) : j ∈ last_sampledElems d := ⟨j, hj, rfl⟩
theorem qsl_mem (d : Inst) {j : Nat} (hj : j < d.B + 1) : j ∈ query_start_locElems d := ⟨j, hj, rfl⟩
theorem seq_mem (d : Inst) {j : Nat} (hj : j < d.B) : j ∈ seq_lensElems d := ⟨j, hj, rfl⟩
theorem pl_mem (d : Inst) {j : Nat} (hj : j < d.PL) : j ∈ prefill_lenElems d := ⟨j, hj, rfl⟩
theorem draft_mem (d : Inst) {j : Nat} (hj : j < d.D) : j ∈ draft_tokensElems d := ⟨j, hj, rfl⟩
theorem cu_mem (d : Inst) {j : Nat} (hj : j < d.B + 1) : j ∈ cu_num_logitsElems d := ⟨j, hj, rfl⟩
theorem ids_mem (d : Inst) {j : Nat} (hj : j < d.T) : j ∈ input_idsElems d := ⟨j, hj, rfl⟩
theorem log_mem (d : Inst) {j : Nat} (hj : j < d.L) : j ∈ logits_indicesElems d := ⟨j, hj, rfl⟩

/-! ## What the generated `Pre` gives the walk -/

theorem v_cu {d : Inst} {init : Mem} (h : Pre d init) : d.cu_num_logits.Valid init := h.1
theorem v_qsl {d : Inst} {init : Mem} (h : Pre d init) : d.query_start_loc.Valid init := h.2.1
theorem v_idx {d : Inst} {init : Mem} (h : Pre d init) : d.idx_mapping.Valid init := h.2.2.1
theorem v_seq {d : Inst} {init : Mem} (h : Pre d init) : d.seq_lens.Valid init := h.2.2.2.1
theorem v_pl {d : Inst} {init : Mem} (h : Pre d init) : d.prefill_len.Valid init := h.2.2.2.2.1
theorem v_last {d : Inst} {init : Mem} (h : Pre d init) : d.last_sampled.Valid init := h.2.2.2.2.2.1
theorem v_draft {d : Inst} {init : Mem} (h : Pre d init) : d.draft_tokens.Valid init := h.2.2.2.2.2.2.1
theorem v_ids {d : Inst} {init : Mem} (h : Pre d init) : d.input_ids.Valid init := h.2.2.2.2.2.2.2.1
theorem v_log {d : Inst} {init : Mem} (h : Pre d init) : d.logits_indices.Valid init := h.2.2.2.2.2.2.2.2.1

/-- The initial values the walk reads are the values `Pre` names, and `Assumes` holds of them. -/
theorem pre_vals {d : Inst} {init : Mem} (hpre : Pre d init) :
    ∃ (idxv : Nat → I64) (seqv' cuv qslv : Nat → I32), Assumes d idxv seqv' cuv qslv ∧
      (∀ b, b < d.B → mridx d init b = ridx d idxv b) ∧
      (∀ b, b < d.B → seqAt d init b = seqv d seqv' b) ∧
      (∀ b, b < d.B + 1 → cuAt d init b = cu d cuv b) ∧
      (∀ b, b < d.B + 1 → mqsl d init b = qsl d qslv b) := by
  obtain ⟨-, -, -, -, -, -, -, -, -, idxv, seqv', cuv, qslv, hr_idx, hr_seq, hr_cu, hr_qsl, hA⟩ := hpre
  exact ⟨idxv, seqv', cuv, qslv, hA,
    fun b hb => rd64_of (i := (b : Int)) (hr_idx b hb),
    fun b hb => rd32_of (i := (b : Int)) (hr_seq b hb),
    fun b hb => rd32_of (i := (b : Int)) (hr_cu b hb),
    fun b hb => rd32_of (i := (b : Int)) (hr_qsl b hb)⟩

/-- Request `b`'s entries are in range. -/
theorem req_ok {d : Inst} {init : Mem} (hpre : Pre d init) (b : Nat) (hb : b < d.B) : ReqOk d init b := by
  obtain ⟨idxv, seqv', cuv, qslv, hA, e_idx, e_seq, e_cu, e_qsl⟩ := pre_vals hpre
  have e_nl : nlog d init b = nl d cuv b := by
    simp only [nlog, nl, e_cu b (by omega), e_cu (b + 1) (by omega)]
  have e_nd : ndraft d init b = nd d cuv b := by simp only [ndraft, nd, e_nl]
  have e_qend : mqend d init b = qend d qslv b := by
    simp only [mqend, qend]; exact e_qsl (b + 1) (by omega)
  obtain ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩, h7⟩, h8⟩ := hA.req b hb
  have e1 := e_idx b hb
  have e2 := e_seq b hb
  have e6 := e_qsl b (by omega)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, fun hpos => ?_⟩
  · omega
  · omega
  · omega
  · omega
  · omega
  · omega
  · omega
  · rw [e_nd] at hpos; rw [e1, e_nd]; exact h8 hpos

/-- `cu_num_logits` starts nonnegative and ends within `logits_indices`'s tensor. -/
theorem cu_start {d : Inst} {init : Mem} (hpre : Pre d init) :
    0 ≤ cuAt d init 0 ∧ cuAt d init d.B ≤ d.L := by
  obtain ⟨idxv, seqv', cuv, qslv, hA, -, -, e_cu, -⟩ := pre_vals hpre
  obtain ⟨⟨⟨hs1, hs2⟩, -⟩, -⟩ := hA.starts
  rw [e_cu 0 (by omega), e_cu d.B (by omega)]
  exact ⟨hs1, hs2⟩

/-- `query_start_loc` starts nonnegative and ends within `input_ids`'s tensor. -/
theorem qsl_start {d : Inst} {init : Mem} (hpre : Pre d init) :
    0 ≤ mqsl d init 0 ∧ mqsl d init d.B ≤ d.T := by
  obtain ⟨idxv, seqv', cuv, qslv, hA, -, -, -, e_qsl⟩ := pre_vals hpre
  obtain ⟨⟨-, hs3⟩, hs4⟩ := hA.starts
  rw [e_qsl 0 (by omega), e_qsl d.B (by omega)]
  exact ⟨hs3, hs4⟩

end Claims.CombineDraftTokens
