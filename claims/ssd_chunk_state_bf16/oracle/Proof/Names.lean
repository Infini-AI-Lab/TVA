import Claim
import TVA.Proof

/-!
# Names for the proof

The block sizes, the grid, the strides and the index arithmetic of the claim's tensors under the
names the proof uses; the value functions the proof reads off the initial memory (`vX`, `vB`,
`vDt`, `vDA`: the element's value, which `Valid` says is present); and the facts that read the
claim's `Inst.ok` (a storage's length from the per-element `_fits`).
-/
namespace Claims.SsdChunkState

open TVA Classical

/-- `BLOCK_SIZE_M`, `BLOCK_SIZE_N`, `BLOCK_SIZE_K`. -/
abbrev BM : Nat := 64
abbrev BN : Nat := 128
abbrev BK : Nat := 64

/-- The grid's `x`: `cdiv(headdim, 64)·cdiv(dstate, 128)`. -/
def gx (d : Inst) : Nat := (d.headdim + BM - 1) / BM * ((d.dstate + BN - 1) / BN)

/-- The strides of the contiguous tensors. -/
def sSb (d : Inst) : Nat := d.nc * (d.nheads * (d.headdim * d.dstate))
def sSc (d : Inst) : Nat := d.nheads * (d.headdim * d.dstate)
def sSh (d : Inst) : Nat := d.headdim * d.dstate
def sDb (d : Inst) : Nat := d.nheads * (d.nc * d.chunk)
def sDh (d : Inst) : Nat := d.nc * d.chunk

/-- Element `(t, g, n)` of `B`. -/
def bIdx (d : Inst) (t g n : Nat) : Nat := t * d.sBs + g * d.sBg + n * d.sBn

/-- Element `(h, c, i)` of `dt` and of `dA`. -/
def dIdx (d : Inst) (h c i : Nat) : Nat := h * (d.nc * d.chunk) + c * d.chunk + i

/-- Element `(c, h, p, n)` of `states`. -/
def stIdx (d : Inst) (c h p n : Nat) : Nat :=
  c * (d.nheads * (d.headdim * d.dstate)) + h * (d.headdim * d.dstate) + p * d.dstate + n

theorem BIdx_eq (d : Inst) (t g n : Nat) : BIdx d t g n = bIdx d t g n := rfl
theorem dtIdx_eq (d : Inst) (h c i : Nat) : dtIdx d h c i = dIdx d h c i := rfl
theorem dAIdx_eq (d : Inst) (h c i : Nat) : dAIdx d h c i = dIdx d h c i := rfl
theorem statesIdx_eq (d : Inst) (c h p n : Nat) : statesIdx d c h p n = stIdx d c h p n := by
  unfold statesIdx stIdx; rw [Nat.mul_assoc]

/-- The group of head `h`. -/
def grp (d : Inst) (h : Nat) : Nat := h / ratio d

/-- The tokens chunk `c` sums. -/
def toks (d : Inst) (c : Nat) : Finset Nat :=
  (Finset.Ico (c * d.chunk) (endTok d c + 1)).filter (fun t => reqOf d t = eReq d c)

/-- The number of `tl.dot` steps of the loop, as a natural number (the claim's `steps` is the
integer `(endTok + 1 - c·chunk + 63) // 64`). -/
def stepsN (d : Inst) (c : Nat) : Nat := (endTok d c + 1 - c * d.chunk + BK - 1) / BK

theorem steps_eq (d : Inst) (c : Nat) (hge : c * d.chunk ≤ endTok d c + 1) :
    steps d c = (stepsN d c : ℤ) := by
  unfold steps stepsN
  simp only [BK]
  omega

theorem sRef_eq (d : Inst) (x B : Nat → Nat → Nat → BF16) (dt dA : Nat → Nat → Nat → F32) (c h p n : Nat) :
    sRef d x B dt dA c h p n =
      ∑ t ∈ toks d c, xV d x t h p * bV d B t h n * wRef d dt dA c h t := rfl

theorem dotMag_eq (d : Inst) (x B : Nat → Nat → Nat → BF16) (dt dA : Nat → Nat → Nat → F32)
    (c h p n : Nat) : dotMag d x B dt dA c h p n =
      ∑ t ∈ toks d c, (Device.liftMag .bf16 (x t h p).toRat : ℝ) *
        max (bHat d B dt dA c h t n) ((2 : ℝ) ^ (-126 : ℤ)) := rfl

theorem inMag_eq (d : Inst) (x B : Nat → Nat → Nat → BF16) (dt : Nat → Nat → Nat → F32) (c h p n : Nat) :
    inMag d x B dt c h p n =
      ∑ t ∈ toks d c, (1 + |xV d x t h p|) * (1 + |bV d B t h n|) * (1 + |dtV d dt c h t|) := rfl

/-- The tensor core's lifted magnitude of a `bfloat16` value. -/
noncomputable def magB (q : ℚ) : ℝ := (Device.liftMag .bf16 q : ℝ)

/-- The value of element `j` of a `bfloat16` buffer in memory `m` (`default` when absent). -/
def rdB (m : Mem) (b : Buf .bf16) (j : Nat) : BF16 := (m.read .bf16 (b.ptr (j : Int)).addr).getD default

/-- The value of element `j` of a `float32` buffer in memory `m` (`default` when absent). -/
def rdF (m : Mem) (b : Buf .f32) (j : Nat) : F32 := (m.read .f32 (b.ptr (j : Int)).addr).getD default

/-- The initial memory's `x`, `B`, `dt`, `dA` as value functions. -/
def vX (m : Mem) (d : Inst) : Nat → Nat → Nat → BF16 := fun t h p => rdB m d.x (xIdx d t h p)
def vB (m : Mem) (d : Inst) : Nat → Nat → Nat → BF16 := fun t g n => rdB m d.B (BIdx d t g n)
def vDt (m : Mem) (d : Inst) : Nat → Nat → Nat → F32 := fun h c i => rdF m d.dt (dtIdx d h c i)
def vDA (m : Mem) (d : Inst) : Nat → Nat → Nat → F32 := fun h c i => rdF m d.dA (dAIdx d h c i)

theorem rdB_of_read {m : Mem} {b : Buf .bf16} {j : Nat} {v : BF16}
    (h : m.read .bf16 (b.ptr (j : Int)).addr = some v) : rdB m b j = v := by
  unfold rdB; rw [h]; rfl

theorem rdF_of_read {m : Mem} {b : Buf .f32} {j : Nat} {v : F32}
    (h : m.read .f32 (b.ptr (j : Int)).addr = some v) : rdF m b j = v := by
  unfold rdF; rw [h]; rfl

/-- `BLOCK_SIZE`s are `64`, `128`, `64`. -/
theorem BM_eq : BM = 64 := rfl
theorem BN_eq : BN = 128 := rfl
theorem BK_eq : BK = 64 := rfl

/-- The `int` form of a `Nat.sub`. -/
theorem toNat_sub1 (n : Nat) : Int.toNat ((n : ℤ) - 1) = n - 1 := by omega

/-- A storage that holds every element of a 3-d view holds `a·b·c` elements. -/
theorem len_of_fits3 {a b c L : Nat} (f : Nat → Nat → Nat → Nat)
    (hf : ∀ i j k, f i j k = i * (b * c) + j * c + k)
    (h : ∀ i j k, i < a → j < b → k < c → f i j k < L) : a * (b * c) ≤ L := by
  rcases Nat.eq_zero_or_pos a with rfl | ha
  · simp
  rcases Nat.eq_zero_or_pos b with rfl | hb
  · simp
  rcases Nat.eq_zero_or_pos c with rfl | hc
  · simp
  have := h (a - 1) (b - 1) (c - 1) (by omega) (by omega) (by omega)
  rw [hf] at this
  have e1 : (a - 1) * (b * c) + (b - 1) * c + (c - 1) + 1 = a * (b * c) := by
    have h1 : (b - 1) * c + c = b * c := by
      rw [← Nat.succ_mul]; congr 1; omega
    have h2 : (a - 1) * (b * c) + b * c = a * (b * c) := by
      rw [← Nat.succ_mul]; congr 1; omega
    omega
  omega

section Ok
variable {d : Inst}

theorem Inst.ok.grid_lt (hd : d.ok) : gx d * d.nc * d.nheads < 2 ^ 31 := hd.grid_size

theorem Inst.ok.nc_pos (hd : d.ok) : 0 < d.nc := by
  have hc : 0 < d.chunk := by obtain ⟨k, hk⟩ := hd.chunk_pow2; rw [hk]; positivity
  have hs := hd.seqlen_pos
  rw [hd.nc_eq]
  apply Nat.div_pos <;> omega

theorem Inst.ok.dt_len (hd : d.ok) : sDb d ≤ d.dt.len :=
  len_of_fits3 (fun i j k => dtIdx d i j k) (fun _ _ _ => rfl) hd.dt_fits

theorem Inst.ok.dA_len (hd : d.ok) : sDb d ≤ d.dA.len :=
  len_of_fits3 (fun i j k => dAIdx d i j k) (fun _ _ _ => rfl) hd.dA_fits

theorem Inst.ok.seq_len (hd : d.ok) : d.seqlen ≤ d.seq_idx.len := by
  have := hd.seqlen_pos
  have := hd.seq_idx_fits (d.seqlen - 1) (by omega)
  simp only [seq_idxIdx] at this
  omega

theorem Inst.ok.x_len (hd : d.ok) :
    xIdx d (d.seqlen - 1) (d.nheads - 1) (d.headdim - 1) < d.x.len :=
  hd.x_fits _ _ _ (by have := hd.seqlen_pos; omega) (by have := hd.heads_pos; omega)
    (by have := hd.headdim_pos; omega)

theorem Inst.ok.b_len (hd : d.ok) :
    bIdx d (d.seqlen - 1) (d.ngroups - 1) (d.dstate - 1) < d.B.len :=
  hd.B_fits _ _ _ (by have := hd.seqlen_pos; omega) (by have := hd.groups_pos; omega)
    (by have := hd.dstate_pos; omega)

theorem Inst.ok.states_len (hd : d.ok) : sSb d ≤ d.states.len := by
  have h := len_of_fits3 (a := d.nc) (b := d.nheads) (c := d.headdim * d.dstate) (L := d.states.len)
    (fun i j k => i * (d.nheads * (d.headdim * d.dstate)) + j * (d.headdim * d.dstate) + k)
    (fun _ _ _ => rfl) (by
      intro i j k hi hj hk
      have hp := hd.headdim_pos
      have hdd := hd.dstate_pos
      have h1 : k / d.dstate < d.headdim := Nat.div_lt_of_lt_mul (by rw [Nat.mul_comm]; exact hk)
      have := hd.states_fits i j (k / d.dstate) (k % d.dstate) hi hj h1 (Nat.mod_lt _ hdd)
      rw [statesIdx_eq] at this
      unfold stIdx at this
      have e : k / d.dstate * d.dstate + k % d.dstate = k := by
        rw [Nat.mul_comm]; exact Nat.div_add_mod k d.dstate
      calc _ = i * (d.nheads * (d.headdim * d.dstate)) + j * (d.headdim * d.dstate) +
            (k / d.dstate * d.dstate + k % d.dstate) := by rw [e]
        _ < _ := by rw [← add_assoc] at *; omega)
  simpa [sSb] using h

end Ok

/-! The claim's reference at the values of the initial memory (reducible abbreviations of the
claim's definitions applied to `vX`, `vB`, `vDt`, `vDA`). -/

abbrev VV (m : Mem) (d : Inst) : Prop := vals d (vX m d) (vB m d) (vDt m d) (vDA m d)
noncomputable abbrev xVI (m : Mem) (d : Inst) (t h p : Nat) : ℝ := xV d (vX m d) t h p
noncomputable abbrev bVI (m : Mem) (d : Inst) (t h n : Nat) : ℝ := bV d (vB m d) t h n
noncomputable abbrev dtVI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := dtV d (vDt m d) c h t
noncomputable abbrev dRefI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := dRef d (vDA m d) c h t
noncomputable abbrev wRefI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := wRef d (vDt m d) (vDA m d) c h t
noncomputable abbrev sRefI (m : Mem) (d : Inst) (c h p n : Nat) : ℝ :=
  sRef d (vX m d) (vB m d) (vDt m d) (vDA m d) c h p n
noncomputable abbrev dErrI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := dErr d (vDA m d) c h t
noncomputable abbrev expRelI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := expRel d (vDA m d) c h t
noncomputable abbrev errEI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := errE d (vDA m d) c h t
noncomputable abbrev eHatI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := eHat d (vDA m d) c h t
noncomputable abbrev errSI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := errS d (vDt m d) (vDA m d) c h t
noncomputable abbrev sHatI (m : Mem) (d : Inst) (c h t : Nat) : ℝ := sHat d (vDt m d) (vDA m d) c h t
noncomputable abbrev errPI (m : Mem) (d : Inst) (c h t n : Nat) : ℝ := errP d (vB m d) (vDt m d) (vDA m d) c h t n
noncomputable abbrev pHatI (m : Mem) (d : Inst) (c h t n : Nat) : ℝ := pHat d (vB m d) (vDt m d) (vDA m d) c h t n
noncomputable abbrev errBI (m : Mem) (d : Inst) (c h t n : Nat) : ℝ := errB d (vB m d) (vDt m d) (vDA m d) c h t n
noncomputable abbrev bHatI (m : Mem) (d : Inst) (c h t n : Nat) : ℝ := bHat d (vB m d) (vDt m d) (vDA m d) c h t n
noncomputable abbrev dotMagI (m : Mem) (d : Inst) (c h p n : Nat) : ℝ :=
  dotMag d (vX m d) (vB m d) (vDt m d) (vDA m d) c h p n
noncomputable abbrev inMagI (m : Mem) (d : Inst) (c h p n : Nat) : ℝ := inMag d (vX m d) (vB m d) (vDt m d) c h p n
noncomputable abbrev tolI (m : Mem) (d : Inst) (c h p n : Nat) : ℝ :=
  tol d (vX m d) (vB m d) (vDt m d) (vDA m d) c h p n

section Vals
variable {d : Inst} {x B : Nat → Nat → Nat → BF16} {dt dA : Nat → Nat → Nat → F32}

theorem vals_x (hV : vals d x B dt dA) {t h p : Nat} (ht : t < d.seqlen) (hh : h < d.nheads)
    (hp : p < d.headdim) : (x t h p).isFinite = true := hV.1.1.1.1 t ht h hh p hp

theorem vals_B (hV : vals d x B dt dA) {t g n : Nat} (ht : t < d.seqlen) (hg : g < d.ngroups)
    (hn : n < d.dstate) : (B t g n).isFinite = true := hV.1.1.1.2 t ht g hg n hn

theorem vals_dt (hV : vals d x B dt dA) {h c i : Nat} (hh : h < d.nheads) (hc : c < d.nc)
    (hi : i < d.chunk) : (dt h c i).isFinite = true := (hV.1.1.2 h hh c hc i hi).1.1

theorem vals_dA (hV : vals d x B dt dA) {h c i : Nat} (hh : h < d.nheads) (hc : c < d.nc)
    (hi : i < d.chunk) : (dA h c i).isFinite = true ∧ (dA h c i).toReal ≤ 0 :=
  (hV.1.1.2 h hh c hc i hi).2

theorem vals_tok (hV : vals d x B dt dA) {c h t : Nat} (hc : c < d.nc) (hh : h < d.nheads)
    (ht : t ∈ toks d c) :
    dRef d dA c h t ≤ 64 ∧ eHat d dA c h t * |dtV d dt c h t| ≤ 2 ^ 126 ∧
      ∀ n, n < d.dstate → |bV d B t h n| * sHat d dt dA c h t ≤ 2 ^ 126 := by
  unfold toks at ht
  rw [Finset.mem_filter, Finset.mem_Ico] at ht
  obtain ⟨⟨h1, h2⟩, h3⟩ := ht
  obtain ⟨⟨hd1, hd2⟩, hb⟩ := hV.1.2 c hc h hh t h1 h2 h3
  refine ⟨hd1.2, by exact_mod_cast hd2.2.2, fun n hn => ?_⟩
  have := (hb n hn).2.2
  exact_mod_cast this

theorem vals_dot (hV : vals d x B dt dA) {c h p n : Nat} (hc : c < d.nc) (hh : h < d.nheads)
    (hp : p < d.headdim) (hn : n < d.dstate) : dotMag d x B dt dA c h p n ≤ 2 ^ 120 := by
  have := (hV.2 c hc h hh p hp n hn).2
  exact_mod_cast this

end Vals

/-- The tokens of chunk `c`: `c·chunk ≤ t ≤ endTok c` and the request at its end. -/
theorem mem_toks {d : Inst} {c t : Nat} :
    t ∈ toks d c ↔ c * d.chunk ≤ t ∧ t < endTok d c + 1 ∧ reqOf d t = eReq d c := by
  unfold toks
  rw [Finset.mem_filter, Finset.mem_Ico, and_assoc]

theorem sub_mul_lt_nat {a b : Nat} (h : ((a : ℤ) - 1) * (b : ℤ) < ((2 ^ 31 : ℕ) : ℤ)) :
    (a - 1) * b < 2 ^ 31 := by
  rcases a with _ | a
  · simp
  · simp only [Nat.add_sub_cancel]
    have e : (((a + 1 : ℕ) : ℤ) - 1) = (a : ℤ) := by push_cast; ring
    rw [e] at h
    exact_mod_cast h

section Ok2
variable {d : Inst}

theorem Inst.ok.sSc_lt (hd : d.ok) : sSc d < 2 ^ 31 := hd.st_lt

theorem Inst.ok.dvd_groups (hd : d.ok) : d.ngroups ∣ d.nheads := Nat.dvd_of_mod_eq_zero hd.groups_dvd

theorem Inst.ok.sX_lt (hd : d.ok) : d.sXs < 2 ^ 31 ∧ d.sXh < 2 ^ 31 ∧ d.sXp < 2 ^ 31 :=
  ⟨hd.sXs_int32, hd.sXh_int32, hd.sXp_int32⟩

theorem Inst.ok.sB_lt (hd : d.ok) : d.sBs < 2 ^ 31 ∧ d.sBg < 2 ^ 31 ∧ d.sBn < 2 ^ 31 :=
  ⟨hd.sBs_int32, hd.sBg_int32, hd.sBn_int32⟩

theorem Inst.ok.batch_lt' (hd : d.ok) :
    d.sXb < 2 ^ 63 ∧ d.sBb < 2 ^ 63 ∧ sSb d < 2 ^ 63 ∧ sDb d < 2 ^ 63 :=
  ⟨hd.sXb_int64, hd.sBb_int64, hd.batch_lt.1, hd.batch_lt.2⟩

theorem Inst.ok.xhead_lt' (hd : d.ok) : (d.nheads - 1) * d.sXh < 2 ^ 31 := sub_mul_lt_nat hd.xhead_lt
theorem Inst.ok.bhead_lt' (hd : d.ok) : (d.ngroups - 1) * d.sBg < 2 ^ 31 := sub_mul_lt_nat hd.bhead_lt
theorem Inst.ok.dt_lt' (hd : d.ok) : (d.nheads - 1) * (d.nc * d.chunk) < 2 ^ 31 := sub_mul_lt_nat hd.dt_lt

/-- The group of a head is a group. -/
theorem grp_lt (hd : d.ok) {h : Nat} (hh : h < d.nheads) : grp d h < d.ngroups := by
  obtain ⟨k, hk⟩ := hd.dvd_groups
  have hk1 : 0 < k := by
    have hk0 : k ≠ 0 := by
      rintro rfl
      have h0 : d.nheads = 0 := by simpa using hk
      exact (Nat.pos_iff_ne_zero.mp hd.heads_pos) h0
    exact Nat.pos_of_ne_zero hk0
  have hrk : ratio d = k := by
    unfold ratio
    rw [hk, Nat.mul_comm d.ngroups k]
    exact Nat.mul_div_left k hd.groups_pos
  unfold grp
  rw [hrk, Nat.div_lt_iff_lt_mul hk1]
  rw [hk] at hh
  exact hh

end Ok2

section RefOk
variable {d : Inst} {x B : Nat → Nat → Nat → BF16} {dt dA : Nat → Nat → Nat → F32}

/-- The side conditions of one token's quantities, from the finiteness of its inputs. -/
theorem tok_ok {c h t n : Nat} (hr : dRef_ok d dA c h t) (hb : bV_ok d B t h n) (hdt : dtV_ok d dt c h t) :
    wRef_ok d dt dA c h t ∧ errS_ok d dt dA c h t ∧ sHat_ok d dt dA c h t ∧ bHat_ok d B dt dA c h t n := by
  have hw : wRef_ok d dt dA c h t := ⟨hr, hdt⟩
  have hde : dErr_ok d dA c h t := hr
  have hex : expRel_ok d dA c h t := ⟨hr, hde⟩
  have hee : errE_ok d dA c h t := ⟨hex, hr, hde⟩
  have heh : eHat_ok d dA c h t := ⟨hr, hee⟩
  have hes : errS_ok d dt dA c h t := ⟨hdt, hee, heh⟩
  have hsh : sHat_ok d dt dA c h t := ⟨hw, hes⟩
  have hep : errP_ok d B dt dA c h t n := ⟨hb, hes, hsh⟩
  have hph : pHat_ok d B dt dA c h t n := ⟨hb, hw, hep⟩
  have heb : errB_ok d B dt dA c h t n := ⟨hep, hph⟩
  exact ⟨hw, hes, hsh, hb, hw, heb⟩

/-- The side conditions of the reference at chunk `c`, element `(h, p, n)`, follow from `vals`. -/
theorem ok_of_vals (hd : d.ok) (hV : vals d x B dt dA) {c h p n : Nat} (hc : c < d.nc)
    (hh : h < d.nheads) (hp : p < d.headdim) (hn : n < d.dstate) :
    sRef_ok d x B dt dA c h p n ∧ tol_ok d x B dt dA c h p n := by
  have hch : 0 < d.chunk := by obtain ⟨k, hk⟩ := hd.chunk_pow2; rw [hk]; positivity
  have hs := hd.seqlen_pos
  have key : ∀ t, c * d.chunk ≤ t → t < endTok d c + 1 →
      xV_ok d x t h p ∧ bV_ok d B t h n ∧ wRef_ok d dt dA c h t ∧ dtV_ok d dt c h t ∧
        bHat_ok d B dt dA c h t n ∧ (x t h p).isFinite = true := by
    intro t h1 h2
    have hpos : 0 < (c + 1) * d.chunk := Nat.mul_pos (Nat.succ_pos c) hch
    have hts : t < d.seqlen := by unfold endTok at h2; omega
    have htc : t < (c + 1) * d.chunk := by unfold endTok at h2; omega
    have hi : t - c * d.chunk < d.chunk := by
      have : (c + 1) * d.chunk = c * d.chunk + d.chunk := by ring
      omega
    have e1 : Int.toNat ((d.chunk : ℤ) - 1) = d.chunk - 1 := by omega
    have e2 : Int.toNat ((t : ℤ) - ((c * d.chunk : ℕ) : ℤ)) = t - c * d.chunk := by omega
    have hxf := vals_x hV hts hh hp
    have hbf := vals_B hV hts (grp_lt hd hh) hn
    have hdtf := vals_dt hV hh hc hi
    have hd1 := (vals_dA hV hh hc (show d.chunk - 1 < d.chunk by omega)).1
    have hd2 := (vals_dA hV hh hc hi).1
    have hr : dRef_ok d dA c h t := by
      simp only [dRef_ok, e1, e2]; exact ⟨hd1, hd2⟩
    have hb : bV_ok d B t h n := hbf
    have hdt' : dtV_ok d dt c h t := by simp only [dtV_ok, e2]; exact hdtf
    obtain ⟨hw, -, -, hbh⟩ := tok_ok (n := n) hr hb hdt'
    exact ⟨hxf, hb, hw, hdt', hbh, hxf⟩
  refine ⟨fun t h1 h2 _ => ?_, ?_, ?_⟩
  · obtain ⟨a1, a2, a3, -⟩ := key t h1 h2
    exact ⟨a1, a2, a3⟩
  · intro t h1 h2 _
    obtain ⟨-, -, -, -, a5, a6⟩ := key t h1 h2
    exact ⟨a6, a5⟩
  · intro t h1 h2 _
    obtain ⟨a1, a2, -, a4, -⟩ := key t h1 h2
    exact ⟨a1, a2, a4⟩

end RefOk

section MemLt
variable {d : Inst}
theorem xmem_lt (hd : d.ok) {j : Nat} (h : j ∈ xElems d) : j < d.x.len := by
  obtain ⟨a, b, c, h1, h2, h3, rfl⟩ := h; exact hd.x_fits a b c h1 h2 h3
theorem Bmem_lt (hd : d.ok) {j : Nat} (h : j ∈ BElems d) : j < d.B.len := by
  obtain ⟨a, b, c, h1, h2, h3, rfl⟩ := h; exact hd.B_fits a b c h1 h2 h3
end MemLt

end Claims.SsdChunkState
