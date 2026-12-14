import Proof.BodyBf16
import Proof.BodyFp8
import Proof.BodyFp8in

/-!
# `kv_cache_write_bf16`: the model's program is `Safe` for every covered dtype pair

The three dtype-specific `Safe` proofs, dispatched on the instance's dtypes (`dtypes`).
-/

namespace Claims.KvCacheWrite

open TVA

/-- Program `i` is `Safe` for every covered dtype pair, with footprints `R d`, `W d init i` and post-condition
`Q d init i`. -/
theorem safe_body {d : Inst} (hd : d.ok) {init : Mem} (hpre : Pre d init) (E : Env)
    (hdivT : Device.DivTotal E.P .binary32)
    (hdivF : Device.DivFull E.P)
    (hcvtT : Device.CvtTotal E.P .binary32 .e4m3)
    (hcvtS : Device.CvtSatF32E4m3 E.P)
    (i : Fin (launch d).size) :
    Safe E (R d) (W d init (i : Nat)) (fun _ m => Q d init (i : Nat) m) init
      ((model d).body ((launch d).ctx i)) := by
  rcases hd.dtypes with ⟨hk, hc⟩ | ⟨hk, hc⟩ | ⟨hk, hc⟩
  · exact safe_bf16 hd hpre E i hk hc
  · exact safe_fp8 hd hpre E hdivT hdivF hcvtT hcvtS i hk hc
  · exact safe_fp8in hd hpre E i hk hc

end Claims.KvCacheWrite
