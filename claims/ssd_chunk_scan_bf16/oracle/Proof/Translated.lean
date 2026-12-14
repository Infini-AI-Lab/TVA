import Proof.Defs

/-!
# The `translated` condition

`Inst.ok.translated` (the translation's range assumptions at the launch's signature) is not a
restriction beyond the other conditions: the assumptions of the eight signatures
`gen__chunk_scan_fwd_kernel_{none,some}_{16,32,64,128}` are all `True`, and the dispatcher rejects
only a block size outside `{16, 32, 64, 128}` or a mismatch of the three optional arguments, none of
which a launch with `BSD_const` has. So `translated` follows from `BSD_const`: it excludes no launch.
-/

namespace Claims.SsdChunkScan.Pf

open TVA

/-- The translation's range assumptions hold at every launch whose `BLOCK_SIZE_DSTATE` is one of the
four block sizes (`Inst.ok.BSD_const`): `translated` is implied by the other `Inst.ok` conditions. -/
theorem translated_of_BSD (d : Inst)
    (hb : d.BSD = 16 ∨ d.BSD = 32 ∨ d.BSD = 64 ∨ d.BSD = 128) : modelOk d := by
  unfold modelOk
  rcases hb with hb | hb | hb | hb <;> by_cases hI : d.hasInit = true <;>
    simp [hI, hb, Translated.Claims.SsdChunkScan._chunk_scan_fwd_kernel_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_16_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_32_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_64_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_some_128_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_16_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_32_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_64_ok,
      Translated.Claims.SsdChunkScan.gen__chunk_scan_fwd_kernel_none_128_ok]

end Claims.SsdChunkScan.Pf
