import Proof.ProgA
import Proof.ProgB
import Proof.ProgC

/-!
# One program of the launch

The three signatures the claim covers (`ProgA`: custom mask with a window, `ProgB`: custom mask without,
`ProgC`: extend batch) each have their walk; `safe_program` picks the one the instance's `cm`
and `sw` select.
-/

namespace Claims.ExtendAttn

open TVA

/-- **One program** of the launch is safe from `init`: it reads inputs only, writes its tile of
`o_extend`, and ends with `Q`. -/
theorem safe_program {P : Platform} (hP : Device P) {d : Inst} (hd : d.ok) {init : Mem}
    (hpre : Pre d init) (i : Fin (launch d).size) :
    Safe ((launch d).env P) (Rf d) (Wf d init i) (fun _ m => Q d init i m) init
      ((model d).body ((launch d).ctx i)) := by
  by_cases hc : d.cm = true
  · by_cases hsw : 0 < d.sw
    · exact safe_program_A hP hd hpre i.isLt hc hsw
    · exact safe_program_B hP hd hpre i.isLt hc hsw
  · exact safe_program_C hP hd hpre i.isLt (by simpa using hc)

end Claims.ExtendAttn
