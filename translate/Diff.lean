import TVA

/-! `#tva_diff a b`: the first place two programs differ. `a` and `b` are closed terms of one type (in practice
`fun (args…) (ctx : Ctx) => (k args…).body ctx` for two models of a kernel). Both are reduced to weak head normal
form side by side; a constructor of `Prog` (or an `ite`, a pair, a site) is compared argument by argument,
continuations under a common fresh variable, and the first pair of arguments that is not definitionally equal is
drilled into until the heads differ. The report is the path of constructors taken and the two differing terms. -/

open Lean Meta Elab Command

namespace TVATrans

def trunc (s : String) (n : Nat := 900) : String :=
  if s.length ≤ n then s else (s.take n).toString ++ " …"

/-- Heads whose arguments are compared one by one (the structure of a program); any other head is compared
whole. -/
def structural (n : Name) : Bool :=
  n.getPrefix == `TVA.Prog || n.getPrefix == `TVA.Site || n.getPrefix == `TVA.PlatQ ||
    n == ``ite || n == ``dite || n == ``Prod.mk || n == ``Sum.inl || n == ``Sum.inr || n == ``TVA.Kernel.mk ||
    n == ``Option.some

partial def firstDiff (a b : Expr) (path : Array String) (fuel : Nat) : MetaM (Option String) := do
  if fuel == 0 then return some s!"(gave up at depth {path.size})"
  let a ← whnf a
  let b ← whnf b
  if a.isLambda && b.isLambda then
    return ← withLocalDecl a.bindingName! a.bindingInfo! a.bindingDomain! fun x =>
      firstDiff (a.bindingBody!.instantiate1 x) (b.bindingBody!.instantiate1 x) path (fuel - 1)
  let fa := a.getAppFn
  let fb := b.getAppFn
  let as := a.getAppArgs
  let bs := b.getAppArgs
  let report : MetaM (Option String) := do
    let pa ← ppExpr a
    let pb ← ppExpr b
    return some s!"after {path.toList}:\n  hand: {trunc (toString pa)}\n  gen:  {trunc (toString pb)}"
  match fa, fb with
  | .const na _, .const nb _ =>
    if na != nb || as.size != bs.size then
      if ← isDefEq a b then return none
      return ← report
    for i in [:as.size] do
      let x := as[i]!
      let y := bs[i]!
      if x.isLambda && y.isLambda then
        if let some r ← firstDiff x y (path.push s!"{na.getString!}") (fuel - 1) then return some r
        continue
      if ← (withTheReader Core.Context (fun c => { c with maxHeartbeats := 1000000 * 1000 }) (isDefEq x y)
            <|> pure false) then continue
      if let some r ← firstDiff x y (path.push s!"{na.getString!}.{i}") (fuel - 1) then return some r
    return none
  | _, _ =>
    if ← isDefEq a b then return none
    report

elab "#tva_diff " a:term:max b:term:max : command => liftTermElabM do
  let a ← Term.elabTerm a none
  let b ← Term.elabTerm b none
  Term.synthesizeSyntheticMVarsNoPostponing
  let a ← instantiateMVars a
  let b ← instantiateMVars b
  match ← firstDiff a b #[] 100000 with
  | none => logInfo "tva_diff: no difference"
  | some r => logInfo m!"tva_diff: {r}"

end TVATrans
