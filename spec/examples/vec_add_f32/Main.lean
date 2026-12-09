/-! **The spec's claim is proved**: the oracle proof of the hand-written claim
(`claims/vec_add_f32/oracle/Proof.lean`, `Claims.VecAdd.main`) carries over through the
equivalence `claim_iff`. -/

theorem Spec.VecAdd.main : Spec.VecAdd.claim.Holds :=
  Spec.VecAdd.claim_iff.2 Claims.VecAdd.main

#print axioms Spec.VecAdd.main
