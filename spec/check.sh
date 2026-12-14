#!/bin/bash
# Regenerate every example's Claim.lean, build it, re-check the equivalence proofs, and (with
# GPU=<n>) run the GPU tests. Usage: spec/check.sh [GPU=1]
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../.venv/bin/python}
LEAN_DIR=$HERE/../lean
TMP=$(mktemp -d)
fail=0
for d in "$HERE"/examples/*/; do
  k=$(basename "$d")
  [ -f "$d/spec.tvs" ] || continue
  (cd "$HERE" && $PY -m tvaspec lean "examples/$k/spec.tvs" -o "examples/$k/Claim.lean") || { echo "FAIL $k: generate"; fail=1; continue; }
  if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$d/Claim.lean" 2>&1) && [ -z "$out" ]; then
    echo "ok   $k: Claim.lean builds"
  else
    echo "FAIL $k: Claim.lean"; echo "$out" | head -20; fail=1
  fi
  if [ -f "$d/EquivProof.lean" ]; then
    python3 "$HERE/equiv/assemble.py" "$HERE/../claims/$k/Claim.lean" "$d/Claim.lean" \
      "$HERE/equiv/Common.lean" "$d/EquivProof.lean" -o "$TMP/Equiv_$k.lean"
    echo "#print axioms Spec.${k}" > /dev/null
    if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$TMP/Equiv_$k.lean" 2>&1) && [ -z "$out" ]; then
      echo "ok   $k: equivalent to claims/$k/Claim.lean"
    else
      echo "FAIL $k: equivalence"; echo "$out" | head -20; fail=1
    fi
  fi
  if [ -f "$d/Main.lean" ]; then
    python3 "$HERE/equiv/assemble.py" "$HERE/../claims/$k/Claim.lean" "$d/Claim.lean" \
      "$HERE/equiv/Common.lean" "$HERE/../claims/$k/oracle/Proof.lean" "$d/EquivProof.lean" \
      "$d/Main.lean" -o "$TMP/Main_$k.lean"
    out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$TMP/Main_$k.lean" 2>&1)
    if echo "$out" | grep -q "depends on axioms: \[propext, Classical.choice, Quot.sound\]" && \
       [ "$(echo "$out" | wc -l)" = 1 ]; then
      echo "ok   $k: the spec's claim is proved (oracle proof + equivalence)"
    else
      echo "FAIL $k: proof"; echo "$out" | head -20; fail=1
    fi
  fi
  if [ -n "${GPU:-}" ]; then
    if (cd "$HERE" && CUDA_VISIBLE_DEVICES=$GPU $PY -m tvaspec test "examples/$k/spec.tvs" 2>&1 | grep -v "^tensor(\|^The maximum" | tail -1 | grep -q "^PASS"); then
      echo "ok   $k: GPU test"
    else
      echo "FAIL $k: GPU test"; fail=1
    fi
  fi
done
# the meaning of each construct: Lean (by rfl) and the test's evaluation
(cd "$HERE" && $PY -m tvaspec lean tests/constructs/spec.tvs -o tests/constructs/Claim.lean)
cat "$HERE/tests/constructs/Claim.lean" "$HERE/tests/constructs/Meaning.lean" > "$TMP/Constructs.lean"
if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$TMP/Constructs.lean" 2>&1) && [ -z "$out" ]; then
  echo "ok   constructs: Lean meaning (tests/constructs/Meaning.lean)"
else
  echo "FAIL constructs: Lean meaning"; echo "$out" | head -20; fail=1
fi
# the instance proofs of the generated conditions (a double, f32(p), an upyint, a family, ...)
(cd "$HERE" && $PY -m tvaspec lean tests/instances/spec.tvs -o tests/instances/Claim.lean)
if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$HERE/tests/instances/Claim.lean" 2>&1) && [ -z "$out" ]; then
  echo "ok   instances: the generated instance proofs (tests/instances)"
else
  echo "FAIL instances: instance proofs"; echo "$out" | head -20; fail=1
fi
# the same spec with the many-signatures form: the dispatcher unfolded first, one `<dispatcher>_eq_gen_<sig>` lemma per signature
(cd "$HERE" && TVASPEC_MANY_SIGNATURES=0 $PY -m tvaspec lean tests/instances/spec.tvs -o "$TMP/ManyInstances.lean")
if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$TMP/ManyInstances.lean" 2>&1) && [ -z "$out" ]; then
  echo "ok   instances (many signatures): dispatcher unfolded first, per-signature lemmas"
else
  echo "FAIL instances (many signatures)"; echo "$out" | head -20; fail=1
fi
# a `tdesc` of a dtype-param tensor, `translate ttir` per signature, and `witness` (claim_satisfiable of a spec with assume)
(cd "$HERE" && $PY -m tvaspec lean tests/witness/spec.tvs -o tests/witness/Claim.lean)
if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$HERE/tests/witness/Claim.lean" 2>&1) && [ -z "$out" ]; then
  echo "ok   witness: tdesc of a dtype-param tensor, claim_satisfiable by witness (tests/witness)"
else
  echo "FAIL witness: tests/witness"; echo "$out" | head -20; fail=1
fi
if (cd "$HERE" && $PY -I tests/test_eval.py > "$TMP/eval.txt"); then
  echo "ok   constructs: $(tail -1 "$TMP/eval.txt")"
else
  echo "FAIL constructs: evaluation"; grep FAIL "$TMP/eval.txt"; fail=1
fi
rm -rf "$TMP"
exit $fail
