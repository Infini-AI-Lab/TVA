#!/bin/bash
# Regenerate every committed claim's spec (claims/, claims-false/) and compare with its Claim.lean and
# translate.json; build the claims of a few small examples (and, with GPU=<n>, run their GPU tests); check
# the construct tests. Usage: spec/check.sh [GPU=1]. The full Lean build of every claim is translate/gate.py's.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PY=${PY:-$HERE/../.venv/bin/python}
LEAN_DIR=$HERE/../lean
TMP=$(mktemp -d)
fail=0
# every committed claim folder is the tool's output (`tva-spec folder`), byte for byte
n=0
for sp in "$HERE"/../claims/*/spec.tvs "$HERE"/../claims-false/*/spec.tvs; do
  d=$(dirname "$sp"); k=$(basename "$(dirname "$d")")/$(basename "$d"); mkdir -p "$TMP/$k"
  cp "$sp" "$d/claim.json" "$TMP/$k/"; [ -d "$d/source" ] && cp -r "$d/source" "$TMP/$k/"
  if ! (cd "$HERE" && $PY -m tvaspec folder "$TMP/$k" 2> "$TMP/$k/err.txt"); then
    echo "FAIL $k: generate"; head -3 "$TMP/$k/err.txt"; fail=1; continue
  fi
  n=$((n+1))
  for f in Claim.lean translate.json README.md claim.json; do
    cmp -s "$TMP/$k/$f" "$d/$f" || { echo "FAIL $k: $f is not the tool's output"; fail=1; }
  done
done
echo "ok   $n committed claim folders regenerate (claims/, claims-false/: Claim.lean, translate.json, README.md, claim.json)"
# the small examples: their claims build, and the kernels meet the specs on the GPU
for k in ${EXAMPLES:-vec_add_f32 softmax_f32 matmul_f16 rejection_greedy_i32 vocab_embedding_bf16}; do
  d=$HERE/../claims/$k
  if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$d/Claim.lean" 2>&1) && [ -z "$out" ]; then
    echo "ok   $k: Claim.lean builds"
  else
    echo "FAIL $k: Claim.lean"; echo "$out" | head -20; fail=1
  fi
  if [ -n "${GPU:-}" ]; then
    if (cd "$HERE" && CUDA_VISIBLE_DEVICES=$GPU $PY -m tvaspec test "$d/spec.tvs" 2>&1 | grep -v "^tensor(\|^The maximum" | tail -1 | grep -q "^PASS"); then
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
# `witness <instance> unfold { tensor = value, ... }`: the witness memory built from given values, a family's table and members
(cd "$HERE" && $PY -m tvaspec lean tests/witness_values/spec.tvs -o tests/witness_values/Claim.lean)
if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$HERE/tests/witness_values/Claim.lean" 2>&1) && [ -z "$out" ]; then
  echo "ok   witness values: claim_satisfiable at a memory of given values, a family's table (tests/witness_values)"
else
  echo "FAIL witness values: tests/witness_values"; echo "$out" | head -20; fail=1
fi
# `witness <instance> unfold { ... }` of an `assume` about a sum under a square root: each range sum written out term by term
(cd "$HERE" && $PY -m tvaspec lean tests/witness_sum/spec.tvs -o tests/witness_sum/Claim.lean)
if out=$(cd "$LEAN_DIR" && flock /var/tmp/tva-lake.lock lake env lean "$HERE/tests/witness_sum/Claim.lean" 2>&1) && [ -z "$out" ]; then
  echo "ok   witness sum: claim_satisfiable of a spread over a small range, sums written out (tests/witness_sum)"
else
  echo "FAIL witness sum: tests/witness_sum"; echo "$out" | head -20; fail=1
fi
if (cd "$HERE" && $PY -I tests/test_eval.py > "$TMP/eval.txt"); then
  echo "ok   constructs: $(tail -1 "$TMP/eval.txt")"
else
  echo "FAIL constructs: evaluation"; grep FAIL "$TMP/eval.txt"; fail=1
fi
rm -rf "$TMP"
exit $fail
