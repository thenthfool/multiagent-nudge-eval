#!/usr/bin/env bash
# Reproducible build, test, and determinism verification script for continuum-eval.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

export PYTHONHASHSEED=0
export TZ=UTC
export LC_ALL=C
if [[ -z "${SOURCE_DATE_EPOCH:-}" ]]; then
  if git rev-parse --is-inside-work-tree >/dev/null 2>&1 && git log -1 --format=%ct >/dev/null 2>&1; then
    SOURCE_DATE_EPOCH="$(git log -1 --format=%ct)"
  else
    SOURCE_DATE_EPOCH=1735689600
  fi
fi
export SOURCE_DATE_EPOCH

PYTHON_BIN="${PYTHON_BIN:-python3}"

echo "==> [1/5] Environment check"
"$PYTHON_BIN" --version
echo "SOURCE_DATE_EPOCH=$SOURCE_DATE_EPOCH PYTHONHASHSEED=$PYTHONHASHSEED"

echo "==> [2/5] Running unit & integration tests (pytest)"
"$PYTHON_BIN" -m pytest -v

echo "==> [3/5] Verifying byte-for-byte deterministic eval & training gym runs"
TMP_VERIFY="$(mktemp -d)"
trap 'rm -rf "$TMP_VERIFY"' EXIT

"$PYTHON_BIN" scripts/run_cli.py run --curriculum all --seed 42 --json-out "$TMP_VERIFY/eval_1.json" >/dev/null
"$PYTHON_BIN" scripts/run_cli.py run --curriculum all --seed 42 --json-out "$TMP_VERIFY/eval_2.json" >/dev/null
diff -u "$TMP_VERIFY/eval_1.json" "$TMP_VERIFY/eval_2.json"
echo "  OK: continuum-eval run is bit-for-bit deterministic."

"$PYTHON_BIN" scripts/run_cli.py gym-train --mode cpu-cem --rounds 4 --seed 42 --json-out "$TMP_VERIFY/gym_1.json" >/dev/null
"$PYTHON_BIN" scripts/run_cli.py gym-train --mode cpu-cem --rounds 4 --seed 42 --json-out "$TMP_VERIFY/gym_2.json" >/dev/null
diff -u "$TMP_VERIFY/gym_1.json" "$TMP_VERIFY/gym_2.json"
echo "  OK: gym-train --mode cpu-cem is bit-for-bit deterministic."

PYTHONPATH=src "$PYTHON_BIN" -m flock_flow run --suite tests/fixtures/shared_dock_v1.json --out "$TMP_VERIFY/dock_1.json" >/dev/null
PYTHONPATH=src "$PYTHON_BIN" -m flock_flow run --suite tests/fixtures/shared_dock_v1.json --out "$TMP_VERIFY/dock_2.json" >/dev/null
diff -u "$TMP_VERIFY/dock_1.json" "$TMP_VERIFY/dock_2.json"
PYTHONPATH=src "$PYTHON_BIN" -m flock_flow rescore "$TMP_VERIFY/dock_1.json" >/dev/null
echo "  OK: Shared Dock is bit-for-bit deterministic and rescores offline."

echo "==> [4/5] Building deterministic wheel & sdist twice to verify identical SHA-256"
"$PYTHON_BIN" scripts/build_dist.py --out-dir "$TMP_VERIFY/dist_a" --epoch "$SOURCE_DATE_EPOCH" >/dev/null
"$PYTHON_BIN" scripts/build_dist.py --out-dir "$TMP_VERIFY/dist_b" --epoch "$SOURCE_DATE_EPOCH" >/dev/null
diff -u "$TMP_VERIFY/dist_a/SHA256SUMS" "$TMP_VERIFY/dist_b/SHA256SUMS"

rm -rf "$ROOT_DIR/dist"
mkdir -p "$ROOT_DIR/dist"
cp "$TMP_VERIFY/dist_a/"* "$ROOT_DIR/dist/"
echo "  OK: double-build SHA-256 checksums match identically:"
cat "$ROOT_DIR/dist/SHA256SUMS"

echo "==> [5/5] Smoke-testing built wheel inside isolated virtualenv"
"$PYTHON_BIN" -m venv --without-pip "$TMP_VERIFY/smoke_venv"
WHEEL_FILE="$(ls "$ROOT_DIR"/dist/*.whl | head -n 1)"
"$PYTHON_BIN" -m pip --python "$TMP_VERIFY/smoke_venv/bin/python" install --no-deps --no-index "$WHEEL_FILE" >/dev/null
"$TMP_VERIFY/smoke_venv/bin/continuum-eval" --help >/dev/null
"$TMP_VERIFY/smoke_venv/bin/flock-flow" rescore "$TMP_VERIFY/dock_1.json" >/dev/null
"$TMP_VERIFY/smoke_venv/bin/python" -c "import continuum_eval, continuum_eval.gym, continuum_eval.backends, flock_flow; print('  OK: installed wheel imports cleanly.')"

echo "==> Reproducible build PASSED."
