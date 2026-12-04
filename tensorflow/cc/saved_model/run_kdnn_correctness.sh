#!/usr/bin/env bash
# Functional correctness gate for the KDNN matmul integration.
#
# Drives the REAL inference path (LoadSavedModel -> MatMul/_FusedMatMul/
# BatchMatMul -> kdnnGemm, with the per-OpKernel blocked-layout prepack cache
# when TF_KDNN_BLOCKING_LAYOUT=1) and compares each mode against the Eigen
# reference:
#     1. Eigen  (TF_DISABLE_KDNN=1)                  -> golden
#     2. KDNN (default ISA: SVE)                     -> must match golden
#     3. KDNN + blocking-layout (SVE)                -> must match golden
#     4. KDNN + blocking-layout + NEON               -> must match golden
# Rounds 2-4 pass --require-kdnn, so a binary built WITHOUT
# --define=enable_kdnn=true exits 3 instead of silently re-running Eigen and
# making the gate print ALL PASS without testing anything. Each run also prints
# "kdnn_built=<0|1> kdnn_enabled=<0|1>" for the log.
# Exits non-zero if any KDNN mode diverges from the Eigen reference.
#
# usage:  run_kdnn_correctness.sh <saved_model_dir> [extra kdnn_func_test flags]
# build first:  bazel build //tensorflow/cc/saved_model:kdnn_func_test
set -uo pipefail

MODEL="${1:?usage: $0 <saved_model_dir> [extra flags]}"; shift || true

# tensorflow root = this script's dir / ../../.. (tensorflow/cc/saved_model -> root)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${TF_DEV:=$(cd "$HERE/../../.." && pwd)}"
BIN="${KDNN_FUNC_TEST:-$TF_DEV/bazel-bin/tensorflow/cc/saved_model/kdnn_func_test}"

[ -x "$BIN" ] || { echo "ERROR: kdnn_func_test not built at $BIN"; \
  echo "  build: bazel build --define=enable_kdnn=true //tensorflow/cc/saved_model:kdnn_func_test"; exit 2; }
[ -e "$MODEL/saved_model.pb" ] || { echo "ERROR: no saved_model.pb under $MODEL"; \
  echo "  generate the const-weight test model (needs the build's TF venv) with:"; \
  echo "    python $HERE/export_constw_model.py $MODEL"; exit 2; }

REF="$(mktemp /tmp/kdnn_ref.XXXXXX.bin)"; trap 'rm -f "$REF"' EXIT
rc=0
echo "==== model: $MODEL ===="
echo "### 1) Eigen reference (golden)"
env -u KDNN_FORCE_NEON -u TF_KDNN_BLOCKING_LAYOUT TF_DISABLE_KDNN=1 \
    "$BIN" "$MODEL" "$REF" --save "$@" || { echo "reference run failed"; exit 1; }
echo "### 2) KDNN default ISA (SVE) vs Eigen"
env -u KDNN_FORCE_NEON -u TF_DISABLE_KDNN -u TF_KDNN_BLOCKING_LAYOUT \
    "$BIN" "$MODEL" "$REF" --require-kdnn "$@" || rc=1
echo "### 3) KDNN + blocking-layout (SVE) vs Eigen"
env -u KDNN_FORCE_NEON -u TF_DISABLE_KDNN TF_KDNN_BLOCKING_LAYOUT=1 \
    "$BIN" "$MODEL" "$REF" --require-kdnn "$@" || rc=1
echo "### 4) KDNN + blocking-layout + NEON vs Eigen"
env -u TF_DISABLE_KDNN KDNN_FORCE_NEON=1 TF_KDNN_BLOCKING_LAYOUT=1 \
    "$BIN" "$MODEL" "$REF" --require-kdnn "$@" || rc=1
echo "=========================================="
if [ $rc -eq 0 ]; then echo "RESULT: ALL PASS  (KDNN SVE/NEON and prepack match Eigen)"; else
  echo "RESULT: FAIL  (a KDNN mode diverges from Eigen, or --require-kdnn refused to run)"; fi
exit $rc
