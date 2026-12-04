#!/usr/bin/env bash
# Build kdnn_func_test as a STANDALONE g++ binary that links the built
# libtensorflow_cc.so + libtensorflow_framework.so (the same build tree that
# produced the wheel) -- no bazel needed to compile the test itself, and KDNN
# is compiled into the framework from source, so the binary dispatches to KDNN
# at runtime (TF_DISABLE_KDNN / KDNN_FORCE_NEON / TF_KDNN_BLOCKING_LAYOUT
# select the mode).
#
# IMPORTANT: linking libtensorflow_framework.so ALONE is NOT enough -- it exports
# LoadSavedModel / the Session interface but NOT the op kernels (MatMul) or
# DirectSession (those live in libtensorflow_cc.so, or are hidden inside the
# Python _pywrap_tensorflow_internal.so). So we link BOTH cc + framework, by FULL
# PATH (not -l...), because the unversioned libNAME.so symlink that `-l` needs is
# only produced when you build the //tensorflow:libNAME.so target explicitly --
# the .so.1 / .so.1.15 real files always exist and link fine (SONAME embedded).
#
# One-time prereq (same flags as the wheel build; --define=enable_kdnn=true bakes
# KDNN into the libs):
#   cd <tensorflow root>
#   bazel build --define=enable_kdnn=true \
#     --cxxopt=-include --cxxopt=limits --cxxopt=-include --cxxopt=cstdint \
#     --host_cxxopt=-include --host_cxxopt=limits --host_cxxopt=-include --host_cxxopt=cstdint \
#     //tensorflow:libtensorflow_cc.so //tensorflow:libtensorflow_framework.so //tensorflow:install_headers
#
# usage: build_standalone_infer_test.sh [out_binary]   (default: /tmp/kdnn_infer_test)
# then:  KDNN_FUNC_TEST=<out_binary> bash run_kdnn_correctness.sh <saved_model_dir>
#        (the binary has an rpath to the libs, so no LD_LIBRARY_PATH needed)
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TF_DEV="$(cd "$HERE/../../.." && pwd)"
OUT="${1:-/tmp/kdnn_infer_test}"
INC="$TF_DEV/bazel-bin/tensorflow/include"
LIBDIR="$TF_DEV/bazel-bin/tensorflow"

[ -f "$INC/tensorflow/cc/saved_model/loader.h" ] || {
  echo "ERROR: install_headers not built ($INC missing)."; echo "  run the one-time bazel prereq (see top of this script)."; exit 2; }

# pick a real .so file (prefer unversioned, fall back to .so.1 / .so.1.15)
pick() { ls "$LIBDIR"/lib"$1".so* 2>/dev/null | grep -vE '\.params$' | head -1; }
CCSO="$(pick tensorflow_cc)"; FWSO="$(pick tensorflow_framework)"
[ -n "$CCSO" ] && [ -n "$FWSO" ] || {
  echo "ERROR: libtensorflow_cc.so / libtensorflow_framework.so not found in $LIBDIR"
  echo "  run the one-time bazel prereq (see top of this script)."; exit 2; }
echo "linking: $(basename "$CCSO") + $(basename "$FWSO")"

# ABI must match the framework build (this build uses the new libstdc++ ABI).
g++ -std=c++14 -O2 -D_GLIBCXX_USE_CXX11_ABI=1 -include limits -include cstdint \
  -I "$INC" -I "$INC/src" \
  "$HERE/kdnn_func_test.cc" \
  "$CCSO" "$FWSO" \
  -Wl,-rpath,"$LIBDIR" \
  -o "$OUT" || { echo "ERROR: g++ failed, $OUT was not produced"; exit 1; }

[ -x "$OUT" ] || { echo "ERROR: g++ returned success but $OUT is missing"; exit 1; }

echo "built: $OUT"
echo "run e.g.:  KDNN_FUNC_TEST=$OUT bash $HERE/run_kdnn_correctness.sh <saved_model_dir>"
