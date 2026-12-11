# Installation Guide

This document describes how to build Kunpeng TensorFlow V1.15.0 with the KDNN features from the patch repository: prepare the build environment, generate the source tree, place the KDNN dependency, build the wheel, and confirm the features after installation. Python 3.7, Bazel 0.26.1 and the KDNN 3.3.0 headers and static library are required before you start.

## Build Environment

| Item | Requirement |
| --- | --- |
| Operating system | openEuler 24.03 LTS SP3, AArch64 |
| Compiler | GCC 12.3.1 |
| Build tool | Bazel 0.26.1 |
| Python | 3.7 |

The Bazel version follows the TensorFlow 1.15 install script, see `tensorflow/tools/ci_build/install/install_bazel.sh`.

The build fetches external repositories. Without internet access, prepare local copies and point `--distdir` and `--repository_cache` at them.

`io_bazel_rules_docker` is declared by the toolchain as a repository rule and fetched remotely. In an offline environment, keep a local copy and pass `--override_repository=io_bazel_rules_docker=<local path>`.

## Get the Source

```bash
git clone -b master_for_poc_261230 https://gitcode.com/boostkit/tensorflow.git kunpeng-tensorflow
cd kunpeng-tensorflow

git remote add tensorflow-upstream https://github.com/tensorflow/tensorflow.git
git fetch tensorflow-upstream refs/tags/v1.15.0:refs/tags/v1.15.0

python3 patches/Tensorflow_V1.15.0/prepare_source.py \
  --feature-set kdnn-core \
  --output-dir ../tensorflow-kdnn-core
```

| `--feature-set` | Patches |
| --- | --- |
| `common-only` | Shared build adaptation only |
| `kdnn-core` | Shared build adaptation and KDNN features |

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> Do not apply the files under `feature/` manually. Part of the content is generated per feature combination, and manual application misses it.

## Prepare KDNN

KDNN is not part of the TensorFlow source tree. Obtain version 3.3.0 and place its headers and static library as follows.

```bash
cd ../tensorflow-kdnn-core
mkdir -p third_party/KDNN/include third_party/KDNN/src
cp -r <kdnn_root>/include/. third_party/KDNN/include/
cp <kdnn_root>/lib/libkdnn.a third_party/KDNN/src/
```

```text
third_party/KDNN/
├── BUILD
├── build_defs.bzl
├── kdnn_adapter.h
├── kdnn_layout_adapter.h
├── kdnn_prepack_build.h
├── kdnn_prepack_config.h
├── kdnn_prepack_contract.h
├── kdnn_tensor_descriptor.h
├── kdnn_threadpool.h
├── kdnn_types_adapter.h
├── kdnn_weights_cache.h
├── include/            # KDNN headers from the package
└── src/
    └── libkdnn.a       # KDNN static library from the package
```

`include` and `src` are local dependencies and are not tracked by version control.

## Build

TensorFlow 1.15 records the Python paths only through `configure`, so the build runs in three steps.

1. Generate the build configuration.

   ```bash
   export PYTHON_BIN_PATH="$(command -v python3.7)"
   export PYTHON_LIB_PATH="$("${PYTHON_BIN_PATH}" -c 'import site; print(site.getsitepackages()[0])')"

   yes "" | TF_NEED_CUDA=0 TF_NEED_ROCM=0 TF_ENABLE_XLA=0 TF_CONFIGURE_IOS=0 \
     CC_OPT_FLAGS="-march=armv8.5-a+fp+simd+bf16+sve" ./configure
   ```

2. Build. `--define=enable_kdnn=true` enables KDNN; without it the library contains no KDNN path.

   ```bash
   bazel build \
     --config=opt \
     --copt=-flax-vector-conversions \
     --host_copt=-flax-vector-conversions \
     --define=enable_kdnn=true \
     //tensorflow/tools/pip_package:build_pip_package
   ```

   > ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
   > With a self-built Bazel, or with GCC 12 and later, the build may fail on Java toolchain selection or on missing headers. Add `--host_javabase=@local_jdk//:jdk` and `--cxxopt=-include --cxxopt=limits` in that case.

3. Build the wheel. The artifact is written to `dist/`.

   ```bash
   mkdir -p dist
   ./bazel-bin/tensorflow/tools/pip_package/build_pip_package ./dist
   ```

   The file is named like `tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl`.

## Verify

```bash
python3.7 -m pip install --no-deps --force-reinstall dist/tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl

python3.7 - <<'EOF'
import numpy as np
import tensorflow as tf

a = tf.constant(np.random.rand(64, 4096).astype(np.float32))
b = tf.constant(np.random.rand(4096, 256).astype(np.float32))
with tf.Session() as sess:
    out = sess.run(tf.matmul(a, b))
print(out.shape, out.dtype)
EOF
```

A `(64, 256)` float32 result means the installation works.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> The numpy version at run time must match the Python environment used to build the wheel, otherwise the import fails with a bfloat16 error. Add `--no-deps` when the dependencies are already installed.

To confirm the KDNN path, enable blocked layout with logging:

```bash
TF_KDNN_BLOCKING_LAYOUT=1 TF_CPP_VMODULE=kdnn_weights_cache=1 python3.7 - <<'EOF'
import numpy as np
import tensorflow as tf

a = tf.constant(np.random.rand(64, 4096).astype(np.float32))
b = tf.constant(np.random.rand(4096, 256).astype(np.float32))
with tf.Session() as sess:
    sess.run(tf.matmul(a, b))
EOF
```

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> Set `TF_DISABLE_KDNN=1` to send every operator back to the native implementation.

## Revision History

| Document Version | Release Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | First release. |
