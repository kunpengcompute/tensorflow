# TensorFlow 1.15.0 Patch Release Notes

This document describes the Kunpeng TensorFlow patch set based on the official TensorFlow `v1.15.0`. The fixed baseline is:

```text
590d6eef7e91a6a7392c8ffffb7b58f2e0c8bc6b
```

The published source revision is recorded in `SOURCE_COMMIT`, and patch checksums in `SHA256SUMS`.

## Patch Series

| Order | Group | Description |
| --- | --- | --- |
| 1 | `common` | Shared Bazel configuration, repository rules and general build fixes |
| 2 | `kdnn` | KDNN integration, matrix multiplication dispatch, blocked weight layout, GEMM cost model, tests and benchmarks |

Supported build combinations:

| Profile | Groups | Purpose |
| --- | --- | --- |
| `common-only` | common | Review the shared changes |
| `kdnn-core` | common + kdnn | Recommended product combination |

Use `prepare_source.py` to create buildable sources. Do not apply the patches manually in order.

```bash
git clone -b master_for_poc_261230 https://gitcode.com/boostkit/tensorflow.git kunpeng-tensorflow
cd kunpeng-tensorflow
git remote add tensorflow-upstream https://github.com/tensorflow/tensorflow.git
git fetch tensorflow-upstream refs/tags/v1.15.0:refs/tags/v1.15.0

python3 patches/Tensorflow_V1.15.0/prepare_source.py \
  --feature-set kdnn-core \
  --output-dir ../tensorflow-kdnn-core
```

Change `--feature-set` to create another combination.

## Feature Dependency

The `kdnn` group contains only the TensorFlow side adapter and operator dispatch, not the KDNN library. Obtain KDNN 3.3.0 and place its headers and static library as follows:

```text
third_party/KDNN/include/        # KDNN headers
third_party/KDNN/src/libkdnn.a   # KDNN static library
```

Enable the KDNN path with `--define=enable_kdnn=true`.

## Integrity Check

```bash
cd patches/Tensorflow_V1.15.0
sha256sum -c SHA256SUMS
```

`prepare_source.py` materializes the full source tree, while `manifest.json` and `patch_manager.py` maintain and verify the patches. The files under `feature/` are generated and must not be edited by hand.
