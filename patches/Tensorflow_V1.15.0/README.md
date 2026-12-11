# TensorFlow 1.15.0 补丁发布说明

本文档介绍鲲鹏 TensorFlow 基于官方 TensorFlow `v1.15.0` 的补丁。固定基线为：

```text
590d6eef7e91a6a7392c8ffffb7b58f2e0c8bc6b
```

发布来源记录在 `SOURCE_COMMIT`，补丁校验值记录在 `SHA256SUMS`。

## 补丁系列

| 顺序 | 分组 | 说明 |
| --- | --- | --- |
| 1 | `common` | 公共 Bazel 配置、仓库规则与通用编译修复 |
| 2 | `kdnn` | KDNN 对接、矩阵乘算子分发、权重分块布局、线程切分代价模型、测试与基准 |

支持以下构建组合：

| Profile | 分组 | 用途 |
| --- | --- | --- |
| `common-only` | common | 检查公共改动 |
| `kdnn-core` | common + kdnn | 推荐产品组合 |

请使用 `prepare_source.py` 创建可构建源码，不要仅按顺序手工应用补丁。

```bash
git clone -b master_for_poc_261230 https://gitcode.com/boostkit/tensorflow.git kunpeng-tensorflow
cd kunpeng-tensorflow
git remote add tensorflow-upstream https://github.com/tensorflow/tensorflow.git
git fetch tensorflow-upstream refs/tags/v1.15.0:refs/tags/v1.15.0

python3 patches/Tensorflow_V1.15.0/prepare_source.py \
  --feature-set kdnn-core \
  --output-dir ../tensorflow-kdnn-core
```

切换 `--feature-set` 即可创建其他组合。

## 特性依赖

`kdnn` 分组只包含 TensorFlow 侧的适配层与算子分发，不含 KDNN 库本身。构建前需要获取 KDNN 3.3.0，并把头文件与静态库放到指定位置：

```text
third_party/KDNN/include/        # KDNN 头文件
third_party/KDNN/src/libkdnn.a   # KDNN 静态库
```

编译时通过 `--define=enable_kdnn=true` 开启 KDNN 路径。

## 完整性检查

```bash
cd patches/Tensorflow_V1.15.0
sha256sum -c SHA256SUMS
```

`prepare_source.py` 用于创建完整源码，`manifest.json` 和 `patch_manager.py` 用于维护和验证补丁。`feature/` 下的文件是生成物，不应手工修改。
