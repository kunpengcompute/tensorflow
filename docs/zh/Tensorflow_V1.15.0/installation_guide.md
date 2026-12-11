# 安装指南

本文档说明如何从补丁仓构建带 KDNN 特性的鲲鹏 TensorFlow V1.15.0：准备构建环境、生成源码树、放置 KDNN 依赖、编译出 wheel 包，并在安装后确认特性生效。构建前需要 Python 3.7、Bazel 0.26.1，以及 KDNN 3.3.0 的头文件和静态库。

## 准备构建环境

构建环境要求如下。

| 项目 | 要求 |
| --- | --- |
| 操作系统 | openEuler 24.03 LTS SP3，AArch64 |
| 编译器 | GCC 12.3.1 |
| 构建工具 | Bazel 0.26.1 |
| Python | 3.7 |

Bazel 版本以 TensorFlow 1.15 自带的安装脚本为准，见源码中的 `tensorflow/tools/ci_build/install/install_bazel.sh`。

构建过程需要访问外部仓库。无法访问外网时，提前准备本地副本，并在构建时用 `--distdir`、`--repository_cache` 指向本地目录。

其中 `io_bazel_rules_docker` 由工具链以仓库规则的方式定义，Bazel 会直接去远端拉取。离线环境可预置一份副本，构建时通过 `--override_repository=io_bazel_rules_docker=<本地路径>` 指定。

## 准备源码

从发布仓克隆，并用 `prepare_source.py` 生成待构建的源码树。

```bash
git clone -b master_for_poc_261230 https://gitcode.com/boostkit/tensorflow.git kunpeng-tensorflow
cd kunpeng-tensorflow

git remote add tensorflow-upstream https://github.com/tensorflow/tensorflow.git
git fetch tensorflow-upstream refs/tags/v1.15.0:refs/tags/v1.15.0

python3 patches/Tensorflow_V1.15.0/prepare_source.py \
  --feature-set kdnn-core \
  --output-dir ../tensorflow-kdnn-core
```

`--feature-set` 取值与含义如下。

| 取值 | 包含的补丁 |
| --- | --- |
| `common-only` | 仅公共构建适配 |
| `kdnn-core` | 公共构建适配与 KDNN 特性 |

> ![icon note](public_sys-resources/icon-note.gif) **说明：**
> 不要按顺序手工应用 `feature/` 下的补丁文件。部分文件由脚本按特性组合生成，手工应用会缺失这部分内容。

## 准备特性依赖

KDNN 不在 TensorFlow 源码树中，需要单独获取版本 3.3.0 的安装包，解压后将头文件和静态库放到指定位置。

```bash
cd ../tensorflow-kdnn-core
mkdir -p third_party/KDNN/include third_party/KDNN/src
cp -r <KDNN解压目录>/include/. third_party/KDNN/include/
cp <KDNN解压目录>/lib/libkdnn.a third_party/KDNN/src/
```

放置完成后的目录结构如下。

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
├── include/            # KDNN 头文件，来自安装包
└── src/
    └── libkdnn.a       # KDNN 静态库，来自安装包
```

`include` 与 `src` 两个目录不在版本管理范围内，属于本地依赖，不要提交。

## 构建

TensorFlow 1.15 的 Python 路径只能由配置步骤写入，因此构建按以下三步执行。

1. 生成构建配置。

   ```bash
   export PYTHON_BIN_PATH="$(command -v python3.7)"
   export PYTHON_LIB_PATH="$("${PYTHON_BIN_PATH}" -c 'import site; print(site.getsitepackages()[0])')"

   yes "" | TF_NEED_CUDA=0 TF_NEED_ROCM=0 TF_ENABLE_XLA=0 TF_CONFIGURE_IOS=0 \
     CC_OPT_FLAGS="-march=armv8.5-a+fp+simd+bf16+sve" ./configure
   ```

2. 编译。`--define=enable_kdnn=true` 是开启 KDNN 的开关，不加该参数时编出的库不包含 KDNN 路径，运行时也不会加载 KDNN。

   ```bash
   bazel build \
     --config=opt \
     --copt=-flax-vector-conversions \
     --host_copt=-flax-vector-conversions \
     --define=enable_kdnn=true \
     //tensorflow/tools/pip_package:build_pip_package
   ```

   > ![icon note](public_sys-resources/icon-note.gif) **说明：**
   > 使用自编译的 Bazel，或使用 GCC 12 及以上版本时，构建可能因 Java 工具链选择失败或缺少头文件报错，需要补充两个参数：`--host_javabase=@local_jdk//:jdk` 和 `--cxxopt=-include --cxxopt=limits`。

3. 生成 wheel 包，产物位于 `dist/` 目录。

   ```bash
   mkdir -p dist
   ./bazel-bin/tensorflow/tools/pip_package/build_pip_package ./dist
   ```

   文件名形如 `tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl`。

## 验证安装

安装 wheel 包并确认算子可正常执行。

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

输出形状为 `(64, 256)`、类型为 `float32` 即说明安装正常。

> ![icon note](public_sys-resources/icon-note.gif) **说明：**
> 运行环境的 numpy 版本要与编译 wheel 时的 Python 环境一致，否则导入时会报告 bfloat16 相关的错误。环境里已装好依赖时，安装命令可加 `--no-deps`。

再确认 KDNN 路径确实生效。开启分块布局并打开日志，执行一次矩阵乘，日志中出现打包相关的输出即表示走的是 KDNN 分块路径。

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

> ![icon note](public_sys-resources/icon-note.gif) **说明：**
> 反向验证可以使用 `TF_DISABLE_KDNN=1`，此时全部算子回到 TensorFlow 原生实现。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | 第一次正式发布。 |
