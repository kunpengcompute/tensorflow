# 快速入门

本文档介绍如何在 Python 环境中使用带 KDNN 特性的鲲鹏 TensorFlow，以及如何确认特性已生效。

## 安装

按[《安装指南》](./installation_guide.md)完成编译后，安装生成的 wheel 包。

```bash
python3.7 -m pip install --force-reinstall dist/tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl
```

导入 TensorFlow 确认版本。

```bash
python3.7 -c "import tensorflow as tf; print(tf.__version__)"
```

输出 `1.15.0` 表示安装成功。

> ![icon note](public_sys-resources/icon-note.gif) **说明：**
> 运行环境的 numpy 版本要与编译 wheel 时用的 Python 环境一致。编译环境用 numpy 1.21.6 时，运行环境也装 1.21.6，版本不一致会在导入时报告 bfloat16 相关的错误。若环境里已经装好 numpy、protobuf、absl-py 等依赖，可加 `--no-deps` 跳过依赖解析。

## 运行矩阵乘

KDNN 路径对使用者透明，不需要修改模型代码。以下示例执行一次矩阵乘。

```python
import numpy as np
import tensorflow as tf

np.random.seed(0)  # 固定输入，便于两次运行逐值比对
a = np.random.rand(64, 4096).astype(np.float32)
b = np.random.rand(4096, 256).astype(np.float32)

x = tf.constant(a)
w = tf.constant(b)

with tf.Session() as sess:
    out = sess.run(tf.matmul(x, w))

print(out.shape, out.dtype, float(out.sum()))
```

`w` 是常量，形状 4096×256，满足分块布局的条件。默认不启用分块布局，执行的是普通 KDNN 路径。将上面的示例保存为 `matmul_demo.py`，本节后续命令都在这个脚本上执行。

## 启用分块布局

设置环境变量后重新执行，权重会在首次使用时打包，后续复用。

```bash
TF_KDNN_BLOCKING_LAYOUT=1 python3.7 matmul_demo.py
```

同一形状重复执行时，打包只发生一次。

## 启用代价模型

代价模型默认关闭，设置后按线程工作量切分。

```bash
TF_KDNN_BLOCKING_LAYOUT=1 KDNN_COST_MODEL=on python3.7 matmul_demo.py
```

## 确认特性生效

打开打包缓存的日志，观察是否发生打包。

```bash
TF_KDNN_BLOCKING_LAYOUT=1 TF_CPP_VMODULE=kdnn_weights_cache=1 python3.7 matmul_demo.py
```

日志中出现打包相关的记录，表示权重已按分块格式缓存。

与关闭 KDNN 的结果对比，可确认 KDNN 路径的数值一致。

```bash
TF_DISABLE_KDNN=1 python3.7 matmul_demo.py
```

只看求和会掩盖个别元素出错——正负误差可能互相抵消，所以要把两次运行的输出逐元素比对。

两次运行是两个独立进程。若把存盘和比对写进同一个脚本，第二次运行会覆盖 `out`，比对就变成自己比自己。正确做法是先分块布局跑一次，在脚本末尾存下结果：

```python
np.save("out_blocked.npy", out)   # 加在脚本末尾，TF_KDNN_BLOCKING_LAYOUT=1 那次运行
```

再关闭 KDNN 另起一个进程，与存盘文件比对：

```python
import numpy as np
import tensorflow as tf

np.random.seed(0)
a = np.random.rand(64, 4096).astype(np.float32)
b = np.random.rand(4096, 256).astype(np.float32)
with tf.Session() as sess:
    out = sess.run(tf.matmul(tf.constant(a), tf.constant(b)))

ref = np.load("out_blocked.npy")
print("max_abs_diff", float(np.max(np.abs(out - ref))))
np.testing.assert_allclose(ref, out, rtol=1e-5, atol=1e-5)
print("assert_allclose OK")
```

实测回显如下（64×4096 与 4096×256，Python 3.7.17，numpy 1.21.6）：

```text
max_abs_diff 0.00048828125
assert_allclose OK
```

两次运行的差异只来自浮点累加顺序，因此比对用相对误差判据。若脚本每次重新随机取数，两次运行的输入不同，比对结果没有意义。

## 在推理服务中使用

编译出的 wheel 可直接用于 TensorFlow Serving 等推理框架的服务端加载，特性在服务进程中同样生效，环境变量在启动服务进程前设置即可。

> ![icon note](public_sys-resources/icon-note.gif) **说明：**
> 分块布局的缓存在进程内维护，服务进程重启后首次请求会重新打包一次。

## 修订记录

| 文档版本 | 发布日期 | 修改说明 |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | 第一次正式发布。 |
