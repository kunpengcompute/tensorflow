# Quick Start

This document shows how to use Kunpeng TensorFlow with the KDNN features from Python and how to confirm they are active.

## Install

Build the wheel as described in the [Installation Guide](./installation_guide.md), then install it.

```bash
python3.7 -m pip install --force-reinstall dist/tensorflow-1.15.0-cp37-cp37m-linux_aarch64.whl
python3.7 -c "import tensorflow as tf; print(tf.__version__)"
```

The output `1.15.0` means the installation succeeded.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> The numpy version at run time must match the numpy version of the Python environment used to build the wheel. If the build environment used numpy 1.21.6, install 1.21.6 at run time as well; a mismatch fails at import time with a bfloat16 error. Add `--no-deps` when numpy, protobuf, absl-py and the other dependencies are already installed.

## Run a Matrix Multiplication

The KDNN path is transparent to users and needs no model change.

```python
import numpy as np
import tensorflow as tf

np.random.seed(0)  # fixed input so two runs can be compared value by value
a = np.random.rand(64, 4096).astype(np.float32)
b = np.random.rand(4096, 256).astype(np.float32)

x = tf.constant(a)
w = tf.constant(b)

with tf.Session() as sess:
    out = sess.run(tf.matmul(x, w))

print(out.shape, out.dtype, float(out.sum()))
```

`w` is constant with shape 4096×256 and meets the blocked layout conditions. Blocked layout is off by default, so the plain KDNN path runs. Save the example as `matmul_demo.py`; the commands below all run that script.

## Enable Blocked Layout

```bash
TF_KDNN_BLOCKING_LAYOUT=1 python3.7 matmul_demo.py
```

The weight is packed on first use and reused afterwards. With the same shape repeated, packing happens once.

## Enable the Cost Model

```bash
TF_KDNN_BLOCKING_LAYOUT=1 KDNN_COST_MODEL=on python3.7 matmul_demo.py
```

## Confirm the Features

```bash
TF_KDNN_BLOCKING_LAYOUT=1 TF_CPP_VMODULE=kdnn_weights_cache=1 python3.7 matmul_demo.py
```

Packing records in the log show the weight was cached in blocked format.

Compare against the native path to confirm numerical agreement.

```bash
TF_DISABLE_KDNN=1 python3.7 matmul_demo.py
```

Comparing only the sum hides per-element errors, because positive and negative deviations cancel out, so compare the two outputs element by element.

The two runs are separate processes. Saving and comparing inside one script overwrites `out` on the second run, so the comparison ends up comparing a result with itself. Run once with blocked layout and save the output at the end of the script:

```python
np.save("out_blocked.npy", out)   # add this at the end, with TF_KDNN_BLOCKING_LAYOUT=1
```

Then disable KDNN in a new process and compare against the saved file:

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

Measured output (64x4096 by 4096x256, Python 3.7.17, numpy 1.21.6):

```text
max_abs_diff 0.00048828125
assert_allclose OK
```

The only difference between the two runs is floating point accumulation order, which is why the comparison uses a relative tolerance. If the script draws fresh random data each time, the two runs compute on different input and the comparison means nothing.

## Use in an Inference Service

The wheel also works in inference frameworks such as TensorFlow Serving. The features take effect inside the service process; set the environment variables before starting it.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> The packed weight cache is per process. The first request after a restart packs the weights again.

## Revision History

| Document Version | Release Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | First release. |
