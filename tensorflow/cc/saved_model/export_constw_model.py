#!/usr/bin/env python
"""Generate the const-weight test model for the KDNN matmul correctness test.

Builds a small 5-layer MLP whose tf.Variable weights freeze into 2D float Const
nodes with large N, so the runtime blocked-layout prepack (TF_KDNN_BLOCKING_LAYOUT)
applies. Used as the reference model for kdnn_func_test / run_kdnn_correctness.sh.

one-command usage (needs the build's TF 1.15 venv + numpy):
    python tensorflow/cc/saved_model/export_constw_model.py [out_dir]
    # default out_dir: ./constw_model
then:
    bash tensorflow/cc/saved_model/run_kdnn_correctness.sh <out_dir>
"""
import sys
import numpy as np
import tensorflow as tf

tf.compat.v1.disable_eager_execution()
export_dir = sys.argv[1] if len(sys.argv) > 1 else "constw_model"
np.random.seed(0)  # deterministic weights -> reproducible Eigen golden

g = tf.Graph()
with g.as_default():
    x = tf.compat.v1.placeholder(tf.float32, [None, 1024], name="x")
    h = x
    # (in, out) chain -- includes large-N matmuls where blocking-layout helps most.
    dims = [(1024, 4096), (4096, 1024), (1024, 4096), (4096, 1024), (1024, 512)]
    for i, (ki, ko) in enumerate(dims):
        W = tf.Variable(np.random.uniform(-0.05, 0.05, [ki, ko]).astype(np.float32), name="W%d" % i)
        b = tf.Variable(np.zeros([ko], np.float32), name="b%d" % i)
        h = tf.nn.relu(tf.matmul(h, W) + b)
    y = tf.identity(h, name="y")
    with tf.compat.v1.Session() as sess:
        sess.run(tf.compat.v1.global_variables_initializer())
        tf.compat.v1.saved_model.simple_save(sess, export_dir, inputs={"x": x}, outputs={"y": y})
print("exported", export_dir, "matmuls:", dims)
