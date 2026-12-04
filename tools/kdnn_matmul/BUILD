load("//tensorflow:tensorflow.bzl", "tf_cc_binary", "tf_copts")

# TF 1.15 port of //tools/kdnn_matmul:kdnn_matmul_bench (see v2.20 for the
# original). Differences from the v2.20 BUILD: kernels come from
# //tensorflow/core:tensorflow (the ops aggregate's registration objects get
# dropped by static linking — no alwayslink in v1.15's tf_cc_binary — so a
# monolithic bench sees "no registered kernels" without it), and
# BatchMatMulV2/V3 do not exist.
tf_cc_binary(
    name = "kdnn_matmul_bench",
    srcs = ["matmul_bench.cc"],
    copts = tf_copts() + ["-fexceptions"],
    linkstatic = 1,
    visibility = ["//visibility:public"],
    deps = [
        "//tensorflow/core:core_cpu",
        "//tensorflow/core:direct_session",
        "//tensorflow/core:framework",
        "//tensorflow/core:lib",
        "//tensorflow/core:protos_all_cc",
        "//tensorflow/core:tensorflow",
    ],
)
