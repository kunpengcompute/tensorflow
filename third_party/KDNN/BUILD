licenses(["notice"])

load(":build_defs.bzl", "generate_reorder_instances")
load(":build_defs.bzl", "generate_binary_instances")
load(":build_defs.bzl", "generate_softmax_instances")
load(":build_defs.bzl", "generate_concat_instances")
load(":build_defs.bzl", "if_enable_kdnn")
load(":build_defs.bzl", "kdnn_target_march_copts")
load(":build_defs.bzl", "kdnn_target_platform_defines")

config_setting(
    name = "enable_kdnn",
    define_values = {
        "enable_kdnn": "true",
    },
    visibility = ["//visibility:public"],
)

# 目标平台选择（--define=target_platform=KP920G|KP920B）。
# 未设或其它取值走 //conditions:default（armv8.5-a+fp+simd+bf16+sve，无额外 define）。
config_setting(
    name = "target_platform_kp920g",
    define_values = {
        "target_platform": "KP920G",
    },
    visibility = ["//visibility:public"],
)

config_setting(
    name = "target_platform_kp920b",
    define_values = {
        "target_platform": "KP920B",
    },
    visibility = ["//visibility:public"],
)

# === 1. 排除规则 ===
BASE_EXCLUDE_PATTERNS = [
    "src/kernels/**/*.cpp",
    "src/kernels/**/*.hpp",
]

# === 2. MatMul JIT ===
MATMUL_JIT_NON_SME_SRCS = glob(
    ["src/kernels/matmul_jit/**/*.cpp"],
    exclude = ["src/kernels/matmul_jit/sme/**/*.cpp"],
)
MATMUL_JIT_SME_SRCS = glob(["src/kernels/matmul_jit/sme/**/*.cpp"])

UNIGEMM_SRCS = glob(
    ["src/kernels/unigemm/*.cpp"],
)

ATTRIBUTES_SRCS = glob(
    ["src/kernels/attributes/*.cpp"],
)

# === 3. Reorder ===
REORDER_NON_SME_SRCS = glob(
    ["src/kernels/reorder/**/*.cpp"],
    exclude = [
        "src/kernels/reorder/sme/**/*.cpp",
        "src/kernels/reorder/generic/default/kdnn_reorder_instances.cpp",
        "src/kernels/reorder/sve/same_layouts/kdnn_fast_reorder_instances.cpp",
    ],
)
REORDER_SME_SRCS = glob(["src/kernels/reorder/sme/**/*.cpp"])

# === 4. 其他源文件 ===
EXTRA_EXCLUDES = [
    "src/kdnn_batch_normalization_bwd.cpp",
    "src/kdnn_batch_normalization_fwd.cpp",
    "src/kdnn_convolution.cpp",
    "src/kdnn_deconvolution.cpp",
    "src/kdnn_group_normalization_bwd.cpp",
    "src/kdnn_group_normalization_fwd.cpp",
    "src/kdnn_layer_normalization.cpp",
    "src/kdnn_lrn_bwd.cpp",
    "src/kdnn_lrn_fwd.cpp",
    "src/kdnn_pooling_bwd.cpp",
    "src/kdnn_pooling_fwd.cpp",
    "src/kdnn_prelu.cpp",
    "src/kdnn_reduction.cpp",
    "src/kdnn_resampling.cpp",
    "src/kdnn_rnn_bwd.cpp",
    "src/kdnn_rnn_fwd.cpp",
    "src/kdnn_shuffle.cpp",
    "src/kdnn_sum.cpp",
]

NON_SME_CPP_SRCS = glob(
    ["src/**/*.cpp"],
    exclude = BASE_EXCLUDE_PATTERNS + ["src/**/sme/**/*.cpp"] + EXTRA_EXCLUDES,
)
C_SRCS = glob(["src/**/*.c"])
ASM_SRCS = glob(["src/**/*.S"])

# === 5. 头文件 ===
HDRS = glob([
    "include/**/*.h",
    "include/**/*.hpp",
])

# === 6.1 只包含 C++ 源文件（不含 C / ASM）===
ALL_CPP_SRCS = (
    NON_SME_CPP_SRCS +
    MATMUL_JIT_NON_SME_SRCS +
    REORDER_NON_SME_SRCS +
    UNIGEMM_SRCS +
    ATTRIBUTES_SRCS
)

# === 6.2 只包含 C / ASM 源文件 ===
ALL_C_ASM_SRCS = (
    C_SRCS +
    ASM_SRCS
)

REORDER_ALL_INSTANCES = generate_reorder_instances(HDRS)
BINARY_ALL_INSTANCES = generate_binary_instances(HDRS)
SOFTMAX_ALL_INSTANCES = generate_softmax_instances(HDRS)
CONCAT_ALL_INSTANCES = generate_concat_instances(HDRS)

# === 7. 库定义 ===
cc_library(
    name = "kdnn_cpp",
    srcs = ALL_CPP_SRCS,
    hdrs = HDRS,
    deps = REORDER_ALL_INSTANCES + BINARY_ALL_INSTANCES + SOFTMAX_ALL_INSTANCES + CONCAT_ALL_INSTANCES,
    includes = [
        "include",
        "src",
        "src/aarch64_codegen",
        "src/brgemm",
        "src/sparse_gemm",
        "src/kernels/unigemm",
    ],
    linkopts = ["-lgomp"],
    copts = kdnn_target_march_copts() + [
        "-include", "cstdint",
        "-fexceptions",
        "-std=c++17",
    ],
    defines = [
        "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
        "KDNN_USE_JIT",
    ] + kdnn_target_platform_defines(),
    visibility = ["//visibility:private"],
)

cc_library(
    name = "kdnn_c_asm",
    srcs = ALL_C_ASM_SRCS,
    hdrs = HDRS,
    includes = [
        "include",
        "src",
        "src/aarch64_codegen",
        "src/brgemm",
        "src/sparse_gemm",
        "src/kernels/unigemm",
    ],
    copts = [
        "-O2",
    ] + kdnn_target_march_copts() + [
        "-fexceptions",
        "-std=c++17",
    ],
    defines = [
        "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
        "KDNN_USE_JIT",
    ] + kdnn_target_platform_defines(),
    visibility = ["//visibility:private"],
)

cc_library(
    name = "kdnn",
    hdrs = HDRS,
    # [LINK TEST] 使用预编译静态库，替代源码现场编译
    srcs = glob(["src/libkdnn.a"]),
    copts = ["-fexceptions"],
    includes = ["include"],
    linkopts = ["-lgomp"],
    alwayslink = 1,
    visibility = ["//visibility:public"],
)

cc_library(
    name = "kdnn_prepack_contract",
    hdrs = [
        "kdnn_prepack_contract.h",
        "kdnn_prepack_build.h",
    ],
    strip_include_prefix = "/third_party/KDNN",
    visibility = ["//visibility:public"],
)

cc_library(
    name = "kdnn_adapter",
    hdrs = [
        "kdnn_adapter.h",
        "kdnn_layout_adapter.h",
        "kdnn_prepack_config.h",
        "kdnn_tensor_descriptor.h",
        "kdnn_threadpool.h",
        "kdnn_types_adapter.h",
        "kdnn_weights_cache.h",
    ],
    includes = ["include"],
    strip_include_prefix = "/third_party/KDNN",
    visibility = ["//visibility:public"],
    deps = [
        ":kdnn",
        ":kdnn_prepack_contract",
    ],
    copts = ["-fexceptions"],
)
