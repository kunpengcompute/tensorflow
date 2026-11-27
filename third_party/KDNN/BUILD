licenses(["notice"])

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

# === 5. 头文件 ===
HDRS = glob([
    "include/**/*.h",
    "include/**/*.hpp",
])

# === 7. 库定义 ===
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
