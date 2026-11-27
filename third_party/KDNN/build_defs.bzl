def if_enable_kdnn(if_true, if_false = []):
    """Shorthand to select() if we are building with KDNN and KDNN is enabled.

    This is only effective when built with KDNN.

    Args:
        if_true: expression to evaluate if building with KDNN and KDNN is enabled      
        if_false: expression to evaluate if building without KDNN or KDNN is not enabled.

    Returns:
        A select evaluating to either if_true or if_false as appropriate.
    """
    return select({
        "//third_party/KDNN:enable_kdnn": if_true,
        "//conditions:default": if_false,
    })

def kdnn_target_march_copts():
    """返回当前目标平台对应的 -march 编译选项。

    通过 --define=target_platform=KP920G|KP920B 选择；未设或其它取值走默认
    armv8.5-a+fp+simd+bf16+sve（同时覆盖 KP920B 的情况，KP920B 复用默认 march）。
    """
    return select({
        "//third_party/KDNN:target_platform_kp920g": ["-march=armv9.2-a+fp+simd+i8mm+sve2"],
        "//conditions:default": ["-march=armv8.5-a+fp+simd+bf16+sve"],
    })

def kdnn_target_platform_defines():
    """返回当前目标平台对应的额外 -D 宏定义。

    - KP920G → KDNNL_920G
    - KP920B → KDNNL_920B
    - 未设/KP920G 之外的取值 → 无额外 define
    """
    return select({
        "//third_party/KDNN:target_platform_kp920g": ["KDNNL_920G"],
        "//third_party/KDNN:target_platform_kp920b": ["KDNNL_920B"],
        "//conditions:default": [],
    })

def kdnn_deps():
    """Shorthand for select() to pull in the correct set of KDNN library deps.
    """
    return select({
        "//third_party/KDNN:enable_kdnn": ["//third_party/KDNN:kdnn_adapter"],
        "//conditions:default": [],
    })

def reorder_instance(name, in_type, out_type, headers):
    """Generates a cc_library that instantiates ReorderDefault<in_type, out_type>.

    This macro compiles the generic reorder instance source file with specific
    IN_TYPE and OUT_TYPE macro definitions to produce a concrete template
    instantiation. It is used internally by the KDNN library to support multiple
    data type combinations.

    Args:
        name: Name of the generated cc_library target.
        in_type: C++ type name for input (e.g., "float", "__fp16").
        out_type: C++ type name for output (e.g., "int8_t", "float").
    """
    native.cc_library(
        name = name,
        srcs = ["src/kernels/reorder/generic/default/kdnn_reorder_instances.cpp"],
        hdrs = headers,
        copts = [
            "-DIN_TYPE={}".format(in_type),
            "-DOUT_TYPE={}".format(out_type),
        ] + kdnn_target_march_copts() + [
            "-std=c++17",
        ],
        includes = [
            "src",
            "include",
            "src/aarch64_codegen",
        ],
        defines = [
            "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
            "KDNN_USE_JIT",
        ] + kdnn_target_platform_defines(),
        visibility = ["//visibility:private"],
    )

def fast_reorder_sve_same_layouts_instance(name, in_type, out_type, headers):
    """Generates a cc_library that instantiates the SVE fast-path reorder kernels
    for same-layout tensor transformations.

    This macro compiles the SVE-specific fast reorder source file with concrete
    IN_TYPE and OUT_TYPE macro definitions. The resulting library provides A
    vectorized SVE implementation optimized for cases where input and output
    tensors share the same logical layout (e.g., NCHW → NCHW with type cast).

    Args:
        name: Name of the generated cc_library target.
        in_type: C++ type name for input (e.g., "float", "__fp16", "__bf16").
        out_type: C++ type name for output (e.g., "float", "int8_t").
    """
    native.cc_library(
        name = name,
        srcs = ["src/kernels/reorder/sve/same_layouts/kdnn_fast_reorder_instances.cpp"],
        hdrs = headers,
        copts = [
            "-DIN_TYPE={}".format(in_type),
            "-DOUT_TYPE={}".format(out_type),
        ] + kdnn_target_march_copts() + [
            "-std=c++17",
        ],
        includes = ["src", "include", "src/aarch64_codegen"],
        defines = [
            "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
            "KDNN_USE_JIT",
        ] + kdnn_target_platform_defines(),
        visibility = ["//visibility:private"],
    )


def generate_reorder_instances(hd):
    """Generates cc_library targets for all supported reorder type combinations.

    This function iterates over all pairs of input and output data types and
    creates both generic and SVE-optimized reorder instantiation libraries.
    It serves as a workaround for Bazel's restriction that BUILD files cannot
    contain loops, by encapsulating the logic in a Starlark macro.

    The generated targets cover all combinations of the following precisions:
    float (f32), __fp16 (f16), __bf16 (bf16), int8_t (s8), uint8_t (u8),
    and int32_t (s32).

    Returns:
        A list of labels (strings) referencing all generated reorder instance
        cc_library targets, suitable for use in a cc_library's deps attribute.
    """
    PRECISIONS = {
        "float": "f32",
        "__fp16": "f16",
        "__bf16": "bf16",
        "int8_t": "s8",
        "uint8_t": "u8",
        "int32_t": "s32",
    }

    all_instance_targets = []

    for in_type, in_short in PRECISIONS.items():
        for out_type, out_short in PRECISIONS.items():
            # 1. Generate generic reorder instance
            generic_name = "reorder_{}_{}".format(in_short, out_short)
            reorder_instance(
                name = generic_name,
                in_type = in_type,
                out_type = out_type,
                headers = hd,
            )
            all_instance_targets.append(":" + generic_name)

            # 2. Generate SVE fast-path reorder instance
            sve_name = "reorder_sve_{}_{}".format(in_short, out_short)
            fast_reorder_sve_same_layouts_instance(
                name = sve_name,
                in_type = in_type,
                out_type = out_type,
                headers = hd,
            )
            all_instance_targets.append(":" + sve_name)
    
    return all_instance_targets


def binary_instance(name, func_type, in_type, comp_type, headers):
    native.cc_library(
        name = name,
        srcs = ["src/kernels/binary/kdnn_binary_instances.cpp"],
        hdrs = headers,
        copts = [
            "-DFUNC_KIND={}".format(func_type),
            "-DCOMP_TYPE={}".format(comp_type),
            "-DSRC0_TYPE={}".format(in_type),
            "-DSRC1_TYPE={}".format(in_type),
            "-DOUT_TYPE={}".format(in_type),
            "-DUSE_NEON=0",
        ] + kdnn_target_march_copts() + [
            "-std=c++17",
        ],
        includes = [
            "src",
            "include",
            "src/aarch64_codegen",
        ],
        defines = [
            "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
            "KDNN_USE_JIT",
        ] + kdnn_target_platform_defines(),
        visibility = ["//visibility:private"],
    )

def sve_binary_instance(name, func_type, in_type, comp_type, headers):
    native.cc_library(
        name = name,
        srcs = ["src/kernels/binary/kdnn_binary_instances.cpp"],
        hdrs = headers,
        copts = [
            "-DFUNC_KIND={}".format(func_type),
            "-DCOMP_TYPE={}".format(comp_type),
            "-DSRC0_TYPE={}".format(in_type),
            "-DSRC1_TYPE={}".format(in_type),
            "-DOUT_TYPE={}".format(in_type),
            "-DUSE_NEON=0",
        ] + kdnn_target_march_copts() + [
            "-std=c++17",
        ],
        includes = [
            "src",
            "include",
            "src/aarch64_codegen",
        ],
        defines = [
            "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
            "KDNN_USE_JIT",
        ] + kdnn_target_platform_defines(),
        visibility = ["//visibility:private"],
    )

def generate_binary_instances(hd):
    
    PRECISIONS = {
        "float": "f32",
        "__fp16": "f16",
        "__bf16": "bf16",
        "int8_t": "s8",
        "uint8_t": "u8",
        "int32_t": "s32",
    }

    BINARY_FUNC_TYPES = [
        "Add",
        "Div",
        "Eq",
        "Ge",
        "Gt",
        "Le",
        "Lt",
        "Max",
        "Min",
        "Mul",
        "Ne",
        "Sub",
    ]

    all_instance_targets = []

    for in_type, in_short in PRECISIONS.items():
        for binary_func in BINARY_FUNC_TYPES:
            if (in_short == "f16"):
                generic_name = "binary_instances_{}_f16_{}_{}_{}".format(binary_func, in_short, in_short, in_short)
                binary_instance(
                    name = generic_name,
                    func_type = binary_func,
                    in_type = in_type,
                    comp_type = "__fp16",
                    headers = hd,
                )
                all_instance_targets.append(":" + generic_name)
            else:
                generic_name = "binary_instances_{}_f32_{}_{}_{}".format(binary_func, in_short, in_short, in_short)
                binary_instance(
                    name = generic_name,
                    func_type = binary_func,
                    in_type = in_type,
                    comp_type = "float",
                    headers = hd,
                )
                all_instance_targets.append(":" + generic_name)
    
    return all_instance_targets


def softmax_forward_instance(name, in_type, comp_type, headers):
    native.cc_library(
        name = name,
        srcs = ["src/kernels/softmax/kdnn_softmax_instances_fwd_cross.cpp",
                "src/kernels/softmax/kdnn_softmax_instances_fwd_last.cpp"],
        hdrs = headers,
        copts = [
            "-DCOMP_TYPE={}".format(comp_type),
            "-DIN_TYPE={}".format(in_type),
            "-DOUT_TYPE={}".format(in_type),
        ] + kdnn_target_march_copts() + [
            "-std=c++17",
        ],
        includes = [
            "src",
            "include",
            "src/aarch64_codegen",
        ],
        defines = [
            "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
            "KDNN_USE_JIT",
        ] + kdnn_target_platform_defines(),
        visibility = ["//visibility:private"],
    )

def softmax_bwd_instance(name, in_type, comp_type, headers):
    native.cc_library(
        name = name,
        srcs = ["src/kernels/softmax/kdnn_softmax_instances_bwd_cross.cpp",
                "src/kernels/softmax/kdnn_softmax_instances_bwd_last.cpp"],
        hdrs = headers,
        copts = [
            "-DCOMP_TYPE={}".format(comp_type),
            "-DIN_TYPE={}".format(in_type),
            "-DOUT_TYPE={}".format(in_type),
        ] + kdnn_target_march_copts() + [
            "-std=c++17",
        ],
        includes = [
            "src",
            "include",
            "src/aarch64_codegen",
        ],
        defines = [
            "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
            "KDNN_USE_JIT",
        ] + kdnn_target_platform_defines(),
        visibility = ["//visibility:private"],
    )

def generate_softmax_instances(hd):
    
    PRECISIONS = {
        "float": "f32",
        "__fp16": "f16",
        "__bf16": "bf16",
        "int8_t": "s8",
        "uint8_t": "u8",
        "int32_t": "s32",
    }

    FLOAT_PRECISIONS = {
        "float": "f32",
        "__fp16": "f16",
        "__bf16": "bf16",
    }

    all_instance_targets = []

    for in_type, in_short in PRECISIONS.items():
        if (in_short == "f16"):
            generic_name = "softmax_fwd_instances_fp16_{}_{}".format(in_short, in_short)
            softmax_forward_instance(
                name = generic_name,
                in_type = in_type,
                comp_type = "__fp16",
                headers = hd,
            )
            all_instance_targets.append(":" + generic_name)
        else:
            generic_name = "softmax_fwd_instances_float_{}_{}".format(in_short, in_short)
            softmax_forward_instance(
                name = generic_name,
                in_type = in_type,
                comp_type = "float",
                headers = hd,
            )
            all_instance_targets.append(":" + generic_name)

    for in_type, in_short in FLOAT_PRECISIONS.items():
        generic_name = "softmax_bwd_instances_float_{}_{}".format(in_short, in_short)
        softmax_bwd_instance(
            name = generic_name,
            in_type = in_type,
            comp_type = "float",
            headers = hd,
        )
        all_instance_targets.append(":" + generic_name)
    
    return all_instance_targets


def concat_instance(name, in_type, comp_type, headers):
    native.cc_library(
        name = name,
        srcs = ["src/kernels/concat/kdnn_concat_inst.cpp"],
        hdrs = headers,
        copts = [
            "-DCOMP_TYPE={}".format(comp_type),
            "-DIN_TYPE={}".format(in_type),
            "-DOUT_TYPE={}".format(in_type),
        ] + kdnn_target_march_copts() + [
            "-std=c++17",
        ],
        includes = [
            "src",
            "include",
            "src/aarch64_codegen",
        ],
        defines = [
            "KDNN_CPU_THREADING_RUNTIME=KDNN_RUNTIME_THREADPOOL",
            "KDNN_USE_JIT",
        ] + kdnn_target_platform_defines(),
        visibility = ["//visibility:private"],
    )

def generate_concat_instances(hd):
    
    PRECISIONS = {
        "float": "f32",
        "__fp16": "f16",
        "__bf16": "bf16",
        "int8_t": "s8",
        "uint8_t": "u8",
        "int32_t": "s32",
    }

    all_instance_targets = []

    for in_type, in_short in PRECISIONS.items():
        generic_name = "concat_instances_float_{}_{}".format(in_short, in_short)
        concat_instance(
            name = generic_name,
            in_type = in_type,
            comp_type = "float",
            headers = hd,
        )
        all_instance_targets.append(":" + generic_name)
    
    return all_instance_targets
