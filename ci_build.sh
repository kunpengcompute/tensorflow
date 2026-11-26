#!/bin/bash
# TensorFlow CI Build Script for Kunpeng Platform

set -e

TF_DIR="${TF_DIR:-/workspace/tensorflow}"
# 1.15: 编译输出不能放在工作区里面。WORKSPACE:1 的名字是 org_tensorflow，1.15 的
# keras_applications 会引用 @org_tensorflow，bazel 就在 output 下建一个指回工作区
# 根的软链，和 output 自己绕成环（infinite symlink expansion）。
OUTPUT_BASE="${OUTPUT_BASE:-/workspace/output}"
REPO_CACHE="${REPO_CACHE:-/workspace/repo_cache}"
DISTDIR="${DISTDIR:-/workspace/download}"

# 构建日志和打包中间产物都不放代码目录里，只有最终的 wheel 落到 ${TF_DIR}/dist
BUILD_LOG="${OUTPUT_BASE}/build_$(date +%Y%m%d_%H%M%S).log"
WHEEL_HOUSE="${OUTPUT_BASE}/wheel_house"

# 代理只在环境里显式设置时才用，免得把容器里的同名变量覆盖成空值。
NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"

# -march 只给 configure 用：--config=opt 会让 configure.py 把它写进
# .tf_configure.bazelrc（configure.py:532-536），bazel 命令行不用再传一遍。
COPT="-march=armv8.5-a+fp+simd+bf16+sve"
BAZEL_TARGET="//tensorflow/tools/pip_package:build_pip_package"

log_info() { echo -e "\033[32m[INFO]\033[0m $1" | tee -a "${BUILD_LOG}"; }
log_warn() { echo -e "\033[33m[WARN]\033[0m $1" | tee -a "${BUILD_LOG}"; }
log_error() { echo -e "\033[31m[ERROR]\033[0m $1" | tee -a "${BUILD_LOG}"; }

mkdir -p "${OUTPUT_BASE}" "${REPO_CACHE}" "${DISTDIR}" "${TF_DIR}/dist"

# CLEAN_CACHE 会删掉 OUTPUT_BASE 下的全部内容，包括日志文件本身，所以必须排在
# 第一次写日志之前，否则刚写的几行会被自己删掉。
CLEANED=0
if [ "${CLEAN_CACHE:-false}" = "true" ]; then
    rm -rf "${OUTPUT_BASE:?}"/*
    CLEANED=1
fi

log_info "构建目录就绪"
if [ "${CLEANED}" = "1" ]; then
    log_info "旧缓存已清理"
fi

cd "${TF_DIR}"

# 1.15: 没有 --repo_env=TF_PYTHON_VERSION，python 路径只能由 configure 写进
# .tf_configure.bazelrc（该文件被 .gitignore 排除，所以每次都要重新生成）
PYTHON_BIN_PATH="$(command -v python3.7)"
PYTHON_LIB_PATH="$("${PYTHON_BIN_PATH}" -c 'import site; print(site.getsitepackages()[0])')"
export PYTHON_BIN_PATH PYTHON_LIB_PATH
log_info "python: ${PYTHON_BIN_PATH}"
if [ ! -f .tf_configure.bazelrc ]; then
    log_info "生成 .tf_configure.bazelrc ..."
    yes "" | TF_NEED_CUDA=0 TF_NEED_ROCM=0 TF_ENABLE_XLA=0 TF_CONFIGURE_IOS=0 \
        CC_OPT_FLAGS="${COPT}" ./configure
fi

# 1.15: io_bazel_rules_docker 由 bazel_toolchains 以 git_repository 方式定义，
# bazel 会直接去 github 克隆。无外网的构建环境里这一步会超时，整次构建失败。
# 构建镜像通常预置了一份副本，默认指向它；环境不同时用 RULES_DOCKER_OVERRIDE 覆盖。
OVERRIDE_FLAGS=()
RULES_DOCKER_OVERRIDE="${RULES_DOCKER_OVERRIDE:-/opt/repos/io_bazel_rules_docker}"
if [ -n "${RULES_DOCKER_OVERRIDE}" ] && [ -d "${RULES_DOCKER_OVERRIDE}" ]; then
    OVERRIDE_FLAGS+=("--override_repository=io_bazel_rules_docker=${RULES_DOCKER_OVERRIDE}")
else
    log_warn "未找到 io_bazel_rules_docker 本地副本 (${RULES_DOCKER_OVERRIDE})，bazel 尝试从 github 克隆"
fi

# --action_env=NAME= 会把这个变量设成空串，覆盖容器里的真实配置，所以只在环境里
# 设了的时候才加。
PROXY_FLAGS=()
if [ -n "${HTTP_PROXY:-}" ]; then
    PROXY_FLAGS+=("--action_env=http_proxy=${HTTP_PROXY}")
fi
if [ -n "${HTTPS_PROXY:-}" ]; then
    PROXY_FLAGS+=("--action_env=https_proxy=${HTTPS_PROXY}")
fi
PROXY_FLAGS+=("--action_env=no_proxy=${NO_PROXY}")

log_info "开始构建 TensorFlow..."
log_info "构建日志: ${BUILD_LOG}"

# 1.15 跟 2.15 的参数差异，逐条说明：
#  - 用 --config=opt，不手写 --copt/--host_copt：configure.py:532-536 会往
#    .tf_configure.bazelrc 写 --copt=<CC_OPT_FLAGS>、--host_copt=-march=native、
#    --define with_default_optimizations=true。
#  - 不传 -std：TF 1.15 的 tf_copts() 自带 -std=c++0x（C++11）。强推 C++17 会让
#    absl 切到 std::string_view，toco/args.cc 里依赖 ADL 的 SimpleAtoi 找不到。
#  - 加 -flax-vector-conversions：TFLite 的 NEON 代码用的是旧版 ACLE 的
#    vdotq_lane_s32 签名，gcc 12 已改成 int8x8_t。
#  - 不传 --linkopt="-Wl,--stub-group-size=0x2000000"：那是 2.15 的链接调优，
#    1.15 用不上。
#  - 不传 --repo_env=PIP_INDEX_URL：1.15 的打包是 setup.py bdist_wheel，不装包。
# KDNN 默认关闭：TF 分支里只有适配层、没有 KDNN 源码，开了会编不过。
# 需要出带 KDNN 的 wheel 时，构建前 export ENABLE_KDNN=true。
KDNN_FLAGS=()
if [ "${ENABLE_KDNN:-false}" = "true" ]; then
    KDNN_FLAGS+=("--define=enable_kdnn=true")
    log_info "KDNN 已开启"
fi

bazel --output_user_root="${OUTPUT_BASE}" build \
    --repository_cache="${REPO_CACHE}" \
    --distdir="${DISTDIR}" \
    --config=opt \
    --copt=-flax-vector-conversions \
    --host_copt=-flax-vector-conversions \
    "${PROXY_FLAGS[@]}" \
    "${KDNN_FLAGS[@]}" \
    "${OVERRIDE_FLAGS[@]}" \
    "${BAZEL_TARGET}" 2>&1 | tee -a "${BUILD_LOG}"

BUILD_STATUS=${PIPESTATUS[0]}

if [ $BUILD_STATUS -eq 0 ]; then
    log_info "构建成功！"
    rm -rf "${WHEEL_HOUSE}"
    mkdir -p "${WHEEL_HOUSE}"
    ./bazel-bin/tensorflow/tools/pip_package/build_pip_package "${WHEEL_HOUSE}"
    WHEEL_FILE=$(find "${WHEEL_HOUSE}" -name "tensorflow-*.whl" -type f 2>/dev/null | head -1)
    if [ -n "${WHEEL_FILE}" ]; then
        log_info "Wheel 包位置: ${WHEEL_FILE}"
        cp "${WHEEL_FILE}" "${TF_DIR}/dist/"
        log_info "已复制到: ${TF_DIR}/dist/"
        ls -lh "${TF_DIR}/dist/"
    else
        log_error "未在 ${WHEEL_HOUSE} 中找到 tensorflow-*.whl"
        exit 1
    fi
    exit 0
else
    log_error "构建失败，状态码: $BUILD_STATUS"
    exit 1
fi
