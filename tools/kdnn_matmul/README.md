# TF 1.15 KDNN MatMul 测试工具

独立 C++ 可执行目标，通过 CPU TensorFlow Session 执行真实 MatMul kernel；无需
Python wheel、SavedModel 或 Serving。输入固定为 FP32、连续存储，支持双方 rank
2～5。默认二维选择 MatMul，高维选择 BatchMatMulV2（广播 shape），融合选择
_FusedMatMul。内置回归还显式覆盖不带广播的旧版 BatchMatMul。
（TF 1.15 没有 MatMulV2 / BatchMatMulV3。）
关闭图优化，避免测试算子被改写。它验证 TF→KDNN 接入，不是 KDNN 裸 kernel 微基准。

## 编译

三种构建模式：release / gcov（对接层覆盖率插桩）/ asan（对接层内存插桩）。
以下命令在 v1.15 检出根目录执行。`toolchain_115` 是外部预置的构建工具链，需由
交付环境提供（下文假定它与分支检出同级）；环境不同请替换为实际路径：

```bash
# release
../toolchain_115/bin/bazel --batch build \
  --host_javabase=@local_jdk//:jdk \
  --action_env=PYTHON_BIN_PATH=../toolchain_115/venv37/bin/python \
  --cxxopt=-include --cxxopt=limits --cxxopt=-include --cxxopt=cstdint \
  --host_cxxopt=-include --host_cxxopt=limits \
  --host_cxxopt=-include --host_cxxopt=cstdint \
  --distdir=../toolchain_115/dl \
  --define=enable_kdnn=true --jobs=8 \
  --copt=-O3 --copt=-march=armv8.5-a \
  --config=monolithic \
  //tools/kdnn_matmul:kdnn_matmul_bench

# gcov：在 release 命令上追加
  --config=gcov

# asan：在 release 命令上追加
  --config=asan
```

> **ISA 要求**：上面的 `--copt=-march=armv8.5-a` 要求目标机支持 ARMv8.5-A
> （鲲鹏 920 满足）。在不支持的机器上运行会因非法指令崩溃；需要兼容更低的
> 微架构时，把该选项换成 `-march=armv8-a` 后重新编译。

`--config=monolithic`（framework_shared_object=false）必选：否则
tf_cc_binary 会注入对 `//tensorflow:libtensorflow_framework.so.1` 的依赖，
其对 `//tensorflow/...` 之外的包不可见。gcov/asan 由 `.bazelrc` 中
`build:gcov` / `build:asan` config 提供，插桩范围**只有 TF 对接层**：
`tensorflow/core/kernels/matmul_op.*` 与 `batch_matmul_op.*` 翻译单元
（`kdnn_adapter.h` 等 adapter 头文件的 inline 代码都编进后者），通过
`--per_file_copt` 追加 `-O1 --coverage` 或 `-fsanitize=address`；KDNN 库
源码与其余 TF 保持 `-O3` 不插桩。三种 config 的 bazel configuration 不同，
产物与缓存互不干扰。

交付工作区内也可用冻结构建脚本（与上面命令等价，含 NUMA/代理等环境处理）：
`bash validation/scripts/build_tf115.sh bench|bench-gcov|bench-asan`。

输出为 `bazel-bin/tools/kdnn_matmul/kdnn_matmul_bench`。独立构建不等于全静态
链接（仍依赖 libstdc++/libgomp 等系统库）；跨机器部署前用 `ldd` 检查动态
依赖，并保留必要的 Bazel runfiles/共享库。

## 使用

以下命令均在 TF 1.15 检出根目录执行。关闭 oneDNN，以免测试其他实现：

```bash
export TF_ENABLE_ONEDNN_OPTS=0
BENCH=./bazel-bin/tools/kdnn_matmul/kdnn_matmul_bench

# 2D，正确性及性能
"$BENCH" --a_shape=59x321 --b_shape=321x128 --threads=16 --mode=all

# 4D，共享二维 RHS
"$BENCH" --a_shape=2x3x17x33 --b_shape=33x35 --mode=check

# 交叉广播，输出 2x3x17x35
"$BENCH" --a_shape=2x1x17x33 --b_shape=1x3x33x35 --mode=check

# 5D
"$BENCH" --a_shape=2x2x2x17x33 --b_shape=2x2x2x33x35 --mode=check

# RHS 转置，输出 2x3x17x35
"$BENCH" --a_shape=2x3x17x33 --b_shape=1x3x33x35 --trans_b=true

# 二维融合 BiasAdd + ReLU
"$BENCH" --a_shape=17x33 --b_shape=33x35 --post_ops=bias_relu
```

shape 用小写 `x` 分隔，表示**逻辑 shape**（A 末两维为 m×k，B 末两维为 k×n）；
`--trans_a/--trans_b=true` 表示该操作数物理上按末两维交换的转置布局存储，工具
内部换算实际内存 shape（BLIS testsuite 同款约定；运行日志的 `storage_a=`/`storage_b=`
给出物理布局）。batch 维顺序不受 trans 影响。这里没有任意 stride、轴置换、padding
或用户指定 blocked buffer 的接口。
blocked layout 由 TF adapter 与 KDNN 协商。两侧 rank 都限制到 5，防止越过 adapter
固定五维描述的边界；六维测试在工具侧拒绝，不作为 TF fallback 测试。

| 参数 | 默认值/含义 |
|---|---|
| `--a_shape` / `--b_shape` | `59x321` / `321x128` |
| `--trans_a` / `--trans_b` | `false`，也接受 0/1 |
| `--threads` | 1，TF intra-op；inter-op 固定为 1 |
| `--mode` | `all`；可选 `check`、`perf` |
| `--warmup` / `--iters` | 10 / 100 |
| `--seed` | 1，同一构建下可复现输入 |
| `--data` | 默认 `random`；另支持 `zeros`、`ones`、`identity`、`alternating`、`scaled` |
| `--atol` / `--rtol` | 均为 1e-4 |
| `--error_bound` | 默认 `gemm-roundoff`；可选 `absrel` |
| `--post_ops` | `none`、`bias`、`bias_relu`；融合仅二维 |
| `--suite` | `none` 或 `regression` |
| `--cases` | 从文件逐行读取用例，与 `--suite` 互斥 |

所有参数使用 `--key=value`。错误参数、TF 执行失败或数值不符均返回非零退出码。
单个输入/输出限制为 1 GiB，但总工作集还包括 RHS prepack 和 TF runtime。

## 入参约束

`--key=value` 形式传参；未知参数、值非法、TF 执行失败或数值不符均以非零码退出。
约束分三类：工具解析层（先于 TF）、算子语义层（TF 建图）、执行层（环境变量）。

### 1. 工具解析层约束

| 参数 | 约束 |
|---|---|
| `--a_shape` / `--b_shape` | 维度用小写 `x` 分隔，表示**逻辑 shape**（A 为 `…x m x k`，B 为 `…x k x n`，与 trans 取值无关）；每维为非负整数（0 合法，测试空张量）；rank 两边都为 **2..5**；维度数超过 5、单值 shape（如 `33`）、负数、非整数（如 `17,33`、`17x33x`）均拒绝 |
| shape 组合 | 收缩维（A 末两维之一与 B 末两维之一）必须相等；batch 维**逐轴**满足"相等或一侧为 1"（广播语义），否则拒绝；输入元素数 ≤ 2^28（约 1 GiB）、输出元素数 ≤ 2^28；shape 乘法溢出 int64 拒绝 |
| `--trans_a` / `--trans_b` | `true`/`false`/`0`/`1` 四种写法；true = 该操作数按末两维交换的**转置布局存储**（物理 buffer 由工具换算分配），逻辑 shape 不变；收缩维恒满足 `a 末维 == b 倒数第二维`，与 trans 取值无关 |
| `--threads` / `--warmup` / `--iters` / `--seed` | 整数，范围 **1..1000000**（seed 允许 0）；`threads=0`、`iters=0`、`warmup<0` 拒绝 |
| `--mode` | `all`（默认）/ `check` / `perf` 三选一；`check` 不计时，`perf` 不对拍 |
| `--post_ops` | `none` / `bias` / `bias_relu` 三选一；非 none 时**要求 a、b 都是 rank 2**（`_FusedMatMul` 限制），高维融合拒绝 |
| `--data` | `random`（默认）/ `zeros` / `ones` / `identity` / `alternating` / `scaled` 六选一 |
| `--atol` / `--rtol` | 非负有限浮点数；NaN/Inf/负数拒绝 |
| `--error_bound` | `gemm-roundoff`（默认）/ `absrel` 二选一；roundoff 规则**仅对 `post_ops=none` 生效**，融合场景强制 absrel，输出里以 `error_bound_effective` 区分 |
| `--suite` / `--cases` | `--suite` 仅 `none` / `regression`；`--cases` 指向逐行用例文件，两参数**互斥**；用例行内不得再出现 `--cases` / `--suite` / `--help`；文件不存在、为空或只有注释均退出 1 |

数值格式统一为十进制（`--threads=08`、`--seed=0x10` 之类非十进制写法拒绝）。
参数重复时以最后一个为准。

### 2. 算子语义层约束

- **dtype 固定 FP32**、**device 固定 CPU**：工具只构造 `DT_FLOAT`、`/device:CPU:0` 的图，没有其他类型的入口。
- **算子自动映射**：rank 2 用 `MatMul`，高维用 `BatchMatMulV2`（广播），融合用 `_FusedMatMul`；内置回归另显式覆盖不带广播的旧版 `BatchMatMul`。TF 1.15 无 MatMulV2/BatchMatMulV3。
- `--trans_a=true` 时 TF 侧仍接受该图，但 KDNN dispatch 要求 `!trans_x`，实际走
  Eigen fallback——工具不报错，数值照常对拍；`KDNN_FORCE_NEON=1` 且 `trans_b=true`
  时同理 fallback。
- 交叉广播（batch 轴两侧各有 1）KDNN 可计算但不进 prepack，走 plain 权重。
- 图优化关闭（L0 + disable_meta_optimizer），测试算子不会被改写/融合。

### 3. 执行层约束（环境变量）

| 变量 | 约束 |
|---|---|
| `TF_ENABLE_ONEDNN_OPTS` | 建议固定 `=0`，避免 oneDNN 路径混入 |
| `TF_KDNN_BLOCKING_LAYOUT` | prepack 总开关；adapter **首次读取后静态缓存**，同一进程内不可翻转——OFF/ON 必须分进程跑 |
| `KDNN_FORCE_NEON` | **只检测存在性，不解析值**：设了（哪怕 `=0`）就是 NEON；不设走 SVE。"关闭 NEON"= 删除该变量 |
| `TF_KDNN_MAX_PREPACK_BYTES` | prepack 字节上限；超出时跳过打包、结果必须仍正确 |
| `TF_DISABLE_KDNN` | `=1` 整条 KDNN 路径关闭（回退 Eigen） |
| `KDNN_SMALL_GEMM` | 验证口径统一 `=0` |

### 4. LLT 驱动（`llt/run_llt.py`）约束

- `--binary` 必须是已构建的 `kdnn_matmul_bench` 路径；
- `--output` 必须是**不存在的目录**（防覆盖既有结果）；缺省则自动建临时目录；
- `--profiles` 逗号分隔，取值仅限内置 6 个 profile（`off_t1` / `on_t1` / `on_t4` /
  `neon_off_t4` / `neon_on_t4` / `quota_t4`），不得重复；
- `--timeout` 正数（秒），单次子进程超时记为 FAIL 不中断其余用例；
- 驱动启动时主动清掉上表 4 个 KDNN 环境变量并强制 `TF_ENABLE_ONEDNN_OPTS=0`，
  外部脏环境不会污染 profile 矩阵。

## 文件批量测试

```bash
"$BENCH" --cases=tools/kdnn_matmul/cases.example.txt --mode=check --threads=16
```

文件每行一个用例，使用空白分隔的 `--key=value` 参数；支持空行、`#` 注释及行尾注释：

```text
# 命令行参数作为所有用例的默认值
--a_shape=59x321 --b_shape=321x128
--a_shape=2x3x17x33 --b_shape=33x35 --threads=4
--a_shape=2x3x17x33 --b_shape=1x3x33x35 --trans_b=true
```

每行从命令行默认配置重新开始，行内参数覆盖默认值，不继承上一行参数。
参数重复时以最后一个为准。文件不是 shell 脚本，不支持引号展开、环境变量展开或
反斜杠续行；行内不能指定 `--cases`、`--suite` 或 `--help`。

用例顺序执行，各有独立 Session/prepack 缓存。普通参数或数值错误会记录物理行号并
继续后续用例；进程崩溃、OOM 等无法保证继续。结尾输出 `cases_summary`，全部成功返回
0，任何失败返回 1。文件不存在、为空或仅包含注释也返回 1。
所有用例共享进程级环境变量，prepack OFF/ON 或不同 ISA 仍须分进程运行。

## 插桩运行（gcov / asan 二进制）

gcov 二进制在退出时把 `.gcda` 写到编译对象路径；bazel execroot 下运行会污染源码树，
且远端机器路径不同，须用 `GCOV_PREFIX`（必要时 `GCOV_PREFIX_STRIP` 去掉构建机绝对路径前缀）：

```bash
BENCH=./bazel-bin/tools/kdnn_matmul/kdnn_matmul_bench
GCOV_PREFIX=/tmp/kdnn_gcov GCOV_PREFIX_STRIP=0 \
  TF_KDNN_BLOCKING_LAYOUT=1 "$BENCH" --suite=regression --threads=16
gcovr -r . --filter='.*(third_party/KDNN|matmul_op).*' \
  --gcov-object-directory /tmp/kdnn_gcov -o /tmp/kdnn_gcov/report.html
```

建议用 `--suite=regression`（28 例，覆盖接入层全部 dispatch 分支），开启
`TF_KDNN_BLOCKING_LAYOUT=1` 以覆盖 prepack 路径。未插桩的 TF 代码不会产生 `.gcda`，
报告自然聚焦接入层。

asan 二进制建议关掉泄漏检测（TF 进程退出时报告噪音大）并开 `abort_on_error`，
跑回归套件 + `--cases` 批量用例；lifecycle 模式（换 RHS buffer、改 M）是 prepack
缓存内存问题最容易暴露的路径：

```bash
ASAN_OPTIONS=detect_leaks=0:abort_on_error=1 \
  TF_KDNN_BLOCKING_LAYOUT=1 "$BENCH" --suite=regression --threads=16
```

注意部分插桩的语义边界：asan 只对接入层的编译单元生效，KDNN 内部 malloc/new、栈、
全局内存的越界全敏；但 TF 用自身 allocator 池管理的 tensor 内存不在 asan 红区保护
范围内，恰好落在池内的越界可能漏检。需要全敏时另行做 TF 全量 asan 构建（耗时长）。

## 正确性回归与 prepack A/B


```bash
TF_KDNN_BLOCKING_LAYOUT=0 "$BENCH" --suite=regression --threads=1
TF_KDNN_BLOCKING_LAYOUT=1 "$BENCH" --suite=regression --threads=1
TF_KDNN_BLOCKING_LAYOUT=1 "$BENCH" --suite=regression --threads=16

# 强制 NEON；不要把 KDNN_FORCE_NEON=0 当成关闭，代码检测的是变量存在
KDNN_FORCE_NEON=1 TF_KDNN_BLOCKING_LAYOUT=1 \
  "$BENCH" --suite=regression --threads=16
```

默认 ISA 由 KDNN 选择。运行默认路径前确保 `KDNN_FORCE_NEON` 未设置。
prepack 开关必须分进程测试：adapter 首次读取后静态缓存环境变量。

回归模式使用内置 shape、转置和融合配置，强制正确性模式，保留用户线程、种子及容差。
覆盖 MatMul、BatchMatMul 的 FP32 入口（无 V2/V3 算子）；2～5D、共享 RHS/LHS、
交叉广播、高维 batch=1、NN/NT/TN/TT、prepack 门槛附近、空输出和 K=0、Bias/Relu。
还在同一 Session 内测试 RHS 换新 buffer、重复执行以及 M 改变。
不测试同地址原地修改 RHS：当前 prepack 缓存假设权重不可变，该情形不在其契约内。

参考结果独立计算 batch 广播索引，double 累加。默认使用从 Eigen
`bench/tensor_contract_tool.cpp` 迁移的 `gemm-roundoff` 规则，逐元素判定：

```text
absrel = atol + rtol * abs(ref)
roundoff = max_k(abs(Aik * Bkj)) * 2^ceil(log2(K)) * 2^-23
allowed = max(absrel, roundoff)
abs(actual - ref) <= allowed
```

K=0 时 roundoff=0。`--error_bound=absrel` 可恢复仅使用 absrel 的判定。
Bias/Relu 融合暂时始终使用 absrel，输出 `error_bound_requested` 和
`error_bound_effective` 明确区分请求值与生效值。该 roundoff 规则不是所有累加顺序
及融合运算的通用严格误差上界。reference 仍为 double，不迁移 Eigen 高维 FP32 reference。

`roundoff_accepted` 统计超过 absrel、但在 roundoff 范围内的元素数量；每次检查分别
输出最多 5 条放宽通过和失败样本，包含展平后的 batch 编号、row/col、actual/ref、
各阈值和 max_product。NaN/Inf 失败。首次和第二次执行均检查，
从而覆盖首次执行与可能的缓存复用；大 shape 的完整参考计算可能耗时较长。

数值 PASS 不表示 KDNN/prepack 命中。工具明确打印 `backend=unverified`；是否命中
只能看 VLOG 日志或进程内计数：

- 首次把权重打包成 blocked layout 时打印一条：
  `KDNN prepacked weights for op <节点名>, shape=..., layout=..., bytes=...`
  （`third_party/KDNN/kdnn_weights_cache.h`），`shape` 是参与打包的权重形状。
- 命中已有缓存时打印：`KDNN reused prepacked weights for op <节点名>, shape=...`。
- 也可以直接读计数：`PackedWeightsCache::PackCount()` / `HitCount()`（同文件），
  单测 `kdnn_batch_matmul_prepack_test.cc` 即按此断言。
- 打开日志：`TF_CPP_VMODULE=kdnn_weights_cache=1`（推荐，只开这个文件），或
  `TF_CPP_MIN_VLOG_LEVEL=1`（全局）。`TF_CPP_MIN_LOG_LEVEL=0` 无效，它只控制
  INFO 及以上级别，管不到 VLOG。

无日志不等于报错：转置 A 会走 TF fallback，强制 NEON 时转置 B 也会 fallback；
复杂广播可走普通 KDNN 权重而不 prepack。普通 KDNN 执行与 fallback 没有计数断言，
不能把本工具输出当作这些路径的命中证明。

## 性能解释

`first_us` 包含首次 Session 执行初始化以及可能的 reorder；后续先执行一次复用调用，
再做 warmup 和 iters 次采样，输出 `mean_us`、最近秩 P50/P99、GFLOPS。
计时包含 Session::Run、feed/fetch、TF 调度与输出分配；不含参考计算和输入生成。
GFLOPS 按 `2 * 输出batch数 * M * N * K` 计算，不计 bias/激活操作。

用同一个二进制、shape、线程和绑核配置做 OFF/ON 交替多轮，比较中位数及离散程度。
不要以小矩阵的 Session 计时推断纯 GEMM kernel 吞吐，也不要用单轮 P99 作稳定结论。
