# FP32 MatMul LLT 功能测试

目标：验证当前 TF→KDNN 稠密 MatMul 接入的数值、shape、广播、转置、prepack 边界、
缓存生命周期与工具自身错误处理。不是性能收益测试，也不声称覆盖 KDNN 所有算子。

## 编译与执行

先按上级 README 编译新版 `kdnn_matmul_bench`（需要支持 `--data`）。在 v2.20 目录：

```bash
# 完整测试：6 个配置，按顺序执行，日志存入新建的临时目录
python3 tools/kdnn_matmul/llt/run_llt.py

# 快速测试；--output 必须是不存在的新目录，防止覆盖结果
python3 tools/kdnn_matmul/llt/run_llt.py --profiles=on_t1 --output=/tmp/matmul_llt_my_run

# 只跑某组，用现有 --cases 接口即可
TF_ENABLE_ONEDNN_OPTS=0 TF_KDNN_BLOCKING_LAYOUT=1 \
  ./bazel-bin/tools/kdnn_matmul/kdnn_matmul_bench \
  --cases=tools/kdnn_matmul/llt/02_batch_broadcast.cases --mode=check --threads=4
```

脚本仅使用 Python 标准库。`--binary` 可指定二进制；`--timeout=120` 为每次子进程
的超时秒数。任意失败/超时最终返回 1，继续执行剩余任务。结果包含逐项日志与
`summary.json`。默认 ISA 由 KDNN 和硬件决定；强制 NEON 需在支持该接入的 AArch64 上运行。

## 用例分组

| 文件 | 用例数 | 检查重点 |
|---|---:|---|
| 01_2d_transpose | 40 | NN/NT/TN/TT；标量、向量、矩形、长宽不对称矩阵 |
| 02_batch_broadcast | 22 | 3/4/5D；共享 A/B；跨 rank；多轴交叉广播；高维 batch=1 |
| 03_tails_prepack | 61 | M=15/16/17；K×N=1023/1024/1025；Batch RHS 总元素 1024 边界；4/8/16/32/64 周围尾块 |
| 04_empty | 10 | M/N/K=0；零 batch 与 singleton 广播；多轴空张量 |
| 05_fusion | 16 | Bias、Bias+ReLU；四种转置；小 M 与 prepack 门槛 |
| 06_values_precision | 33 | 零/全一/矩形单位/交替正负/混合尺度；长 K=4095/4096/4097/8192；多随机种子 |

共 182 条文件用例，每条首轮与第二轮都比对 double reference。
另在每个配置执行已有 28 项内置回归：显式覆盖 MatMul、BatchMatMul（无广播）与 BatchMatMulV2
（广播）的 FP32 入口（TF 1.15 没有 V3 算子），以及同一 Session 的 RHS 替换、缓存复用、M 改变。文件用例没有跨行缓存，不能
用两个相邻 shape 代替这个生命周期测试。

`--data` 同时影响 A/B/bias：random 为 [-1,1] 均匀分布；zeros/ones 为常量；identity
在各个物理矩阵中填矩形单位阵、bias 为 0；alternating 按展平索引交替 ±1；scaled
对随机值循环乘 2^-8、1、2^8。每个 batch 的随机数据不同，可发现批次错位。
zeros/ones/identity/alternating 用例使用 absrel 且 atol=rtol=0，严格检查可精确表示的结果；
scaled/长 K 使用 gemm-roundoff。所有输入有限；未以随机数据测试 NaN/Inf 语义。

## 配置矩阵与判定

| profile | prepack | 线程 | ISA/内存限制 |
|---|---:|---:|---|
| off_t1 | 0 | 1 | 默认 |
| on_t1 | 1 | 1 | 默认 |
| on_t4 | 1 | 4 | 默认 |
| neon_off_t4 | 0 | 4 | 强制 NEON |
| neon_on_t4 | 1 | 4 | 强制 NEON |
| quota_t4 | 1 | 4 | blocked buffer 上限 1 字节，验证跳过 prepack 后仍正确 |

全量含 1092 个文件用例执行、168 个内置回归用例执行，以及 31 项负向/工具测试。
每个文件作为一个子进程任务，故 summary.json 的任务数不是矩阵用例数。
脚本清理继承的 ISA/prepack 配置，关闭 oneDNN，并设置
`TF_CPP_VMODULE=kdnn_weights_cache=1` 打开 adapter 缓存日志（VLOG 不受
`TF_CPP_MIN_LOG_LEVEL` 控制）。开启 prepack 的常规 profile，入口 suite 必须同时出现
`KDNN prepacked weights for op` 和 `KDNN reused prepacked weights for op`（suite 的
check 用例连续执行两次）；关闭 prepack 的 profile 必须两者都不出现；quota profile
必须出现 `KDNN prepack skipped` 且不出现 pack/reuse。fuzz 脚本在固定的
`num_threads_override` 用例上断言 pack/reuse，在 quota 用例上断言 skipped。
日志断言属于 profile 级命中证据，不是每一条用例的 KDNN/fallback 计数断言。
NEON 转置 B、转置 A 等 fallback 场景仍应数值正确。

负向检查包括：K 不匹配、广播不兼容（含零维）、双方 rank 超限、负维度、shape 格式、
元素数溢出、内存上限、线程/迭代/容差/模式错误、高维融合、未知参数。
期望退出码必须为 1 且包含指定诊断；崩溃、超时不能当作“预期失败”。
另测试空/缺失 cases 文件、cases/suite 冲突、CRLF/注释、失败后继续和逐行参数隔离；
以零容差验证 absrel 拒绝舍入差异、roundoff 接受差异，并运行性能模式冒烟检查。

## 范围限制

- 当前工具仅 FP32，未覆盖 F16/BF16/复数、稀疏 MatMul 或其他 KDNN 算子。
- TF Tensor 连续存储；不覆盖任意 stride、非连续视图、任意轴置换或用户传 blocked buffer。
- 未覆盖多请求并发争用同一 OpKernel、同地址可变权重、分配失败注入及 sanitizer 检查。
- 无逐 case 后端计数，因此数值正确不等于所有期望路径都已被自动断言。
- NaN/Inf、subnormal/FTZ、极端溢出输入的业务语义需另建专项测试。
- 六维以上在工具入口拒绝，不能据此验证 TF 六维 fallback 的正确性。
