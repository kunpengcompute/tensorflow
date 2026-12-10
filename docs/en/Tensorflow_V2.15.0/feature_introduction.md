# Feature Introduction

<!-- md-trans-meta sourceCommit=b8eec6cd7560e121c73da4928b2b64ce4bc97e2b translatedAt=2026-11-26T06:48:54.835Z pushedAt=2026-11-26T08:29:14.144Z -->

This document describes the Kunpeng BoostKit TensorFlow inference optimization features, covering KDNN thread passthrough, SparseMatmul multi-threading optimization, the EmbeddingTableLookup operator, ANNC static graph fusion, ANNC graph compilation optimization, and TF Serving thread scheduling optimization. It is intended for users who need to improve TensorFlow inference throughput and reduce inference latency.

## TensorFlow KDNN Thread Passthrough

### Overview

This section introduces the basic concepts and implementation principles of the TensorFlow KDNN thread passthrough optimization feature.

To improve TensorFlow inference performance, Kunpeng BoostKit proposes a TensorFlow KDNN thread passthrough optimization solution. KDNN provides high-performance implementations of core inference operators based on Kunpeng processor hardware. At the original Kernels implementation layer, a dispatch component distributes KDNN-supported operators to the KDNN backend. KDNN thread passthrough submits computational tasks to the framework thread pool for unified scheduling through KDNN, reusing the framework thread pool and reducing the time overhead of thread creation and destruction.

**KDNN thread passthrough**: When the KDNN optimization feature is enabled, if the operator input/output meets the constraints, the KDNN library is invoked; otherwise, the open-source TensorFlow interface is used. KDNN submits computational tasks to the framework thread pool for unified scheduling, reusing the framework thread pool. The KDNN optimization feature is integrated into TensorFlow through compilation options and code patches, with a KDNN feature switch added based on TensorFlow 2.15.

### Software Architecture

The software architecture of KDNN integrated with TensorFlow is shown in [Figure 1](#fig4919356464).

**Figure 1**  Software architecture of KDNN integrated with TensorFlow<a id="fig4919356464"></a>

![Software architecture of KDNN integrated with TensorFlow](figures/software-architecture-of-kdnn-integrated-with-tensorflow.png "Software architecture of KDNN integrated with TensorFlow")

### Specifications

This section describes the operators that currently support the KDNN thread passthrough feature and their usage specifications.

The constraints of operators that support the KDNN thread passthrough feature are shown in [Table 1](#table8731173784819).

**Table 1** KDNN thread passthrough feature support scope

<a id="table8731173784819"></a>

| Operator Name | Data Type Constraint | Dimension Constraint | Other Constraints |
| --- | --- | --- | --- |
| ConcatV2 | fp32, fp16, bf16, int32, int8, or uint8 | None | None |
| BatchMatMul | fp32 | 2D-5D | None |
| SparseMatmul | fp32 | 2D | The number of columns in the output matrix is not less than 32. |
| Einsum | fp32 | None | None |
| Sigmoid | fp32 | Any non-empty dimension | None |
| FloorMod | int64 or fp32 | Any non-empty dimension | None |
| Softmax | fp32 | 2D | Only softmax operations along the second dimension (row) are supported. |

### Application Scenarios

The TensorFlow KDNN thread passthrough optimization feature is primarily used in high-concurrency inference scenarios, delivering improved throughput and significantly reduced inference latency.

### Principles

This section describes the optimization feature of KDNN thread passthrough to help users better utilize it.

**Figure 2**  OMP parallelism<a name="fig19954351104320"></a><a id="omp-parallel"></a>

![OMP parallelism](figures/omp-parallelism.png "OMP parallelism")

As shown in [**Figure 2**](#omp-parallel), in the OMP version of KDNN, each operator creates *N* OMP threads for computation, and *M* concurrent kernels create `M × N` OMP threads.

**Figure 3** Passthrough to the threadpool<a name="fig1203165984517"></a><a id="passthrough-to-the-threadpool"></a>

![Passthrough to the threadpool](figures/passthrough-to-the-threadpool.png "Passthrough to the threadpool")

As shown in [**Figure 3**](#passthrough-to-the-threadpool), when thread passthrough is enabled, the framework thread pool is reused. KDNN submits computation tasks to the framework thread pool for unified scheduling, which reduces thread creation overhead and avoids the problem of thread count explosion.

## SparseMatmul Multi-threading Optimization

### Overview

The SparseMatmul operator belongs to the KDNN operator library and is used to compute the product of a sparse matrix and a dense matrix, supporting single-precision FP32 input. This operator serves as the core component of the NN layer in recommendation models.
The operator is designed based on the Compressed Sparse Row (CSR) storage structure, achieving efficient utilization of computation and memory access by skipping zero blocks during the loading and computation stages. The core computation kernel has been SIMD-optimized for the Kunpeng platform, supports the NEON instruction set, and implements multi-threading optimization.

### Optimization Design

The SparseMatmul multi-threading optimization includes the following key design aspects:

- **Data parallelism**: The output matrix is partitioned based on the column dimension, and each thread processes a distinct column block.
- **Lock-free design**: An independent buffer is allocated for each thread, avoiding synchronization overhead between threads and eliminating false sharing issues.
- **Load balancing**: The uniform slicing strategy is used to distribute workloads evenly across threads.
- **Memory optimization**: Memory-aligned allocation interfaces are used to improve SIMD vectorization execution efficiency.

In the following scenarios, the system automatically falls back to the serial algorithm to avoid the additional overhead introduced by multi-threaded scheduling:

- The thread pool is unavailable.
- Nested parallelism exists.
- Only single-threaded execution is used.

Through the parallelization transformation and execution path optimization of Sparse MatMul, the operator can more fully utilize hardware resources in multi-core CPU scenarios, thereby reducing computation time.

### Optimization Implementation

**Algorithm Logic**

- **Column sharding strategy**: Evenly divide the columns of the output matrix by the number of threads.
- **Thread-private buffer**: Allocate an independent computation buffer for each thread to avoid data contentions.
- **Parallel execution**: Reuse the framework thread pool, where KDNN submits computation tasks to the framework thread pool for unified scheduling.
- **Single-threaded fallback condition**: The serial algorithm is used when the thread pool pointer is null, the current execution is already within a parallel region, or the number of threads in the thread pool is less than or equal to 1.

**Interface Change**

The `ThreadpoolIface *tp` parameter is added to the API function signature to transfer the thread pool instance.

## EmbeddingTableLookup

### Overview

EmbeddingTableLookup is the core operator in the KEmbedding operator library, designed for efficient sparse embedding lookup operations in recommendation systems. This operator performs sparse embedding lookups by key from a preloaded resource table and outputs standard SparseTensor triplets (indices, values, dense_shape), delivering high performance and low latency.
A typical use case is to load an offline-built sparse embedding table into the inference process memory and then perform fast lookups for a batch of keys during inference, which suits the needs of the data processing layer in recommendation models.

### Usage Procedure

Using the EmbeddingTableLookup operator typically involves three steps.

1. Call `EmbeddingIndexToValueTable` to create a resource table handle.
2. Call `InitializeEmbeddingIndexToValueTableFromTextFile` to initialize the resource table from a binary file.
3. Call `EmbeddingTableLookup` to perform batch lookup.

The retention of `TextFile` in the name `InitializeEmbeddingIndexToValueTableFromTextFile` is due to historical naming; the input file actually read is not a text file, but a KEmbedding binary table file.

### File and Memory Organization

An Embedding table file consists of two parts:

- File header: stores metadata such as `total_key_size` and byte order.
- Data area: each key sequentially stores the number of valid dimensions, the valid dimension index array, and the corresponding float value array.

After loading is complete, the resource table is internally stored in a bucketed manner:

- The outer layer is an `std::vector` with a fixed number of buckets.
- Each bucket internally uses `absl::flat_hash_map<uint64_t, EmbeddingValue>`.
- The value consists of several `(valid_value_index, valid_value)` pairs.

### Example Description

Assume the following content is constructed:

- key `101` -> `(0, 1.0)`, `(2, 3.0)`
- key `202` -> `(1, 2.5)`

Use the following input for lookup:

```python
keys = [101, 202, 999]  
emb_dim = 4
```

The output result is:

```python
indices = [[0, 0], [0, 2], [1, 1]]
values = [1.0, 3.0, 2.5]
dense_shape = [3, 4]  
```

### Arm Optimization Design

On the Arm64 platform, the EmbeddingTableLookup operator has been optimized in the following aspects. These optimizations significantly improve the performance of the EmbeddingTableLookup operator on the Arm platform, making it suitable for high-concurrency recommendation model inference scenarios.

**Key-based Sharded Parallel Lookup**

- The key vector is partitioned among multiple worker threads using the TensorFlow shard parallel method.
- Each thread is responsible for key lookup within a specific range, which is suitable for batch request scenarios.

**Reducing Memory Allocation and Reallocation Overhead**

- The original method reserves memory based on the "maximum possible value" via `reserve(key_cnt * emb_dim)`, but the actual result is usually much smaller than this value, leading to memory waste.
- The optimized implementation first performs a count through `shard_results` to obtain the exact `value_tensor_size`, and then allocates the final output in a single operation.

**Eliminating Intermediate Vector Buffering for Direct Tensor Writes**

- The original method first accumulates results into an intermediate vector, and then copies them to the output tensor.
- The optimized implementation first calculates the total size, directly allocates the output tensor, and then writes the results straight into it, cutting down on extra memory copy overhead.

## TensorFlow ANNC Static Graph Fusion

### Overview

This section introduces the basic concepts and implementation principles of the TensorFlow ANNC static graph fusion optimization feature.

To improve TensorFlow inference performance, Kunpeng BoostKit proposes a TensorFlow ANNC static graph fusion optimization solution. Kunpeng BoostKit provides multiple custom operators, and during the graph optimization phase, the remapper mechanism is used to replace computation subgraphs that match specific characteristics with custom operators. Static graph fusion achieves end-to-end performance improvement by eliminating intermediate memory overhead and optimizing memory access logic. The following operators are currently supported:

- KPFusedEmbeddingActionIdGather
- KPFusedGather
- KPFusedEmbeddingPadding
- KPFusedEmbeddingPaddingFast
- KPFusedSparseDynamicStitch
- KPFusedSparseReshape
- KPFusedSparseSegmentReduce
- KPFusedSparseSegmentReduceNonzero
- KPFusedSparseSelect

The ANNC static graph fusion feature switch is integrated into TensorFlow via a code patch, added on top of TensorFlow v2.15.
When the ANNC static graph fusion feature is enabled, if a subgraph of the computational graph conforms to a specific structure and its inputs and outputs satisfy the constraints, the eligible subgraph will be replaced with the corresponding custom operator during the graph optimization phase.

### Software Architecture

The software architecture of ANNC static graph fusion is shown in [Figure 4](#fig4919356463).

**Figure 4**  Software architecture of ANNC static graph fusion<a id="fig4919356463"></a>

![Software architecture of ANNC static graph fusion](figures/software-architecture-of-the-annc-static-graph-fusion.png "Software architecture of ANNC static graph fusion")

### Specifications

This section describes the currently supported custom operators and their usage constraints.

#### KPFusedEmbeddingActionIdGather

**Open-Source Subgraph Structure**

![KPFusedEmbeddingActionIdGather](figures/1KPFusedEmbeddingActionIdGather.png "Open-source operator subgraph of KPFusedEmbeddingActionIdGather")

**Input/Output Constraints**

| Input Name | Data Type    | Shape   |
| ---------- | ------------ | ------- |
| Input 1    | int32/int64  | 2D Tensor |
| Input 2    | float        | 2D Tensor |
| Input 3    | int32/int64  | 2D Tensor |
| Input 4    | int32        | Scalar  |
| Input 5    | int32        | Scalar  |

| Output Name | Data Type |
| ----------- | --------- |
| Output 1    | float     |

#### KPFusedGather

**Open-Source Subgraph Structure**

![KPFusedGather](figures/2KPFusedGather.png "Open-source operator subgraph of KPFusedGather")

**Input/Output Constraints**

| Input Name | Data Type | Shape    |
| ---------- | --------- | -------- |
| Input 1    | float     | 2D Tensor |
| Input 2    | int64     | 2D Tensor |
| Input 3    | int32     | [2]       |

| Output Name | Data Type |
| ---- | ---- |
| Output 1    | int64    |
| Output 2    | int32    |
| Output 3    | float    |

#### KPFusedEmbeddingPadding

**Open-Source Subgraph Structure**

![KPFusedEmbeddingPadding](figures/3KPFusedEmbeddingPadding.png "Open-source operator subgraph of KPFusedEmbeddingPadding")

**Input/Output Constraints**

| Input Name | Data Type | Shape    |
| ---------- | --------- | -------- |
| Input 1    | int64     | [2]      |
| Input 2    | float     | 2D Tensor |
| Input 3    | int32     | Scalar   |
| Input 4    | int32     | [2]      |
| Input 5    | int32     | Scalar   |

| Output Name | Data Type |
| ----------- | --------- |
| Output 1    | int32     |
| Output 2    | float     |

#### KPFusedEmbeddingPaddingFast

**Open-Source Subgraph Structure**

![KPFusedEmbeddingPaddingFast](figures/4KPFusedEmbeddingPaddingFast.png "Open-source operator subgraph of KPFusedEmbeddingPaddingFast")

**Input/Output Constraints**

| Input Name | Data Type | Shape |
| -------- | -------- | ------- |
| Input 1    | int64    | [2]     |
| Input 2    | float    | 2D Tensor |
| Input 3    | int32    | Scalar    |
| Input 4    | int32    | [2]     |
| Input 5    | int32    | Scalar    |

| Output Name | Data Type |
| ----------- | --------- |
| Output 1    | int32     |
| Output 2    | int32     |

#### KPFusedSparseDynamicStitch

**Open-Source Subgraph Structure**

![KPFusedSparseDynamicStitch](figures/5KPFusedSparseDynamicStitch.png "Open-source operator subgraph of KPFusedSparseDynamicStitch")

**Input/Output Constraints**

| Input Name | Data Type | Shape |
| -------- | -------- | ----------------- |
| Input 1 | int64 | Tensor |
| Input 2 | float | Non-empty list of 2D tensors |

| Output Name | Data Type |
| -------- | -------- |
| Output 1 | float |

#### KPFusedSparseReshape

**Open-Source Subgraph Structure**

![KPFusedSparseReshape](figures/6KPFusedSparseReshape.png "Open-source operator subgraph of KPFusedSparseReshape")

**Input/Output Constraints**

| Input Name | Data Type    | Shape    |
| ---------- | ------------ | -------- |
| Input 1    | int64        | 2D Tensor |
| Input 2    | int32        | [2]      |
| Input 3    | int64        | [2]      |
| Input 4    | int32/int64  | Scalar   |

| Output Name | Data Type |
| ----------- | --------- |
| Output 1    | int64     |
| Output 2    | int64     |

#### KPFusedSparseSegmentReduce

**Open-Source Subgraph Structure**

![KPFusedSparseSegmentReduce](figures/7KPFusedSparseSegmentReduce.png "Open-source operator subgraph of KPFusedSparseSegmentReduce")

**Input/Output Constraints**

| Input Name | Data Type    | Shape    |
| ---------- | ------------ | -------- |
| Input 1    | float        | 2D Tensor |
| Input 2    | int32/int64  | 1D Tensor |
| Input 3    | int64        | 2D Tensor |
| Input 4    | int32        | [2]      |
| Input 5    | int32        | Scalar   |

| Output Name | Data Type |
| ----------- | --------- |
| Output 1    | float     |
| Output 2    | int32     |

#### KPFusedSparseSegmentReduceNonzero

**Open-Source Subgraph Structure**

![KPFusedSparseSegmentReduceNonzero](figures/8KPFusedSparseSegmentReduceNonzero.png "Open-source operator subgraph of KPFusedSparseSegmentReduceNonzero")

**Input/Output Constraints**

| Input Name | Data Type    | Shape    |
| ---------- | ------------ | -------- |
| Input 1    | float        | 1D Tensor |
| Input 2    | int32/int64  | 1D Tensor |
| Input 3    | int64        | 2D Tensor |
| Input 4    | int32        | [2]      |

| Output Name | Data Type |
| ----------- | --------- |
| Output 1    | int32     |
| Output 2    | int32     |
| Output 3    | float     |

#### KPFusedSparseSelect

**Open-Source Subgraph Structure**

![KPFusedSparseSelect](figures/9KPFusedSparseSelect.png "Open-source operator subgraph of KPFusedSparseSelect")

**Input/Output Constraints**

| Input Name | Data Type | Shape |
| -------- | -------- | ---- |
| Input 1    | int32    | Tensor |
| Input 2    | int32    | Tensor |
| Input 3    | int32    | Tensor |
| Input 4    | int32    | Scalar |
| Input 5    | int32    | Scalar |
| Input 6    | int32    | Scalar |
| Input 7    | int32    | Scalar |

| Output Name | Data Type |
| -------- | -------- |
| Output 1    | int32    |
| Output 2    | float    |
| Output 3    | float    |

> ![icon note](public_sys-resources/icon-note.gif) **NOTE**
> When Embedding operator fusion is enabled, if a subgraph meeting the requirements exists, it will be replaced with the corresponding custom operator during the graph optimization phase; otherwise, the open-source TensorFlow interface is used.

### Application Scenarios

TensorFlow ANNC static graph fusion is primarily used in high-concurrency inference scenarios, delivering improved throughput and significantly reduced inference latency.

### Principles

This section describes the ANNC static graph fusion optimization feature to help users better utilize it.

After ANNC static graph fusion is enabled, subgraphs meeting the requirements are replaced with corresponding custom operators during the graph optimization phase, thereby reducing intermediate memory overhead, optimizing memory access logic, and achieving end-to-end performance improvement.

**Figure 5** Operator fusion principle<a name="fig4919356474"></a>

![ANNC static graph fusion principle](figures/operator-fusion-principle.png "ANNC static graph fusion principle")

## TensorFlow ANNC Graph Compilation Optimization Feature (Legacy)

> ![icon note](public_sys-resources/icon-note.gif) **NOTE**
> This feature is frozen in a standalone Legacy patch and only supports direct application to the official TensorFlow `v2.15.0` baseline. It is not part of the currently maintained default profile, and compatibility with other feature patches is not guaranteed.

### Overview

This section describes the basic concepts and implementation principles of the TensorFlow Accelerated Neural Network Compiler (ANNC) for graph compilation optimization.

To improve the inference performance of TensorFlow Serving (hereinafter referred to as TF Serving), Kunpeng BoostKit proposes the TensorFlow ANNC graph compilation optimization solution. ANNC is a compiler focused on accelerating neural network computation, concentrating on accelerating recommendation inference performance through computational graph optimization, high-performance fusion operator generation and integration technologies, and efficient code generation and optimization capabilities. As an extended acceleration suite based on the Open eXternal Linear Algebra Compiler (OpenXLA), ANNC is released in the ANNC open-source repository of the openEuler community. It features Kunpeng-affinity optimization characteristics. It is integrated into the TensorFlow inference framework and eXternal Linear Algebra Compiler (XLA) through compilation options and code patches, adding TensorFlow graph fusion, XLA graph fusion, operator optimization, and constant folding optimization features based on TensorFlow Serving/TensorFlow 2.15.

- TensorFlow graph fusion: fusion and rewriting of graphs at the TensorFlow model level.
- XLA graph fusion: ANNC-driven XLA graph fusion.
- Operator optimization: ANNC-driven operator optimization.
- Constant folding optimization: ANNC-driven constant folding optimization.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE**
> OpenXLA is an open ecosystem consisting of high-performance, portable, and scalable machine learning infrastructure components.
> XLA is an open-source compiler for machine learning. It optimizes models from the TensorFlow framework, to enable efficient execution across various hardware platforms including GPUs, CPUs, and machine learning accelerators.

### Software Architecture

[**Figure 6**](#tf-serving-software-architecture) shows the TF Serving software architecture. [**Table 1**](#tf-serving-software-component-functions) describes the functions of each component.

**Figure 6** TF Serving software architecture<a name="fig2460131971612"></a><a id="tf-serving-software-architecture"></a>

![TF Serving software architecture](figures/tf-serving-software-architecture.png "TF Serving software architecture")

**Table 1** TF Serving software component functions<a id="tf-serving-software-component-functions"></a>

<a name="table17527817415"></a>

| Component Name | Description |
| --- | --- |
| TF Serving | A high-performance inference server designed specifically for TensorFlow model deployment. |
| SavedModel | A standardized model saving format provided by TensorFlow, which allows trained models to be imported, inferred, and retrained in different TensorFlow environments. |
| Graph Fusion | ANNC graph fusion module. |
| TensorFlow | An open-source machine learning framework primarily used for training and inference of deep learning models. |
| ANNC | An AI compiler optimized for machine learning models, capable of compiling models into high-performance executable code. |
| XLA Extension | ANNC's XLA-based extension component. |
| XLA | An open-source machine learning compiler. |
| Kernels | TensorFlow operator implementation. |

### Application Scenarios

The TensorFlow ANNC feature is mainly used in recommendation systems and advertising delivery. It can greatly improve inference performance for coarse-ranking models in high-concurrency scenarios, boosting throughput while significantly reducing latency.

### Principles

This section describes the TensorFlow/XLA optimization features to help users better utilize them.

**TensorFlow Graph Fusion**

Some subgraphs in TensorFlow models contain redundant computations. By identifying specific graph patterns, you can fuse multiple operators in the subgraphs into one fused operator. This avoids extra work, optimizes memory access, and improves model inference performance. For details, see [**Figure 7** TensorFlow graph fusion](#tensorflow-graph-fusion). This function enables graph fusion and rewriting at the TensorFlow model level on the frontend, and supports manual creation of custom fused operators on the backend.

**Figure 7** TensorFlow graph fusion<a name="fig836316691915"></a><a id="tensorflow-graph-fusion"></a>

![TensorFlow graph fusion](figures/tensorflow-graph-fusion.png "TensorFlow graph fusion")

**XLA Graph Fusion**

XLA provides multiple hardware-agnostic graph fusion optimization policies. However, the resulting cluster (including the fused parts) may still contain redundant computations. For example, sub-expressions are repeated or can be merged across different fusion operations. As shown in [**Figure 8** XLA graph fusion](#xla-graph-fusion), this function aims to identify redundant computations after fusion, such as the F1 operations in the figure, and eliminates redundant computations through pre-fusion policies, such as the fusion of the F4, F5, and F6 operations in the figure, to further improve the model inference efficiency.

**Figure 8** XLA graph fusion<a name="fig5154159193015"></a><a id="xla-graph-fusion"></a>

![XLA graph fusion](figures/xla-graph-fusion.png "XLA graph fusion")

**Operator Optimization**

This feature performs operator optimization across stages, including offloading the Matrix Multiplication (MatMul) operator to XLA, calling the General Matrix Multiplication (GEMM) operation interface provided by Open Basic Linear Algebra Subprograms (OpenBLAS), and replacing the Softmax function with a more efficient implementation. In addition, it identifies specific operation patterns to eliminate redundant computations and further improve the model inference performance. For example, in scenarios where multiple slices are concatenated, redundant slicing operations are removed.

**Constant Folding Optimization**

This function focuses on optimizing the packing overhead of constant operands in matrix multiplication operators. It applies to OpenBLAS call scenarios involving a matrix multiplication operator `C = A * B`, where at least one operand is a constant (for example, weight B in an inference model). The values and shape of such an operand are known at compile time and remain unchanged at runtime. When this optimization is not enabled, the ANNC compiler needs to pack and rearrange the constant operand to meet hardware memory access alignment and cache locality requirements, as shown in [**Figure 9** Data packing](#data-packing). Since the valid layout of the constant operand can be uniquely determined at compile time, the packing operation can be moved to the compilation phase in this scenario. When this optimization is enabled, the offline packing tool and the dedicated repack-free backend kpgeemm are used during compilation to completely eliminate the redundant runtime overhead, as shown in [**Figure 10** Constant folding workflow](#constant-folding-workflow).

**Figure 9** Data packing<a name="fig836316691916"></a><a id="data-packing"></a>

![Data packing](figures/data-packing.png "Data packing")

**Figure 10** Constant folding workflow<a name="fig836316691917"></a><a id="constant-folding-workflow"></a>

![Constant folding workflow](figures/constant-folding-workflow.png "Constant folding workflow")

For details about function configuration, see <a href="./quick_start.md">Quick Start</a>.

## TensorFlow Serving Thread Scheduling Optimization Feature (Legacy)

> ![icon note](public_sys-resources/icon-note.gif) **NOTE**
> This feature has been frozen in a standalone Legacy patch and is only supported for direct application to the official TensorFlow `v2.15.0` baseline. It is not part of the currently maintained default profile, and compatibility with other feature patches is not guaranteed.

### Overview

This section describes the basic concepts and implementation principles of the thread scheduling optimization feature for TensorFlow Serving.

Kunpeng BoostKit developed a thread scheduling optimization solution to enhance TF Serving inference performance. TensorFlow employs inter-operator thread pools to parallelize independent operators; this approach can lead to task contention in high-concurrency scenarios when multiple sessions share the same thread pool, substantially degrading computational efficiency for entire graphs. Kunpeng BoostKit's solution addresses this limitation through refined operator scheduling algorithms and advanced thread management optimizations, delivering significant throughput improvements for concurrent model inference.

Implemented as patches integrated into openEuler's `sra_tensorflow_adapter` repository, these optimizations introduce two new configuration parameters for TF Serving/TensorFlow v2.15:

- Batch operator scheduling (`--batch_op_scheduling`): Enables the operator scheduling optimization and XLA thread pool management optimization features. When single-core inference latency meets requirements, this option can be used to enhance concurrent processing capability and overall throughput.
- Thread affinity isolation (`--task_affinity_isolation`): Provides the following isolation methods: When TensorFlow scheduling is used, sequential core binding is recommended. When this option is enabled together with the `--batch_op_scheduling` option, and hyper-threading is enabled, interleaved core binding is recommended.

  - Sequential core binding allocates TensorFlow computing threads to the first K cores and TF Serving communication threads to remaining cores.
  - Interleaved core binding (applicable when hyper-threading is enabled) assigns TensorFlow threads to physical cores and TF Serving communication threads to virtual cores.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE**
> XLA serves as TensorFlow's optimizing compiler, specifically designed to enhance the execution speed of linear algebra operations. By transforming TensorFlow computational graphs into highly efficient, hardware-specific instructions, XLA delivers significant performance improvements.

### Software Architecture

[**Figure 11**](#tf-serving-software-architecture-1) shows the TF Serving software architecture. [**Table 1**](#tf-serving-component-functions) describes the functions of each module.

**Figure 11** TF Serving software architecture<a name="fig9660112419318"></a><a id="tf-serving-software-architecture-1"></a>

![TF Serving Software Architecture 0](figures/tf-serving-software-architecture-0.png "TF-Serving-Software-Architecture-0")

**Table 1** TF Serving component functions<a id="tf-serving-component-functions"></a>

<a name="table17527817415"></a>

| Module Name | Description |
| --- | --- |
| TF Serving | A high-performance inference server designed specifically for TensorFlow model deployment. |
| TensorFlow | An open-source machine learning framework primarily used for training and inference of deep learning models. |
| SavedModel | A standardized model serialization format provided by TensorFlow, enabling trained models to be imported, inferred, and retrained across different TensorFlow environments. |

### Application Scenarios

The TF Serving thread scheduling optimization feature delivers adaptable solutions for diverse inference workloads:

- It can greatly improve inference performance for coarse-ranking models in high-concurrency scenarios, boosting throughput while significantly reducing latency.
- Effectively optimizes latency-sensitive, low-concurrency scenarios through proper thread management parameter configuration.

### Principles

This section details TensorFlow Serving's thread pool architecture for inference, clarifying the principles of the feature to guide optimal configuration decisions.

**Figure 12** TensorFlow Serving thread pool overview<a name="fig158087456394"></a><a id="tf-serving-thread-pool-overview"></a>

![TensorFlow Serving thread pool overview](figures/tf-serving-thread-pool-overview.png "TF Serving thread pool overview")

The inference threads in TensorFlow Serving fall into two functional categories: communication threads and computing threads.

Communication threads:

- `grpcpp_sync_ser` threads manage client inference requests (including parsing, inference triggering, and response delivery).

Computing threads:

- `tf_Compute` threads coordinate parallel tasks across operators.
- `tf_numa_-1_Eige` threads execute intra-operator parallel tasks.

XLA-enabled deployments create threads for XLA computation.

- `host_executor` threads coordinate parallel tasks across XLA operators.
- `tf_XLAEigen` threads execute intra-XLA-operator parallel tasks.

[**Figure 13** Inference request handling process](#inference-request-handling-process) shows the overall inference request handling process.

**Figure 13** Inference request handling process<a name="fig1746025495015"></a><a id="inference-request-handling-process"></a>

![Inference request handling process](./figures/Inference-request-handing-process.png "Inference request handling process")

Client inference requests are parsed by `grpcpp_sync_ser` threads before triggering session-based inference execution. Parallel operator processing occurs through `tf_Compute`/`host_executor` threads, with `tf_numa_-1_Eige`/`tf_XLAEigen` threads handling intra-operator parallel computing.

Kunpeng BoostKit improves the operator scheduling algorithm and uses batch operator scheduling. [**Figure 14** Inference process after optimization](#inference-process-after-optimization) shows the overall inference process.

**Figure 14** Inference process after optimization<a name="fig1321324116542"></a><a id="inference-process-after-optimization"></a>

![Inference process after optimization](figures/inference-process-after-optimization.png "Inference process after optimization")

Client inference requests are parsed by `grpcpp_sync_ser` threads before triggering session-based inference, with operators running sequentially in `tf_Compute` threads (disabling intra-operator parallelism).

This optimization reduces cross-session interference, enabling lower per-session inference latency, improved TensorFlow Serving concurrency, and additional gains from thread affinity isolation between communication and computing threads.

The thread scheduling feature enables:

- Batch operator scheduling (via `--batch_op_scheduling`) for enhanced throughput in high-concurrency scenarios
- Optimized XLA thread pool management, enabled alongside batch operator scheduling, to schedule XLA operators onto the current thread, thereby reducing context switching overhead.
- Configurable thread affinity isolation (via `--task_affinity_isolation`) for binding communication and computing threads to different CPU cores

For details about function configuration, see <a href="./quick_start.md">Quick Start</a>.

## Change History

| Version | Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-09-30 | This is the first official release. |
