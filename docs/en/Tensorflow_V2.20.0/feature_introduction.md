# Feature Introduction

<!-- md-trans-meta sourceCommit=e7a0fe3fb64a43f5fadc1652e65b805d8d31d3ce translatedAt=2026-11-26T06:48:54.835Z pushedAt=2026-11-26T08:29:14.144Z -->

This document describes the TensorFlow FAGO static graph fusion feature, covering its basic concepts, software architecture, supported operators, and input/output constraints. It applies to performance optimization scenarios for high-concurrency inference based on TensorFlow.

## TensorFlow KDNN Kernel Optimizations

### Overview

This section introduces the basic concepts and implementation principles of the TensorFlow KDNN kernel optimizations feature.

To improve TensorFlow inference performance, Kunpeng BoostKit proposes the TensorFlow KDNN kernel optimizations solution. KDNN is a high-performance operator library for Kunpeng processors, providing deeply optimized implementations of core inference operators such as GEMM, Softmax, and sparse matrix multiplication, fully leveraging Kunpeng processor hardware features. By referencing the KDNN high-performance operator library, TensorFlow uses the dispatch component at the original Kernels implementation layer to distribute KDNN-supported operators to the KDNN backend. KDNN submits computation tasks to the framework thread pool for unified scheduling, reusing the framework thread pool to reduce the time overhead of thread creation and destruction.

- **KDNN kernel optimizations**: When the KDNN optimization feature is enabled, KDNN is invoked if the operator inputs and outputs meet the constraints; otherwise, the TensorFlow open-source interface is used. KDNN submits computation tasks to the framework thread pool for unified scheduling, reusing the framework thread pool.

- **Sparse matrix multiplication densification optimization**: When the KDNN optimization feature and this optimization are enabled, if the operator meets the conditions of sparsity no greater than 0.5 and at least 2^13 non-zero elements, the sparse matrix is converted to a dense matrix for computation.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> The KDNN optimization feature is integrated into TensorFlow through compilation options and a code patch, adding KDNN feature environment variables based on TensorFlow 2.20.

### Software Architecture

The software architecture of KDNN integrated with TensorFlow is shown in [Figure 1](#fig4919356464).

**Figure 1**  Software architecture of KDNN integrated with TensorFlow<a name="fig4919356464"></a>

![Software architecture of KDNN integrated with TensorFlow](./figures/software-architecture-of-kdnn-integrated-with-tensorflow.png "Software architecture of KDNN integrated with TensorFlow")

### Specifications

This section describes the operators that currently support the KDNN kernel optimizations feature and their usage specifications.

The constraints of operators that support the KDNN kernel optimizations feature are shown in [Table 1](#table8731173784819).

**Table 1** KDNN kernel optimizations feature support scope

<a name="table8731173784819"></a>

| Operator Name | Data Type Constraint | Dimension Constraint | Other Constraints |
| --- | --- | --- | --- |
| ConcatV2 | fp32, fp16, bf16, int32, int8, or uint8 | None | None |
| BatchMatMul | fp32 | 2D-5D | None |
| SparseMatMul | fp32 | 2D | The number of columns in the output matrix is not less than 32. |
| Einsum | fp32 | None | None |
| Sigmoid | fp32 | Any non-empty dimension | None |
| FloorMod | int64 or fp32 | Any non-empty dimension | None |
| Softmax | fp32 | 2D | Only softmax operations along the second dimension (row) are supported. |

### Application Scenarios

The TensorFlow KDNN kernel optimizations feature is mainly used in high-concurrency inference scenarios, delivering improved throughput and a significant reduction in inference latency.

### Principles

This section describes the KDNN kernel optimizations to help users use them more effectively.

#### KDNN Thread Passthrough

**Figure 2** OMP parallelism<a name="fig19954351104320"></a><a id="omp-parallel"></a>

![OMP parallelism](figures/omp-parallelism.png "OMP parallelism")

As shown in [**Figure 2**](#omp-parallel), in the OMP version of KDNN, each operator creates *N* OMP threads for computation, and *M* concurrent kernels create `M × N` OMP threads.

**Figure 3** Passthrough to the threadpool<a name="fig1203165984517"></a><a id="passthrough-to-the-threadpool"></a>

![Passthrough to the threadpool](figures/passthrough-to-the-threadpool.png "Passthrough to the threadpool")

As shown in [**Figure 3**](#passthrough-to-the-threadpool), when KDNN kernel optimizations are enabled, the KDNN operators support thread passthrough: the computation tasks of operators are directly submitted to the framework thread pool for unified scheduling and execution, instead of creating separate OMP threads. This not only reduces the overhead of thread creation and destruction, but also avoids the problem of thread count explosion when the number of concurrent kernels increases. In passthrough mode, the number of threads is uniformly controlled by the framework thread pool, and no separate thread count configuration is required for KDNN operators.

#### Sparse Matrix Multiplication Densification

**Figure 4**  Sparse matrix multiplication densification<a name="fig19954351104321"></a><a id="sparse-matrix-multiplication-densification"></a>

![Sparse matrix multiplication densification](figures/sparse-matrix-multiplication-densification.png "Sparse matrix multiplication densification")

As shown in [**Figure 4**](#sparse-matrix-multiplication-densification), when the optimization feature is enabled, the sparse matrix multiplication operator converts the sparse matrix to a dense matrix and uses the `KDNN::Gemm` interface when the number of non-zero elements is no less than 8,192 and the sparsity is no greater than 0.5.

## EmbeddingTableLookup Operator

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

```output
indices = [[0, 0], [0, 2], [1, 1]]
values = [1.0, 3.0, 2.5]
dense_shape = [3, 4]  
```

### Arm Optimization Design

On the Arm64 platform, the EmbeddingTableLookup operator has been optimized in the following aspects. These optimizations significantly improve the performance of the EmbeddingTableLookup operator on the Arm platform, making it suitable for high-concurrency recommendation model inference scenarios.

**Key-based Sharded Parallel Lookup**

- The key vector is partitioned among multiple worker threads using the TensorFlow shard parallel method.
- Each thread is responsible for key lookup within a specific range, which is suitable for batch request scenarios.

**Reducing Memory Allocation and Expansion Overhead**

- The original method reserves memory based on the "maximum possible value" via `reserve(key_cnt * emb_dim)`, but the actual result is usually much smaller than this value, leading to memory waste.
- The optimized implementation first performs a count through `shard_results` to obtain the exact `value_tensor_size`, and then allocates the final output in a single operation.

**Eliminating Intermediate Vector Buffering for Direct Tensor Writes**

- The original method first accumulates results into an intermediate vector, and then copies them to the output tensor.
- The optimized implementation first calculates the total size, directly allocates the output tensor, and then writes the results straight into it, cutting down on extra memory copy overhead.

## TensorFlow ANNC Static Graph Fusion

### Overview

This section introduces the basic concepts and implementation principles of the TensorFlow ANNC static graph fusion optimization feature.

To improve TensorFlow inference performance, Kunpeng BoostKit proposes a TensorFlow ANNC static graph fusion optimization solution. Kunpeng BoostKit provides multiple custom operators, and during the graph optimization phase, the remapper mechanism is used to replace computation subgraphs that match specific characteristics with custom operators. Static graph fusion achieves end-to-end performance improvement by eliminating intermediate memory overhead and optimizing memory access logic.

**ANNC static graph fusion includes two types of operators**:

**CPU operators (Embedding fusion operators for CPU inference)**:

- KPFusedEmbeddingActionIdGather
- KPFusedGather
- KPFusedEmbeddingPadding
- KPFusedEmbeddingPaddingFast
- KPFusedSparseDynamicStitch
- KPFusedSparseDynamicStitchSum/Mean/SqrtN (including the Fast variant)
- KPFusedSparseReshape
- KPFusedSparseSegmentReduce
- KPFusedSparseSegmentReduceNonzero
- KPFusedSparseSelect

**GPU operator (FlashAttention fused operator for GPU inference, requiring CUDA support)**:

- FlashAttentionForward

The ANNC static graph fusion feature is integrated into TensorFlow through a code patch, added on top of TensorFlow v2.20.
When the ANNC static graph fusion feature is enabled, if a subgraph of the computational graph conforms to a specific structure and its inputs and outputs satisfy the constraints, the eligible subgraph will be replaced with the corresponding custom operator during the graph optimization phase.

### Software Architecture

The software architecture of ANNC static graph fusion is shown in [Figure 5](#fig4919356463).

**Figure 5**  Software architecture of ANNC static graph fusion<a name="fig4919356463"></a>

![Software architecture of ANNC static graph fusion](./figures/Software%20architecture%20of%20ANNC%20static%20graph%20fusion%20FlashAttentionForward%20.png)

### Specifications

This section describes the currently supported custom operators and their usage constraints.

#### CPU Operators

##### KPFusedEmbeddingActionIdGather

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

##### KPFusedGather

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

##### KPFusedEmbeddingPadding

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

##### KPFusedEmbeddingPaddingFast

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

##### KPFusedSparseDynamicStitch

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

##### KPFusedSparseDynamicStitchSum/Mean/SqrtN

**Open-Source Subgraph Structure**

![KPFusedSparseDynamicStitchReduce](./figures/KPFusedSparseDynamicStitchReduce.png)

The KPFusedSparseDynamicStitchSum/Mean/SqrtN operator fuses a segment-reduction subgraph composed of "ParallelDynamicStitch + SparseSegmentSum/SparseSegmentMean/SparseSegmentSqrtN", merging the shard collection and stitching of multiple embedding tables and segment reduction (sum, mean, or scaling by sqrt(N)) into a single fused operator. When the number of embedding tables participating in the stitching is a power of 2, the graph optimizer automatically selects the Fast variant with better memory access performance (KPFusedSparseDynamicStitchFastSum/FastMean/FastSqrtN).

**Input/Output Constraints**

| Input Name | Data Type | Shape |
| -------- | -------- | ---- |
| Input 1    | int64    | Tensor |
| Input 2    | float    | Non-empty list of 2D tensors |
| Input 3    | int64    | 2D Tensor |
| Input 4    | int32    | [2]  |
| Input 5    | int32    | [2]  |
| Input 6    | int32    | [2]  |

| Output Name | Data Type |
| -------- | -------- |
| Output 1 | float |

##### KPFusedSparseReshape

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

##### KPFusedSparseSegmentReduce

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

##### KPFusedSparseSegmentReduceNonzero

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

##### KPFusedSparseSelect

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

#### GPU Operator

##### FlashAttentionForward

**Open-Source Subgraph Structure**

![FlashAttentionForward](figures/FlashAttentionForward.png "Open-source operator subgraph of FlashAttentionForward")

**Input/Output Constraints**

| Input Name | Data Type | Shape |
| -------- | ----------- | ------- |
| Input 1    | float       | 3D Tensor |
| Input 2    | float       | 3D Tensor |
| Input 3    | float       | 3D Tensor |
| Input 4    | float       | 2D Tensor |

| Output Name | Data Type | Shape |
| -------- | -------- | ------- |
| Output 1    | float    | 3D Tensor |
| Output 2    | float    | 2D Tensor |

**This operator is a GPU operator and requires CUDA environment support.**

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> When Embedding operator fusion is enabled, if a subgraph meeting the requirements exists, it will be replaced with the corresponding custom operator during the graph optimization phase; otherwise, the open-source TensorFlow interface is used.

### Application Scenarios

TensorFlow ANNC static graph fusion is mainly used in high-concurrency inference scenarios, delivering improved throughput and a significant reduction in inference latency.

- **CPU operators**: Suitable for CPU-only inference scenarios, optimizing Embedding layer computation.
- **GPU operators**: Suitable for GPU inference scenarios and require CUDA environment support.

### Principles

This section describes the ANNC static graph fusion optimization feature to help users better utilize it.

After ANNC static graph fusion is enabled, a subgraph meeting the requirements is replaced with the corresponding custom operator during the graph optimization phase, thereby reducing intermediate memory overhead, optimizing memory access logic, and achieving end-to-end performance improvement.

**Figure 6**  Operator fusion principle<a name="fig4919356474"></a>

![ANNC static graph fusion principle](figures/ANNC-static-graph-fusion-principle.png "ANNC static graph fusion principle")

## Change History

| Version | Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | This is the first official release.|
