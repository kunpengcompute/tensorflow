# Features

This document describes how Kunpeng TensorFlow V1.15.0 implements KDNN operator optimization and ANNC fused operator optimization, and when each one applies. Use it to decide whether a given inference model benefits from these optimizations and what changes when they are enabled. Familiarity with the TensorFlow 1.15 execution flow and the matrix multiplication call path is assumed.

## TensorFlow KDNN Operator Optimization

### Introduction

KDNN is a high-performance operator library for Kunpeng processors. It provides NEON and SVE implementations of inference-critical operators such as matrix multiplication. Kunpeng TensorFlow dispatches qualifying operators to KDNN at the kernel level, while the underlying library is supplied separately by the KDNN package.

KDNN does not create its own threads. The framework prepares the thread pool before invoking an operator, and KDNN uses that pool directly through the adapter layer, so only one set of threads exists.

For inference workloads where weights stay constant, this release adds two optimizations on the KDNN path:

- **Blocked layout**: constant weights are reordered once into the internal blocked format and reused on subsequent executions.
- **Cost-model thread partition**: the split is decided from the work each thread actually carries instead of a fixed even division, improving load balance.

### Architecture

The KDNN path has three layers.

| Layer | Responsibility | Location |
| --- | --- | --- |
| TensorFlow kernel | Decides whether an operator qualifies, calls KDNN, otherwise falls back to the native implementation | `tensorflow/core/kernels/` |
| KDNN adapter | Tensor description conversion, thread pool hand-off, packed weight cache | `third_party/KDNN/` |
| KDNN library | Actual computation, NEON or SVE kernels selected at run time | KDNN package |

The adapter converts TensorFlow shapes and memory order into KDNN tensor descriptions, passes the framework thread pool as the parallel interface, and maintains the packed weight cache.

During graph optimization, matrix multiplication nodes whose right operand is constant are marked so that the cache can tell whether the weight stays unchanged for the session.

### Specifications

| Operator | Data type | Notes |
| --- | --- | --- |
| MatMul | float32 | Runs on CPU |
| BatchMatMul | float32 | Runs on CPU, rank 2 to 5 |
| _FusedMatMul | float32 | BiasAdd and BiasAdd+Relu only; left matrix not transposed; bias length equals the output column count |

Blocked layout applies only when the thresholds below are met. Smaller matrices keep the plain path so that packing cost does not exceed the gain.

| Condition | MatMul | BatchMatMul |
| --- | --- | --- |
| Rows of the left matrix (m) | At least 16 | At least 16 |
| Weight dimensions k and n | Both greater than 0 | Not applicable |
| Weight size | k at least 1024, or n at least ceil(1024/k) | At least 1024 elements |
| Transposed weight | Must not be transposed | Must not be transposed |
| Batch broadcast | Not applicable | Broadcast is not supported; the right-hand matrix may only align when its batch dimension is 1 |
| Weight rank | 2 | 2 to 5 |

The checks live in `third_party/KDNN/kdnn_weights_cache.h` (MatMul at line 61, BatchMatMul at line 75) and `third_party/KDNN/kdnn_tensor_descriptor.h` (rank at line 41).

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> When a condition is not met, no error is raised. The operator falls back to the native implementation with identical results and different performance.

### Application Scenarios

- Inference services where weights are constant and the same shapes run repeatedly.
- NLP and recommendation models with small batches and wide reduction dimensions.
- Models already using KDNN that want to cut weight preparation cost and improve thread balance.

Blocked layout gives no benefit when weights change on every request, because packing cannot be reused.

### Implementation

#### Thread hand-off

TensorFlow passes the session thread pool when an operator runs. The adapter converts it into the parallel interface KDNN expects, and KDNN kernels submit work through it instead of creating threads.

The thread count therefore matches the framework setting (`TF_NUM_INTRAOP_THREADS`), and no second pool competes for the same cores.

![KDNN thread hand-off and cost model](figures/KDNN-thread-handoff-and-cost-model.png "KDNN thread hand-off and cost model")

#### Blocked layout for weights

The plain path copies weights into the layout kernels expect on every execution. In inference, weights are constant, so this copy is only needed once.

With the feature enabled, the first use of a weight reorders it into the blocked format and stores it in the cache. Later executions reference the cached buffer. The cache key covers shape, data type and layout, not the weight content. Packing only applies to weights the graph analysis proves constant, and a constant cannot change during the lifetime of a graph, so an entry never has to be invalidated by a content change; a non-constant weight never reaches the packing path at all.

![KDNN blocked weight layout](figures/KDNN-blocked-weight-layout-flow.png "KDNN blocked weight layout")

Cache size is capped at 256 MiB by default and can be changed with an environment variable. Once the cap is reached no new packing request is accepted; existing entries keep being reused and new weights use the plain path.

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> The cache belongs to the operator instance and lives as long as the model.

#### Cost-model thread partition

A multi-threaded matrix multiplication splits the output among threads. An even split leaves some threads idle when blocks differ in cost.

The cost model estimates the work of each output block, then chooses the number and size of blocks so that threads carry comparable work. It changes only how the work is executed, never the result.

The model is off by default and enabled with `KDNN_COST_MODEL=on`.

## TensorFlow ANNC Fused Operator Optimization

### Introduction

ANNC is a standalone fusion plugin and is not shipped with this patch. It reads the graph through the TensorFlow graph optimization interface, replaces a qualifying matrix multiplication subgraph with a single fused node, and lets the ANNC backend generate a kernel for that shape.

TensorFlow 1.15 does not contain ANNC fusion code. The plugin is loaded as a preloaded shared library, graph rewriting runs in a separate process, and the fused operator uses the framework thread pool, consistent with the KDNN path.

### Application Scenarios

Inference models where matrix multiplication and its variants (such as tensordot forms) dominate, with constant weights.

### Implementation

A subgraph is fused only when all three conditions hold:

- The weight comes from a constant node, has rank 2, and the data is contiguous.
- The output shape, data type and memory order match those before fusion.
- The shape falls within the range where the backend can generate a dedicated kernel.

If any condition fails, the subgraph stays unchanged.

Execution has two paths: load a prebuilt kernel when the weight is constant and the kernel was generated offline, or generate and cache one on first execution for the actual shape.

If rewriting fails, the original graph is returned and the model still runs, losing only the optimization.

### Usage

| Environment variable | Purpose | Default |
| --- | --- | --- |
| `ANNC_ENABLE` | Enable graph rewriting | Off |
| `ANNC_PIPELINE_PATH` | Path to the fusion pipeline executable | `/usr/local/bin/annc-tf-pipeline` |
| `ANNC_TIMEOUT` | Pipeline timeout in seconds | 300 |
| `ANNC_WORK_DIR` | Pipeline working directory | Empty |
| `ANNC_BACKEND` | Backend selection | Empty |

### Specifications

| Item | Requirement |
| --- | --- |
| Target platform | Kunpeng 920 7282C |
| Operating system | openEuler 24.03 LTS SP3, AArch64 |
| Numerical accuracy | float32, identical to the unfused graph (`rtol=1e-5, atol=1e-5`) |
| Performance | 10% improvement over the unfused graph |

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> Deploy the ANNC plugin according to the ANNC repository instructions, then set the variables above.

## Revision History

| Document Version | Release Date | Description |
| ---- | ---- | ---- |
| 01 | 2026-12-30 | First release. |
