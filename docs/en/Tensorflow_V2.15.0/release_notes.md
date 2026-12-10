# Release Notes

<!-- md-trans-meta sourceCommit=74b05f0fe0bb5ced961ecff9e7e7b453c846ad01 translatedAt=2026-11-26T06:48:54.835Z pushedAt=2026-11-26T08:29:14.144Z -->

## Version Mapping

### Product Information

<a name="table62675726"></a>

| Item | Content |
| --- | --- |
| Product Name | Kunpeng BoostKit |
| Product Version | 26.2.RC1 |
| Software Name | Kunpeng TensorFlow Inference Optimization |
| Software Version | v1.2.0 |

### OS, Compiler, and CPU Compatibility

<a name="table59918346913"></a>

| OS | CPU Type | Compiler |
| --- | --- | --- |
| openEuler 24.03 LTS SP3 | New Kunpeng 920 processor model | GCC 12.3.1 |
| openEuler 24.03 LTS SP3 | Kunpeng 950 processor | GCC 12.3.1 |

### Virus Scan Results

Virus scanning is not involved because no software package is released.

## Important Notes

### Precautions

For details, see [Installation Guide](./installation_guide.md).

## v1.2.0

### Change Description

- Added the EmbeddingTableLookup operator to the KEmbedding operator library, further enhancing feature processing capabilities for inference models.
- Added the SparseMatmul multi-threading optimization. This optimization partitions the output matrix by column blocks, with each thread processing an independent column block. Performance of sparse matrix multiplication on multi-core CPUs is improved through lock-free design, load balancing, and memory optimization.

**Modified Features<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

None

**Removed Features <a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

None

### Resolved Issues

None

### Known Issues

None

## v1.1.0

### Change Description

- Added the TensorFlow ANNC static graph fusion feature, adapted to the Kunpeng 950 processor and supporting static graph fusion of operators such as KPFusedEmbeddingActionIdGather.
- Added the TensorFlow ANNC constant folding optimization, adapted to the Kunpeng 950 processor.

**Modified Features<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

None

**Removed Features <a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

None

### Resolved Issues

None

### Known Issues

None

## v1.0.0

### Change Description

Added the TensorFlow KDNN thread passthrough feature, supporting operators such as batchmatmul, concat, and softmax.

**Modified Features<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

None

**Removed Features <a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

None

### Resolved Issues

None

### Known Issues

None

## 25.2.RC1

### Change Description

**New Features <a name="zh-cn_topic_0000002518399190_section11862975"></a>**

<a name="zh-cn_topic_0000002518399190_table41916133"></a>

| Algorithm Name | Description |
| --- | --- |
| TensorFlow graph fusion | Added graph fusion and graph rewriting features at the TensorFlow model level. |
| XLA operator fusion | Added the ANNC XLA graph fusion feature. |
| Operator optimization | Added the ANNC operator optimization feature. |

**Modified Features<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

None

**Removed Features <a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

None

### Resolved Issues

None

### Known Issues

None

## 25.1.RC1

### Change Description

**New Features<a name="section11862975"></a>**

<a name="table41916133"></a>

| Algorithm Name | Description |
| --- | --- |
| Operator batch scheduling | Added the operator batch scheduling and XLA thread pool management optimization feature. |
| Thread affinity isolation | Added the thread affinity isolation feature. |

**Modified Features<a name="section16450949161512"></a>**

None

**Removed Features<a name="section9218125814159"></a>**

None

### Resolved Issues

None

### Known Issues

None

## Related Documentation

### v1.2.0 Documentation

<a name="table41916133"></a>

| Document Name | Description | Delivery Format |
| --- | --- | --- |
| Release Notes | This document provides version release information for Kunpeng TensorFlow. | Open-source repository |
| Feature Introduction | This document provides usage guidance for Kunpeng TensorFlow optimization features. | Open-source repository |
| Installation Guide | This document provides installation and usage instructions for Kunpeng TensorFlow. | Open-source repository |
| Quick Start | This document provides a quick start guide for the Kunpeng TensorFlow Inference Optimization feature. | Open-source repository |
| API Reference | This document provides API usage instructions for the Kunpeng TensorFlow Inference Optimization feature. | Open-source repository |

### Obtaining Documentation

Visit the [open-source repository](https://gitcode.com/boostkit/tensorflow) to view or download related documents.
