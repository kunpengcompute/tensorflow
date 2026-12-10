# Release Notes

<!-- md-trans-meta sourceCommit=74b05f0fe0bb5ced961ecff9e7e7b453c846ad01 translatedAt=2026-11-26T03:40:53.361Z pushedAt=2026-11-27T08:06:22.915Z -->

## Version Mapping

### Product Information

<a name="table62675726"></a>

| Item | Content |
| --- | --- |
| Product Name | Kunpeng BoostKit |
| Product Version | 26.3.0 |
| Software Name | Kunpeng TensorFlow Inference Optimization |
| Software Version | V1.3.0 |

### OS, Compiler, and CPU Compatibility

<a name="table59918346913"></a>

| OS | CPU Type | Compiler |
| --- | --- | --- |
| openEuler 24.03 LTS SP3 | Kunpeng 950 processor | GCC 12.3.1 |

### GPU Driver Compatibility

<a name="table59918346913"></a>

| CUDA | cuDNN |
| --- | --- |
| 12.8.0 | 9.5.0 |

### Virus Scan Results

Virus scanning is not involved because no software package is released.

## Important Notes

For details, see [Installation Guide](./installation_guide.md).

## V1.3.0

### Feature Updates

- Added the TensorFlow KDNN kernel optimizations feature, which supports operators such as batchmatmul, softmax, einsum, floormod, sigmoid, and SparseMatMul connecting to KDNN. Among them, SparseMatMul adaptively selects the sparse fast path or dense GEMM computation based on the actual sparsity.
- Added the TensorFlow ANNC static graph fusion feature, adapted for the Kunpeng 950 processor, supporting static graph fusion for operators such as KPFusedEmbeddingActionIdGather and KPFusedSparseDynamicStitchSum/Mean/SqrtN.
- Added the EmbeddingTableLookup operator in the KEmbedding operator library, further enriching the feature processing capability of inference models.

**Modified Features<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

None

**Removed Features<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

None

### Resolved Issues

None

### Known Issues

None

## V1.2.0

### Change Description

- Added the TensorFlow FlashAttentionGraphOptimization (FAGO) static graph fusion feature, supporting static graph fusion for the FlashAttentionForward operator.

**Modified Features<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

None

**Removed Features<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

None

### Resolved Issues

None

### Known Issues

None

## Related Documentation

### v1.3.0 Documentation

<a name="table41916133"></a>

| Document Name | Description | Delivery Format |
| --- | --- | --- |
| Release Notes | Provides version release information for Kunpeng TensorFlow. | Open-source repository |
| Feature Introduction | Provides usage guidance for Kunpeng TensorFlow optimization features. | Open-source repository |
| Installation Guide | Provides installation and usage instructions for Kunpeng TensorFlow. | Open-source repository |
| Quick Start | Provides a quick start guide for the Kunpeng TensorFlow Inference Optimization feature. | Open-source repository |
| API Reference | Provides API usage instructions for the Kunpeng TensorFlow Inference Optimization feature. | Open-source repository |

### Obtaining Documentation

Visit the [open-source repository](https://gitcode.com/boostkit/tensorflow) to view or download related documents.
