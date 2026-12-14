# 版本说明书

## 版本配套说明

### 产品版本信息

<a name="table62675726"></a>

| 项目 | 内容 |
| --- | --- |
| 产品名称 | Kunpeng BoostKit |
| 产品版本 | 26.3.0 |
| 软件名称 | 鲲鹏TensorFlow推理优化 |
| 软件版本 | V1.3.0 |

### 操作系统、编译器和CPU配套说明

<a name="table59918346913"></a>

| 操作系统 | CPU类型 | 编译器 |
| --- | --- | --- |
| openEuler 24.03 LTS SP3 | 鲲鹏950 7592C处理器 | GCC 12.3.1 |

### GPU驱动配套说明

<a name="table59918346913"></a>

| CUDA | CuDNN |
| --- | --- |
| 12.8.0 | 9.5.0 |

### 病毒扫描结果

不涉及软件包发布，不涉及病毒扫描。

## 版本使用注意事项

版本详细使用注意事项请参见《[安装指南](./installation_guide.md)》。

## V1.3.0

### 更新说明

- 新增TensorFlow KDNN算子优化特性，支持batchmatmul、softmax、einsum、floormod、sigmoid和SparseMatMul等算子对接KDNN，其中SparseMatMul会根据实际稀疏度自适应选择稀疏快路径或转稠密GEMM计算。
- 新增TensorFlow ANNC静态图融合特性，适配鲲鹏950 7592C处理器，支持KPFusedEmbeddingActionIdGather、KPFusedSparseDynamicStitchSum/Mean/SqrtN等算子静态图融合。
- 新增KEmbedding算子库中的EmbeddingTableLookup算子，进一步丰富推理模型的特征处理能力。

**修改特性<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

无

**删除特性<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

无

### 已解决的问题

无

### 遗留问题

无

## V1.2.0

### 更新说明

- 新增TensorFlow FlashAttentionGraphOptimization(FAGO)静态图融合特性，支持FlashAttentionForward算子静态图融合。

**修改特性<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

无

**删除特性<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

无

### 已解决的问题

无

### 遗留问题

无

## 版本配套文档

### v1.3.0版本配套文档

<a name="table41916133"></a>

| 文档名称 | 内容简介 | 交付形式 |
| --- | --- | --- |
| 《版本说明书》 | 本文档提供鲲鹏TensorFlow的版本发布信息。 | 开源仓 |
| 《特性介绍》 | 本文档提供鲲鹏TensorFlow优化特性使用指导。 | 开源仓 |
| 《安装指南》 | 本文档提供鲲鹏TensorFlow的安装使用指导。 | 开源仓 |
| 《快速入门》 | 本文档提供鲲鹏TensorFlow推理优化特性快速入门指导。 | 开源仓 |
| 《API参考》 | 本文档提供鲲鹏TensorFlow推理优化特性API使用说明。 | 开源仓 |

### 获取文档的方法

您可以通过访问[开源仓](https://gitcode.com/boostkit/tensorflow)浏览和获取相关文档。
