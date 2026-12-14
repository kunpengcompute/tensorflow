# 版本说明书

## 版本配套说明

### 产品版本信息

<a name="table62675726"></a>

| 项目 | 内容 |
| --- | --- |
| 产品名称 | Kunpeng BoostKit |
| 产品版本 | 26.2.RC1 |
| 软件名称 | 鲲鹏TensorFlow推理优化 |
| 软件版本 | v1.2.0 |

### 操作系统、编译器和CPU配套说明

<a name="table59918346913"></a>

| OS | CPU Type | Compiler |
| --- | --- | --- |
| openEuler 22.03 LTS SP3 | New Kunpeng 920 processor model | GCC 12.3.1 |
| openEuler 24.03 LTS SP3 | Kunpeng 950 processor | GCC 12.3.1 |

### 病毒扫描结果

不涉及软件包发布，不涉及病毒扫描。

## 版本使用注意事项

### 使用注意事项

请参见《[安装指南](./installation_guide.md)》。

## v1.2.0

### 更新说明

- 新增KEmbedding算子库中的EmbeddingTableLookup算子，进一步丰富推理模型的特征处理能力。
- 新增SparseMatmul多线程优化，该优化按输出矩阵的列块进行划分，每个线程处理独立的列块。通过无锁设计、负载均衡和内存优化等技术，提升了稀疏矩阵乘法在多核CPU场景下的计算性能。

**修改特性<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

无

**删除特性<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

无

### 已解决的问题

无

### 遗留问题

无

## v1.1.0

### 更新说明

- 新增TensorFlow ANNC静态图融合特性，适配鲲鹏950 7592C处理器，支持KPFusedEmbeddingActionIdGather等算子静态图融合。
- 新增TensorFlow ANNC常量折叠优化，适配鲲鹏950 7592C处理器。

**修改特性<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

无

**删除特性<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

无

### 已解决的问题

无

### 遗留问题

无

## v1.0.0

### 更新说明

新增TensorFlow KDNN线程直通特性，支持batchmatmul、concat和softmax等算子对接KDNN。

**修改特性<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

无

**删除特性<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

无

### 已解决的问题

无

### 遗留问题

无

## 25.2.RC1

### 更新说明

**新增特性<a name="zh-cn_topic_0000002518399190_section11862975"></a>**

<a name="zh-cn_topic_0000002518399190_table41916133"></a>

| 算法名称 | 更新说明 |
| --- | --- |
| TensorFlow图融合 | 新增TensorFlow模型层面的图融合与图重写功能。 |
| XLA算子融合 | 新增ANNC XLA图融合特性。 |
| 算子优化 | 新增ANNC算子优化特性。 |

**修改特性<a name="zh-cn_topic_0000002518399190_section16450949161512"></a>**

无

**删除特性<a name="zh-cn_topic_0000002518399190_section9218125814159"></a>**

无

### 已解决的问题

无

### 遗留问题

无

## 25.1.RC1

### 更新说明

**新增特性<a name="section11862975"></a>**

<a name="table41916133"></a>

| 算法名称 | 更新说明 |
| --- | --- |
| 算子批量调度 | 新增算子批量调度和XLA线程池管理优化特性。 |
| 线程亲和性隔离 | 新增线程亲和性隔离特性。 |

**修改特性<a name="section16450949161512"></a>**

无

**删除特性<a name="section9218125814159"></a>**

无

### 已解决的问题

无

### 遗留问题

无

## 版本配套文档

### v1.2.0版本配套文档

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
