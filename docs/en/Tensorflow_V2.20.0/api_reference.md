# API Reference

<!-- md-trans-meta sourceCommit=cc3c2994d26d9eb908b02b0e7003c1e477bfb1df translatedAt=2026-11-26T06:48:54.835Z pushedAt=2026-11-26T08:29:14.144Z -->

This document describes the usage instructions and examples of the TensorFlow FAGO static graph fusion feature. It is intended for users who need to use the TensorFlow FAGO feature.

## TensorFlow ANNC Static Graph Fusion Feature Usage Instructions

ANNC static graph fusion includes CPU operators and GPU operators. **GPU operators require CUDA environment support, while CPU operators do not.**

The TensorFlow ANNC static graph fusion feature is controlled by environment variables. All operators are controlled by the primary environment variable `ANNC_FUSED_ALL`, and the primary environment variable and each operator's environment variable have an "OR" relationship: if either one is enabled (`1`), fusion of the corresponding operator is enabled; only when both are disabled is the operator not fused. The environment variables default to `0`, meaning that ANNC static graph fusion is disabled. To use this feature, you need to manually configure the environment variables to enable it before graph optimization. Taking Python as an example, you can enable all fused operators (including CPU and GPU operators) with the following commands:

```python
import os
os.environ['ANNC_FUSED_ALL'] = '1'
```

You can also enable only specific operators, for example, enabling fusion only for the GPU operator FlashAttentionForward.

```python
import os
os.environ['ANNC_FUSED_FLASHATTN_FWD'] = '1'
```

**Table 1** Environment variables<a id="table473618378219"></a>

| Environment Variable | Type | Value Range | Operator Type | Function |
| -------- | ------------ | --------------- | -------- | ------------------ |
| ANNC_FUSED_EMB_ACTIONID_GATHER | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedEmbeddingActionIdGather operator. |
| ANNC_FUSED_GATHER | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedGather operator. |
| ANNC_FUSED_EMD_PADDING | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedEmbeddingPadding operator. |
| ANNC_FUSED_EMD_PADDING_FAST | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedEmbeddingPaddingFast operator. |
| ANNC_FUSED_SPS_STITCH | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedSparseDynamicStitch operator. |
| ANNC_FUSED_SPS_STITCH_REDUCE | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedSparseDynamicStitch(Fast)\[Sum\|Mean\|SqrtN\] operator. |
| ANNC_FUSED_SPS_RESHAPE | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedSparseReshape operator. |
| ANNC_FUSED_SPS_REDUCE | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedSparseSegmentReduce operator. |
| ANNC_FUSED_SPS_REDUCE_NONZERO | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedSparseSegmentReduceNonzero operator. |
| ANNC_FUSED_SPS_SELECT | Process environment variable | `1`: enabled<br>`0`: disabled | CPU | Enables ANNC static graph fusion for the KPFusedSparseSelect operator. |
| ANNC_FUSED_FLASHATTN_FWD | Process environment variable | `1`: enabled<br>`0`: disabled | GPU | Enables ANNC static graph fusion for the FlashAttentionForward operator; requires CUDA environment support. |
| ANNC_FUSED_ALL | Process environment variable | `1`: enabled<br>`0`: disabled | CPU/GPU shared | Primary environment variable that enables all ANNC fused operators (including CPU and GPU operators). |

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> For each operator, the operator is not fused only when both `ANNC_FUSED_ALL` and the environment variable corresponding to that operator are disabled (value not `1`); enabling either one enables fusion. GPU operators additionally require CUDA support in the runtime environment.

## TensorFlow KDNN Kernel Optimizations Feature Usage Instructions

TensorFlow KDNN kernel optimizations are controlled by process environment variables.

- The KDNN feature is **disabled by default** and can be enabled manually by setting the environment variable.
- The densification environment variable for sparse matrix multiplication is a subordinate environment variable within the KDNN feature and takes effect only when the KDNN feature is enabled. Densification is **enabled by default**, meaning that it automatically performs dense computation when the sparsity condition is met.

**Usage Example**

Set the process environment variable before the first invocation of a KDNN operator. Take Python as an example:

```python
import os
# Enable the KDNN feature
os.environ['TF_ENABLE_KDNN_OPTS'] = '1'
# Optional: Disable densification for sparse matrix multiplication (enabled by default)
os.environ['TF_ENABLE_KDNN_SPARSE_MATMUL_TO_DENSE'] = '0'
```

**Table 2** Environment variables<a id="table473618378220"></a>

| Environment Variable | Type | Value Range | Default State | Function |
| -------- | ------------ | --------------- | ------ | ------------------ |
| TF_ENABLE_KDNN_OPTS | Process environment variable | `0`: disabled<br>`1`: enabled | Disabled | Primary environment variable, controlling whether KDNN kernel optimizations are enabled. |
| TF_ENABLE_KDNN_SPARSE_MATMUL_TO_DENSE | Process environment variable | `0`: disabled<br>`1`: enabled<br>Other values: treated as the default value `1` | Enabled | Controls whether the densification computation path is enabled for the SparseMatMul operator. |

> ![icon note](public_sys-resources/icon-note.gif) **NOTE:**
> The densification environment variable for sparse matrix multiplication is a subordinate environment variable of the KDNN feature and takes effect only when `TF_ENABLE_KDNN_OPTS` is set to `1`.

## EmbeddingTableLookup Operator in the KEmbedding Operator Library

The EmbeddingTableLookup operator, a custom operator in the KEmbedding operator library, is used to efficiently perform sparse embedding lookup.

**Interface Description**

This operator retrieves sparse embeddings from the resource table `EmbeddingIndexToValueTable` based on keys and outputs a standard SparseTensor triplet.

* `indices`: contains the coordinates of the hit non-zero elements.
* `values`: contains the corresponding embedding values.
* `dense_shape`: contains the shape of the complete embedding matrix.

**Interface Type**

TensorFlow OpKernel class.

**Input Parameters**

| Parameter | Type | Description |
| ---------------- | ------------- | ------ |
| keys | int64 tensor | List of embedding keys to look up, whose shape is `[key_cnt]`. |
| table_handle | resource | Resource table handle, created through `EmbeddingIndexToValueTable` and loaded with embedding data. |

**Output Parameters**

| Parameter | Type | Description |
| --------------- | ------------- | ------------- |
| indices | int64 tensor | Indices of the SparseTensor, whose shape is `[N, 2]`, where N is the total number of non-zero elements hit, and the second dimension is `[row, col]`. |
| values | float tensor | Values of the SparseTensor, whose shape is `[N]`, in one-to-one correspondence with `indices`. |
| dense_shape | int64 tensor | Dense shape, whose shape is `[2]`, with the value `[key_cnt, emb_dim]`. |

**Core Attribute**

| Attribute | Description |
| ----------- | --------- |
| emb_dim | Embedding dimension, used to construct the output `dense_shape`. |

**Interface Source File**

`third_party/kembedding/src/kernels/embedding_table_lookup_op.cc`

**Other Related Operators**

- `EmbeddingIndexToValueTable`: creates a resource table handle.
- `InitializeEmbeddingIndexToValueTableFromTextFile`: initializes the resource table from a binary file.
  
  The retention of `TextFile` in this interface name is due to historical naming. The actual input file read is not a text file, but a kembedding binary table file described below.

**Usage Example**

```python
import tensorflow as tf

# Load the kembedding custom operator dynamic library.
kembedding_module = tf.load_op_library(
    'path/to/bazel-bin/third_party/kembedding/kembedding_embedding_table_lookup.so'
)

# Create and initialize the resource table.
with tf.compat.v1.Session() as sess:
    # Step 1: Create the resource table handle.
    table_handle = kembedding_module.embedding_index_to_value_table()

    # Step 2: Load embedding table data from the kembedding binary table file.
    # Note: The interface name contains text_file due to historical naming; filename should be the path to the binary table file.
    sess.run(
        kembedding_module.initialize_embedding_index_to_value_table_from_text_file(
            table_handle=table_handle,
            filename='path/to/embedding_table.bin'
        )
    )

    # Step 3: Perform batch lookup.
    keys = tf.constant([101, 202, 999], dtype=tf.int64)
    indices, values, dense_shape = kembedding_module.embedding_table_lookup(
        table_handle=table_handle,
        keys=keys,
        emb_dim=4
    )

    # Obtain the result.
    result_indices, result_values, result_shape = sess.run(
        [indices, values, dense_shape]
    )

    # Result example:
    # indices = [[0, 0], [0, 2], [1, 1]]
    # values = [1.0, 3.0, 2.5]
    # dense_shape = [3, 4]
```

## Change History

| Version | Date | Description |
| ----| ---- | ---- |
| 01 | 2026-12-30 | This is the first official release.<ul><li>Added usage instructions for the TensorFlow KDNN kernel optimizations feature.</li><li>Added the KEmbedding custom operator library, with instructions for the EmbeddingTableLookup operator.</li><li>Added usage instructions for the TensorFlow ANNC static graph fusion feature.</li></ul> |
