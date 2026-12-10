/* Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef TENSORFLOW_CORE_UTIL_KDNN_ADAPTER_H_
#define TENSORFLOW_CORE_UTIL_KDNN_ADAPTER_H_
#include "kdnn.hpp"
#include "tensorflow/core/framework/op_kernel.h"
#include "tensorflow/core/util/matmul_bcast.h"
#include "tensorflow/core/util/work_sharder.h"
#include "kdnn_threadpool.h"
#include "kdnn_types_adapter.h"
#include "kdnn_layout_adapter.h"
#include "tensorflow/core/util/port.h"
#include "tensorflow/core/framework/tensor.h"
#include "operations/kdnn_softmax.hpp"
#include "operations/kdnn_eltwise.hpp"

namespace tensorflow {

inline void kdnnFusedGemm(OpKernelContext* ctx, const Tensor& a, const Tensor& b, Tensor* out,
                    bool fusion_relu, bool trans_x, bool trans_y) {
  // Use int64_t so we do not silently truncate TensorFlow's int64 dim_size
  // into int when constructing KDNN descriptors. The caller in matmul_op_fused.cc
  // already bounds-checks m/n/k against INT_MAX before dispatching here, but
  // this function is public — keep the local type consistent with KDNN::TensorInfo.
  const int64_t m = a.dim_size(0);
  const int64_t n = b.dim_size(trans_y ? 0 : 1);
  const int64_t k = b.dim_size(trans_y ? 1 : 0);
  const float *A = a.flat<float>().data();
  const float *B = b.flat<float>().data();
  float *C = out->flat<float>().data();
  const Tensor& bias = ctx->input(2);
  const float *Bias = bias.flat<float>().data();
  if (bias.dims() != 1 || bias.dim_size(0) != n) {
    OP_REQUIRES_OK(ctx, errors::InvalidArgument("bias must be 1-dimensional and match n",
                            bias.shape().DebugString()));
  }
  KDNN::PostOpsDataPtrs po_ptrs;
  KDNN::PostOps post_ops;
  if (fusion_relu) {
    post_ops.AppendEltwise(KDNN::ActivationFunction::RELU);
    po_ptrs.push_back(&post_ops);
  }
  // intra_op thread_pool
  thread::ThreadPool* thread_pool = 
    ctx->device()
    ->tensorflow_cpu_worker_threads()
    ->workers;
  kdnn::KDNNThreadPool kdnn_tp(thread_pool);
  KDNN::Threading::ActivateThreadpool(&kdnn_tp);
  const KDNN::TensorInfo srcInfo = {{m, k}, KDNN::Element::TypeT::F32, KDNN::Layout::AB};
  const KDNN::TensorInfo weightsInfo = {{k, n}, KDNN::Element::TypeT::F32, trans_y ? KDNN::Layout::BA : KDNN::Layout::AB};
  const KDNN::TensorInfo dstInfo = {{m, n}, KDNN::Element::TypeT::F32, KDNN::Layout::AB};
  const KDNN::TensorInfo biasInfo = {{1, n}, KDNN::Element::TypeT::F32, KDNN::Layout::AB};
  KDNN::Attributes attr;
  attr.SetPostOps(post_ops);
  KDNN::Gemm gemm(srcInfo, weightsInfo, dstInfo, biasInfo, attr);
  gemm.Run(A, B, C, Bias, po_ptrs); 
  KDNN::Threading::DeactivateThreadpool();
}

template<typename Tindices>
inline void kdnnSparseMatmul(OpKernelContext* ctx,
                      const std::size_t nnz,
                      const std::size_t rhs_right, const std::size_t lhs_right,
                      const int lhs_index_a, const int rhs_index_a,
                      typename TTypes<float>::Matrix out,
                      typename TTypes<Tindices>::ConstMatrix a_indices,
                      typename TTypes<float>::ConstVec a_values,
                      const float* b_data) {
    int lhs_left = out.dimension(0);
    std::vector<int> pntrb(lhs_left);
    std::vector<int> pntre(lhs_left);
    std::vector<int> row_counts(lhs_left);
    for (size_t i = 0; i < nnz; ++i) {
        ++row_counts[a_indices(i, lhs_index_a)];
    }

    int current_pos = 0;
    for (size_t i = 0; i < lhs_left; ++i) {
        pntrb[i] = current_pos;
        current_pos += row_counts[i];
        pntre[i] = current_pos;
    }

    // Reorder indices and values into row-major order so that CSR row
    // pointers (pntrb/pntre) correctly map row ranges onto the CSR arrays.
    std::vector<int> row_pos = pntrb;
    std::vector<int> idx(nnz);
    std::vector<float> sorted_values(nnz);
    for (size_t i = 0; i < nnz; ++i) {
        int row = a_indices(i, lhs_index_a);
        int pos = row_pos[row]++;
        idx[pos] = a_indices(i, rhs_index_a);
        sorted_values[pos] = a_values(i);
    }

    const KDNN::CsrSparseTensorInfo aInfo = {{lhs_left, lhs_right},
        KDNN::Element::TypeT::F32, KDNN::Layout::AB, pntrb, pntre, idx, nnz};
    const KDNN::TensorInfo bInfo = {{lhs_right, rhs_right},
        KDNN::Element::TypeT::F32, KDNN::Layout::AB};
    const KDNN::TensorInfo dstInfo = {{lhs_left, rhs_right},
        KDNN::Element::TypeT::F32, KDNN::Layout::AB};
    // intra_op thread_pool
    thread::ThreadPool* thread_pool = ctx->device()->tensorflow_cpu_worker_threads()->workers;
    kdnn::KDNNThreadPool kdnn_tp(thread_pool);
    KDNN::Threading::ActivateThreadpool(&kdnn_tp);
    KDNN::SparseGemm sparse_csr(aInfo, bInfo, dstInfo);
    sparse_csr.Run(sorted_values.data(), b_data, out.data());
    KDNN::Threading::DeactivateThreadpool();
}

template<typename T>
inline void KDNNConcatImpl(OpKernelContext* ctx,
                    const std::vector<std::unique_ptr<typename TTypes<T, 2>::ConstMatrix>>& inputs,
                    typename TTypes<T, 2>::Matrix* output) {
  KDNN::Element::TypeT kdnnType = KDNN::Element::TypeAdapter<T>::value;
  KDNN::Layout kdnnLayout = KDNN::LayoutAdapter<2, false>::value;
  OP_REQUIRES(ctx, kdnnType != KDNN::Element::TypeT::UNDEFINED,
    errors::InvalidArgument("unsupported kdnn data type"));
  OP_REQUIRES(ctx, kdnnLayout != KDNN::Layout::UNDEFINED,
    errors::InvalidArgument("unsupported kdnn layout"));
  std::vector<KDNN::TensorInfo> inputInfos;
  std::vector<const void *> input_ptrs;
  inputInfos.reserve(inputs.size());
  input_ptrs.reserve(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto dim0 = inputs[i]->dimension(0);
    auto dim1 = inputs[i]->dimension(1);
    inputInfos.emplace_back(KDNN::TensorInfo{{dim0, dim1}, kdnnType, kdnnLayout});
    input_ptrs.push_back(static_cast<const void*>(inputs[i]->data()));
  }
  void* output_ptr = static_cast<void *>(output->data());
  thread::ThreadPool* thread_pool = 
    ctx->device()
    ->tensorflow_cpu_worker_threads()
    ->workers;
  kdnn::KDNNThreadPool kdnn_tp(thread_pool);
  KDNN::Threading::ActivateThreadpool(&kdnn_tp);
  KDNN::TensorInfo outputInfo({output->dimension(0), output->dimension(1)}, kdnnType, kdnnLayout);
  KDNN::ConcatLayer concat(inputInfos, 1, outputInfo);
  concat.Run(input_ptrs.data(), output_ptr);
  KDNN::Threading::DeactivateThreadpool();
}

inline KDNN::TensorInfo MakeInfo(const tensorflow::Tensor* tensor, bool transposed) {
  const tensorflow::TensorShape& shape = tensor->shape();
  int dims = shape.dims();

  // KDNN's Gemm kernels only accept up to 5 dimensions (3 batch dims + 2
  // matrix dims) in their ABCDE layout descriptor. The call sites in
  // kdnnGemm() / kdnnBatchGemm() already guard with rank ∈ [2, 5] before
  // reaching here. DCHECK catches violations in debug builds; the clamp is
  // defensive for any future caller that bypasses the Gemm entry points.
  // dims < 2 cannot occur in practice — we always see rank-3 reshaped or
  // higher tensors from the matmul path.
  DCHECK_GE(dims, 2);
  DCHECK_LE(dims, 5);
  if (dims > 5) {
    dims = 5;
  }

  std::vector<int64_t> d5 = {1, 1, 1, 1, 1};
  for (int i = 0; i < dims; ++i) {
    d5[4 - i] = shape.dim_size(shape.dims() - 1 - i);
  }

  if (transposed) {
    std::swap(d5[3], d5[4]);
  }

  return KDNN::TensorInfo(
    {d5[0], d5[1], d5[2], d5[3], d5[4]},
    KDNN::Element::TypeT::F32,
    transposed ? KDNN::Layout::ABCED : KDNN::Layout::ABCDE
  );
}

inline KDNN::TensorInfo MakeOutputInfo(const KDNN::TensorInfo &tensorA, const KDNN::TensorInfo &tensorB) {
  // KDNN ABCDE layout: slots 0-2 carry up to 3 batch dims (left to right),
  // slot 3 is logical rows(M), slot 4 is logical cols(K). MakeInfo() swaps
  // slots 3/4 on transpose and pairs it with Layout::ABCED — Layout already
  // encodes the transposition, so slot 3 always holds rows and slot 4 always
  // holds cols regardless of whether either input was transposed. Do NOT
  // re-read slots by transpose flag here; the swap has already folded the
  // correct row/col values into each slot.
  //
  // What MakeOutputInfo *does* need to handle: A and B can have different
  // numbers of dims under broadcasting. Use the larger dims for the batch
  // loop and pad missing slots with 1 so that GetNumDims() never underflows.
  std::vector<int64_t> d5 = {1, 1, 1, 1, 1};
  const int dimsA = tensorA.GetNumDims();
  const int dimsB = tensorB.GetNumDims();
  const int dims = std::max(dimsA, dimsB);
  for (int i = 0; i < dims - 2; ++i) {
    const int64_t a = (i < dimsA) ? tensorA.GetDims()[i] : 1;
    const int64_t b = (i < dimsB) ? tensorB.GetDims()[i] : 1;
    d5[i] = std::max(a, b);
  }
  d5[3] = tensorA.GetDims()[3];  // dst M = A's rows (already post-swap)
  d5[4] = tensorB.GetDims()[4];  // dst N = B's cols (already post-swap)
  return KDNN::TensorInfo(
    {d5[0], d5[1], d5[2], d5[3], d5[4]},
    KDNN::Element::TypeT::F32, KDNN::Layout::ABCDE
  );
}

inline void kdnnGemm(OpKernelContext* ctx, const Tensor& a, const Tensor& b, Tensor* out,
                     bool trans_x, bool trans_y) {
  const int a_rank = a.dims();
  const int b_rank = b.dims();
  // KDNN Gemm fixed to 2D AB/BA descriptor.
  if (a_rank < 2 || b_rank < 2 || a_rank > 5 || b_rank > 5) {
    ctx->CtxFailure(errors::InvalidArgument(
        "kdnnGemm: input rank out of KDNN-supported range [2, 5]. "
        "a rank=", a_rank, " b rank=", b_rank));
    return;
  }
  // int64_t to avoid silently truncating TensorFlow's int64 dim_size when we
  // hand the descriptors over to KDNN. KDNN::TensorInfo accepts int64 dims.
  const int64_t m = a.dim_size(trans_x ? a_rank - 1 : a_rank - 2);
  const int64_t n = b.dim_size(trans_y ? b_rank - 2 : b_rank - 1);
  const int64_t k = b.dim_size(trans_y ? b_rank - 1 : b_rank - 2);
  const float *A = a.flat<float>().data();
  const float *B = b.flat<float>().data();
  float *C = out->flat<float>().data();
  thread::ThreadPool* thread_pool = 
    ctx->device()
    ->tensorflow_cpu_worker_threads()
    ->workers;
  kdnn::KDNNThreadPool kdnn_tp(thread_pool);
  KDNN::Threading::ActivateThreadpool(&kdnn_tp);
  const KDNN::TensorInfo srcInfo = {{m, k}, KDNN::Element::TypeT::F32, trans_x ? KDNN::Layout::BA : KDNN::Layout::AB};
  const KDNN::TensorInfo weightsInfo = {{k, n}, KDNN::Element::TypeT::F32, trans_y ? KDNN::Layout::BA : KDNN::Layout::AB};
  const KDNN::TensorInfo dstInfo = {{m, n}, KDNN::Element::TypeT::F32, KDNN::Layout::AB};
  KDNN::Gemm gemm(srcInfo, weightsInfo, dstInfo);
  gemm.Run(A, B, C); 
  KDNN::Threading::DeactivateThreadpool();
}

inline void kdnnBatchGemm(OpKernelContext* ctx, const Tensor& a, const Tensor& b, Tensor* out,
                          bool trans_x, bool trans_y) {
  // KDNN batch Gemm fixed to 5 dims (3 batch + 2 matrix).
  const int a_rank = a.dims();
  const int b_rank = b.dims();
  if (a_rank < 2 || a_rank > 5 || b_rank < 2 || b_rank > 5) {
    ctx->CtxFailure(errors::InvalidArgument(
        "kdnnBatchGemm: input rank out of KDNN-supported range [2, 5]. "
        "a rank=", a_rank, " b rank=", b_rank));
    return;
  }

  const float *A = a.flat<float>().data();
  const float *B = b.flat<float>().data();
  float *C = out->flat<float>().data();
  thread::ThreadPool* thread_pool = 
    ctx->device()
    ->tensorflow_cpu_worker_threads()
    ->workers;
  kdnn::KDNNThreadPool kdnn_tp(thread_pool);
  KDNN::Threading::ActivateThreadpool(&kdnn_tp);
  const KDNN::TensorInfo srcInfo = MakeInfo(&a, trans_x);
  const KDNN::TensorInfo weightsInfo = MakeInfo(&b, trans_y);
  const KDNN::TensorInfo dstInfo = MakeOutputInfo(srcInfo, weightsInfo);
  KDNN::Gemm gemm(srcInfo, weightsInfo, dstInfo);
  gemm.Run(A, B, C); 
  KDNN::Threading::DeactivateThreadpool();
}

template <typename Functor>
inline void kdnnFloormodOp(OpKernelContext* ctx, const Tensor &input_0, const Tensor &input_1, Tensor *output) {
    typedef typename Functor::in_type Tin;    // Input scalar data type.
    const Tin* src = input_0.flat<Tin>().data();
    const Tin* src_1 = input_1.flat<Tin>().data();
    Tin* dst = output->flat<Tin>().data();

    KDNN::Shape tensorShape({input_0.shape().num_elements()});
    thread::ThreadPool* thread_pool = 
        ctx->device()
        ->tensorflow_cpu_worker_threads()
        ->workers;
    kdnn::KDNNThreadPool kdnn_tp(thread_pool);
    KDNN::Threading::ActivateThreadpool(&kdnn_tp);

    if (std::is_same<Tin, int64_t>::value) {
        KDNN::TensorInfo inputTensorInfo(tensorShape, KDNN::Element::TypeT::S64, KDNN::Layout::A);
        KDNN::TensorInfo inputTensorInfo_1(tensorShape, KDNN::Element::TypeT::S64, KDNN::Layout::A);
        KDNN::TensorInfo outputTensorInfo(tensorShape, KDNN::Element::TypeT::S64, KDNN::Layout::A);
        KDNN::BinaryLayer layer(inputTensorInfo, inputTensorInfo_1, outputTensorInfo, KDNN::BinaryFunction::FLOORMOD);
        layer.Run(src, src_1, dst);
    } else {
        KDNN::TensorInfo inputTensorInfo(tensorShape, KDNN::Element::TypeT::F32, KDNN::Layout::A);
        KDNN::TensorInfo inputTensorInfo_1(tensorShape, KDNN::Element::TypeT::F32, KDNN::Layout::A);
        KDNN::TensorInfo outputTensorInfo(tensorShape, KDNN::Element::TypeT::F32, KDNN::Layout::A);
        KDNN::BinaryLayer layer(inputTensorInfo, inputTensorInfo_1, outputTensorInfo, KDNN::BinaryFunction::FLOORMOD);
        layer.Run(src, src_1, dst);
    }

    KDNN::Threading::DeactivateThreadpool();
    return;
}

template <typename Functor>
inline void kdnnSigmoidOp(OpKernelContext* ctx, const Tensor &input, Tensor *output)
{
    typedef typename Functor::in_type Tin;
    const Tin* src = input.flat<Tin>().data();
    Tin* dst = output->flat<Tin>().data();
    KDNN::Shape tensorShape({input.shape().num_elements()});
    KDNN::TensorInfo inputTensorInfo(tensorShape, KDNN::Element::TypeT::F32, KDNN::Layout::A);
    KDNN::TensorInfo outputTensorInfo(tensorShape, KDNN::Element::TypeT::F32, KDNN::Layout::A);

    thread::ThreadPool* thread_pool = 
        ctx->device()
        ->tensorflow_cpu_worker_threads()
        ->workers;
    kdnn::KDNNThreadPool kdnn_tp(thread_pool);
    KDNN::Threading::ActivateThreadpool(&kdnn_tp);
    KDNN::ActivationLayerFWD layer(inputTensorInfo, outputTensorInfo, KDNN::ActivationFunction::SIGMOID);
    layer.Run(src, dst);
    KDNN::Threading::DeactivateThreadpool();
    return;
}

template <typename T>
inline void kdnnSoftmaxOp(OpKernelContext* ctx, const Tensor &input, Tensor *output)
{
    const T* src = input.flat_inner_dims<T>().data();
    T* dst = output->flat_inner_dims<T>().data();
    KDNN::Shape tensorShape({input.flat_inner_dims<T>().dimension(0), input.flat_inner_dims<T>().dimension(1)});
    KDNN::TensorInfo inputTensorInfo(tensorShape, KDNN::Element::TypeT::F32, KDNN::Layout::AB);
    KDNN::TensorInfo outputTensorInfo(tensorShape, KDNN::Element::TypeT::F32, KDNN::Layout::AB);

    thread::ThreadPool* thread_pool = 
        ctx->device()
        ->tensorflow_cpu_worker_threads()
        ->workers;
    kdnn::KDNNThreadPool kdnn_tp(thread_pool);
    KDNN::Threading::ActivateThreadpool(&kdnn_tp);
    KDNN::SoftmaxLayerFWD layer(inputTensorInfo, outputTensorInfo, 1, KDNN::AlgorithmKind::SOFTMAX);
    layer.Run(src, dst);
    KDNN::Threading::DeactivateThreadpool();
    return;
}

}// namespace tensorflow
#endif