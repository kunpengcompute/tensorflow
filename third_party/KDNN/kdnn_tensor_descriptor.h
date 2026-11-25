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

#ifndef TENSORFLOW_THIRD_PARTY_KDNN_TENSOR_DESCRIPTOR_H_
#define TENSORFLOW_THIRD_PARTY_KDNN_TENSOR_DESCRIPTOR_H_

#include <utility>

#include "kdnn.hpp"
#include "tensorflow/core/framework/tensor_shape.h"
#include "tensorflow/core/platform/logging.h"

namespace tensorflow {
namespace kdnn_prepack {

// Raw metadata for a contiguous F32 tensor. No layout validation or stride
// calculation is performed until a KDNN TensorInfo is needed for execution.
struct TensorDescriptor {
    KDNN::Shape dims;
    KDNN::Layout layout;
    KDNN::TensorInfo MakeInfo() const
    {
      return {dims, KDNN::Element::TypeT::F32, layout};
    }
};

// Magic numbers 2 and 5: ranks 2..5 fit the fixed 5-D KDNN::Shape below;
// rank 1 lacks matrix dims and ranks above 5 exceed it.
inline bool SupportsBatchRank(int rank) { return rank >= 2 && rank <= 5; }

// Callers must establish the rank before normalizing an execution descriptor.
inline TensorDescriptor DescribeBatchTensor(const TensorShape& shape,
                                            bool transposed)
{
    DCHECK(SupportsBatchRank(shape.dims()));
    KDNN::Shape dims{1, 1, 1, 1, 1};
    for (int i = 0; i < shape.dims(); ++i) {
      // Magic number 5: right-align the source dims into the fixed 5-D shape.
      dims[5 - shape.dims() + i] = shape.dim_size(i);
    }
    // Magic numbers 3 and 4: the trailing matrix dims of ABCDE; a
    // transposed operand swaps them.
    if (transposed) std::swap(dims[3], dims[4]);
    return {dims, transposed ? KDNN::Layout::ABCED : KDNN::Layout::ABCDE};
}

}  // namespace kdnn_prepack
}  // namespace tensorflow

#endif  // TENSORFLOW_THIRD_PARTY_KDNN_TENSOR_DESCRIPTOR_H_
