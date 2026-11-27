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

#ifndef TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_CONTRACT_H_
#define TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_CONTRACT_H_

// Shared by graph annotation, build capabilities and kernel adapters. Keep
// this contract independent of TensorFlow graphs and KDNN descriptors.
namespace tensorflow {

enum class KDNNArch { kUnknown, kNeon, kSve };
enum class KDNNPrepackKind { kMatMul, kBatchMatMul };

namespace kdnn_prepack {

constexpr char kImmutableRhsAttr[] = "_kdnn_rhs_is_immutable";

enum class RhsStability {
    kDynamic,
    kImmutableForKernelLifetime,
};

}  // namespace kdnn_prepack
}  // namespace tensorflow

#endif  // TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_CONTRACT_H_
