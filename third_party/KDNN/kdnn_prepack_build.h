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

#ifndef TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_BUILD_H_
#define TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_BUILD_H_

#include "kdnn_prepack_contract.h"

#ifndef TF_KDNN_HAS_PREPACK_API
#define TF_KDNN_HAS_PREPACK_API 1
#endif
#ifndef TF_KDNN_NEON_MATMUL_PREPACK
#define TF_KDNN_NEON_MATMUL_PREPACK 1
#endif
#ifndef TF_KDNN_NEON_BATCH_PREPACK
#define TF_KDNN_NEON_BATCH_PREPACK 1
#endif
// The bundled SVE kernels consume VL-blocked immutable weights.
#ifndef TF_KDNN_SVE_MATMUL_PREPACK
#define TF_KDNN_SVE_MATMUL_PREPACK 1
#endif
#ifndef TF_KDNN_SVE_BATCH_PREPACK
#define TF_KDNN_SVE_BATCH_PREPACK 1
#endif

namespace tensorflow {
namespace kdnn_prepack {

inline bool BuildSupportsPrepack(KDNNArch arch, KDNNPrepackKind kind)
{
    if (!TF_KDNN_HAS_PREPACK_API) return false;
    switch (arch) {
      case KDNNArch::kNeon:
        return kind == KDNNPrepackKind::kMatMul ? TF_KDNN_NEON_MATMUL_PREPACK
                                              : TF_KDNN_NEON_BATCH_PREPACK;
      case KDNNArch::kSve:
        return kind == KDNNPrepackKind::kMatMul ? TF_KDNN_SVE_MATMUL_PREPACK
                                              : TF_KDNN_SVE_BATCH_PREPACK;
      default:
        return false;
    }
}

}  // namespace kdnn_prepack
}  // namespace tensorflow

#endif  // TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_BUILD_H_
