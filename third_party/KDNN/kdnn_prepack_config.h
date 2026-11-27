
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

#ifndef TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_CONFIG_H_
#define TENSORFLOW_THIRD_PARTY_KDNN_PREPACK_CONFIG_H_

#include <cstdlib>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include "tensorflow/core/platform/logging.h"
#include "kdnn_prepack_build.h"

namespace tensorflow {
namespace kdnn_prepack {

// Retain the destination branches' environment-variable interface. Layout
// negotiation in the bundled KDNN uses this same presence-based ISA switch.
inline bool NeonForced()
{
    static const bool forced = std::getenv("KDNN_FORCE_NEON") != nullptr;
    return forced;
}

inline bool SupportsPrepack(KDNNPrepackKind kind)
{
    return BuildSupportsPrepack(NeonForced() ? KDNNArch::kNeon : KDNNArch::kSve,
                                kind);
}

inline bool IsEnabled()
{
    static const bool enabled = [] {
      const char* value = std::getenv("TF_KDNN_BLOCKING_LAYOUT");
      return value != nullptr && std::atoi(value) != 0;
    }();
    return enabled;
}

inline std::size_t MaxPackedBytes()
{
    static const std::size_t max_bytes = []() -> std::size_t {
        // 默认上限为 256 MiB。
        constexpr std::size_t kDefaultMaxBytes = std::size_t{256} << 20;

        const char* env = std::getenv("TF_KDNN_MAX_PREPACK_BYTES");
        if (env == nullptr || *env == '\0') {
            return kDefaultMaxBytes;
        }

        const std::string value(env);

        const auto invalid = [&]() -> std::size_t {
            LOG(WARNING) << "Invalid TF_KDNN_MAX_PREPACK_BYTES='" << value
                         << "'; using " << kDefaultMaxBytes;
            return kDefaultMaxBytes;
        };

        // stoull 接受负号，因此需要显式拒绝负数。
        if (value.find('-') != std::string::npos) {
            return invalid();
        }

        std::size_t end = 0;
        try {
            const unsigned long long parsed = std::stoull(value, &end, 10);

            // 拒绝尾随字符，以及无法用 size_t 表示的值。
            if (end != value.size() ||
                parsed > std::numeric_limits<std::size_t>::max()) {
                return invalid();
            }

            return static_cast<std::size_t>(parsed);
        } catch (const std::invalid_argument&) {
            return invalid();
        } catch (const std::out_of_range&) {
            return invalid();
        }
    }();

    return max_bytes;
}

}  // namespace kdnn_prepack
}  // namespace tensorflow
#endif
