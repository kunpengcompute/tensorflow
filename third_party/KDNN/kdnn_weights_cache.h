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

#ifndef TENSORFLOW_THIRD_PARTY_KDNN_WEIGHTS_CACHE_H_
#define TENSORFLOW_THIRD_PARTY_KDNN_WEIGHTS_CACHE_H_

#include <atomic>
#include <exception>
#include <memory>
#include <utility>

#include "absl/strings/string_view.h"
#include "kdnn.hpp"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/platform/mutex.h"
#include "kdnn_prepack_config.h"
#include "kdnn_tensor_descriptor.h"

namespace tensorflow {
namespace kdnn_prepack {

struct PackedWeightsEntry {
    KDNNPrepackKind kind;
    TensorShape source_shape;
    KDNN::TensorInfo plain_info;
    KDNN::Layout layout;
    Tensor packed;
};

struct WeightsView {
    WeightsView() = default;
    WeightsView(const void* data, KDNN::Layout layout,
                std::shared_ptr<const PackedWeightsEntry> owner)
      : data(data), layout(layout), owner(std::move(owner)) {}
    const void* data = nullptr;
    KDNN::Layout layout = KDNN::Layout::AB;
    // Keep this view alive until Gemm::Run finishes, including after replacement
    // of the cache entry. Plain views borrow the caller's input Tensor instead.
    std::shared_ptr<const PackedWeightsEntry> owner;
};

class WeightsRequest {
public:
    static WeightsRequest Matrix(int64_t m, int64_t k, int64_t n,
                                 bool transposed)
    {
      return {KDNNPrepackKind::kMatMul,
              {{k, n}, transposed ? KDNN::Layout::BA : KDNN::Layout::AB},
              m >= kMinRows && k > 0 && n > 0 &&
                  (k >= kMinElements || n >= (kMinElements + k - 1) / k) &&
                  !transposed};
    }
    static WeightsRequest Batch(const Tensor& weights, int64_t m, bool transposed,
                                bool supported_broadcast)
   {
      const bool valid_rank = SupportsBatchRank(weights.dims());
      const TensorDescriptor descriptor =
          valid_rank ? DescribeBatchTensor(weights.shape(), transposed)
                     : TensorDescriptor{{1, 1, 1, 1, 1},
                                        transposed ? KDNN::Layout::ABCED
                                                   : KDNN::Layout::ABCDE};
      return {KDNNPrepackKind::kBatchMatMul, descriptor,
              valid_rank && !transposed && supported_broadcast && m >= kMinRows &&
                  weights.NumElements() >= kMinElements};
    }

    const TensorDescriptor& plain_descriptor() const { return plain_; }

private:
    friend class PackedWeightsCache;
    // Magic numbers 16 and 1024: profitability thresholds. Smaller
    // matrices do not amortize the reorder plus blocked buffer, and small M
    // over-splits threads on the blocked-direct path.
    static constexpr int64_t kMinRows = 16;
    static constexpr int64_t kMinElements = 1024;
    WeightsRequest(KDNNPrepackKind kind, TensorDescriptor plain, bool eligible)
      : kind_(kind), plain_(plain), eligible_(eligible) {}
    KDNNPrepackKind kind_;
    TensorDescriptor plain_;
    bool eligible_;
};

// Each instance belongs to one OpKernel and one fixed RHS source. Immutable
// permission means the source's values remain constant for that kernel's whole
// lifetime, even when a pure transform produces a different buffer address.
// Permission comes from executable-graph analysis or a kernel-owned snapshot;
// it cannot be inferred from shape or pointer equality. Inputs are contiguous
// F32 tensors; their strides are derived from the descriptor's shape/layout.
class PackedWeightsCache {
public:
    explicit PackedWeightsCache(RhsStability stability = RhsStability::kDynamic)
      : stability_(stability) {}

    // Observability for tests and profiling. Process wide because the caches
    // live inside OpKernel instances; PackCount counts entries built, HitCount
    // counts prepares served from an entry that was already there.
    static int64_t PackCount() {
      return PackRef().load(std::memory_order_relaxed);
    }
    static int64_t HitCount() {
      return HitRef().load(std::memory_order_relaxed);
    }
    static void ResetCounts() {
      PackRef().store(0, std::memory_order_relaxed);
      HitRef().store(0, std::memory_order_relaxed);
    }

    WeightsView Prepare(const Tensor& weights, const WeightsRequest& request,
                      absl::string_view op_name) 
    {
      WeightsView plain{weights.flat<float>().data(), request.plain_.layout,
                      nullptr};
#if TF_KDNN_HAS_PREPACK_API
    // Profitability and permission are independent. Check both before lookup.
      if (stability_ != RhsStability::kImmutableForKernelLifetime ||
          !IsEnabled() || !request.eligible_ ||
          !SupportsPrepack(request.kind_))
        return plain;
      try {
        auto entry = Load();
        if (Matches(entry, weights, request)) {
          HitRef().fetch_add(1, std::memory_order_relaxed);
          VLOG(1) << "KDNN reused prepacked weights for op " << op_name
                  << ", shape=" << weights.shape().DebugString();
          return View(std::move(entry));
        }
        mutex_lock lock(mu_);
        entry = Load();
        if (Matches(entry, weights, request)) {
          HitRef().fetch_add(1, std::memory_order_relaxed);
          VLOG(1) << "KDNN reused prepacked weights for op " << op_name
                  << ", shape=" << weights.shape().DebugString();
          return View(std::move(entry));
        }
        auto next = BuildPackedEntry(weights, request);
        if (!next) return plain;
        std::atomic_store_explicit(&entry_, next, std::memory_order_release);
        PackRef().fetch_add(1, std::memory_order_relaxed);
        VLOG(1) << "KDNN prepacked weights for op " << op_name
                << ", shape=" << weights.shape().DebugString()
                << ", layout=" << static_cast<int>(next->layout)
                << ", bytes=" << next->packed.TotalBytes();
        return View(std::move(next));
      } catch (const std::exception& e) {
        // TF1.15 has no LOG_FIRST_N. Keep the once-per-site warning shared
        // across both framework versions without changing execution failures.
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
          LOG(WARNING) << "KDNN prepack failed; using plain weights: " << e.what();
        }
    }
#endif
      return plain;
    }

private:
    static std::atomic<int64_t>& PackRef() {
      static std::atomic<int64_t> count{0};
      return count;
    }
    static std::atomic<int64_t>& HitRef() {
      static std::atomic<int64_t> count{0};
      return count;
    }

#if TF_KDNN_HAS_PREPACK_API
  // Called only on a miss with mu_ held. Build fully before publication; a
  // rejected or failed optional prepack leaves the existing entry intact.
    static std::shared_ptr<const PackedWeightsEntry> BuildPackedEntry(
        const Tensor& weights, const WeightsRequest& request)
    {
      const auto type = KDNN::Element::TypeT::F32;
      const KDNN::TensorInfo plain_info = request.plain_.MakeInfo();
      const auto layout = KDNN::Gemm::GetDesiredWeiLayout(request.plain_.dims,
                                                          type, type, type);
      if (!KDNN::Service::IsLayoutBlocked(layout)) return nullptr;
      const KDNN::TensorInfo packed_info{request.plain_.dims, type, layout};
      const size_t bytes = KDNN::Service::GetRequiredMemSize(packed_info);
      if (bytes > MaxPackedBytes()) {
        // Skipping silently would make the quota profile indistinguishable from
        // "prepack never attempted"; one VLOG per rejected weight is enough.
        VLOG(1) << "KDNN prepack skipped for shape "
                << weights.shape().DebugString() << ": packed bytes " << bytes
                << " exceed limit " << MaxPackedBytes();
        return nullptr;
      }
      Tensor packed(DT_FLOAT, TensorShape({static_cast<int64_t>(
                                 (bytes + sizeof(float) - 1) / sizeof(float))}));
      KDNN::ReorderLayer reorder(plain_info, packed_info);
      reorder.Run(weights.flat<float>().data(), packed.flat<float>().data());
      return std::make_shared<const PackedWeightsEntry>(PackedWeightsEntry{
          request.kind_, weights.shape(), plain_info, layout, std::move(packed)});
    }
#endif

    std::shared_ptr<const PackedWeightsEntry> Load() const
    {
      return std::atomic_load_explicit(&entry_, std::memory_order_acquire);
    }
    static bool Matches(const std::shared_ptr<const PackedWeightsEntry>& entry,
                        const Tensor& weights, const WeightsRequest& request)
    {
      return entry && entry->kind == request.kind_ &&
             entry->source_shape == weights.shape() &&
             entry->plain_info.GetDims() == request.plain_.dims &&
             entry->plain_info.GetLayout() == request.plain_.layout;
    }
    static WeightsView View(std::shared_ptr<const PackedWeightsEntry> entry)
    {
      return {entry->packed.flat<float>().data(), entry->layout,
              std::move(entry)};
    }
    const RhsStability stability_;
    mutex mu_;
    std::shared_ptr<const PackedWeightsEntry> entry_;
};

}  // namespace kdnn_prepack
}  // namespace tensorflow
#endif
