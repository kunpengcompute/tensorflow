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

#ifndef TENSORFLOW_CORE_UTIL_KDNN_THREADPOOL_H_
#define TENSORFLOW_CORE_UTIL_KDNN_THREADPOOL_H_

#include <list>
#include <memory>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <cerrno>
#include <limits>

#define EIGEN_USE_THREADS

#include "kdnn.hpp"
#include "tensorflow/core/lib/core/blocking_counter.h"
#include "tensorflow/core/lib/core/threadpool.h"

namespace kdnn {

inline int KdnnNumThreadsOverride()
{
    static const int override = []() -> int {
        const char* env = std::getenv("KDNN_NUM_THREADS");
        if (env == nullptr || *env == '\0') {
            return -1;
        }

        const std::string value(env);
        std::size_t end = 0;

        try {
            const int parsed = std::stoi(value, &end, 10);

            // 拒绝尾随字符和非正数。
            if (end != value.size() || parsed <= 0) {
                return -1;
            }

            return parsed;
        } catch (const std::invalid_argument&) {
            // 无法解析为整数。
            return -1;
        } catch (const std::out_of_range&) {
            // 超出 int 的范围。
            return -1;
        }
    }();

    return override;
}

using tensorflow::thread::ThreadPool;

class KDNNThreadPool : public KDNN::Threading::ThreadpoolIface {
public:
    KDNNThreadPool() = default;

    KDNNThreadPool(ThreadPool* threadPool,
                      int numThreads = -1)
        : threadPool_(threadPool),
            eigenInterface_(threadPool ? threadPool->AsEigenThreadPool() : nullptr) {
        SetNumAndMaxThreads(numThreads);
    }
  
    int GetNumThreads() const override { return numThreads_; }

    KDNN::Threading::ThreadpoolCapabilities GetCapabilities() const
    {
        return {
            sizeof(KDNN::Threading::ThreadpoolCapabilities),
              KDNN::Threading::THREADPOOL_CAPABILITIES_VERSION,
              KDNN::Threading::ThreadpoolScheduler::EIGEN_PARALLEL_FOR,
              eigenInterface_ ? eigenInterface_->NumThreads() : 0
        };
    }

    void ParallelFor(int n, int64_t cost_per_unit,
                  const std::function<void(int, int)>& fn) override
    {
        threadPool_ ->ParallelFor(n, cost_per_unit, fn);
    }

    bool IsInParallel() const override
    {
        if (eigenInterface_ == nullptr) {
            return false;
        }
        return eigenInterface_->CurrentThreadId() != -1;
    }

    uint64_t GetFlags() const override { return 0; }

    ~KDNNThreadPool() {}

private:
     ThreadPool* threadPool_ = nullptr;
     Eigen::ThreadPoolInterface* eigenInterface_ = nullptr;
     int numThreads_ = 1;
     inline void SetNumAndMaxThreads(int numThreads)
     {
        if (eigenInterface_ == nullptr) {
          numThreads_ = 1;
          return;
        }
        int poolThreads = eigenInterface_->NumThreads();
    
        if (KdnnNumThreadsOverride() > 0) {
          numThreads_ = std::min(poolThreads, KdnnNumThreadsOverride());
          return;
        }
    
        if (numThreads > 0) {
          numThreads_ = std::min(poolThreads, numThreads);
          return;
        }
  
        numThreads_ = poolThreads;
     }
};
      
// A binding belongs to this scope, not to the shareable pool adapter. The pool
// must outlive the guard, which must be destroyed on its constructing thread.
// Use lexical scopes; do not manually rebind the same pool within this scope.
class ScopedThreadpoolActivation final {
public:
    explicit ScopedThreadpoolActivation(KDNNThreadPool& pool)
        : pool_(&pool),
        ownsBinding_(KDNN::Threading::ActivateThreadpoolWithCapabilities(
            pool_, pool.GetCapabilities())) {}

    ~ScopedThreadpoolActivation()
    {
        if (ownsBinding_) {
        KDNN::Threading::DeactivateThreadpoolIfActive(pool_);
        }
    }

    ScopedThreadpoolActivation(const ScopedThreadpoolActivation&) = delete;
    ScopedThreadpoolActivation& operator=(const ScopedThreadpoolActivation&) = delete;
    ScopedThreadpoolActivation(ScopedThreadpoolActivation&&) = delete;
    ScopedThreadpoolActivation& operator=(ScopedThreadpoolActivation&&) = delete;

private:
    KDNNThreadPool* const pool_;
    const bool ownsBinding_;
};

}  // namespace kdnn

#endif  // TENSORFLOW_CORE_UTIL_KDNN_THREADPOOL_H_
