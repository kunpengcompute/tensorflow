/* Copyright (c) Huawei Technologies Co., Ltd. 2026.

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

#include <algorithm>
#include <vector>

#include "tensorflow/core/framework/fake_input.h"
#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/framework/tensor_testutil.h"
#include "tensorflow/core/kernels/ops_testutil.h"
#include "tensorflow/core/lib/core/status_test_util.h"
#include "tensorflow/core/platform/test.h"

#if defined(ENABLE_KDNN)
#include "kdnn_prepack_config.h"
#include "kdnn_weights_cache.h"
#endif

namespace tensorflow {
namespace {

class KdnnBatchMatMulPrepackTest : public OpsTestBase {
 protected:
  Status Init(bool adj_x, bool adj_y) {
    TF_RETURN_IF_ERROR(NodeDefBuilder("batch_matmul", "BatchMatMulV2")
                           .Input(FakeInput(DT_FLOAT))
                           .Input(FakeInput(DT_FLOAT))
                           .Attr("T", DT_FLOAT)
                           .Attr("adj_x", adj_x)
                           .Attr("adj_y", adj_y)
                           .Finalize(node_def()));
    return InitOp();
  }

  void RunCase(const TensorShape& lhs_shape, const TensorShape& rhs_shape,
               bool adj_y = false, bool adj_x = false) {
    TF_ASSERT_OK(Init(adj_x, adj_y));
    // lhs_shape describes the stored layout, so an adjointed lhs holds [k, m].
    const int64 m = lhs_shape.dim_size(lhs_shape.dims() - (adj_x ? 1 : 2));
    const int64 k = lhs_shape.dim_size(lhs_shape.dims() - (adj_x ? 2 : 1));
    const int64 n = rhs_shape.dim_size(
        rhs_shape.dims() - (adj_y ? 2 : 1));
    const int64 batch = lhs_shape.num_elements() / (m * k);
    const int64 rhs_batch = rhs_shape.num_elements() / (k * n);
    std::vector<float> lhs(lhs_shape.num_elements());
    std::vector<float> rhs(rhs_shape.num_elements());
    for (int64 i = 0; i < static_cast<int64>(lhs.size()); ++i) {
      lhs[i] = static_cast<float>((i * 17 + 3) % 29 - 14) / 29.0f;
    }
    for (int64 i = 0; i < static_cast<int64>(rhs.size()); ++i) {
      rhs[i] = static_cast<float>((i * 13 + 5) % 31 - 15) / 31.0f;
    }
    AddInputFromArray<float>(lhs_shape, lhs);
    AddInputFromArray<float>(rhs_shape, rhs);

    // The first execution builds the packed RHS and the second one is expected
    // to reuse that cache entry. The hit itself is only observable through
    // TF_CPP_VMODULE=kdnn_weights_cache=1, so what is asserted here is that the
    // reuse does not change the result.
    TF_ASSERT_OK(RunOpKernel());
    TF_ASSERT_OK(RunOpKernel());

    const int64 out_batch = std::max(batch, rhs_batch);
    TensorShape output_shape = lhs_shape;
    const int nd = lhs_shape.dims();
    for (int d = 0; d + 2 < nd; ++d) {
      output_shape.set_dim(
          d, std::max(lhs_shape.dim_size(d), rhs_shape.dim_size(d)));
    }
    output_shape.set_dim(nd - 2, m);
    output_shape.set_dim(nd - 1, n);
    Tensor expected(allocator(), DT_FLOAT, output_shape);
    auto expected_flat = expected.flat<float>();
    for (int64 b = 0; b < out_batch; ++b) {
      const int64 lb = batch == 1 ? 0 : b;
      const int64 wb = rhs_batch == 1 ? 0 : b;
      for (int64 row = 0; row < m; ++row) {
        for (int64 col = 0; col < n; ++col) {
          float sum = 0.0f;
          for (int64 depth = 0; depth < k; ++depth) {
            const int64 lhs_index =
                adj_x ? (lb * k + depth) * m + row : (lb * m + row) * k + depth;
            const int64 rhs_index =
                adj_y ? (wb * n + col) * k + depth
                      : (wb * k + depth) * n + col;
            sum += lhs[lhs_index] * rhs[rhs_index];
          }
          expected_flat((b * m + row) * n + col) = sum;
        }
      }
    }
    test::ExpectTensorNear<float>(expected, *GetOutput(0), 1e-4);
  }
};

TEST_F(KdnnBatchMatMulPrepackTest, FullBatchRhs) {
  RunCase(TensorShape({3, 17, 33}), TensorShape({3, 33, 35}));
}

TEST_F(KdnnBatchMatMulPrepackTest, Rank2Weights) {
  RunCase(TensorShape({17, 33}), TensorShape({33, 35}));
}

TEST_F(KdnnBatchMatMulPrepackTest, SingletonRhsBroadcast) {
  RunCase(TensorShape({3, 17, 33}), TensorShape({1, 33, 35}));
}

TEST_F(KdnnBatchMatMulPrepackTest, Rank4SingletonRhsBroadcast) {
  RunCase(TensorShape({2, 3, 17, 33}), TensorShape({1, 1, 33, 35}));
}

TEST_F(KdnnBatchMatMulPrepackTest, Rank5FullBatchRhs) {
  RunCase(TensorShape({2, 2, 2, 17, 33}),
          TensorShape({2, 2, 2, 33, 35}));
}

TEST_F(KdnnBatchMatMulPrepackTest, AdjointRhsFallsBackToPlainWeights) {
  RunCase(TensorShape({3, 17, 33}), TensorShape({3, 35, 33}),
          /*adj_y=*/true);
}

// A stored lhs shared across the batch keeps the RHS const, so this pins the
// broadcast path: the result must still match the reference.
TEST_F(KdnnBatchMatMulPrepackTest, LeftHandSideBroadcast) {
  RunCase(TensorShape({1, 17, 33}), TensorShape({3, 33, 35}));
}

// adj_x routes around the KDNN GEMM (the adapter only takes an [M, K] lhs), so
// this is a fallback case like the adj_y one above.
TEST_F(KdnnBatchMatMulPrepackTest, AdjointLhsFallsBackToEigen) {
  RunCase(TensorShape({33, 17}), TensorShape({33, 35}), /*adj_y=*/false,
          /*adj_x=*/true);
}

#if defined(ENABLE_KDNN)
// The cache must build one packed entry and then serve every later request from
// it. Packing needs TF_KDNN_BLOCKING_LAYOUT=1 and an ISA that has a blocked
// layout; without either the cache is a pass-through and this test is a no-op.
TEST(KdnnPackedWeightsCacheTest, SecondPrepareHitsTheCache) {
  if (!kdnn_prepack::IsEnabled()) {
    LOG(INFO) << "skipping: TF_KDNN_BLOCKING_LAYOUT is not enabled";
    return;
  }
  kdnn_prepack::PackedWeightsCache cache(
      kdnn_prepack::RhsStability::kImmutableForKernelLifetime);
  Tensor weights(DT_FLOAT, TensorShape({2048, 2048}));
  auto flat = weights.flat<float>();
  for (int64 i = 0; i < flat.size(); ++i) flat(i) = 0.5f;
  const auto request = kdnn_prepack::WeightsRequest::Matrix(32, 2048, 2048, false);

  kdnn_prepack::PackedWeightsCache::ResetCounts();
  cache.Prepare(weights, request, "test");
  const int64 packs = kdnn_prepack::PackedWeightsCache::PackCount();
  if (packs == 0) {
    LOG(INFO) << "skipping: this ISA has no blocked layout";
    return;
  }
  EXPECT_EQ(packs, 1);
  EXPECT_EQ(kdnn_prepack::PackedWeightsCache::HitCount(), 0);

  cache.Prepare(weights, request, "test");
  EXPECT_EQ(kdnn_prepack::PackedWeightsCache::PackCount(), 1);
  EXPECT_EQ(kdnn_prepack::PackedWeightsCache::HitCount(), 1);
}
#endif

}  // namespace
}  // namespace tensorflow
