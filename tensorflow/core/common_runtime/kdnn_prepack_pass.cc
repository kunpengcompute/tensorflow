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

#include "tensorflow/core/common_runtime/kdnn_prepack_pass.h"

#include <deque>
#include <vector>

#include "tensorflow/core/common_runtime/optimization_registry.h"
#include "tensorflow/core/framework/node_def_util.h"
#include "tensorflow/core/graph/graph.h"
#include "kdnn_prepack_contract.h"

namespace tensorflow {
namespace {

using kdnn_prepack::kImmutableRhsAttr;

bool IsConstantTransform(const Node& node) {
  const auto& op = node.type_string();
  // All data operands must be constant, including shape/perm/axis. Keep this
  // whitelist narrow: stateful reads and function calls are not constant merely
  // because some of their inputs are weights. Switch is handled separately.
  return !node.op_def().is_stateful() && node.num_outputs() == 1 &&
         (op == "Identity" || op == "StopGradient" || op == "Cast" ||
          op == "Reshape" || op == "Transpose" || op == "Squeeze" ||
          op == "ExpandDims");
}

}  // namespace

void AnnotateKdnnPrepack(Graph* graph) {
  std::vector<bool> immutable(graph->num_node_ids(), false);
  // Magic number -1: node not tracked; tracked nodes hold the count of
  // inputs not yet confirmed immutable, and 0 marks the node immutable.
  std::vector<int> pending(graph->num_node_ids(), -1);
  std::deque<Node*> ready;
  for (Node* node : graph->op_nodes()) {
    if (node->type_string() == "Const") {
      immutable[node->id()] = true;
      ready.push_back(node);
    } else if (node->type_string() == "Switch") {
      // A non-reference Switch forwards input 0 unchanged to either output.
      // Its predicate controls liveness, not the value of a live output. Both
      // outputs are therefore immutable whenever the data input is immutable,
      // even if the predicate changes between calls. Do not include RefSwitch
      // or Merge: references can change, and Merge can select different values.
      pending[node->id()] = 1;
    } else if (IsConstantTransform(*node)) {
      // Count data inputs only. Control edges are skipped when the counter is
      // decremented below, so counting them would pin the node above zero and
      // keep its consumers from ever being marked immutable.
      int data_inputs = 0;
      for (const Edge* edge : node->in_edges()) {
        if (!edge->IsControlEdge()) ++data_inputs;
      }
      pending[node->id()] = data_inputs;
    }
  }
  // A worklist also handles cycles conservatively, without recursive DFS or
  // repeatedly walking a large weight subgraph for every MatMul.
  while (!ready.empty()) {
    Node* node = ready.front();
    ready.pop_front();
    for (const Edge* edge : node->out_edges()) {
      if (edge->IsControlEdge()) continue;
      Node* dst = edge->dst();
      if (dst->type_string() == "Switch" && edge->dst_input() != 0) continue;
      if (pending[dst->id()] > 0 && --pending[dst->id()] == 0) {
        immutable[dst->id()] = true;
        ready.push_back(dst);
      }
    }
  }
  for (Node* node : graph->op_nodes()) {
    const auto& op = node->type_string();
    const auto* previous = node->attrs().Find(kImmutableRhsAttr);
    if (op != "MatMul" && op != "BatchMatMul" && op != "BatchMatMulV2" &&
        op != "_FusedMatMul") {
      // ClearAttr triggers copy-on-write even when the attribute is absent.
      // Avoid copying shared NodeDefs, especially large Const payloads.
      if (previous != nullptr) node->ClearAttr(kImmutableRhsAttr);
      continue;
    }
    const Edge* rhs = nullptr;
    const bool allowed =
        node->input_edge(1, &rhs).ok() && immutable[rhs->src()->id()];
    // Recompute from edges; never trust imported/copied annotations. Preserve
    // the shared NodeDef when an existing annotation already matches.
    if (previous == nullptr || previous->value_case() != AttrValue::kB ||
        previous->b() != allowed) {
      node->AddAttr(kImmutableRhsAttr, allowed);
    }
  }
}

namespace {

class KdnnPrepackPass final : public GraphOptimizationPass {
 public:
  Status Run(const GraphOptimizationPassOptions& options) override;
};

Status KdnnPrepackPass::Run(const GraphOptimizationPassOptions& options) {
  if (options.graph != nullptr && *options.graph != nullptr) {
    AnnotateKdnnPrepack(options.graph->get());
  }
  if (options.partition_graphs != nullptr) {
    for (auto& partition : *options.partition_graphs) {
      AnnotateKdnnPrepack(partition.second.get());
    }
  }
  return Status();
}

// Independent of ANNC/Grappler enablement. Recheck after partitioning so an
// inter-device Recv cannot inherit an earlier constant annotation. Function
// graphs that only run POST_REWRITE_FOR_EXEC are covered as well. The classic
// GraphOptimizer also rechecks after its rewrites, including non-inlined
// single-device function bodies which do not run either registry grouping.
// Magic number 100: groupings run passes in ascending phase order; a large
// number keeps this pass late, after other optimizations
REGISTER_OPTIMIZATION(OptimizationPassRegistry::POST_REWRITE_FOR_EXEC, 100,
                      KdnnPrepackPass);
REGISTER_OPTIMIZATION(OptimizationPassRegistry::POST_PARTITIONING, 100,
                      KdnnPrepackPass);

}  // namespace
}  // namespace tensorflow
