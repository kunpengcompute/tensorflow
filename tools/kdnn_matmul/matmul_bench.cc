// Copyright 2026. Licensed under the Apache License, Version 2.0.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "tensorflow/core/framework/node_def_builder.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/protobuf/rewriter_config.pb.h"
#include "tensorflow/core/public/session.h"

namespace {
using Shape = std::vector<int64_t>;
using tensorflow::DT_FLOAT;
using tensorflow::Tensor;
struct Options {
  Shape a{59, 321}, b{321, 128};
  bool ta = false, tb = false;
  int threads = 1, warmup = 10, iters = 100, seed = 1;
  double atol = 1e-4, rtol = 1e-4;
  std::string error_bound = "gemm-roundoff";
  std::string cases;
  std::string data = "random";
  std::string mode = "all", post = "none", suite = "none";
};
void Require(bool ok, const std::string& message) {
  if (!ok) throw std::runtime_error(message);
}
void Check(const tensorflow::Status& s) { Require(s.ok(), s.ToString()); }
int64_t Integer(const std::string& s) {
  size_t used = 0;
  auto v = std::stoll(s, &used);
  Require(used == s.size(), "Invalid integer: " + s);
  return v;
}
Shape ParseShape(const std::string& s) {
  Shape out;
  size_t start = 0;
  do {
    auto end = s.find('x', start);
    auto d = Integer(s.substr(start, end - start));
    Require(d >= 0, "Negative dimension");
    out.push_back(d);
    if (end == std::string::npos) break;
    start = end + 1;
  } while (true);
  Require(out.size() >= 2 && out.size() <= 5,
          "Both input ranks must be 2..5 (KDNN adapter limit)");
  return out;
}
int64_t Product(const Shape& s) {
  int64_t p = 1;
  for (auto d : s) {
    Require(d == 0 || p <= std::numeric_limits<int64_t>::max() / d,
            "Shape overflow");
    p *= d;
  }
  return p;
}
std::string Text(const Shape& s) {
  std::string r;
  for (auto d : s) {
    if (!r.empty()) r += 'x';
    r += std::to_string(d);
  }
  return r;
}
Tensor Input(const Shape& s, std::mt19937& gen, const std::string& data) {
  Require(Product(s) <= (int64_t{1} << 28), "Input exceeds 1 GiB safety limit");
  tensorflow::TensorShape shape;
  for (auto d : s) shape.AddDim(d);
  Tensor t(DT_FLOAT, shape);
  std::uniform_real_distribution<float> dist(-1, 1);
  for (int64_t i = 0; i < t.NumElements(); ++i) {
    float value = dist(gen);
    if (data == "zeros") value = 0;
    if (data == "ones") value = 1;
    if (data == "identity") {
      // Independent rectangular identities in each physical matrix; bias=0.
      value =
          s.size() < 2 ? 0 : ((i / s.back()) % s[s.size() - 2] == i % s.back());
    }
    if (data == "alternating") value = (i % 2 == 0 ? 1.0f : -1.0f);
    if (data == "scaled")
      value = std::ldexp(value, static_cast<int>(i % 3) * 8 - 8);
    t.flat<float>()(i) = value;
  }
  return t;
}
struct Geometry {
  Shape batch, output;
  int64_t m, k, n, count;
};
Geometry Dims(const Options& o) {
  Geometry g;
  auto ar = o.a.size(), br = o.b.size();
  g.m = o.a[ar - (o.ta ? 1 : 2)];
  g.k = o.a[ar - (o.ta ? 2 : 1)];
  g.n = o.b[br - (o.tb ? 2 : 1)];
  Require(g.k == o.b[br - (o.tb ? 1 : 2)], "Contracting dimensions differ");
  size_t rank = std::max(ar, br) - 2;
  g.batch.assign(rank, 1);
  for (size_t i = 0; i < rank; ++i) {
    int64_t a = i + ar >= rank + 2 ? o.a[i + ar - rank - 2] : 1;
    int64_t b = i + br >= rank + 2 ? o.b[i + br - rank - 2] : 1;
    Require(a == b || a == 1 || b == 1, "Incompatible batch broadcasting");
    g.batch[i] = a == 1 ? b : a;
  }
  g.count = Product(g.batch);
  g.output = g.batch;
  g.output.push_back(g.m);
  g.output.push_back(g.n);
  Require(Product(g.output) <= (int64_t{1} << 28),
          "Output exceeds 1 GiB safety limit");
  return g;
}
int64_t BatchOffset(int64_t index, const Shape& out, const Shape& in) {
  int64_t offset = 0, stride = 1;
  for (int i = static_cast<int>(out.size()) - 1,
           j = static_cast<int>(in.size()) - 3;
       i >= 0; --i, --j) {
    auto coordinate = index % out[i];
    index /= out[i];
    if (j >= 0) {
      offset += (in[j] == 1 ? 0 : coordinate) * stride;
      stride *= in[j];
    }
  }
  return offset;
}
void Validate(const Options& o, const Geometry& g, const Tensor& a,
              const Tensor& b, const Tensor& bias, const Tensor& c) {
  tensorflow::TensorShape expected;
  for (auto d : g.output) expected.AddDim(d);
  Require(c.shape() == expected, "Output shape mismatch");
  double max_abs = 0, max_rel = 0;
  int64_t bad = 0, roundoff_accepted = 0;
  const bool use_roundoff =
      o.error_bound == "gemm-roundoff" && o.post == "none";
  // Same next-power-of-two K / 2^23 rule as tensor_contract_tool.cpp.
  // Handle K=0 explicitly; integer shifts avoid log2 rounding at powers of two.
  int exponent = 0;
  for (uint64_t remaining = g.k > 0 ? static_cast<uint64_t>(g.k - 1) : 0;
       remaining != 0; remaining >>= 1)
    ++exponent;
  for (int64_t batch = 0; batch < g.count; ++batch) {
    auto ai = BatchOffset(batch, g.batch, o.a) * g.m * g.k;
    auto bi = BatchOffset(batch, g.batch, o.b) * g.k * g.n;
    for (int64_t m = 0; m < g.m; ++m)
      for (int64_t n = 0; n < g.n; ++n) {
        double ref = 0, max_product = 0;
        for (int64_t k = 0; k < g.k; ++k) {
          const double product =
              static_cast<double>(
                  a.flat<float>()(ai + (o.ta ? k * g.m + m : m * g.k + k))) *
              b.flat<float>()(bi + (o.tb ? n * g.k + k : k * g.n + n));
          ref += product;
          if (use_roundoff)
            max_product = std::max(max_product, std::abs(product));
        }
        if (o.post != "none") ref += bias.flat<float>()(n);
        if (o.post == "bias_relu") ref = std::max(0.0, ref);
        double got = c.flat<float>()((batch * g.m + m) * g.n + n);
        double error = std::abs(got - ref);
        max_abs = std::max(max_abs, error);
        max_rel = std::max(max_rel, error / std::max(std::abs(ref), 1e-30));
        const double absrel = o.atol + o.rtol * std::abs(ref);
        const double roundoff = use_roundoff && g.k > 0
                                    ? std::ldexp(max_product, exponent - 23)
                                    : 0;
        const double allowed = std::max(absrel, roundoff);
        const bool finite = std::isfinite(got) && std::isfinite(ref);
        const bool failed = !finite || error > allowed;
        const bool relaxed = finite && !failed && error > absrel;
        if ((failed && bad < 5) || (relaxed && roundoff_accepted < 5)) {
          std::cout << (failed ? "mismatch" : "roundoff_accepted")
                    << " batch=" << batch << " row=" << m << " col=" << n
                    << " got=" << got << " ref=" << ref << " abs_err=" << error
                    << " absrel_allowed=" << absrel
                    << " roundoff_allowed=" << roundoff
                    << " allowed=" << allowed << " max_product=" << max_product
                    << "\n";
        }
        if (failed) ++bad;
        if (relaxed) ++roundoff_accepted;
      }
  }
  std::cout << "check=" << (bad ? "FAIL" : "PASS") << " bad=" << bad
            << " max_abs=" << max_abs << " max_rel=" << max_rel
            << " error_bound_requested=" << o.error_bound
            << " error_bound_effective="
            << (use_roundoff ? "gemm-roundoff" : "absrel")
            << " roundoff_accepted=" << roundoff_accepted << "\n";
  Require(bad == 0, "Numerical comparison failed");
}
void Run(Options o, const std::string& override_op = "",
         bool lifecycle = false) {
  // --a_shape/--b_shape carry LOGICAL dims (... m,k and ... k,n), the BLIS
  // testsuite convention. trans=true means the operand is stored with its
  // last two dims swapped; derive the physical storage here so everything
  // downstream (Dims/Input/Validate and the TF graph attrs) keeps operating
  // on physical memory, exactly as before.
  const Shape a_logical = o.a, b_logical = o.b;
  auto swap_last2 = [](Shape& s) {
    std::swap(s[s.size() - 2], s[s.size() - 1]);
  };
  if (o.ta) swap_last2(o.a);
  if (o.tb) swap_last2(o.b);
  auto g = Dims(o);
  Require(o.post == "none" || (o.a.size() == 2 && o.b.size() == 2),
          "Fused MatMul only supports rank 2");
  const char* blocking = std::getenv("TF_KDNN_BLOCKING_LAYOUT");
  const bool force_const = blocking && std::strcmp(blocking, "1") == 0;
  std::string op = override_op.empty()
                       ? (o.post != "none" ? "_FusedMatMul"
                                           : (o.a.size() == 2 && o.b.size() == 2
                                                  ? "MatMul"
                                                  : "BatchMatMulV2"))
                       : override_op;
  std::mt19937 gen(o.seed);
  Tensor a = Input(o.a, gen, o.data), b = Input(o.b, gen, o.data),
         bias = Input({g.n}, gen, o.data);
  tensorflow::GraphDef graph;
  auto placeholder = [&](const std::string& name) {
    Check(tensorflow::NodeDefBuilder(name, "Placeholder")
              .Attr("dtype", DT_FLOAT)
              .Finalize(graph.add_node()));
  };
  placeholder("a");
  if (force_const) {
    tensorflow::TensorProto proto;
    proto.set_dtype(DT_FLOAT);
    for (auto d : b.shape().dim_sizes())
      proto.mutable_tensor_shape()->add_dim()->set_size(d);
    {
      const float* data = b.flat<float>().data();
      for (int64_t i = 0; i < b.NumElements(); ++i)
        proto.mutable_float_val()->Add(data[i]);
    }
    Check(tensorflow::NodeDefBuilder("b", "Const")
              .Attr("dtype", DT_FLOAT)
              .Attr("value", proto)
              .Finalize(graph.add_node()));
  } else {
    placeholder("b");
  }
  tensorflow::NodeDefBuilder node("result", op);
  node.Input("a", 0, DT_FLOAT).Input("b", 0, DT_FLOAT);
  node.Attr("T", DT_FLOAT);
  if (op == "MatMul" || op == "_FusedMatMul")
    node.Attr("transpose_a", o.ta).Attr("transpose_b", o.tb);
  else
    node.Attr("adj_x", o.ta).Attr("adj_y", o.tb);
  if (op == "_FusedMatMul") {
    placeholder("bias");
    std::vector<tensorflow::NodeDefBuilder::NodeOut> args{
        {"bias", 0, DT_FLOAT}};
    std::vector<std::string> fused{"BiasAdd"};
    if (o.post == "bias_relu") fused.push_back("Relu");
    node.Input(args).Attr("num_args", 1).Attr("fused_ops", fused);
  }
  node.Device("/device:CPU:0");
  Check(node.Finalize(graph.add_node()));
  tensorflow::SessionOptions opts;
  opts.config.set_intra_op_parallelism_threads(o.threads);
  opts.config.set_inter_op_parallelism_threads(1);
  opts.config.set_use_per_session_threads(true);
  (*opts.config.mutable_device_count())["GPU"] = 0;
  auto* go = opts.config.mutable_graph_options();
  go->mutable_optimizer_options()->set_opt_level(
      tensorflow::OptimizerOptions::L0);
  go->mutable_rewrite_options()->set_disable_meta_optimizer(true);
  std::unique_ptr<tensorflow::Session> session(tensorflow::NewSession(opts));
  Require(session != nullptr, "Cannot create TF session");
  Check(session->Create(graph));
  std::vector<std::pair<std::string, Tensor>> feeds{{"a:0", a}};
  if (!force_const) feeds.emplace_back("b:0", b);
  if (o.post != "none") feeds.emplace_back("bias:0", bias);
  std::vector<Tensor> outputs;
  auto execute = [&]() {
    outputs.clear();
    auto start = std::chrono::steady_clock::now();
    Check(session->Run(feeds, {"result:0"}, {}, &outputs));
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start)
        .count();
  };
  std::cout << "op=" << op << " a=" << Text(a_logical) << " b=" << Text(b_logical)
            << " output=" << Text(g.output) << " storage_a=" << Text(o.a)
            << " storage_b=" << Text(o.b) << " trans_a=" << o.ta
            << " trans_b=" << o.tb << " threads=" << o.threads
             << " post_ops=" << o.post << " data=" << o.data
             << " const_rhs=" << (force_const ? "true" : "false") << "\n";
  double first = execute();
  if (o.mode != "perf") Validate(o, g, a, b, bias, outputs.at(0));
  // Always check a second call as well: it may consume a newly packed RHS.
  execute();
  if (o.mode != "perf") Validate(o, g, a, b, bias, outputs.at(0));
  if (o.mode != "check") {
    for (int i = 0; i < o.warmup; ++i) execute();
    std::vector<double> times;
    double sum = 0;
    for (int i = 0; i < o.iters; ++i) {
      double us = execute();
      times.push_back(us);
      sum += us;
    }
    std::sort(times.begin(), times.end());
    auto percentile = [&](double p) {
      return times[static_cast<size_t>(std::ceil(p * times.size())) - 1];
    };
    std::cout << "first_us=" << first << " mean_us=" << sum / o.iters
              << " p50_us=" << percentile(.50) << " p99_us=" << percentile(.99)
              << " gflops="
              << (2.0 * g.count * g.m * g.n * g.k) / (sum / o.iters) / 1000
              << "\n";
  }
  if (lifecycle) {
    Require(!force_const, "lifecycle run requires a placeholder RHS");
    // Allocate while the original RHS is still live, guaranteeing a new buffer.
    b = Input(o.b, gen, o.data);
    feeds[1].second = b;
    execute();
    Validate(o, g, a, b, bias, outputs.at(0));
    execute();
    Validate(o, g, a, b, bias, outputs.at(0));
    o.a[o.a.size() - (o.ta ? 1 : 2)] = 59;
    g = Dims(o);
    a = Input(o.a, gen, o.data);
    feeds[0].second = a;
    execute();
    Validate(o, g, a, b, bias, outputs.at(0));
    std::cout
        << "lifecycle=PASS (replacement RHS and changed M, same session)\n";
  }
  Check(session->Close());
}
void Suite(Options o) {
  o.mode = "check";
  o.post = "none";
  o.ta = o.tb = false;
  int passed = 0;
  auto run = [&](const char* a, const char* b, const std::string& op = "") {
    o.a = ParseShape(a);
    o.b = ParseShape(b);
    Run(o, op);
    ++passed;
  };
  for (auto op : {"MatMul", "BatchMatMul", "BatchMatMulV2"})
    run("17x33", "33x35", op);
  run("3x17x33", "3x33x35", "BatchMatMul");
  run("3x17x33", "3x33x35");
  run("2x3x17x33", "33x35");
  run("17x33", "2x3x33x35");
  run("2x1x17x33", "1x3x33x35");
  run("2x2x2x17x33", "2x2x2x33x35");
  run("1x1x17x33", "33x35");
  // Same logical problem (2x17x33 · 2x33x35) across all four storage
  // layouts; shapes are logical, trans only flips storage orientation.
  for (int ta = 0; ta < 2; ++ta)
    for (int tb = 0; tb < 2; ++tb) {
      o.ta = ta;
      o.tb = tb;
      run("2x17x33", "2x33x35");
    }
  o.ta = o.tb = false;
  for (auto a : {"1x32", "15x32", "16x32", "17x32", "59x32"}) run(a, "32x32");
  run("17x31", "31x33");
  run("17x25", "25x41");
  run("0x33", "33x35");
  run("17x0", "0x35");
  run("0x17x33", "1x33x35");
  o.post = "bias";
  run("17x33", "33x35");
  o.post = "bias_relu";
  run("17x33", "33x35");
  o.post = "none";
  // With prepack enabled the RHS is a const node, so the lifecycle cases
  // (which swap in a fresh RHS) cannot run: Run() rejects force_const.
  // Skip just those two; every other suite case stays covered.
  const char* blocking = std::getenv("TF_KDNN_BLOCKING_LAYOUT");
  const bool packed_rhs = blocking && std::strcmp(blocking, "1") == 0;
  if (!packed_rhs) {
    o.a = {17, 33};
    o.b = {33, 35};
    Run(o, "", true);
    ++passed;
    o.a = {2, 17, 33};
    o.b = {2, 33, 35};
    Run(o, "", true);
    ++passed;
  }
  std::cout << "suite=PASS cases=" << passed << "\n";
}
Options ParseOptions(const std::vector<std::string>& args, Options o,
                     bool case_line = false) {
  for (const auto& arg : args) {
    auto pos = arg.find('=');
    Require(pos != std::string::npos, "Use --key=value");
    auto key = arg.substr(0, pos), v = arg.substr(pos + 1);
    Require(!case_line || (key != "--cases" && key != "--suite"),
            "Case lines cannot contain --cases or --suite");
    if (key == "--a_shape")
      o.a = ParseShape(v);
    else if (key == "--b_shape")
      o.b = ParseShape(v);
    else if (key == "--trans_a" || key == "--trans_b") {
      Require(v == "true" || v == "false" || v == "0" || v == "1",
              "Invalid boolean");
      if (key == "--trans_a")
        o.ta = (v == "true" || v == "1");
      else
        o.tb = (v == "true" || v == "1");
    } else if (key == "--threads" || key == "--warmup" || key == "--iters" ||
               key == "--seed") {
      auto n = Integer(v);
      Require(n >= 0 && n <= 1000000, "Integer option outside 0..1000000");
      if (key == "--threads")
        o.threads = n;
      else if (key == "--warmup")
        o.warmup = n;
      else if (key == "--iters")
        o.iters = n;
      else
        o.seed = n;
    } else if (key == "--mode")
      o.mode = v;
    else if (key == "--post_ops")
      o.post = v;
    else if (key == "--suite")
      o.suite = v;
    else if (key == "--data")
      o.data = v;
    else if (key == "--cases") {
      Require(!v.empty(), "Empty cases path");
      o.cases = v;
    } else if (key == "--error_bound")
      o.error_bound = v;
    else if (key == "--atol" || key == "--rtol") {
      size_t used;
      double d = std::stod(v, &used);
      Require(used == v.size() && std::isfinite(d) && d >= 0,
              "Invalid tolerance");
      (key == "--atol" ? o.atol : o.rtol) = d;
    } else
      throw std::runtime_error("Unknown option: " + key);
  }
  Require(o.threads > 0 && o.iters > 0, "threads and iters must be positive");
  Require(o.mode == "all" || o.mode == "check" || o.mode == "perf",
          "Invalid mode");
  Require(o.post == "none" || o.post == "bias" || o.post == "bias_relu",
          "Invalid post_ops");
  Require(o.suite == "none" || o.suite == "regression", "Invalid suite");
  Require(o.data == "random" || o.data == "zeros" || o.data == "ones" ||
              o.data == "identity" || o.data == "alternating" ||
              o.data == "scaled",
          "Invalid data pattern");
  Require(o.error_bound == "absrel" || o.error_bound == "gemm-roundoff",
          "Invalid error_bound (expected absrel or gemm-roundoff)");
  Require(o.cases.empty() || o.suite == "none",
          "--cases and --suite are mutually exclusive");
  return o;
}
int RunCases(const Options& defaults) {
  std::ifstream input(defaults.cases);
  Require(input.is_open(), "Cannot open cases file: " + defaults.cases);
  std::string line;
  size_t line_number = 0, passed = 0, failed = 0;
  while (std::getline(input, line)) {
    ++line_number;
    auto comment = line.find('#');
    if (comment != std::string::npos) line.resize(comment);
    std::istringstream tokens(line);
    std::vector<std::string> args;
    for (std::string token; tokens >> token;) args.push_back(token);
    if (args.empty()) continue;
    std::cout << "case_begin file=" << defaults.cases << " line=" << line_number
              << std::endl;
    try {
      Run(ParseOptions(args, defaults, true));
      ++passed;
      std::cout << "case_end line=" << line_number << " status=PASS\n";
    } catch (const std::exception& e) {
      ++failed;
      std::cerr << "case_end line=" << line_number
                << " status=FAIL error=" << e.what() << "\n";
    }
  }
  Require(!input.bad(), "Error reading cases file: " + defaults.cases);
  Require(passed + failed != 0, "Cases file contains no cases");
  std::cout << "cases_summary total=" << passed + failed << " passed=" << passed
            << " failed=" << failed << "\n";
  return failed ? 1 : 0;
}
}  // namespace
int main(int argc, char** argv) {
  try {
    std::vector<std::string> args(argv + 1, argv + argc);
    if (std::find(args.begin(), args.end(), "--help") != args.end()) {
      std::cout
          << "--a_shape=59x321 --b_shape=321x128 --trans_a=false "
             "--trans_b=false\n"
          << "--threads=1 --mode=check|perf|all --warmup=10 --iters=100 "
             "--seed=1\n"
          << "--error_bound=gemm-roundoff|absrel (default: gemm-roundoff)\n"
          << "--atol=0.0001 --rtol=0.0001 --post_ops=none|bias|bias_relu\n"
          << "--suite=regression OR --cases=PATH (one --key=value case per "
             "line; # comments)\n"
          << "--data=random|zeros|ones|identity|alternating|scaled\n";
      return 0;
    }
    Options o = ParseOptions(args, Options{});
    std::cout
        << "execution=TF_Session_CPU timing_includes_session_overhead=true\n"
        << "backend=unverified (use adapter logs to confirm prepack; "
           "correctness alone is not path proof)\n";
    if (!o.cases.empty()) return RunCases(o);
    if (o.suite == "regression")
      Suite(o);
    else
      Run(o);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 1;
  }
}
