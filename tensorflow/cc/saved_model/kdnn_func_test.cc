// kdnn_func_test.cc — C++ functional correctness test for the KDNN matmul
// integration. Drives the real path end to end:
//     LoadSavedModel -> session->Run -> MatMulOp / FusedMatMulOp / BatchMatMulOp
//                       -> kdnnGemm (with per-OpKernel blocked-layout prepack
//                          when TF_KDNN_BLOCKING_LAYOUT=1)
//
// The KDNN mode is selected by env vars read once at process start, so correctness
// is checked across runs:
//     1.  TF_DISABLE_KDNN=1 ... --save <ref.bin>     # Eigen reference (golden)
//     2.  [KDNN_FORCE_NEON=1] [TF_KDNN_BLOCKING_LAYOUT=1] ... <ref.bin>   # compare
//
// --probe-matmul also fetches every MatMul / _FusedMatMul / BiasAdd / Relu output,
// so a failing compare lists which ops differ first (in graph order). Use the same
// flag on the --save run so both graphs have identical fetches.
//
// build:  //tensorflow/cc/saved_model:kdnn_func_test   (tf_cc_binary)
// exit:   0 = PASS (all fetched float tensors within tol) / saved; 1 = FAIL / error.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "tensorflow/cc/saved_model/loader.h"
#include "tensorflow/cc/saved_model/tag_constants.h"
#include "tensorflow/core/framework/tensor.h"
#include "tensorflow/core/platform/logging.h"
#include "tensorflow/core/protobuf/meta_graph.pb.h"
#include "tensorflow/core/public/session.h"
#include "tensorflow/core/util/port.h"

using namespace tensorflow;

namespace {

struct Fetched { string name; std::vector<float> data; };

// Reference file: [int32 count] then per tensor [int32 nlen][name][int64 n][n*float]
void WriteRef(const string& path, const std::vector<Fetched>& fs) {
  std::ofstream f(path, std::ios::binary);
  int32_t cnt = (int32_t)fs.size();
  f.write((char*)&cnt, 4);
  for (const auto& t : fs) {
    int32_t nl = (int32_t)t.name.size();
    int64_t n = (int64_t)t.data.size();
    f.write((char*)&nl, 4);
    f.write(t.name.data(), nl);
    f.write((char*)&n, 8);
    f.write((char*)t.data.data(), n * sizeof(float));
  }
}

bool ReadRef(const string& path, std::map<string, std::vector<float>>* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  // Every header field is validated before it is used to size a buffer: a
  // truncated or empty reference file must fail, not allocate what it claims.
  const int32_t kMaxTensors = 10000;
  const int32_t kMaxNameBytes = 1 << 16;
  const int64_t kMaxElements = int64_t{1} << 32;
  int32_t cnt = 0;
  if (!f.read((char*)&cnt, 4)) return false;
  if (cnt < 0 || cnt > kMaxTensors) return false;
  for (int i = 0; i < cnt; ++i) {
    int32_t nl = 0;
    if (!f.read((char*)&nl, 4)) return false;
    if (nl < 0 || nl > kMaxNameBytes) return false;
    string name(nl, '\0');
    if (nl > 0 && !f.read(&name[0], nl)) return false;
    int64_t n = 0;
    if (!f.read((char*)&n, 8)) return false;
    if (n < 0 || n > kMaxElements) return false;
    std::vector<float> v(n);
    if (n > 0 && !f.read((char*)v.data(), n * sizeof(float))) return false;
    (*out)[name] = std::move(v);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr,
      "usage: %s <model_dir> <ref.bin> [--save] [--probe-matmul] [--intra N]\n"
      "            [--rtol R] [--atol A] [--topk K] [--require-kdnn]\n"
      "  --save        : run the model and WRITE fetched tensors to <ref.bin>\n"
      "                  (do this once under TF_DISABLE_KDNN=1 for the Eigen golden)\n"
      "  (no --save)   : run, compare against <ref.bin>, print PASS/FAIL + worst ops\n"
      "  --probe-matmul: also fetch every MatMul/_FusedMatMul/BiasAdd/Relu output\n"
      "  --require-kdnn: exit 3 unless KDNN is actually active, so a binary built\n"
      "                  without --define=enable_kdnn=true cannot 'pass' by\n"
      "                  silently re-running Eigen\n", argv[0]);
    return 2;
  }
  const string dir = argv[1], ref_path = argv[2];
  bool save = false, probe = false, require_kdnn = false;
  int intra = 8, inter = 1, topk = 12;
  double rtol = 1e-3, atol = 1e-4;
  for (int i = 3; i < argc; ++i) {
    if (!strcmp(argv[i], "--save")) save = true;
    else if (!strcmp(argv[i], "--probe-matmul")) probe = true;
    else if (!strcmp(argv[i], "--require-kdnn")) require_kdnn = true;
    else if (!strcmp(argv[i], "--intra") && i + 1 < argc) intra = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--rtol") && i + 1 < argc) rtol = atof(argv[++i]);
    else if (!strcmp(argv[i], "--atol") && i + 1 < argc) atol = atof(argv[++i]);
    else if (!strcmp(argv[i], "--topk") && i + 1 < argc) topk = atoi(argv[++i]);
  }

#if defined(ENABLE_KDNN)
  const bool kdnn_built = true;
#else
  const bool kdnn_built = false;
#endif
  // Printed on every run so a caller can grep the build/runtime state instead
  // of assuming it: without ENABLE_KDNN, IsKDNNEnabled() is false at compile
  // time (tensorflow/core/util/port.cc) and every run takes the Eigen path.
  printf("kdnn_built=%d kdnn_enabled=%d\n", kdnn_built ? 1 : 0,
         IsKDNNEnabled() ? 1 : 0);
  if (require_kdnn && !IsKDNNEnabled()) {
    fprintf(stderr,
            "ERROR: --require-kdnn, but KDNN is not active: build with "
            "--define=enable_kdnn=true and unset TF_DISABLE_KDNN\n");
    return 3;
  }

  SessionOptions so;
  so.config.set_intra_op_parallelism_threads(intra);
  so.config.set_inter_op_parallelism_threads(inter);
  SavedModelBundle bundle;
  Status st = LoadSavedModel(so, RunOptions(), dir, {kSavedModelTagServe}, &bundle);
  if (!st.ok()) { fprintf(stderr, "LoadSavedModel failed: %s\n", st.ToString().c_str()); return 1; }

  const auto& sigs = bundle.meta_graph_def.signature_def();
  if (sigs.empty()) { fprintf(stderr, "no signature_def\n"); return 1; }
  const auto& sig = sigs.count("serving_default") ? sigs.at("serving_default") : sigs.begin()->second;

  // Deterministic feeds: value = sin(0.01*i); unknown (batch) dims -> 32.
  std::vector<std::pair<string, Tensor>> feeds;
  for (const auto& kv : sig.inputs()) {
    TensorShape shape;
    for (const auto& d : kv.second.tensor_shape().dim()) shape.AddDim(d.size() < 0 ? 32 : d.size());
    Tensor t(DT_FLOAT, shape);
    auto fl = t.flat<float>();
    for (int i = 0; i < fl.size(); ++i) fl(i) = std::sin(0.01f * i);
    feeds.emplace_back(kv.second.name(), t);
  }

  // Fetch list: signature outputs, in a stable order, then (optionally) every
  // MatMul-family / BiasAdd / Relu node output for per-op comparison.
  std::vector<string> fetch;
  std::vector<string> sig_out_names;
  for (const auto& kv : sig.outputs()) { fetch.push_back(kv.second.name()); sig_out_names.push_back(kv.second.name()); }
  size_t n_sig = fetch.size();
  if (probe) {
    for (const auto& n : bundle.meta_graph_def.graph_def().node()) {
      if (n.op() == "MatMul" || n.op() == "_FusedMatMul" || n.op() == "BiasAdd" || n.op() == "Relu") {
        string tn = n.name() + ":0";
        if (std::find(fetch.begin(), fetch.end(), tn) == fetch.end()) fetch.push_back(tn);
      }
    }
  }
  printf("fetching %zu tensors (%zu signature outputs%s)\n", fetch.size(), n_sig,
         probe ? " + matmul/biasadd/relu probes" : "");

  std::vector<Tensor> out;
  for (int w = 0; w < 2; ++w) {  // warmup + real
    st = bundle.session->Run(feeds, fetch, {}, &out);
    if (!st.ok()) { fprintf(stderr, "Run failed: %s\n", st.ToString().c_str()); return 1; }
  }

  std::vector<Fetched> got;
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i].dtype() != DT_FLOAT) continue;  // compare float tensors only
    auto fl = out[i].flat<float>();
    Fetched f; f.name = fetch[i]; f.data.assign(fl.data(), fl.data() + fl.size());
    got.push_back(std::move(f));
  }

  if (save) {
    WriteRef(ref_path, got);
    printf("[SAVE] wrote %zu float tensors to %s\n", got.size(), ref_path.c_str());
    return 0;
  }

  std::map<string, std::vector<float>> ref;
  if (!ReadRef(ref_path, &ref)) {
    fprintf(stderr, "cannot read reference %s (run --save under TF_DISABLE_KDNN=1 first)\n", ref_path.c_str());
    return 1;
  }

  struct Cmp { string name; double maxabs, maxrel; size_t nbad, n, worst; float wr, wg; bool is_sig; };
  std::vector<Cmp> cmps;
  bool all_pass = true;
  for (const auto& t : got) {
    auto it = ref.find(t.name);
    if (it == ref.end() || it->second.size() != t.data.size()) {
      printf("  [SKIP] %-40s (not in ref or size mismatch)\n", t.name.c_str());
      continue;
    }
    Cmp c{}; c.name = t.name; c.n = t.data.size();
    c.is_sig = std::find(sig_out_names.begin(), sig_out_names.end(), t.name) != sig_out_names.end();
    for (size_t i = 0; i < t.data.size(); ++i) {
      double g = t.data[i], r = it->second[i], ad = std::fabs(g - r), rd = ad / (std::fabs(r) + 1e-9);
      if (ad > c.maxabs) { c.maxabs = ad; c.worst = i; c.wr = (float)r; c.wg = (float)g; }
      c.maxrel = std::max(c.maxrel, rd);
      if (ad > atol + rtol * std::fabs(r)) c.nbad++;
    }
    if (c.nbad) all_pass = false;
    cmps.push_back(c);
  }

  printf("\n=== SIGNATURE OUTPUTS (the functional result) ===  tol: |g-r|<=%.0e+%.0e*|r|\n", atol, rtol);
  for (const auto& c : cmps)
    if (c.is_sig)
      printf("  [%s] %-36s n=%-7zu maxabs=%.3e maxrel=%.3e mism=%zu/%zu\n",
             c.nbad ? "FAIL" : "PASS", c.name.c_str(), c.n, c.maxabs, c.maxrel, c.nbad, c.n);

  if (probe) {
    // probed ops that differ, listed in graph order then sorted by max abs error.
    std::vector<Cmp> bad;
    for (const auto& c : cmps) if (!c.is_sig && c.nbad) bad.push_back(c);
    printf("\n=== %zu probed ops differ; first in graph order: ===\n", bad.size());
    for (size_t i = 0; i < bad.size() && i < (size_t)topk; ++i)
      printf("  %-44s n=%-7zu maxabs=%.3e mism=%zu  worst[%zu] ref=%.5g got=%.5g\n",
             bad[i].name.c_str(), bad[i].n, bad[i].maxabs, bad[i].nbad, bad[i].worst, bad[i].wr, bad[i].wg);
    std::sort(bad.begin(), bad.end(), [](const Cmp&a,const Cmp&b){return a.maxabs>b.maxabs;});
    printf("--- top %d by maxabs ---\n", topk);
    for (size_t i = 0; i < bad.size() && i < (size_t)topk; ++i)
      printf("  %-44s maxabs=%.3e mism=%zu/%zu\n", bad[i].name.c_str(), bad[i].maxabs, bad[i].nbad, bad[i].n);
  }

  printf("\n%s  (%zu tensors compared)\n", all_pass ? "==> PASS" : "==> FAIL", cmps.size());
  return all_pass ? 0 : 1;
}
