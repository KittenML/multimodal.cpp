// models/vieneu/cuda/tools/vn_cli.cc: parity and micro-benchmark driver for the VieNeu CUDA engine (tool only).
//   vn_cli parity <pack.bin> <ref.json> <out_dir>   prefill hidden + greedy codes vs the vendor, codec PCM dump
//   vn_cli bench  <pack.bin> <rows> <frames>        frame-graph and codec-call timings (CUDA events)
#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "../vn_engine.h"

using vn::Engine;

static std::string slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static int parity(Engine& e, const std::string& refp, const std::string& outd) {
  vc::json::Value ref;
  std::string err;
  if (!vc::json::parse(slurp(refp), &ref, &err)) {
    std::fprintf(stderr, "ref.json: %s\n", err.c_str());
    return 2;
  }
  std::string report = "{\"cases\":[";
  int ci = 0;
  for (const auto& c : ref.get("cases")->arr) {
    std::vector<int> ids;
    for (const auto& v : c.get("ids")->arr) ids.push_back((int)v.num);
    vn::RowParams p;
    p.temperature = 0.f;  // greedy: the vendor rule with temperature <= 0 is argmax of the penalised logits
    p.cap = (int)c.number_or("cap", 300);
    p.seed = 1234;
    const int voice = (int)c.number_or("voice", e.default_voice());
    std::string r = e.admit(0, ids, voice, p);
    if (!r.empty()) {
      std::fprintf(stderr, "admit: %s\n", r.c_str());
      return 3;
    }
    e.codec_reset(0);
    std::vector<float> h;
    e.read_h(0, &h);
    const auto& h0 = c.get("h0")->arr;
    double dot = 0, na = 0, nb = 0, mad = 0;
    for (int i = 0; i < 768; ++i) {
      const double a = h[i], b = h0[i].num;
      dot += a * b;
      na += a * a;
      nb += b * b;
      mad = std::max(mad, std::fabs(a - b));
    }
    // greedy frames
    std::vector<std::vector<int>> codes;
    int length = 0;
    for (int f = 0; f < 400; ++f) {
      e.frame(1);
      cudaStreamSynchronize(e.lm_stream());
      const int* st = e.status();
      int c16[16];
      e.read_codes(0, f, c16);
      codes.emplace_back(c16, c16 + 16);
      if (st[1]) {
        length = st[2];
        break;
      }
    }
    e.release(0);
    const auto& vcodes = c.get("codes")->arr;
    int same_prefix = 0, same = 0;
    bool diverged = false;
    for (size_t f = 0; f < codes.size() && f < vcodes.size(); ++f) {
      bool eq = true;
      for (int q = 0; q < 16; ++q) eq = eq && (codes[f][q] == (int)vcodes[f].arr[q].num);
      same += eq;
      if (!eq) diverged = true;
      if (!diverged) ++same_prefix;
    }
    // codec on the VENDOR codes, streamed in 4-frame blocks (lead-in 2 like the vendor cadence)
    std::vector<float> pcm;
    e.codec_reset(0);
    cudaStreamSynchronize(e.codec_stream());
    size_t f0 = 0;
    const size_t F = vcodes.size();
    while (f0 < F) {
      const int k = (int)std::min<size_t>(f0 == 0 ? 2 : 4, F - f0);
      std::vector<int> blk;
      for (int j = 0; j < k; ++j)
        for (int q = 0; q < 16; ++q) blk.push_back((int)vcodes[f0 + j].arr[q].num);
      std::vector<float> mono;
      e.codec_decode_codes(0, blk, k, &mono);
      pcm.insert(pcm.end(), mono.begin(), mono.end());
      f0 += k;
    }
    const std::string pp = outd + "/case" + std::to_string(ci) + ".f32";
    std::ofstream(pp, std::ios::binary).write(reinterpret_cast<const char*>(pcm.data()), pcm.size() * 4);
    std::string cs = "[";
    for (size_t f = 0; f < codes.size(); ++f) {
      cs += f ? ",[" : "[";
      for (int q = 0; q < 16; ++q) cs += (q ? "," : "") + std::to_string(codes[f][q]);
      cs += "]";
    }
    cs += "]";
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "%s{\"case\":%d,\"h_cos\":%.8f,\"h_maxabs\":%.6g,\"frames_ours\":%zu,\"length_ours\":%d,"
                  "\"frames_vendor\":%zu,\"same_prefix\":%d,\"same_frames\":%d,\"pcm\":\"%s\",\"codes\":",
                  ci ? "," : "", ci, dot / std::sqrt(na * nb), mad, codes.size(), length, vcodes.size(), same_prefix,
                  same, pp.c_str());
    report += buf + cs + "}";
    std::printf("case %d: h_cos %.6f maxabs %.4g frames ours %zu vendor %zu same_prefix %d same %d\n", ci,
                dot / std::sqrt(na * nb), mad, codes.size(), vcodes.size(), same_prefix, same);
    ++ci;
  }
  report += "]}";
  std::ofstream(outd + "/parity.json") << report;
  return 0;
}

// teacher forcing: the vendor greedy codes are forced back in; raw logits [frames][16][1024] go to tf_case<i>.f32
static int teacher(Engine& e, const std::string& refp, const std::string& outd, int nf) {
  vc::json::Value ref;
  std::string err;
  if (!vc::json::parse(slurp(refp), &ref, &err)) return 2;
  int ci = 0;
  for (const auto& c : ref.get("cases")->arr) {
    std::vector<int> ids;
    for (const auto& v : c.get("ids")->arr) ids.push_back((int)v.num);
    vn::RowParams p;
    p.temperature = 0.f;
    p.cap = (int)c.number_or("cap", 300);
    std::string r = e.admit(0, ids, (int)c.number_or("voice", e.default_voice()), p);
    if (!r.empty()) return 3;
    const auto& vcodes = c.get("codes")->arr;
    std::vector<float> all;
    for (int f = 0; f < nf && f < (int)vcodes.size(); ++f) {
      std::vector<int> forced;
      for (int q = 0; q < 16; ++q) forced.push_back((int)vcodes[f].arr[q].num);
      std::vector<float> lg, tl;
      e.debug_frame(1, forced, &lg, &tl);
      all.insert(all.end(), lg.begin(), lg.end());
    }
    e.release(0);
    std::ofstream(outd + "/tf_case" + std::to_string(ci) + ".f32", std::ios::binary)
        .write(reinterpret_cast<const char*>(all.data()), all.size() * 4);
    ++ci;
  }
  std::printf("TF-DONE %d cases\n", ci);
  return 0;
}

static int bench(Engine& e, int rows, int frames) {
  std::vector<int> ids = {16, 3};
  for (int i = 0; i < 120; ++i) ids.push_back(44 + (i * 7) % 300);
  ids.push_back(4);
  vn::RowParams p;
  p.cap = 290;
  cudaEvent_t a, b;
  cudaEventCreate(&a);
  cudaEventCreate(&b);
  // prefill timing (one prompt)
  for (int r = 0; r < rows; ++r) {
    p.seed = 1000 + r;
    if (r == 1) {
      cudaEventRecord(a, e.lm_stream());
    }
    std::string err = e.admit(r, ids, e.default_voice(), p);
    if (!err.empty()) {
      std::fprintf(stderr, "admit: %s\n", err.c_str());
      return 3;
    }
    if (r == 1) {
      cudaEventRecord(b, e.lm_stream());
    }
  }
  cudaStreamSynchronize(e.lm_stream());
  float pms = 0;
  if (rows > 1) cudaEventElapsedTime(&pms, a, b);
  for (int i = 0; i < 3; ++i) e.frame(rows);
  cudaStreamSynchronize(e.lm_stream());
  cudaEventRecord(a, e.lm_stream());
  for (int i = 0; i < frames; ++i) e.frame(rows);
  cudaEventRecord(b, e.lm_stream());
  cudaEventSynchronize(b);
  float ms = 0;
  cudaEventElapsedTime(&ms, a, b);
  // codec calls (k = 1..4, all rows); fresh histories so windows fill like a real ~4 s clip (reset every 13 calls)
  std::vector<int> slots, first;
  for (int r = 0; r < rows; ++r) {
    slots.push_back(r);
    first.push_back(0);
  }
  float kms[5] = {0, 0, 0, 0, 0};
  for (int k = 1; k <= 4; ++k) {
    for (int r = 0; r < rows; ++r) e.codec_reset(r);
    for (int i = 0; i < 3; ++i) cudaEventSynchronize(e.codec(slots, first, k, nullptr));
    const int nc = 13;
    for (int r = 0; r < rows; ++r) e.codec_reset(r);
    cudaEventRecord(a, e.codec_stream());
    for (int i = 0; i < nc; ++i) cudaEventSynchronize(e.codec(slots, first, k, nullptr));
    cudaEventRecord(b, e.codec_stream());
    cudaEventSynchronize(b);
    cudaEventElapsedTime(&kms[k], a, b);
    kms[k] /= nc;
  }
  const float cms = kms[4] * 20;
  const int nc = 20;
  std::printf("{\"rows\":%d,\"codec_k1_ms\":%.3f,\"codec_k2_ms\":%.3f,\"codec_k3_ms\":%.3f,\"codec_k4_ms\":%.3f}\n", rows,
              kms[1], kms[2], kms[3], kms[4]);
  std::printf("{\"rows\":%d,\"bucket\":%d,\"frame_ms\":%.4f,\"codec4_ms\":%.4f,\"prefill_ms\":%.4f,\"prompt_len\":%zu}\n",
              rows, e.bucket_for(rows), ms / frames, cms / nc, pms, ids.size());
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: vn_cli parity <pack.bin> <ref.json> <out_dir> | bench <pack.bin> <rows> <frames>\n");
    return 1;
  }
  const std::string mode = argv[1];
  vn::EngineOptions opt;
  if (const char* b = std::getenv("VN_BMAX")) opt.bmax = std::atoi(b);
  if (const char* g = std::getenv("VN_GRAPHS")) opt.graphs = std::atoi(g) != 0;
  if (const char* f = std::getenv("VN_FUSE_NORM")) opt.fuse_norm = std::atoi(f) != 0;
  Engine e;
  const auto t0 = std::chrono::steady_clock::now();
  const std::string err = e.load(argv[2], opt);
  if (!err.empty()) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 2;
  }
  std::fprintf(stderr, "loaded in %.2f s\n",
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  if (mode == "parity") return parity(e, argv[3], argc > 4 ? argv[4] : ".");
  if (mode == "tf") return teacher(e, argv[3], argc > 4 ? argv[4] : ".", 16);
  if (mode == "bench") return bench(e, std::atoi(argv[3]), argc > 4 ? std::atoi(argv[4]) : 100);
  return 1;
}
