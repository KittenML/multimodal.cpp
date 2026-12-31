// Mithi v1 Flash native engine for HIP. See mithi_engine.h for the stage plan.
// Numeric spec: models/mithi/hip/proto (initial prototype, code-identical to the publisher reference) and the
// publisher package mithi_tts (tts.py synth_sentence, prosody.py, kokoro/istftnet.py).
#include "../../../kernels/hip/mithi/mk_kokoro_kernels.h"
#include "../../../kernels/hip/mithi/mithi_kernels.h"
#include "mithi_engine.h"
#include "../gpu_weights.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#define HC(x)                                                                                                      \
  do {                                                                                                             \
    hipError_t e_ = (x);                                                                                           \
    if (e_ != hipSuccess)                                                                                          \
      throw std::runtime_error(std::string("HIP ") + hipGetErrorString(e_) + " at " + __FILE__ + ":" +             \
                               std::to_string(__LINE__));                                                          \
  } while (0)
#define BC(x)                                                                                                      \
  do {                                                                                                             \
    int s_ = (x);                                                                                                  \
    if (s_ != 0) throw std::runtime_error(std::string("BLAS ") + kk_blas_err(s_) + " at " + std::to_string(__LINE__)); \
  } while (0)

namespace mithi_hip {

using json = nlohmann::json;
using namespace mk_kk;

namespace {

int64_t now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr int D = 384;       // writer width
constexpr int NH = 13;       // depth heads
constexpr int IB = 768;      // IndicBERT hidden
constexpr int GAP = KK_GAP;  // packed-domain gap rows (kokoro layout)

uint16_t f2bf_exact(float v, bool* exact) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  if (u & 0xffffu) *exact = false;
  return uint16_t(u >> 16);
}

// numpy.interp(arange(n), pos, fp) with pos = (arange(k) + 0.5) / k * n - 0.5 (prosody._interp), float64.
void np_interp_centres(const double* fp, int k, int n, double* out) {
  std::vector<double> xp(k);
  for (int i = 0; i < k; ++i) xp[i] = ((double(i) + 0.5) / double(k)) * double(n) - 0.5;
  for (int i = 0; i < n; ++i) {
    const double x = double(i);
    if (x < xp[0]) { out[i] = fp[0]; continue; }
    if (x > xp[k - 1]) { out[i] = fp[k - 1]; continue; }
    int j = 0;
    while (j + 1 < k && xp[j + 1] <= x) ++j;  // xp[j] <= x < xp[j+1] (or j = k-1 when x == xp[k-1])
    if (j == k - 1 || xp[j] == x) { out[i] = fp[j]; continue; }
    const double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    double r = slope * (x - xp[j]) + fp[j];
    if (std::isnan(r)) {
      r = slope * (x - xp[j + 1]) + fp[j + 1];
      if (std::isnan(r) && fp[j] == fp[j + 1]) r = fp[j];
    }
    out[i] = r;
  }
}

struct Tensor {
  std::vector<int64_t> shape;
  float* d = nullptr;        // device fp32
  const float* h = nullptr;  // host fp32 (valid during load only)
  size_t numel() const {
    size_t n = 1;
    for (auto s : shape) n *= size_t(s);
    return n;
  }
};

struct Dom {  // packed layout of one length domain (kokoro-hip)
  int n = 0, rows = 0;
  std::vector<int> start, len;
  int2* rmap = nullptr;
  int *d_start = nullptr, *d_len = nullptr;
  int *cbeg = nullptr, *cend = nullptr, *sc0 = nullptr, *sc1 = nullptr;
  int nchunks = 0;
};

struct AdaIN {
  int side, C, off;
  const float *inw, *inb;
};

}  // namespace

struct Engine::Impl {
  Options o;
  json meta;
  std::vector<std::string> voices, wlangs;
  std::vector<std::vector<float>> vpack;  // rows x 256 per voice
  std::vector<int> vrows;
  int breath_id = 7, D_P = 80, D_E = 64, N_ST = 81, N_E = 65, PITCH_NONE = 81, REF_P = 20, REF_E = 24;
  int edge_max = 2;
  float pitch_factor = 1.f;
  float writer_temp = 0.7f, voicing_temp = 0.f, top_p = 1.f;
  std::vector<int> rel_classes, abs_classes;
  std::vector<uint8_t> is_pause;

  std::vector<char> host;  // safetensors file (freed after load)
  mithi::GpuTensors gguf_host;  // or the tensors of a GGUF (freed after load)
  char* wdev = nullptr;
  std::map<std::string, Tensor> W;
  std::vector<void*> owned;  // extra device allocations

  hipDeviceProp_t props{};
  int torch_grid_cap = 0;  // torch calc_execution_policy cap: multiProcessorCount * (maxThreadsPerMultiProcessor / 256)

  // ------------------------------------------------------------------ writer stage
  hipStream_t ws{};
  hipGraph_t graph{};
  hipGraphExec_t gexec{};
  mk::SlotState* d_st = nullptr;
  mk::SlotState* h_st = nullptr;  // pinned
  int *d_sor = nullptr, *d_nact = nullptr;
  int* h_nact = nullptr;  // pinned: highest active slot + 1, copied by the graph's first node
  int graph_steps = 4;
  int* d_enc_ids = nullptr;
  float *d_H = nullptr, *d_CKV = nullptr, *d_Kc = nullptr, *d_Vc = nullptr, *d_prevc = nullptr;
  int *d_dec = nullptr, *d_codes = nullptr;
  float *d_x = nullptr, *d_qkv = nullptr, *d_att = nullptr, *d_q = nullptr, *d_ff = nullptr;
  mk::HeadsParams HP{};
  std::vector<int> row_active;  // 0/1
  std::vector<uint64_t> row_tag;
  std::vector<int64_t> row_admit_ns;
  std::vector<int> row_steps;
  std::vector<int> row_S;  // encoder tokens of the row's piece (each step consumes at most one)
  int64_t step_count = 0;
  // bf16 copies of the writer decoder GEMM weights (exact), keyed by tensor name
  std::map<std::string, uint16_t*> WB;
  // prefill scratch (writer stream)
  float *pf_e = nullptr, *pf_h = nullptr, *pf_qkv = nullptr, *pf_ctx = nullptr, *pf_ao = nullptr, *pf_ff = nullptr,
        *pf_wv = nullptr, *pf_wp = nullptr, *pf_x = nullptr, *pf_y = nullptr, *pf_wqkv = nullptr, *pf_wff = nullptr;
  int *pf_ids = nullptr, *pf_tw = nullptr, *pf_bids = nullptr, *pf_own = nullptr;
  char* wstage = nullptr;
  size_t wstage_size = 4 << 20, wstage_top = 0;

  // ------------------------------------------------------------------ tail stage
  hipStream_t ts{};
  kk_blas_t blas{};
  float *fcw = nullptr, *fcb = nullptr;
  int fcn = 0;
  std::map<std::string, AdaIN> ada;
  std::map<std::string, float*> WT;               // conv taps (K, Cin, Cout) for k_conv_v2
  std::map<const float*, float*> WTT;             // Linear (N x K) -> (K x N) for k_gemm
  char* arena = nullptr;
  size_t arena_size = 0, arena_top = 0, arena_peak = 0;
  char* stage = nullptr;
  size_t stage_size = 64 << 20, stage_top = 0;
  int microbatch = 8;
  int conv_mode = 2;
  hipEvent_t ev0{}, ev1{};
  std::vector<std::pair<std::string, float>> times;
  std::string last_prof;
  mutable std::mutex prof_mu;

  ~Impl() {
    if (ws) (void)hipStreamSynchronize(ws);
    if (ts) (void)hipStreamSynchronize(ts);
    if (gexec) (void)hipGraphExecDestroy(gexec);
    if (graph) (void)hipGraphDestroy(graph);
    for (void* p : owned) (void)hipFree(p);
    for (auto& kv : WT) (void)hipFree(kv.second);
    for (auto& kv : WTT) (void)hipFree(kv.second);
    for (auto& kv : WB) (void)hipFree(kv.second);
    if (wdev) (void)hipFree(wdev);
    if (h_st) (void)hipHostFree(h_st);
    if (h_nact) (void)hipHostFree(h_nact);
    if (wstage) (void)hipHostFree(wstage);
    if (stage) (void)hipHostFree(stage);
    if (blas) kk_blas_destroy(blas);
    if (ev0) (void)hipEventDestroy(ev0);
    if (ev1) (void)hipEventDestroy(ev1);
    if (ws) (void)hipStreamDestroy(ws);
    if (ts) (void)hipStreamDestroy(ts);
  }

  uint64_t engine_bytes = 0;
  template <class T>
  T* dalloc(size_t n, bool zero = true) {
    void* p = nullptr;
    HC(hipMalloc(&p, std::max<size_t>(1, n) * sizeof(T)));
    engine_bytes += std::max<size_t>(1, n) * sizeof(T);
    if (zero) HC(hipMemset(p, 0, std::max<size_t>(1, n) * sizeof(T)));
    owned.push_back(p);
    return (T*)p;
  }

  const Tensor& t(const std::string& k) const {
    auto it = W.find(k);
    if (it == W.end()) throw std::runtime_error("missing tensor " + k);
    return it->second;
  }
  float* w(const std::string& k) {
    float* d = t(k).d;
    if (!d) throw std::runtime_error("tensor has no device copy: " + k);
    return d;
  }

  // ================================================================== load
  void read_safetensors(const std::string& st_path) {
    std::ifstream f(st_path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + st_path);
    const size_t sz = size_t(f.tellg());
    f.seekg(0);
    host.resize(sz);
    f.read(host.data(), sz);
    uint64_t hl = 0;
    std::memcpy(&hl, host.data(), 8);
    json hdr = json::parse(host.begin() + 8, host.begin() + 8 + hl);
    const size_t base = 8 + hl;
    for (auto it = hdr.begin(); it != hdr.end(); ++it) {
      if (it.key() == "__metadata__") continue;
      const auto& v = it.value();
      if (v["dtype"] != "F32") throw std::runtime_error("tensor " + it.key() + " is not F32");
      Tensor T;
      for (auto& sh : v["shape"]) T.shape.push_back(sh.get<int64_t>());
      T.h = (const float*)(host.data() + base + v["data_offsets"][0].get<size_t>());
      W[it.key()] = T;
    }
  }

  void load() {
    if (o.weights.empty()) {
      read_safetensors(o.pack_dir + "/mithi.safetensors");
      std::ifstream mf(o.pack_dir + "/mithi.json");
      if (!mf) throw std::runtime_error("cannot open mithi.json");
      meta = json::parse(mf);
    } else {
      meta = mithi::read_manifest(o.pack_dir);
      mithi::GgufPack gguf(o.weights);
      gguf_host = mithi::hip_tensors(gguf, meta);
      for (const auto& [name, t] : gguf_host) {
        W[name].shape = t.shape;
        W[name].h = t.v.data();
      }
    }
    // Device copies only for tensors a kernel reads in fp32 (host data stays readable during load):
    //  - tail convs (3-D taps) run from their (K, Cin, Cout) transposed copies when conv_mode == 2 and K is 3/5/7/11;
    //  - writer decoder GEMM weights run from exact bf16 copies; depth heads and code embeddings from packed buffers;
    //  - voice packs are host-only (one 128-float style row per piece is uploaded with each tail call).
    // (updated memory pass: ~240 MB less device memory than uploading the whole safetensors blob)
    auto device_needed = [&](const std::string& k, const std::vector<int64_t>& shape) {
      if (k.rfind("voice.", 0) == 0) return false;
      if (k.rfind("wr.h", 0) == 0 || k.rfind("wr.code", 0) == 0) return false;
      if (k.rfind("wr.dec", 0) == 0 && k.size() > 2 && k.compare(k.size() - 2, 2, ".w") == 0) {
        for (const char* g : {".qkv.w", ".o.w", ".caq.w", ".cao.w", ".ff1.w", ".ff2.w"})
          if (k.size() > std::strlen(g) && k.compare(k.size() - std::strlen(g), std::strlen(g), g) == 0) return false;
      }
      const bool tail = k.rfind("te.", 0) == 0 || k.rfind("dec.", 0) == 0 || k.rfind("gen.", 0) == 0;
      if (tail && shape.size() == 3 && o.conv_mode == 2) {
        const int64_t K = shape[0];
        if (K == 3 || K == 5 || K == 7 || K == 11) return false;
      }
      return true;
    };
    size_t total = 0;
    std::vector<std::pair<std::string, size_t>> plan;  // name -> device offset
    for (const auto& [name, T] : W) {
      if (!device_needed(name, T.shape)) continue;
      plan.push_back({name, total});
      total += (T.numel() * 4 + 255) & ~size_t(255);
    }
    HC(hipMalloc(&wdev, std::max<size_t>(total, 256)));
    engine_bytes += total;
    {
      std::vector<char> blob(total);
      for (auto& pr : plan) {
        Tensor& T = W[pr.first];
        std::memcpy(blob.data() + pr.second, T.h, T.numel() * 4);
        T.d = (float*)(wdev + pr.second);
      }
      HC(hipMemcpy(wdev, blob.data(), total, hipMemcpyHostToDevice));
    }
    voices = meta["voices"].get<std::vector<std::string>>();
    wlangs = meta["writer_langs"].get<std::vector<std::string>>();
    breath_id = meta["breath_id"];
    D_P = meta["D_P"];
    D_E = meta["D_E"];
    N_ST = meta["N_ST"];
    N_E = meta["N_E"];
    PITCH_NONE = meta["PITCH_NONE"];
    REF_P = meta["REF_P"];
    REF_E = meta["REF_E"];
    rel_classes = meta["rel_classes"].get<std::vector<int>>();
    abs_classes = meta["abs_classes"].get<std::vector<int>>();
    const auto& s = meta["settings"];
    writer_temp = s["writer_temp"].get<float>();
    voicing_temp = s["voicing_temp"].get<float>();
    top_p = s["writer_top_p"].get<float>();
    edge_max = s["edge_max"].get<int>();
    pitch_factor = float(std::pow(2.0, s["pitch_shift"].get<double>() / 12.0));
    is_pause.assign(256, 0);
    for (int id : meta["pause_ids"]) is_pause[size_t(id) & 255] = 1;
    for (auto& v : voices) {
      const Tensor& T = t("voice." + v);
      vrows.push_back(int(T.shape[0]));
      vpack.emplace_back(T.h, T.h + T.numel());
      if (T.shape[1] != 256) throw std::runtime_error("voice pack width");
    }
    HC(hipGetDeviceProperties(&props, o.device));
    torch_grid_cap = props.multiProcessorCount * (props.maxThreadsPerMultiProcessor / 256);
    load_writer();
    load_tail();
    host.clear();
    host.shrink_to_fit();
    gguf_host.clear();
    for (auto& kv : W) kv.second.h = nullptr;
  }

  uint16_t* to_bf16(const std::string& name) {
    const Tensor& T = t(name);
    std::vector<uint16_t> b(T.numel());
    bool exact = true;
    for (size_t i = 0; i < b.size(); ++i) b[i] = f2bf_exact(T.h[i], &exact);
    if (!exact) return nullptr;
    uint16_t* d = nullptr;
    HC(hipMalloc(&d, b.size() * 2));
    engine_bytes += b.size() * 2;
    HC(hipMemcpy(d, b.data(), b.size() * 2, hipMemcpyHostToDevice));
    WB[name] = d;
    return d;
  }

  void load_writer() {
    const int R = o.rows, Tm = o.tmax, Sm = o.smax;
    if (R < 1 || R > 256) throw std::runtime_error("rows must be 1..256");
    if (Tm > 1024 || Sm > 1024) throw std::runtime_error("tmax/smax <= 1024 (attention LDS)");
    HC(hipStreamCreateWithFlags(&ws, hipStreamNonBlocking));
    d_st = dalloc<mk::SlotState>(R);
    HC(hipHostMalloc(&h_st, sizeof(mk::SlotState) * R));
    std::vector<mk::SlotState> init(R);
    for (auto& q : init) { std::memset(&q, 0, sizeof q); q.done = 1; }
    HC(hipMemcpy(d_st, init.data(), sizeof(mk::SlotState) * R, hipMemcpyHostToDevice));
    std::vector<int> ident(R);
    for (int i = 0; i < R; ++i) ident[i] = i;
    d_sor = dalloc<int>(R);
    HC(hipMemcpy(d_sor, ident.data(), R * 4, hipMemcpyHostToDevice));
    d_nact = dalloc<int>(1);
    HC(hipMemcpy(d_nact, &R, 4, hipMemcpyHostToDevice));
    HC(hipHostMalloc(&h_nact, sizeof(int)));
    *h_nact = R;
    graph_steps = std::max(1, o.graph_steps);
    d_enc_ids = dalloc<int>(size_t(R) * Sm);
    d_H = dalloc<float>(size_t(R) * Sm * D);
    d_CKV = dalloc<float>(size_t(4) * R * Sm * 2 * D, false);
    d_Kc = dalloc<float>(size_t(4) * R * Tm * D, false);
    d_Vc = dalloc<float>(size_t(4) * R * Tm * D, false);
    d_prevc = dalloc<float>(size_t(R) * D);
    d_dec = dalloc<int>(size_t(R) * Tm);
    d_codes = dalloc<int>(size_t(R) * Tm * NH);
    d_x = dalloc<float>(size_t(R) * D);
    d_qkv = dalloc<float>(size_t(R) * 3 * D);
    d_att = dalloc<float>(size_t(R) * D);
    d_q = dalloc<float>(size_t(R) * D);
    d_ff = dalloc<float>(size_t(R) * 4 * D);
    for (int l = 0; l < 4; ++l)
      for (const char* n : {"qkv", "o", "caq", "cao", "ff1", "ff2"}) {
        std::string k = "wr.dec" + std::to_string(l) + "." + n + ".w";
        if (!to_bf16(k)) throw std::runtime_error("writer weight is not bf16-exact: " + k);
      }
    // fused depth heads
    std::vector<uint16_t> W1(size_t(NH) * 256 * D), W2T(size_t(NH) * 256 * 256, 0);
    std::vector<float> b1(size_t(NH) * 256), b2(size_t(NH) * 256, 0.f);
    int EPAD = 0;
    for (int c : abs_classes) EPAD = std::max(EPAD, c);
    std::vector<float> E(size_t(NH) * EPAD * D, 0.f);
    bool exact = true;
    for (int k = 0; k < NH; ++k) {
      const Tensor& w1 = t("wr.h" + std::to_string(k) + ".1.w");  // (256, 384)
      const Tensor& bb1 = t("wr.h" + std::to_string(k) + ".1.b");
      const Tensor& w2 = t("wr.h" + std::to_string(k) + ".2.w");  // (C, 256)
      const Tensor& bb2 = t("wr.h" + std::to_string(k) + ".2.b");
      if (w1.shape[0] != 256 || w1.shape[1] != D) throw std::runtime_error("head shape");
      const int C = int(w2.shape[0]);
      if (C != rel_classes[k] || C > 256) throw std::runtime_error("head classes");
      for (size_t i = 0; i < size_t(256) * D; ++i) W1[size_t(k) * 256 * D + i] = f2bf_exact(w1.h[i], &exact);
      for (int i = 0; i < 256; ++i) b1[size_t(k) * 256 + i] = bb1.h[i];
      for (int c = 0; c < C; ++c) {
        for (int j = 0; j < 256; ++j) W2T[(size_t(k) * 256 + j) * 256 + c] = f2bf_exact(w2.h[size_t(c) * 256 + j], &exact);
        b2[size_t(k) * 256 + c] = bb2.h[c];
      }
      const Tensor& e = t("wr.code" + std::to_string(k));
      if (e.shape[0] != abs_classes[k]) throw std::runtime_error("code embedding classes");
      std::memcpy(&E[size_t(k) * EPAD * D], e.h, e.numel() * 4);
    }
    if (!exact) throw std::runtime_error("depth heads are not bf16-exact");
    uint16_t* dW1 = dalloc<uint16_t>(W1.size(), false);
    uint16_t* dW2 = dalloc<uint16_t>(W2T.size(), false);
    float* db1 = dalloc<float>(b1.size(), false);
    float* db2 = dalloc<float>(b2.size(), false);
    float* dE = dalloc<float>(E.size(), false);
    uint8_t* dpause = dalloc<uint8_t>(256, false);
    HC(hipMemcpy(dW1, W1.data(), W1.size() * 2, hipMemcpyHostToDevice));
    HC(hipMemcpy(dW2, W2T.data(), W2T.size() * 2, hipMemcpyHostToDevice));
    HC(hipMemcpy(db1, b1.data(), b1.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(db2, b2.data(), b2.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dE, E.data(), E.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dpause, is_pause.data(), 256, hipMemcpyHostToDevice));
    HP.W1 = dW1;
    HP.b1 = db1;
    HP.W2T = dW2;
    HP.b2 = db2;
    HP.E = dE;
    HP.EPAD = EPAD;
    static const char* names[NH] = {"dur", "voiced", "uv0", "uv1", "d1", "d2", "d3", "d4", "d5", "f1", "f2", "f3", "breath"};
    for (int k = 0; k < NH; ++k) {
      HP.ncls[k] = rel_classes[k];
      const std::string nm = names[k];
      const float tk = (nm == "voiced" || nm == "uv0" || nm == "uv1") ? voicing_temp : writer_temp;
      HP.temp[k] = tk;
    }
    HP.top_p = top_p;
    HP.ln_g = w("wr.dec_norm.w");
    HP.ln_b = w("wr.dec_norm.b");
    HP.is_pause = dpause;
    HP.breath_id = breath_id;
    HP.D_P = D_P;
    HP.D_E = D_E;
    HP.N_ST = N_ST;
    HP.N_E = N_E;
    HP.PITCH_NONE = PITCH_NONE;
    // prefill scratch
    const int Sb = 512;
    pf_e = dalloc<float>(size_t(Sb) * 128, false);
    pf_h = dalloc<float>(size_t(Sb) * IB, false);
    pf_qkv = dalloc<float>(size_t(Sb) * 3 * IB, false);
    pf_ctx = dalloc<float>(size_t(Sb) * IB, false);
    pf_ao = dalloc<float>(size_t(Sb) * IB, false);
    pf_ff = dalloc<float>(size_t(Sb) * 4 * IB, false);
    pf_wv = dalloc<float>(size_t(Sb) * IB, false);
    pf_wp = dalloc<float>(size_t(Sb) * D, false);
    pf_x = dalloc<float>(size_t(Sm) * D, false);
    pf_y = dalloc<float>(size_t(Sm) * D, false);
    pf_wqkv = dalloc<float>(size_t(Sm) * 3 * D, false);
    pf_wff = dalloc<float>(size_t(Sm) * 4 * D, false);
    pf_ids = dalloc<int>(Sm, false);
    pf_tw = dalloc<int>(Sm, false);
    pf_bids = dalloc<int>(Sb, false);
    pf_own = dalloc<int>(Sb, false);
    HC(hipHostMalloc(&wstage, wstage_size));
    row_active.assign(R, 0);
    row_tag.assign(R, 0);
    row_admit_ns.assign(R, 0);
    row_steps.assign(R, 0);
    row_S.assign(R, 0);
    build_wstep();
    if (o.graphs) capture();
  }

  // ------------------------------------------------------------------ writer kernels
  // m = grid rows; m_dev (optional) = rows actually computed (<= m), read by the kernel (graph replays: active slots)
  template <typename WT>
  void gemm_rows(hipStream_t s, const float* X, int ldx, int m, const WT* Wt, int N, int K, const float* bias, int act,
                 const float* res, int ldr, float* Y, int ldy, const float* lng = nullptr, const float* lnb = nullptr,
                 float eps = 1e-5f, const int* m_dev = nullptr) {
    if (K % 4 || ldx % 4) throw std::runtime_error("gemm_rows: K and ldx must be multiples of 4");
    dim3 g((N + SK_TN - 1) / SK_TN, (m + SK_TM - 1) / SK_TM);
    mk::k_gemm_sk<WT><<<g, 256, 0, s>>>(X, ldx, m, m_dev, Wt, N, K, bias, act, res, ldr, Y, ldy, lng, lnb, eps);
  }

  // step_mask: which kernel groups enqueue_step launches (all by default; the group profiler runs one group at a time)
  // bit 0 input, 1 qkv GEMM, 2 self-attn, 3 o GEMM, 4 caq GEMM, 5 cross-attn, 6 cao GEMM, 7 ff1 GEMM, 8 ff2 GEMM, 9 heads
  unsigned step_mask = ~0u;
  bool on(int b) const { return (step_mask >> b) & 1u; }

  mk::WStep WS{};
  void build_wstep() {
    std::vector<mk::WLayer> layers(4);
    for (int l = 0; l < 4; ++l) {
      const std::string p = "wr.dec" + std::to_string(l) + ".";
      mk::WLayer& L = layers[l];
      L.qkv = WB.at(p + "qkv.w");
      L.o = WB.at(p + "o.w");
      L.caq = WB.at(p + "caq.w");
      L.cao = WB.at(p + "cao.w");
      L.ff1 = WB.at(p + "ff1.w");
      L.ff2 = WB.at(p + "ff2.w");
      L.qkv_b = w(p + "qkv.b");
      L.o_b = w(p + "o.b");
      L.caq_b = w(p + "caq.b");
      L.cao_b = w(p + "cao.b");
      L.ff1_b = w(p + "ff1.b");
      L.ff2_b = w(p + "ff2.b");
      L.n1g = w(p + "n1.w");
      L.n1b = w(p + "n1.b");
      L.n2g = w(p + "n2.w");
      L.n2b = w(p + "n2.b");
      L.n3g = w(p + "n3.w");
      L.n3b = w(p + "n3.b");
    }
    mk::WLayer* dl = dalloc<mk::WLayer>(4, false);
    HC(hipMemcpy(dl, layers.data(), sizeof(mk::WLayer) * 4, hipMemcpyHostToDevice));
    WS.L = dl;
    WS.tok = w("wr.tok");
    WS.H = d_H;
    WS.enc_ids = d_enc_ids;
    WS.dec_ids = d_dec;
    WS.Kc = d_Kc;
    WS.Vc = d_Vc;
    WS.CKV = d_CKV;
    WS.R = o.rows;
    WS.Smax = o.smax;
    WS.Tmax = o.tmax;
    WS.breath_id = breath_id;
  }

  void enqueue_step(hipStream_t s) {
    const int R = o.rows, Tm = o.tmax, Sm = o.smax;
    if (o.writer_kernel == 1) {  // fused: one workgroup per row does the whole step
      if (on(9)) mk::k_writer_step_row<<<R, 256, 0, s>>>(WS, d_st, d_sor, d_nact, HP, d_codes, d_prevc);
      return;
    }
    if (on(0)) mk::k_step_input<<<R, 128, 0, s>>>(d_st, d_sor, d_nact, d_enc_ids, Sm, d_H, w("wr.tok"), d_prevc, d_dec, Tm, breath_id, d_x);
    for (int l = 0; l < 4; ++l) {
      const std::string p = "wr.dec" + std::to_string(l) + ".";
      float* Kc = d_Kc + size_t(l) * R * Tm * D;
      float* Vc = d_Vc + size_t(l) * R * Tm * D;
      const float* CKV = d_CKV + size_t(l) * R * Sm * 2 * D;
      if (on(1))
        gemm_rows(s, d_x, D, R, WB.at(p + "qkv.w"), 3 * D, D, w(p + "qkv.b"), mk::A_NONE, nullptr, 0, d_qkv, 3 * D, w(p + "n1.w"),
                  w(p + "n1.b"), 1e-5f, d_nact);
      if (on(2)) mk::k_dec_self_attn<<<dim3(R, 6), 64, 0, s>>>(d_qkv, d_st, d_sor, d_nact, Kc, Vc, Tm, d_att);
      if (on(3)) gemm_rows(s, d_att, D, R, WB.at(p + "o.w"), D, D, w(p + "o.b"), mk::A_NONE, d_x, D, d_x, D, nullptr, nullptr, 1e-5f, d_nact);
      if (on(4))
        gemm_rows(s, d_x, D, R, WB.at(p + "caq.w"), D, D, w(p + "caq.b"), mk::A_NONE, nullptr, 0, d_q, D, w(p + "n2.w"), w(p + "n2.b"), 1e-5f, d_nact);
      if (on(5)) mk::k_dec_cross_attn<<<dim3(R, 6), 64, 0, s>>>(d_q, d_st, d_sor, d_nact, CKV, Sm, d_att);
      if (on(6)) gemm_rows(s, d_att, D, R, WB.at(p + "cao.w"), D, D, w(p + "cao.b"), mk::A_NONE, d_x, D, d_x, D, nullptr, nullptr, 1e-5f, d_nact);
      if (on(7))
        gemm_rows(s, d_x, D, R, WB.at(p + "ff1.w"), 4 * D, D, w(p + "ff1.b"), mk::A_RELU, nullptr, 0, d_ff, 4 * D, w(p + "n3.w"),
                  w(p + "n3.b"), 1e-5f, d_nact);
      if (on(8)) gemm_rows(s, d_ff, 4 * D, R, WB.at(p + "ff2.w"), D, 4 * D, w(p + "ff2.b"), mk::A_NONE, d_x, D, d_x, D, nullptr, nullptr, 1e-5f, d_nact);
    }
    if (on(9)) mk::k_heads<<<R, 256, 0, s>>>(d_x, d_st, d_sor, d_nact, HP, d_codes, Tm, d_prevc);
  }

  // Per-group device time of one step: a graph with only that group (x reps), replayed; ms per step-equivalent.
  // Note: the groups run on the current slot state but do not advance it consistently (profiling only: the slots
  // are not used for output afterwards).
  std::string profile_groups(int reps) {
    set_nact();
    HC(hipStreamSynchronize(ws));
    static const char* names[10] = {"input", "gemm_qkv", "self_attn", "gemm_o", "gemm_caq", "cross_attn", "gemm_cao", "gemm_ff1",
                                    "gemm_ff2", "heads"};
    json j;
    hipEvent_t e0, e1;
    HC(hipEventCreate(&e0));
    HC(hipEventCreate(&e1));
    double sum = 0;
    for (int g = -1; g < 10; ++g) {
      step_mask = g < 0 ? 0u : (1u << g);
      hipGraph_t gr;
      hipGraphExec_t ge;
      HC(hipStreamBeginCapture(ws, hipStreamCaptureModeThreadLocal));
      for (int r = 0; r < reps; ++r) enqueue_step(ws);
      if (g < 0) mk::k_noop<<<1, 1, 0, ws>>>();
      HC(hipStreamEndCapture(ws, &gr));
      HC(hipGraphInstantiate(&ge, gr, nullptr, nullptr, 0));
      HC(hipGraphLaunch(ge, ws));
      HC(hipStreamSynchronize(ws));
      HC(hipEventRecord(e0, ws));
      const int it = 10;
      for (int i = 0; i < it; ++i) HC(hipGraphLaunch(ge, ws));
      HC(hipEventRecord(e1, ws));
      HC(hipEventSynchronize(e1));
      float ms = 0;
      HC(hipEventElapsedTime(&ms, e0, e1));
      const double per = ms / it / reps;
      if (g < 0) j["empty_graph_ms"] = ms / it;
      else {
        j[names[g]] = per;
        sum += per;
      }
      (void)hipGraphExecDestroy(ge);
      (void)hipGraphDestroy(gr);
    }
    step_mask = ~0u;
    j["sum_ms_per_step"] = sum;
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    return j.dump();
  }

  void capture() {
    HC(hipStreamBeginCapture(ws, hipStreamCaptureModeThreadLocal));
    for (int i = 0; i < graph_steps; ++i) enqueue_step(ws);
    HC(hipStreamEndCapture(ws, &graph));
    HC(hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
  }

  template <class T>
  T* wupload(T* dst, const std::vector<T>& v) {
    if (v.empty()) return dst;
    const size_t b = (v.size() * sizeof(T) + 255) & ~size_t(255);
    if (b > wstage_size) throw std::runtime_error("writer upload too large");
    if (wstage_top + b > wstage_size) {
      HC(hipStreamSynchronize(ws));
      wstage_top = 0;
    }
    char* h = wstage + wstage_top;
    wstage_top += b;
    std::memcpy(h, v.data(), v.size() * sizeof(T));
    HC(hipMemcpyAsync(dst, h, v.size() * sizeof(T), hipMemcpyHostToDevice, ws));
    return dst;
  }

  // writer.read for one piece on the writer stream: H (S x 384) -> dst (ld 384)
  void prefill(const Piece& p, int voice, int lang, float* dstH) {
    const int S = int(p.ids.size());
    std::vector<int> tw(S, -1);
    const bool words = p.words_ok && p.n_words > 0 && !p.bert_ids.empty();
    if (words) {
      if (int(p.tok_word.size()) != S) throw std::runtime_error("tok_word length");
      tw = p.tok_word;
      const int Sb = int(p.bert_ids.size());
      if (Sb > 512) throw std::runtime_error("indic-bert input longer than 512 pieces");
      wupload(pf_bids, p.bert_ids);
      wupload(pf_own, p.bert_owner);
      mk::k_ib_embed<<<Sb, 128, 0, ws>>>(pf_bids, w("ib.wemb"), w("ib.pemb"), w("ib.temb"), w("ib.eln.g"), w("ib.eln.b"), pf_e);
      gemm_rows<float>(ws, pf_e, 128, Sb, w("ib.map.w"), IB, 128, w("ib.map.b"), mk::A_NONE, nullptr, 0, pf_h, IB);
      for (int layer = 0; layer < 12; ++layer) {
        gemm_rows<float>(ws, pf_h, IB, Sb, w("ib.qkv.w"), 3 * IB, IB, w("ib.qkv.b"), mk::A_NONE, nullptr, 0, pf_qkv, 3 * IB);
        mk::k_mha<<<dim3(12, (Sb + 63) / 64), 64, 0, ws>>>(pf_qkv, 3 * IB, IB, 2 * IB, Sb, pf_ctx, IB);
        gemm_rows<float>(ws, pf_ctx, IB, Sb, w("ib.o.w"), IB, IB, w("ib.o.b"), mk::A_NONE, nullptr, 0, pf_ao, IB);
        mk::k_ln<<<Sb, 256, 0, ws>>>(pf_ao, IB, pf_h, IB, w("ib.aln.g"), w("ib.aln.b"), 1e-12f, pf_ao, IB, IB);
        gemm_rows<float>(ws, pf_ao, IB, Sb, w("ib.ffn.w"), 4 * IB, IB, w("ib.ffn.b"), mk::A_GELU_ERF, nullptr, 0, pf_ff, 4 * IB);
        gemm_rows<float>(ws, pf_ff, 4 * IB, Sb, w("ib.ffo.w"), IB, 4 * IB, w("ib.ffo.b"), mk::A_NONE, nullptr, 0, pf_ctx, IB);
        mk::k_ln<<<Sb, 256, 0, ws>>>(pf_ctx, IB, pf_ao, IB, w("ib.fln.g"), w("ib.fln.b"), 1e-12f, pf_h, IB, IB);
      }
      mk::k_word_mean<<<p.n_words, 256, 0, ws>>>(pf_h, pf_own, Sb, p.n_words, pf_wv);
      gemm_rows<float>(ws, pf_wv, IB, p.n_words, w("wr.word.w"), D, IB, w("wr.word.b"), mk::A_NONE, nullptr, 0, pf_wp, D);
    }
    wupload(pf_ids, p.ids);
    wupload(pf_tw, tw);
    mk::k_read_input<<<S, 128, 0, ws>>>(pf_ids, pf_tw, w("wr.tok"), pf_wp, w("wr.no_word"), w("wr.spk"), w("wr.lang"), voice, lang, pf_x);
    mk::k_dwconv7_add<<<S, 128, 0, ws>>>(pf_x, S, w("wr.enc_pos.w"), w("wr.enc_pos.b"), pf_y);
    for (int l = 0; l < 4; ++l) {
      const std::string q = "wr.enc" + std::to_string(l) + ".";
      gemm_rows<float>(ws, pf_y, D, S, w(q + "qkv.w"), 3 * D, D, w(q + "qkv.b"), mk::A_NONE, nullptr, 0, pf_wqkv, 3 * D, w(q + "n1.w"),
                       w(q + "n1.b"));
      mk::k_mha<<<dim3(6, (S + 63) / 64), 64, 0, ws>>>(pf_wqkv, 3 * D, D, 2 * D, S, pf_x, D);
      gemm_rows<float>(ws, pf_x, D, S, w(q + "o.w"), D, D, w(q + "o.b"), mk::A_NONE, pf_y, D, pf_y, D);
      gemm_rows<float>(ws, pf_y, D, S, w(q + "ff1.w"), 4 * D, D, w(q + "ff1.b"), mk::A_RELU, nullptr, 0, pf_wff, 4 * D, w(q + "n2.w"),
                       w(q + "n2.b"));
      gemm_rows<float>(ws, pf_wff, 4 * D, S, w(q + "ff2.w"), D, 4 * D, w(q + "ff2.b"), mk::A_NONE, pf_y, D, pf_y, D);
    }
    mk::k_ln<<<S, 256, 0, ws>>>(pf_y, D, nullptr, 0, w("wr.enc_norm.w"), w("wr.enc_norm.b"), 1e-5f, dstH, D, D);
  }

  int free_slot() const {
    for (int r = 0; r < o.rows; ++r)
      if (!row_active[r]) return r;
    return -1;
  }

  bool admit(uint64_t tag, const Piece& p, int voice, int lang, uint64_t seed, std::string* err) {
    const int S = int(p.ids.size());
    if (S < 1 || S > o.smax) {
      if (err) *err = "piece has " + std::to_string(S) + " tokens (max " + std::to_string(o.smax) + ")";
      return false;
    }
    if (voice < 0 || voice >= int(voices.size()) || lang < 0 || lang >= int(wlangs.size())) {
      if (err) *err = "bad voice or language";
      return false;
    }
    for (int id : p.ids)
      if (id < 0 || id >= int(t("wr.tok").shape[0])) {
        if (err) *err = "token id out of range";
        return false;
      }
    const int r = free_slot();
    if (r < 0) {
      if (err) *err = "no free writer slot";
      return false;
    }
    const int R = o.rows, Sm = o.smax;
    float* Hs = d_H + size_t(r) * Sm * D;
    prefill(p, voice, lang, Hs);
    for (int l = 0; l < 4; ++l) {
      const std::string q = "wr.dec" + std::to_string(l) + ".";
      float* CKV = d_CKV + (size_t(l) * R + r) * Sm * 2 * D;
      gemm_rows<float>(ws, Hs, D, S, w(q + "cakv.w"), 2 * D, D, w(q + "cakv.b"), mk::A_NONE, nullptr, 0, CKV, 2 * D);
    }
    wupload(d_enc_ids + size_t(r) * Sm, p.ids);
    HC(hipMemcpyAsync(d_prevc + size_t(r) * D, w("wr.start"), D * 4, hipMemcpyDeviceToDevice, ws));
    mk::SlotState q;
    std::memset(&q, 0, sizeof q);
    q.S = S;
    q.prev_p5 = REF_P;
    q.prev_e3 = REF_E;
    q.seed = seed;
    std::vector<mk::SlotState> one{q};
    wupload(d_st + r, one);
    row_active[r] = 1;
    row_tag[r] = tag;
    row_admit_ns[r] = now_ns();
    row_steps[r] = 0;
    row_S[r] = S;
    return true;
  }

  // n_active (highest active slot + 1) lives on the device; it is re-uploaded on the writer stream only when it
  // changes (admission/finish). A per-step memcpy node cost ~0.5 ms/step under WSL2 (s2 wbench, fused kernel 0.26-0.40
  // ms of device time vs 0.92 ms per step with the node).
  int nact_dev = -1;
  void set_nact() {
    int hi = 0;
    for (int r = 0; r < o.rows; ++r)
      if (row_active[r]) hi = r + 1;
    hi = std::max(1, hi);
    if (hi == nact_dev) return;
    HC(hipStreamSynchronize(ws));  // the pinned word may still be read by an earlier copy
    *h_nact = hi;
    HC(hipMemcpyAsync(d_nact, h_nact, sizeof(int), hipMemcpyHostToDevice, ws));
    nact_dev = hi;
  }

  // n steps, rounded up to whole graphs of graph_steps steps (extra steps on finished rows are no-ops)
  void step(int n) {
    set_nact();
    int done = 0;
    if (o.graphs) {
      for (; done < n; done += graph_steps) HC(hipGraphLaunch(gexec, ws));
    } else {
      for (; done < n; ++done) enqueue_step(ws);
    }
    step_count += done;
    for (int r = 0; r < o.rows; ++r)
      if (row_active[r]) row_steps[r] += done;
  }

  void poll(std::vector<WriterOut>* done) {
    const int R = o.rows, Tm = o.tmax;
    HC(hipMemcpyAsync(h_st, d_st, sizeof(mk::SlotState) * R, hipMemcpyDeviceToHost, ws));
    HC(hipStreamSynchronize(ws));
    wstage_top = 0;
    std::vector<int> fin;
    for (int r = 0; r < R; ++r)
      if (row_active[r] && h_st[r].done) fin.push_back(r);
    if (fin.empty()) return;
    const int64_t tnow = now_ns();
    std::vector<std::vector<int>> dec(fin.size()), cod(fin.size());
    for (size_t i = 0; i < fin.size(); ++i) {
      const int r = fin[i], T = h_st[r].t;
      dec[i].resize(T);
      cod[i].resize(size_t(T) * NH);
      HC(hipMemcpyAsync(dec[i].data(), d_dec + size_t(r) * Tm, size_t(T) * 4, hipMemcpyDeviceToHost, ws));
      HC(hipMemcpyAsync(cod[i].data(), d_codes + size_t(r) * Tm * NH, size_t(T) * NH * 4, hipMemcpyDeviceToHost, ws));
    }
    HC(hipStreamSynchronize(ws));
    for (size_t i = 0; i < fin.size(); ++i) {
      const int r = fin[i];
      WriterOut wo;
      wo.tag = row_tag[r];
      wo.dec_ids = std::move(dec[i]);
      wo.codes13 = std::move(cod[i]);
      wo.draws = h_st[r].draws;
      wo.overflow = h_st[r].overflow != 0;
      wo.admitted_ns = row_admit_ns[r];
      wo.done_ns = tnow;
      wo.steps = row_steps[r];
      done->push_back(std::move(wo));
      row_active[r] = 0;
    }
  }

  void cancel(uint64_t tag) {
    for (int r = 0; r < o.rows; ++r)
      if (row_active[r] && row_tag[r] == tag) {
        mk::SlotState q;
        std::memset(&q, 0, sizeof q);
        q.done = 1;
        std::vector<mk::SlotState> one{q};
        wupload(d_st + r, one);
        row_active[r] = 0;
      }
  }

  // ================================================================== tail (kokoro-hip decoder stage)
  void load_tail() {
    HC(hipStreamCreateWithFlags(&ts, hipStreamNonBlocking));
    BC(kk_blas_create(&blas, ts));
    HC(hipEventCreate(&ev0));
    HC(hipEventCreate(&ev1));
    microbatch = std::max(1, o.tail_microbatch);
    conv_mode = o.conv_mode;
    auto tailw = [](const std::string& k) { return k.rfind("te.", 0) == 0 || k.rfind("dec.", 0) == 0 || k.rfind("gen.", 0) == 0; };
    // AdaIN registry (decoder side only: Mithi has no predictor)
    std::vector<std::pair<std::string, int>> layers;
    for (auto& kv : W) {
      const std::string& k = kv.first;
      if (!tailw(k) || k.size() < 5 || k.compare(k.size() - 5, 5, ".fc.w") != 0) continue;
      layers.push_back({k.substr(0, k.size() - 5), int(kv.second.shape[0])});
    }
    int tot = 0;
    for (auto& l : layers) tot += l.second;
    std::vector<float> hw(size_t(tot) * 128), hb(tot);
    int off = 0;
    for (auto& l : layers) {
      const Tensor& fw = t(l.first + ".fc.w");
      const Tensor& fb = t(l.first + ".fc.b");
      if (fw.shape[1] != 128) throw std::runtime_error("adain fc width");
      std::memcpy(&hw[size_t(off) * 128], fw.h, size_t(l.second) * 128 * 4);
      std::memcpy(&hb[off], fb.h, size_t(l.second) * 4);
      AdaIN a{0, l.second / 2, off, nullptr, nullptr};
      if (W.count(l.first + ".inw")) {
        a.inw = w(l.first + ".inw");
        a.inb = w(l.first + ".inb");
      }
      ada[l.first] = a;
      off += l.second;
    }
    fcn = tot;
    fcw = dalloc<float>(hw.size(), false);
    fcb = dalloc<float>(hb.size(), false);
    HC(hipMemcpy(fcw, hw.data(), hw.size() * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(fcb, hb.data(), hb.size() * 4, hipMemcpyHostToDevice));
    for (auto& kv : W) {
      if (!tailw(kv.first)) continue;
      auto& dims = kv.second.shape;
      if (dims.size() == 3) {  // conv taps (K, Cout, Cin) -> (K, Cin, Cout)
        const int K = int(dims[0]), Co = int(dims[1]), Ci = int(dims[2]);
        const float* src = kv.second.h;
        std::vector<float> tt(size_t(K) * Ci * Co);
        for (int k = 0; k < K; ++k)
          for (int co = 0; co < Co; ++co)
            for (int ci = 0; ci < Ci; ++ci) tt[(size_t(k) * Ci + ci) * Co + co] = src[(size_t(k) * Co + co) * Ci + ci];
        float* dptr;
        HC(hipMalloc(&dptr, tt.size() * 4));
        engine_bytes += tt.size() * 4;
        HC(hipMemcpy(dptr, tt.data(), tt.size() * 4, hipMemcpyHostToDevice));
        WT[kv.first] = dptr;
      } else if (dims.size() == 2) {
        add_t(kv.second.h, kv.second.d, int(dims[0]), int(dims[1]));
      }
    }
    add_t(hw.data(), fcw, fcn, 128);
    // STFT tables (as kokoro-hip)
    float c[11][20], s_[11][20], hw20[20];
    for (int k = 0; k < 11; ++k)
      for (int n = 0; n < 20; ++n) {
        const int q = (k * n) % 20;
        const double a = 2.0 * 3.14159265358979323846 * q / 20.0;
        double cv = std::cos(a), sv = std::sin(a);
        if (q % 5 == 0) {
          cv = (q == 0) ? 1 : (q == 10 ? -1 : 0);
          sv = (q == 5) ? 1 : (q == 15 ? -1 : 0);
        }
        c[k][n] = float(cv);
        s_[k][n] = float(sv);
      }
    for (int n = 0; n < 20; ++n) hw20[n] = float(0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * n / 20.0));
    HC(hipMemcpyToSymbol(HIP_SYMBOL(kk_cos20), c, sizeof(c)));
    HC(hipMemcpyToSymbol(HIP_SYMBOL(kk_sin20), s_, sizeof(s_)));
    HC(hipMemcpyToSymbol(HIP_SYMBOL(kk_hann20), hw20, sizeof(hw20)));
    HC(hipHostMalloc(&stage, stage_size));
    arena_size = size_t(o.tail_arena_mb) << 20;
    HC(hipMalloc(&arena, arena_size));
    engine_bytes += arena_size;
  }

  void add_t(const float* hostw, const float* devw, int N, int K) {
    std::vector<float> tt(size_t(K) * N);
    for (int n_ = 0; n_ < N; ++n_)
      for (int k = 0; k < K; ++k) tt[size_t(k) * N + n_] = hostw[size_t(n_) * K + k];
    float* dptr;
    HC(hipMalloc(&dptr, tt.size() * 4));
    engine_bytes += tt.size() * 4;
    HC(hipMemcpy(dptr, tt.data(), tt.size() * 4, hipMemcpyHostToDevice));
    WTT[devw] = dptr;
  }

  void* alloc(size_t bytes, bool zero = true) {
    const size_t b = (bytes + 255) & ~size_t(255);
    if (arena_top + b > arena_size)
      throw std::runtime_error("tail arena exhausted (" + std::to_string((arena_top + b) >> 20) + " MiB)");
    void* p = arena + arena_top;
    arena_top += b;
    arena_peak = std::max(arena_peak, arena_top);
    if (zero) HC(hipMemsetAsync(p, 0, b, ts));
    return p;
  }
  float* falloc(size_t n, bool zero = true) { return (float*)alloc(n * sizeof(float), zero); }

  template <class T>
  T* upload(const std::vector<T>& v) {
    T* p = (T*)alloc(std::max<size_t>(1, v.size()) * sizeof(T), false);
    if (v.empty()) return p;
    const size_t b = (v.size() * sizeof(T) + 255) & ~size_t(255);
    if (b > stage_size) throw std::runtime_error("upload larger than staging");
    if (stage_top + b > stage_size) {
      HC(hipStreamSynchronize(ts));
      stage_top = 0;
    }
    char* h = stage + stage_top;
    stage_top += b;
    std::memcpy(h, v.data(), v.size() * sizeof(T));
    HC(hipMemcpyAsync(p, h, v.size() * sizeof(T), hipMemcpyHostToDevice, ts));
    return p;
  }

  Dom make_dom(const std::vector<int>& lens) {
    Dom d;
    d.n = int(lens.size());
    d.len = lens;
    int r = GAP;
    for (int L : lens) {
      d.start.push_back(r);
      r += L + GAP;
    }
    d.rows = r;
    std::vector<int2> rm(r, make_int2(-1, 0));
    std::vector<int> cb, ce, s0, s1;
    for (int s = 0; s < d.n; ++s) {
      for (int i = 0; i < lens[s]; ++i) rm[d.start[s] + i] = make_int2(s, i);
      s0.push_back(int(cb.size()));
      for (int i = 0; i < lens[s]; i += 1024) {
        cb.push_back(d.start[s] + i);
        ce.push_back(d.start[s] + std::min(lens[s], i + 1024));
      }
      s1.push_back(int(cb.size()));
    }
    d.nchunks = int(cb.size());
    d.rmap = upload(rm);
    d.d_start = upload(d.start);
    d.d_len = upload(d.len);
    d.cbeg = upload(cb);
    d.cend = upload(ce);
    d.sc0 = upload(s0);
    d.sc1 = upload(s1);
    return d;
  }

  static int nblk(size_t n) { return int(std::min<size_t>((n + 255) / 256, 65536)); }

  void tic() {
    if (o.prof) HC(hipEventRecord(ev0, ts));
  }
  void toc(const char* name) {
    if (!o.prof) return;
    HC(hipEventRecord(ev1, ts));
    HC(hipEventSynchronize(ev1));
    float ms = 0;
    HC(hipEventElapsedTime(&ms, ev0, ev1));
    times.push_back({name, ms});
    HC(hipEventRecord(ev0, ts));
  }

  // Y (rows x N) = X (rows x K) @ Wt^T, Wt (N x K) PyTorch layout. k_gemm: fixed per-output order (batch-invariant).
  void gemm(const float* X, int ldx, const float* Wt, int K, int N, float* Y, int ldy, int rows, float beta = 0.f) {
    if (rows <= 0) return;
    if (beta != 0.f) {
      BC(kk_sgemm_tn(blas, N, rows, K, Wt, K, X, ldx, beta, Y, ldy));
      return;
    }
    auto it = WTT.find(Wt);
    if (it == WTT.end()) throw std::runtime_error("k_gemm: no transposed copy of a weight");
    const float* wt = it->second;
    const bool vec = (ldx % 4 == 0) && (N % 4 == 0) && ((uintptr_t(X) & 15) == 0) && ((uintptr_t(wt) & 15) == 0);
    const long big = long((rows + 127) / 128) * ((N + 127) / 128);
    if (big >= 192) {
      dim3 g((rows + 127) / 128, (N + 127) / 128);
      if (vec) k_gemm<128, 128, true><<<g, 256, 0, ts>>>(X, ldx, wt, K, N, Y, ldy, rows);
      else k_gemm<128, 128, false><<<g, 256, 0, ts>>>(X, ldx, wt, K, N, Y, ldy, rows);
    } else {
      dim3 g((rows + 31) / 32, (N + 63) / 64);
      if (vec) k_gemm<32, 64, true><<<g, 256, 0, ts>>>(X, ldx, wt, K, N, Y, ldy, rows);
      else k_gemm<32, 64, false><<<g, 256, 0, ts>>>(X, ldx, wt, K, N, Y, ldy, rows);
    }
  }

  void conv(const float* x, int ldx, int Cin, const std::string& name, int Cout, int dil, float* y, int ldy, const Dom& d) {
    auto& sh = t(name + ".w").shape;
    const int K = int(sh[0]);
    if (sh[1] != Cout || sh[2] != Cin) throw std::runtime_error("conv shape " + name);
    const int pad = (K - 1) * dil / 2;
    if (pad > GAP) throw std::runtime_error("pad > gap");
    const float* Wk = w(name + ".w");
    const int M = d.rows - 2 * GAP;
    for (int k = 0; k < K; ++k)
      BC(kk_sgemm_tn(blas, Cout, M, Cin, Wk + size_t(k) * Cout * Cin, Cin, x + size_t(GAP + k * dil - pad) * ldx, ldx, k == 0 ? 0.f : 1.f,
                     y + size_t(GAP) * ldy, ldy));
  }

  template <int K>
  void launch_v2(const float* x, int Cin, const float* wt, int Cout, int dil, int pad, float* y, const Dom& d, const float* bias,
                 const float* res, int ldr, float scale) {
    const int nb = (d.rows + 128 * dil - 1) / (128 * dil);
    dim3 grid(nb * dil, (Cout + 63) / 64);
    k_conv_v2<K><<<grid, 256, 0, ts>>>(x, Cin, wt, Cout, dil, pad, d.rows, bias, res, ldr, scale, y, d.rmap);
  }

  void epilogue(float* y, int ldy, int C, const Dom& d, const float* bias, const float* res, int ldr, float scale) {
    k_epilogue<<<nblk(size_t(d.rows) * C), 256, 0, ts>>>(y, ldy, C, d.rows, bias, res, ldr, scale, d.rmap);
  }

  // y = ((conv(x) + bias) + res) * scale over the packed domain, gap rows -> 0
  void conv_ep(const float* x, int Cin, const std::string& name, int Cout, int dil, float* y, const Dom& d, const float* bias,
               const float* res, int ldr, float scale) {
    if (conv_mode == 0) {
      conv(x, Cin, Cin, name, Cout, dil, y, Cout, d);
      epilogue(y, Cout, Cout, d, bias, res, ldr, scale);
      return;
    }
    auto& sh = t(name + ".w").shape;
    const int K = int(sh[0]);
    if (sh[1] != Cout || sh[2] != Cin) throw std::runtime_error("conv shape " + name);
    const int pad = (K - 1) * dil / 2;
    if (pad > GAP) throw std::runtime_error("pad > gap");
    const float* wt = WT.at(name + ".w");
    switch (K) {
      case 3: launch_v2<3>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
      case 5: launch_v2<5>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
      case 7: launch_v2<7>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
      case 11: launch_v2<11>(x, Cin, wt, Cout, dil, pad, y, d, bias, res, ldr, scale); return;
      default: break;
    }
    dim3 grid((d.rows + KK_CT_BM - 1) / KK_CT_BM, (Cout + KK_CT_BN - 1) / KK_CT_BN);
    k_conv_tile<<<grid, 256, 0, ts>>>(x, Cin, w(name + ".w"), Cout, K, dil, pad, 0, d.rows, bias, res, ldr, scale, y, Cout, d.rmap, d.rows);
  }

  float2* in_stats(const float* x, int ldx, int C, const Dom& d) {
    float4* part = (float4*)alloc(size_t(d.nchunks) * C * sizeof(float4), false);
    float2* stats = (float2*)alloc(size_t(d.n) * C * sizeof(float2), false);
    k_in_partial<<<dim3(d.nchunks, (C + 63) / 64), dim3(64, 4), 0, ts>>>(x, ldx, C, d.cbeg, d.cend, part);
    k_in_final<<<dim3(d.n, (C + 63) / 64), 64, 0, ts>>>(part, C, d.sc0, d.sc1, 1e-5f, stats);
    return stats;
  }

  void adain_act(const float* x, int ldx, float* y, int ldy, int C, const Dom& d, const std::string& name, const float* gb, int ldgb,
                 int act, float slope, const float* alpha) {
    auto& a = ada.at(name);
    if (a.C != C) throw std::runtime_error("adain C " + name);
    float2* stats = in_stats(x, ldx, C, d);
    k_adain_act<<<nblk(size_t(d.rows) * C), 256, 0, ts>>>(x, ldx, y, ldy, C, d.rows, stats, a.inw, a.inb, gb, ldgb, a.off, act, slope, alpha,
                                                          d.rmap);
  }

  void resblk1d(const std::string& n, const float* x, int ldx, int Cin, int Cout, bool up, const Dom& din, const Dom& dout, float* y,
                const float* gb, int ldgb) {
    const size_t mark = arena_top;
    float* t1 = falloc(size_t(din.rows) * Cin, false);
    adain_act(x, ldx, t1, Cin, Cin, din, n + ".n1", gb, ldgb, ACT_LEAKY, 0.2f, nullptr);
    const float* c1in = t1;
    if (up) {
      float* t1u = falloc(size_t(dout.rows) * Cin, false);
      k_dwconvT<<<nblk(size_t(dout.rows) * Cin), 256, 0, ts>>>(t1, din.d_start, din.d_len, w(n + ".pool.w"), w(n + ".pool.b"), t1u, Cin,
                                                               dout.rows, dout.rmap);
      c1in = t1u;
    }
    float* t2 = falloc(size_t(dout.rows) * Cout);
    conv_ep(c1in, Cin, n + ".c1", Cout, 1, t2, dout, w(n + ".c1.b"), nullptr, 0, 1.f);
    float* t3 = falloc(size_t(dout.rows) * Cout, false);
    adain_act(t2, Cout, t3, Cout, Cout, dout, n + ".n2", gb, ldgb, ACT_LEAKY, 0.2f, nullptr);
    const float* sc = x;
    int ldsc = ldx;
    if (up) {
      float* xu = falloc(size_t(dout.rows) * Cin, false);
      if (ldx != Cin) throw std::runtime_error("upsample expects dense x");
      k_upsample2<<<nblk(size_t(dout.rows) * Cin), 256, 0, ts>>>(x, din.d_start, xu, Cin, dout.rows, dout.rmap);
      sc = xu;
      ldsc = Cin;
    }
    if (Cin != Cout) {
      float* scp = falloc(size_t(dout.rows) * Cout, false);
      gemm(sc, ldsc, w(n + ".sc.w"), Cin, Cout, scp, Cout, dout.rows);
      sc = scp;
      ldsc = Cout;
    }
    conv_ep(t3, Cout, n + ".c2", Cout, 1, y, dout, w(n + ".c2.b"), sc, ldsc, 0.70710677f);
    arena_top = mark;
  }

  void adainres1(const std::string& n, const float* x, int C, const Dom& d, float* y, const float* gb, int ldgb) {
    static const int dils[3] = {1, 3, 5};
    const size_t mark = arena_top;
    float* t1 = falloc(size_t(d.rows) * C, false);
    float* t2 = falloc(size_t(d.rows) * C);
    float* cur = y;
    HC(hipMemcpyAsync(cur, x, size_t(d.rows) * C * sizeof(float), hipMemcpyDeviceToDevice, ts));
    for (int j = 0; j < 3; ++j) {
      const std::string p = n + "." + std::to_string(j);
      adain_act(cur, C, t1, C, C, d, p + ".n1", gb, ldgb, ACT_SNAKE, 0.f, w(p + ".a1"));
      conv_ep(t1, C, p + ".c1", C, dils[j], t2, d, w(p + ".c1.b"), nullptr, 0, 1.f);
      adain_act(t2, C, t1, C, C, d, p + ".n2", gb, ldgb, ACT_SNAKE, 0.f, w(p + ".a2"));
      conv_ep(t1, C, p + ".c2", C, 1, t2, d, w(p + ".c2.b"), cur, C, 1.f);
      std::swap(cur, t2);
    }
    if (cur != y) HC(hipMemcpyAsync(y, cur, size_t(d.rows) * C * sizeof(float), hipMemcpyDeviceToDevice, ts));
    arena_top = mark;
  }

  void lstm(const std::string& n, const float* x, int ldx, int In, const Dom& d, float* out, int ldo) {
    const size_t mark = arena_top;
    float* G = falloc(size_t(d.rows) * 2048, false);
    gemm(x, ldx, w(n + ".wih"), In, 2048, G, 2048, d.rows);
    k_lstm<<<dim3(d.n, 2), 256, 0, ts>>>(G, w(n + ".b"), w(n + ".whhT_f"), w(n + ".whhT_b"), d.d_start, d.d_len, out, ldo, 0);
    arena_top = mark;
  }

  void decode(const std::vector<int>& codes13, std::vector<int>* dur_out, std::vector<float>* f0_out, std::vector<float>* en_out) const {
    // P5 = [dur, uv0, uv1, p1..p5, e1..e3] = absolute columns [0, 2..11]
    const int T = int(codes13.size() / NH);
    std::vector<int> P(size_t(T) * 11);
    for (int i = 0; i < T; ++i) {
      P[size_t(i) * 11] = codes13[size_t(i) * NH];
      for (int c = 1; c < 11; ++c) P[size_t(i) * 11 + c] = codes13[size_t(i) * NH + 1 + c];
    }
    if (T > 0) {
      P[0] = std::min(P[0], edge_max);
      P[size_t(T - 1) * 11] = std::min(P[size_t(T - 1) * 11], edge_max);
    }
    std::vector<int>& dur = *dur_out;
    dur.resize(T);
    long long tot = 0;
    for (int i = 0; i < T; ++i) {
      dur[i] = P[size_t(i) * 11];
      tot += dur[i];
    }
    const size_t n = size_t(2 * tot);
    std::vector<float>& f0 = *f0_out;
    std::vector<float>& en = *en_out;
    f0.assign(n, 0.f);
    en.assign(n, 0.f);
    long long s = 0;
    std::vector<double> buf, pts(5);
    for (int i = 0; i < T; ++i) {
      const int d = dur[i];
      if (d == 0) continue;
      const long long a = 2 * s, b = 2 * (s + d);
      s += d;
      const int* row = &P[size_t(i) * 11];
      double ep[3];
      for (int j = 0; j < 3; ++j) ep[j] = -6.0 + 0.25 * double(row[8 + j]);
      buf.resize(size_t(b - a));
      np_interp_centres(ep, 3, int(b - a), buf.data());
      for (long long j = a; j < b; ++j) en[size_t(j)] = float(buf[size_t(j - a)]);
      bool none = false;
      for (int j = 0; j < 5; ++j) none |= row[3 + j] == PITCH_NONE;
      if (none) continue;
      const long long v0 = a + std::min<long long>(row[1], b - a), v1 = b - std::min<long long>(row[2], b - a);
      if (v1 > v0) {
        for (int j = 0; j < 5; ++j) pts[j] = -10.0 + 0.5 * double(row[3 + j]);
        buf.resize(size_t(v1 - v0));
        np_interp_centres(pts.data(), 5, int(v1 - v0), buf.data());
        for (long long j = v0; j < v1; ++j) f0[size_t(j)] = float(100.0 * std::pow(2.0, buf[size_t(j - v0)] / 12.0));
      }
    }
    for (auto& v : f0) v = v * pitch_factor;
  }

  void tail(const std::vector<TailIn>& in, std::vector<std::vector<float>>* audio) {
    times.clear();
    arena_top = 0;
    HC(hipStreamSynchronize(ts));
    stage_top = 0;
    tic();
    const int n = int(in.size());
    audio->assign(n, {});
    if (n == 0) return;
    std::vector<std::vector<int>> dur(n);
    std::vector<std::vector<float>> f0(n), en(n);
    std::vector<int> tl(n), F(n);
    for (int i = 0; i < n; ++i) {
      decode(in[i].codes13, &dur[i], &f0[i], &en[i]);
      tl[i] = int(in[i].dec_ids.size());
      if (int(dur[i].size()) != tl[i]) throw std::runtime_error("codes/dec_ids length mismatch");
      F[i] = 0;
      for (int v : dur[i]) F[i] += v;
      if (F[i] <= 0) throw std::runtime_error("piece has no frames");
    }
    Dom dt = make_dom(tl);
    std::vector<int> tok(dt.rows, 0);
    for (int i = 0; i < n; ++i) std::memcpy(&tok[dt.start[i]], in[i].dec_ids.data(), sizeof(int) * tl[i]);
    int* d_tok = upload(tok);
    std::vector<float> sd(size_t(n) * 128);
    for (int i = 0; i < n; ++i) {
      const int v = in[i].voice, rows = vrows[v];
      int row = std::min(in[i].nps, rows) - 1;
      if (row < 0) row += rows;
      std::memcpy(&sd[size_t(i) * 128], &vpack[v][size_t(row) * 256], 128 * 4);
    }
    float* d_sd = upload(sd);
    float* gb = falloc(size_t(n) * fcn, false);
    {
      std::vector<int2> allv(std::max(n, 1), make_int2(0, 0));
      int2* av = upload(allv);
      gemm(d_sd, 128, fcw, 128, fcn, gb, fcn, n);
      k_bias_act<<<nblk(size_t(n) * fcn), 256, 0, ts>>>(gb, fcn, fcn, n, fcb, ACT_NONE, 0.f, av);
    }
    const int ldgb = fcn;
    // ---- Kokoro text encoder (token level) ----
    const int TR = dt.rows;
    float* te = falloc(size_t(TR) * 512, false);
    {
      const size_t mark = arena_top;
      float* a = falloc(size_t(TR) * 512, false);
      float* b = falloc(size_t(TR) * 512);
      k_embed<<<nblk(size_t(TR) * 512), 256, 0, ts>>>(d_tok, w("te.emb"), 512, a, dt.rmap, TR);
      for (int i = 0; i < 3; ++i) {
        const std::string p = "te.cnn" + std::to_string(i);
        conv_ep(a, 512, p, 512, 1, b, dt, nullptr, nullptr, 0, 1.f);
        k_layernorm<<<TR, 256, 0, ts>>>(b, 512, w(p + ".b"), nullptr, 0, w(p + ".ln.g"), w(p + ".ln.b"), 1e-5f, ACT_LEAKY, 0.2f, a, 512, 512,
                                        dt.rmap);
      }
      lstm("te.lstm", a, 512, 512, dt, te, 512);
      arena_top = mark;
    }
    toc("text_encoder");
    const size_t markA = arena_top;
    for (int b0 = 0; b0 < n; b0 += microbatch) {
      arena_top = markA;
      HC(hipStreamSynchronize(ts));
      stage_top = 0;
      const int m = std::min(microbatch, n - b0);
      std::vector<int> lF(m), l2F(m), lG1(m), lG2(m), lS(m);
      for (int i = 0; i < m; ++i) {
        const int f = F[b0 + i];
        lF[i] = f;
        l2F[i] = 2 * f;
        lG1[i] = 20 * f;
        lG2[i] = 120 * f + 1;
        lS[i] = 600 * f;
      }
      Dom dF = make_dom(lF), d2F = make_dom(l2F), dG1 = make_dom(lG1), dG2 = make_dom(lG2);
      std::vector<int> f2t(dF.rows, -1);
      for (int i = 0; i < m; ++i) {
        int r = dF.start[i];
        const int tsx = dt.start[b0 + i];
        for (int tk = 0; tk < tl[b0 + i]; ++tk)
          for (int k = 0; k < dur[b0 + i][tk]; ++k) f2t[r++] = tsx + tk;
      }
      int* d_f2t = upload(f2t);
      const float* gbm = gb + size_t(b0) * ldgb;
      // F0 / N curves (2F per piece) from decode(), packed [F0 | N]
      std::vector<float> hf(size_t(d2F.rows) * 2, 0.f);
      for (int i = 0; i < m; ++i)
        for (int j = 0; j < l2F[i]; ++j) {
          hf[size_t(d2F.start[i] + j) * 2] = f0[b0 + i][j];
          hf[size_t(d2F.start[i] + j) * 2 + 1] = en[b0 + i][j];
        }
      float* f0n = upload(hf);
      // ---- decoder ----
      float* asr = falloc(size_t(dF.rows) * 512, false);
      k_gather_rows<<<nblk(size_t(dF.rows) * 512), 256, 0, ts>>>(te, 512, d_f2t, asr, 512, 512, dF.rows);
      float* cat = falloc(size_t(dF.rows) * 1090, false);
      float* enc_in = falloc(size_t(dF.rows) * 514, false);
      k_copy_cols<<<nblk(size_t(dF.rows) * 512), 256, 0, ts>>>(enc_in, 514, 0, asr, 512, 0, 512, dF.rows);
      k_conv_s2<<<(dF.rows + 255) / 256, 256, 0, ts>>>(f0n, 2, d2F.d_start, d2F.d_len, w("dec.F0conv.w"), w("dec.F0conv.b"), enc_in, 514, 512,
                                                       dF.rows, dF.rmap);
      k_conv_s2<<<(dF.rows + 255) / 256, 256, 0, ts>>>(f0n + 1, 2, d2F.d_start, d2F.d_len, w("dec.Nconv.w"), w("dec.Nconv.b"), enc_in, 514,
                                                       513, dF.rows, dF.rmap);
      float* x1024 = falloc(size_t(dF.rows) * 1024, false);
      resblk1d("dec.enc", enc_in, 514, 514, 1024, false, dF, dF, x1024, gbm, ldgb);
      float* ares = falloc(size_t(dF.rows) * 64, false);
      gemm(asr, 512, w("dec.asr.w"), 512, 64, ares, 64, dF.rows);
      epilogue(ares, 64, 64, dF, w("dec.asr.b"), nullptr, 0, 1.f);
      k_copy_cols<<<nblk(size_t(dF.rows) * 64), 256, 0, ts>>>(cat, 1090, 1024, ares, 64, 0, 64, dF.rows);
      k_copy_cols<<<nblk(size_t(dF.rows) * 2), 256, 0, ts>>>(cat, 1090, 1088, enc_in, 514, 512, 2, dF.rows);
      for (int i = 0; i < 3; ++i) {
        k_copy_cols<<<nblk(size_t(dF.rows) * 1024), 256, 0, ts>>>(cat, 1090, 0, x1024, 1024, 0, 1024, dF.rows);
        resblk1d("dec.dec" + std::to_string(i), cat, 1090, 1090, 1024, false, dF, dF, x1024, gbm, ldgb);
      }
      k_copy_cols<<<nblk(size_t(dF.rows) * 1024), 256, 0, ts>>>(cat, 1090, 0, x1024, 1024, 0, 1024, dF.rows);
      float* xg = falloc(size_t(d2F.rows) * 512, false);
      resblk1d("dec.dec3", cat, 1090, 1090, 512, true, dF, d2F, xg, gbm, ldgb);
      toc("decoder");
      // ---- generator source (torch-exact SineGen noise) ----
      std::vector<int> pst(m), sst(m), nstride(m);
      std::vector<unsigned long long> seeds(m), noff(m);
      int ptot = 0, stot = 0;
      for (int i = 0; i < m; ++i) {
        pst[i] = ptot;
        ptot += l2F[i];
        sst[i] = stot;
        stot += lS[i];
        const long long numel = 9LL * lS[i];
        const long long grid = std::min<long long>((numel + 255) / 256, torch_grid_cap);
        nstride[i] = int(256 * grid);
        seeds[i] = in[b0 + i].seed;
        noff[i] = 4ull * (unsigned long long)in[b0 + i].draws + 4ull;  // rand_ini (9 values) consumes 4 first
      }
      int* d_pst = upload(pst);
      int* d_sst = upload(sst);
      int* d_slen = upload(lS);
      int* d_nstride = upload(nstride);
      unsigned long long* d_seeds = upload(seeds);
      unsigned long long* d_noff = upload(noff);
      float* P = falloc(size_t(ptot) * 9, false);
      k_src_phase<<<m, 32, 0, ts>>>(f0n, 2, d2F.d_start, d2F.d_len, P, d_pst);
      float* har = falloc(size_t(stot), false);
      int maxS = 0;
      for (int v : lS) maxS = std::max(maxS, v);
      mk::k_source_exact<<<dim3((maxS + 255) / 256, m), 256, 0, ts>>>(f0n, 2, d2F.d_start, d2F.d_len, P, d_pst, d_sst, d_slen, m, d_seeds,
                                                                      d_noff, d_nstride, w("gen.src.w"), w("gen.src.b"), har);
      float* har22 = falloc(size_t(dG2.rows) * 22, false);
      k_stft<<<(dG2.rows + 255) / 256, 256, 0, ts>>>(har, d_sst, d_slen, har22, dG2.rows, dG2.rmap);
      toc("gen_source");
      // ---- generator stage 1 (256 ch, 20F) ----
      k_scale_act<<<nblk(size_t(d2F.rows) * 512), 256, 0, ts>>>(xg, 512, d2F.rows, 1.f, ACT_LEAKY, 0.1f, d2F.rmap);
      float* col = falloc(size_t(dG1.rows) * 264, false);
      k_im2col_nc0<<<nblk(size_t(dG1.rows) * 264), 256, 0, ts>>>(har22, dG2.d_start, dG2.d_len, col, dG1.rows, dG1.rmap);
      float* xs0 = falloc(size_t(dG1.rows) * 256, false);
      gemm(col, 264, w("gen.nc0.w"), 264, 256, xs0, 256, dG1.rows);
      epilogue(xs0, 256, 256, dG1, w("gen.nc0.b"), nullptr, 0, 1.f);
      float* xsrc = falloc(size_t(dG1.rows) * 256, false);
      adainres1("gen.nres0", xs0, 256, dG1, xsrc, gbm, ldgb);
      float* Y = falloc(size_t(d2F.rows) * 20 * 256, false);
      gemm(xg, 512, w("gen.ups0.w"), 512, 20 * 256, Y, 20 * 256, d2F.rows);
      float* x1 = falloc(size_t(dG1.rows) * 256, false);
      k_convT_gather<<<nblk(size_t(dG1.rows) * 256), 256, 0, ts>>>(Y, d2F.d_start, d2F.d_len, 20, 10, 5, 256, w("gen.ups0.b"), xsrc, 0, x1,
                                                                   dG1.rows, dG1.rmap);
      float* xs = falloc(size_t(dG1.rows) * 256, false);
      float* rbo = falloc(size_t(dG1.rows) * 256, false);
      for (int j = 0; j < 3; ++j) {
        adainres1("gen.rb" + std::to_string(j), x1, 256, dG1, rbo, gbm, ldgb);
        k_axpy<<<nblk(size_t(dG1.rows) * 256), 256, 0, ts>>>(xs, rbo, size_t(dG1.rows) * 256, j == 0 ? 0 : 1);
      }
      k_scale_act<<<nblk(size_t(dG1.rows) * 256), 256, 0, ts>>>(xs, 256, dG1.rows, 3.f, ACT_LEAKY, 0.1f, dG1.rmap);
      toc("gen_stage1");
      // ---- generator stage 2 (128 ch, 120F+1) ----
      float* xs1 = falloc(size_t(dG2.rows) * 128, false);
      gemm(har22, 22, w("gen.nc1.w"), 22, 128, xs1, 128, dG2.rows);
      epilogue(xs1, 128, 128, dG2, w("gen.nc1.b"), nullptr, 0, 1.f);
      float* xsrc2 = falloc(size_t(dG2.rows) * 128, false);
      adainres1("gen.nres1", xs1, 128, dG2, xsrc2, gbm, ldgb);
      float* Y2 = falloc(size_t(dG1.rows) * 12 * 128, false);
      gemm(xs, 256, w("gen.ups1.w"), 256, 12 * 128, Y2, 12 * 128, dG1.rows);
      float* x2 = falloc(size_t(dG2.rows) * 128, false);
      k_convT_gather<<<nblk(size_t(dG2.rows) * 128), 256, 0, ts>>>(Y2, dG1.d_start, dG1.d_len, 12, 6, 3, 128, w("gen.ups1.b"), xsrc2, 1, x2,
                                                                   dG2.rows, dG2.rmap);
      float* xs2 = falloc(size_t(dG2.rows) * 128, false);
      float* rbo2 = falloc(size_t(dG2.rows) * 128, false);
      for (int j = 0; j < 3; ++j) {
        adainres1("gen.rb" + std::to_string(3 + j), x2, 128, dG2, rbo2, gbm, ldgb);
        k_axpy<<<nblk(size_t(dG2.rows) * 128), 256, 0, ts>>>(xs2, rbo2, size_t(dG2.rows) * 128, j == 0 ? 0 : 1);
      }
      k_scale_act<<<nblk(size_t(dG2.rows) * 128), 256, 0, ts>>>(xs2, 128, dG2.rows, 3.f, ACT_LEAKY, 0.01f, dG2.rmap);
      toc("gen_stage2");
      float* post = falloc(size_t(dG2.rows) * 22);
      conv_ep(xs2, 128, "gen.post", 22, 1, post, dG2, w("gen.post.b"), nullptr, 0, 1.f);
      k_spec<<<(dG2.rows + 255) / 256, 256, 0, ts>>>(post, dG2.rows);
      float* wav = falloc(size_t(stot), false);
      k_istft<<<dim3((maxS + 255) / 256, m), 256, 0, ts>>>(post, dG2.d_start, dG2.d_len, d_sst, d_slen, m, wav);
      std::vector<float> hostwav(stot);
      HC(hipMemcpyAsync(hostwav.data(), wav, size_t(stot) * 4, hipMemcpyDeviceToHost, ts));
      HC(hipStreamSynchronize(ts));
      toc("gen_post");
      for (int i = 0; i < m; ++i) (*audio)[b0 + i].assign(hostwav.begin() + sst[i], hostwav.begin() + sst[i] + lS[i]);
    }
    HC(hipStreamSynchronize(ts));
    if (o.prof) {
      std::string s = "n=" + std::to_string(n);
      char b[64];
      for (auto& tt : times) {
        std::snprintf(b, sizeof b, " %s=%.2f", tt.first.c_str(), tt.second);
        s += b;
      }
      std::lock_guard<std::mutex> lk(prof_mu);
      last_prof = s;
    }
  }
};

// ======================================================================================================== Engine
std::unique_ptr<Engine> Engine::create(const Options& o, std::string* err) {
  std::unique_ptr<Engine> e(new Engine());
  e->d_.reset(new Impl());
  e->d_->o = o;
  try {
    HC(hipSetDevice(o.device));
    e->d_->load();
  } catch (const std::exception& ex) {
    if (err) *err = ex.what();
    return nullptr;
  }
  return e;
}

Engine::~Engine() = default;

const std::vector<std::string>& Engine::voices() const { return d_->voices; }
const std::vector<std::string>& Engine::langs() const { return d_->wlangs; }
int Engine::lang_index(const std::string& l) const {
  for (size_t i = 0; i < d_->wlangs.size(); ++i)
    if (d_->wlangs[i] == l) return int(i);
  return -1;
}

std::string Engine::info_json() const {
  json j;
  j["engine"] = "mithi-hip";
  j["format"] = d_->meta.value("format", "");
  j["revision"] = d_->meta.value("revision", "");
  j["rows"] = d_->o.rows;
  j["tmax"] = d_->o.tmax;
  j["smax"] = d_->o.smax;
  j["graphs"] = d_->o.graphs;
  j["graph_steps"] = d_->graph_steps;
  j["writer_kernel"] = d_->o.writer_kernel;
  j["conv_mode"] = d_->conv_mode;
  j["tail_microbatch"] = d_->microbatch;
  j["device"] = d_->props.name;
  j["gcn_arch"] = d_->props.gcnArchName;
  j["mp_count"] = d_->props.multiProcessorCount;
  j["max_threads_mp"] = d_->props.maxThreadsPerMultiProcessor;
  j["voices"] = d_->voices;
  return j.dump();
}

void Engine::bind_thread() const { (void)hipSetDevice(d_->o.device); }

void Engine::memory(uint64_t* used, uint64_t* total, uint64_t* engine_bytes) const {
  size_t fr = 0, tot = 0;
  (void)hipMemGetInfo(&fr, &tot);
  *used = tot - fr;
  *total = tot;
  *engine_bytes = d_->engine_bytes;
}
uint64_t Engine::tail_arena_peak() const { return d_->arena_peak; }

int Engine::writer_free() const {
  int n = 0;
  for (int a : d_->row_active) n += a == 0;
  return n;
}
int Engine::writer_active() const { return d_->o.rows - writer_free(); }

bool Engine::writer_admit(uint64_t tag, const Piece& p, int voice, int lang, uint64_t seed, std::string* err) {
  try {
    return d_->admit(tag, p, voice, lang, seed, err);
  } catch (const std::exception& ex) {
    if (err) *err = ex.what();
    return false;
  }
}
void Engine::writer_step(int n) { d_->step(n); }
std::string Engine::writer_profile(int n) { return d_->profile_groups(n); }
void Engine::writer_poll(std::vector<WriterOut>* done) { d_->poll(done); }
void Engine::writer_cancel(uint64_t tag) { d_->cancel(tag); }
int Engine::writer_min_remaining() const {
  int m = 1 << 30;
  for (int r = 0; r < d_->o.rows; ++r)
    if (d_->row_active[r]) m = std::min(m, d_->row_S[r] - d_->row_steps[r]);
  return m == (1 << 30) ? 0 : std::max(0, m);
}

void Engine::tail(const std::vector<TailIn>& in, std::vector<std::vector<float>>* audio, std::string* err) {
  try {
    d_->tail(in, audio);
  } catch (const std::exception& ex) {
    if (err) *err = ex.what();
    audio->clear();
  }
}

std::string Engine::last_profile() const {
  std::lock_guard<std::mutex> lk(d_->prof_mu);
  return d_->last_prof;
}

void Engine::probe_exponential(uint64_t seed, int ndraw, std::vector<float>* expo, std::vector<float>* uni) {
  float *de, *du;
  HC(hipMalloc(&de, size_t(ndraw) * 256 * 4));
  HC(hipMalloc(&du, size_t(ndraw) * 256 * 4));
  mk::k_rng_probe<<<ndraw, 256, 0, d_->ws>>>(seed, ndraw, de, du);
  expo->resize(size_t(ndraw) * 256);
  uni->resize(size_t(ndraw) * 256);
  HC(hipStreamSynchronize(d_->ws));
  HC(hipMemcpy(expo->data(), de, expo->size() * 4, hipMemcpyDeviceToHost));
  HC(hipMemcpy(uni->data(), du, uni->size() * 4, hipMemcpyDeviceToHost));
  (void)hipFree(de);
  (void)hipFree(du);
}

void Engine::probe_randn(uint64_t seed, uint64_t off, uint64_t n, std::vector<float>* out) {
  float* d;
  HC(hipMalloc(&d, n * 4));
  const long long grid = std::min<long long>(((long long)n + 255) / 256, (long long)d_->torch_grid_cap);
  mk::k_randn_probe<<<int((n + 255) / 256), 256, 0, d_->ws>>>(seed, off, n, (unsigned long long)(256 * grid), d);
  out->resize(n);
  HC(hipStreamSynchronize(d_->ws));
  HC(hipMemcpy(out->data(), d, n * 4, hipMemcpyDeviceToHost));
  (void)hipFree(d);
}

void Engine::probe_read(const Piece& p, int voice, int lang, std::vector<float>* H) {
  const int S = int(p.ids.size());
  float* d;
  HC(hipMalloc(&d, size_t(S) * D * 4));
  d_->prefill(p, voice, lang, d);
  H->resize(size_t(S) * D);
  HC(hipStreamSynchronize(d_->ws));
  d_->wstage_top = 0;
  HC(hipMemcpy(H->data(), d, H->size() * 4, hipMemcpyDeviceToHost));
  (void)hipFree(d);
}

void Engine::decode_codes(const std::vector<int>& codes13, std::vector<int>* dur, std::vector<float>* f0, std::vector<float>* en) const {
  d_->decode(codes13, dur, f0, en);
}

void to_pcm16(const float* x, size_t n, std::vector<uint8_t>* out) {
  const size_t o0 = out->size();
  out->resize(o0 + 2 * n);
  for (size_t i = 0; i < n; ++i) {
    double v = std::nearbyint(double(x[i]) * 32768.0);
    if (v < -32768.0) v = -32768.0;
    if (v > 32767.0) v = 32767.0;
    const int16_t s = int16_t(v);
    (*out)[o0 + 2 * i] = uint8_t(uint16_t(s) & 0xff);
    (*out)[o0 + 2 * i + 1] = uint8_t(uint16_t(s) >> 8);
  }
}

}  // namespace mithi_hip
