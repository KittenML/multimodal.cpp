// kyutai_engine.hip: native Kyutai TTS 1.6B engine for AMD RDNA3 (HIP), the core of the Multimodal.cpp "kyutai-tts"
// plugin on the amd-rx7900xtx lane (kyutai-hip). No Python, no PyTorch: weights come from the model pack written
// once by tools/export_pack.py; text front end in C++ (kyutai_text.cc).
//
// Step program (same schedule as the initial step-program prototype, kc-snapshot mm_kyutai/engine.py, which is the
// parity reference):
//   * continuous batching over slot-indexed state (rows join/leave between 80 ms steps), prefix buckets 1..64;
//   * per bucket, HIP graphs for: backbone step + text sampler (main), depformer frame (depth: in-proj GEMM +
//     kdep.hip frame program), token bookkeeping (post), and Mimi decode of the rows that emit PCM (mimi);
//   * one host sync per step for the text state machine (C++), one for the PCM copy.
// Numerics (X tier): bf16 weights/activations with fp32 accumulation/statistics in the LM (WMMA GEMMs), Mimi in fp32.
// Every GEMM keeps a fixed per-row reduction order, so a row's bytes do not depend on the bucket (batch invariant).
#include "kyutai_engine.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "kdep.h"
#include "kjson.h"
#include "kyutai_kernels.cuh"
#include "kyutai_text.h"
#include "../pack_names.h"

using namespace kyh;

namespace {

void hcheck(hipError_t e, const char* what, int line) {
  if (e != hipSuccess)
    throw std::runtime_error(std::string("HIP error ") + hipGetErrorString(e) + " at " + what + " (line " +
                             std::to_string(line) + ")");
}
#define HC(x) hcheck((x), #x, __LINE__)
#define KL(kernel, grid, block, ...) hipLaunchKernelGGL(kernel, grid, block, 0, s, __VA_ARGS__)

inline unsigned nb(size_t n, unsigned t = 256) { return (unsigned)((n + t - 1) / t); }
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------------------------------- safetensors
struct StTensor {
  std::string dtype;
  std::vector<int64_t> shape;
  size_t off = 0, nbytes = 0;
  char* dev = nullptr;
};
struct StFile {
  std::map<std::string, StTensor> t;
  char* arena = nullptr;
  size_t bytes = 0;
  ~StFile() {
    if (arena) (void)hipFree(arena);
  }
  const StTensor& get(const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) const {
    auto it = t.find(name);
    if (it == t.end()) throw std::runtime_error("pack: missing tensor " + name);
    if (it->second.dtype != dtype) throw std::runtime_error("pack: " + name + " dtype " + it->second.dtype);
    std::vector<int64_t> want(shape);
    if (!want.empty() && it->second.shape != want) {
      std::string got;
      for (auto d : it->second.shape) got += std::to_string(d) + ",";
      throw std::runtime_error("pack: " + name + " shape [" + got + "]");
    }
    return it->second;
  }
  template <class T>
  T* p(const std::string& name, const char* dtype, std::initializer_list<int64_t> shape = {}) const {
    return (T*)get(name, dtype, shape).dev;
  }
};

void load_st(const std::string& path, StFile* f, size_t* total) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) throw std::runtime_error("pack: cannot open " + path);
  uint64_t hlen = 0;
  if (std::fread(&hlen, 8, 1, fp) != 1 || hlen > (1u << 30)) {
    std::fclose(fp);
    throw std::runtime_error("pack: bad safetensors header " + path);
  }
  std::string hdr(hlen, '\0');
  if (std::fread(&hdr[0], 1, hlen, fp) != hlen) {
    std::fclose(fp);
    throw std::runtime_error("pack: short header " + path);
  }
  const kjson::Value h = kjson::parse(hdr);
  std::vector<std::pair<size_t, std::string>> order;
  size_t arena = 0;
  for (const auto& kv : h.obj) {
    if (kv.first == "__metadata__") continue;
    StTensor t;
    t.dtype = kv.second.at("dtype").as_str();
    for (const auto& d : kv.second.at("shape").arr) t.shape.push_back(d.as_int());
    const auto& o = kv.second.at("data_offsets");
    const size_t a = (size_t)o[0].as_int(), b = (size_t)o[1].as_int();
    t.nbytes = b - a;
    t.off = arena;
    arena += (t.nbytes + 255) & ~(size_t)255;
    order.emplace_back(a, kv.first);
    f->t[kv.first] = t;
  }
  std::sort(order.begin(), order.end());
  HC(hipMalloc(&f->arena, std::max<size_t>(arena, 256)));
  f->bytes = arena;
  const size_t base = 8 + hlen;
  const size_t CH = 64u << 20;
  std::vector<char> buf(CH);
  for (const auto& oe : order) {
    StTensor& t = f->t[oe.second];
    t.dev = f->arena + t.off;
    if (std::fseek(fp, (long)(base + oe.first), SEEK_SET) != 0) throw std::runtime_error("pack: seek " + path);
    for (size_t done = 0; done < t.nbytes;) {
      const size_t n = std::min(CH, t.nbytes - done);
      if (std::fread(buf.data(), 1, n, fp) != n) {
        std::fclose(fp);
        throw std::runtime_error("pack: short read " + path);
      }
      HC(hipMemcpy(t.dev + done, buf.data(), n, hipMemcpyHostToDevice));
      done += n;
    }
  }
  std::fclose(fp);
  if (total) *total += arena;
}

std::string read_text(const std::string& path) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) throw std::runtime_error("cannot open " + path);
  std::string s;
  char b[65536];
  size_t n;
  while ((n = std::fread(b, 1, sizeof b, fp)) > 0) s.append(b, n);
  std::fclose(fp);
  return s;
}

// ------------------------------------------------------------------------------------------- GEMM dispatch
int g_bg_mode = 1;  // 1 = tree reduction (SPLIT 16 / gated 8, default), 0 = flat (SPLIT 8 / 4)
template <int K, int EPI>
void bgemm(hipStream_t s, const bf16* W, const bf16* X, int B, int N, bf16* Y, int ldy, bf16* R, int ldr,
           int half = 0) {
  BGArgs a{W, X, B, Y, ldy, R, ldr, half};
  if (g_bg_mode == 1) {
    constexpr int SPLIT = (EPI == BG_GATED) ? 8 : 16;
    hipLaunchKernelGGL((k_bgemm<K, EPI, SPLIT, true>), dim3(N / 16), dim3(32 * SPLIT), 0, s, a);
  } else {
    constexpr int SPLIT = (EPI == BG_GATED) ? 4 : 8;
    hipLaunchKernelGGL((k_bgemm<K, EPI, SPLIT, false>), dim3(N / 16), dim3(32 * SPLIT), 0, s, a);
  }
}
void sgemm(hipStream_t s, int M, int N, int K, const float* A, int lda, const float* Bw, int ldb, float* C, int ldc,
           const float* bias, int acc) {
  hipLaunchKernelGGL(k_sgemm_nt, dim3((N + 63) / 64, (M + 63) / 64), dim3(256), 0, s, M, N, K, A, lda, Bw, ldb, C,
                     ldc, bias, acc);
}

const int kBuckets[] = {1, 2, 4, 8, 16, 32, 64};
int pick_bucket(int n, int maxb) {
  for (int b : kBuckets)
    if (b >= n && b <= maxb) return b;
  return maxb;
}

}  // namespace

// ============================================================================================ engine
struct kyh_engine {
  // ---- configuration
  kyh_options opt{};
  int B = 64;              // slots
  int S = 65;              // slots + 1 scratch slot (Mimi padding rows)
  int delay_steps = 16, final_padding = 4, max_delay = 2;
  float temp = 0.6f;
  int topk_text = 25, topk_audio = 250;
  double frame_rate = 12.5;
  int padding_between = 1;
  bool multi_speaker = true;
  int delays_h[NK];
  int initial_h[NK];
  StateMachine machine;
  Tokenizer tok;
  std::vector<std::string> voice_names;
  int ncross = 0;
  std::string revision;

  // ---- device weights
  StFile lmf, mimf;
  std::vector<std::unique_ptr<StFile>> vf;
  struct LW {
    const bf16 *sa_in, *sa_out, *ca_q, *ca_out, *ff_in, *ff_out, *nc_w, *nc_b;
    const float *n1, *n2;
  } L[NL];
  const bf16 *emb, *t1, *t2, *text_linear, *dep_in, *dep_t1, *dep_t2;
  const float* out_norm;
  KDepWeights kd{};
  struct MLW {
    const float *ln1_w, *ln1_b, *ln2_w, *ln2_b, *in, *out, *ls1, *ls2, *l1, *l2;
  } ML_[ML];
  const float *q_first_cb, *q_rest_cb, *q_first_proj, *q_rest_proj, *up_w;
  const float *c0_w, *c0_b, *cf_w, *cf_b;
  struct SBlk {
    const float *tr_w, *tr_b, *ra_w, *ra_b, *rb_w, *rb_b;
    int r, Ci, Co, Tin, Tout;
  } blk[4];
  bf16* cond_all = nullptr;   // [voices][D]
  bf16* cross_all = nullptr;  // [NL][voices][2][H][ncross][HD]
  size_t vstride = 0;         // per voice inside a layer: 2 * H * ncross * HD

  // ---- device state
  hipStream_t st = nullptr;
  // Mimi overlap (opt.mimi_overlap): Mimi of step t runs on stm while step t + 1's backbone/depformer run on st.
  hipStream_t stm = nullptr;
  hipEvent_t ev_post = nullptr, ev_mimi = nullptr;
  std::vector<int> pend_slots;  // rows whose PCM is in flight on stm (-1 = dropped: the row was cancelled)
  bool pend_active = false;
  int overlap_min_rows = 4;
  bf16 *kv_k = nullptr, *kv_v = nullptr;  // [NL][S][H][CAP][HD]
  int *d_off, *d_cache, *d_delays, *d_initial, *d_inp, *d_text, *d_text_in, *d_frame, *d_voice, *d_rowmap,
      *d_moff, *d_slots;
  unsigned long long *d_seed, *d_ctr;
  long long* d_audio;
  bf16 *d_X, *d_H, *d_QKV, *d_Q, *d_A, *d_G, *d_XO, *d_TL, *d_P, *d_E0;
  void* d_kws = nullptr;
  // Mimi
  float *m_kv_k, *m_kv_v;  // [ML][S][MH][MCAP][MHD]
  float *m_up_partial, *m_c0_prev, *m_cf_prev, *m_tr_partial[4], *m_ra_prev[4];
  float *m_lat, *m_x0, *m_x1, *m_col, *m_e, *m_h, *m_qkv, *m_q, *m_att, *m_t, *m_f, *m_pcm;
  int16_t* m_pcm16;
  // pinned host staging
  int *h_text, *h_text_in, *h_rowmap, *h_voice, *h_slots;
  unsigned long long* h_seed;
  int16_t* h_pcm16;
  float* h_pcmf;

  // ---- graphs
  std::map<int, hipGraphExec_t> g_main, g_depth, g_post0, g_post1, g_mimi;
  size_t device_bytes = 0;

  // ---- scheduler
  struct Req {
    uint64_t rid;
    std::vector<Entry> entries;
    kyh_event_cb cb;
    void* user;
    uint64_t seed;
    int voice;
    double t_sub;
  };
  struct Row {
    uint64_t rid = 0;
    FsmState fsm;
    kyh_event_cb cb = nullptr;
    void* user = nullptr;
    int n = 0;
    int frames = 0;
    bool active = false;
    bool cancelled = false;
    double t_admit = 0;
  };
  std::vector<Row> rows;  // by slot
  std::deque<Req> pending;
  std::mutex mu;
  std::condition_variable cv;
  std::atomic<bool> stop{false};
  std::thread th;
  std::atomic<uint64_t> next_rid{1};
  std::atomic<int> inflight{0};
  std::vector<uint64_t> cancels;
  // stats
  uint64_t n_steps = 0, n_row_steps = 0, n_frames = 0, n_done = 0, n_err = 0;
  uint64_t bucket_steps[8] = {0};
  bool prof = false;
  int attn_pbf16 = 0;  // KYH_ATTN_PBF16: probabilities rounded to bf16 before P.V (reference fused-SDPA numerics)
  double t_main = 0, t_fsm = 0, t_depth = 0, t_mimi = 0, t_cb = 0;
  std::string last_error;

  // ========================================================================================== load
  void load(const std::string& dir, const char* voice_sel) {
    const kjson::Value meta = kjson::parse(read_text(dir + "/pack.json"));
    if (!mm_kyutai::pack_schema_ok(meta.at("schema").as_str())) throw std::runtime_error("pack: schema");
    revision = meta.at("revision").as_str();
    delay_steps = (int)meta.at("delay_steps").as_int();
    final_padding = (int)meta.at("final_padding").as_int();
    const auto& set = meta.at("settings");
    temp = (float)set.at("temperature").as_num();
    padding_between = (int)set.at("padding_between").as_int();
    frame_rate = meta.at("frame_rate").as_num();
    multi_speaker = meta.at("multi_speaker").as_bool();
    const auto& m = meta.at("machine");
    machine.ids.card = (int)m.at("card").as_int();
    machine.second_stream_ahead = (int)m.at("second_stream_ahead").as_int();
    machine.max_padding = (int)m.at("max_padding").as_int();
    machine.initial_padding = (int)m.at("initial_padding").as_int();
    const auto& lm = meta.at("lm");
    if (lm.at("delays").size() != NK) throw std::runtime_error("pack: delays");
    max_delay = 0;
    for (int k = 0; k < NK; k++) {
      delays_h[k] = (int)lm.at("delays")[k].as_int();
      max_delay = std::max(max_delay, delays_h[k]);
    }
    if (max_delay != MAXD || lm.at("context").as_int() != CAP) throw std::runtime_error("pack: max_delay/context");
    if ((int)lm.at("text_card_in").as_int() != TEXT_IN || machine.ids.card != TEXT_IN)
      throw std::runtime_error("pack: text card");
    initial_h[0] = (int)lm.at("initial_text").as_int();
    for (int k = 1; k < NK; k++) initial_h[k] = (int)lm.at("initial_audio").as_int();
    if (lm.at("zero").as_int() != -1 || lm.at("ungenerated").as_int() != -2) throw std::runtime_error("pack: ids");
    for (int k = 0; k < NQ; k++) kd.sched[k] = (int)lm.at("sched")[k].as_int();

    std::string err;
    if (!tok.load(dir + "/tokenizer.model", &err)) throw std::runtime_error(err);

    load_st(dir + "/lm.safetensors", &lmf, &device_bytes);
    load_st(dir + "/mimi.safetensors", &mimf, &device_bytes);
    map_weights();

    // voices
    std::vector<const kjson::Value*> vs;
    for (const auto& v : meta.at("voices").arr) {
      if (!voice_sel || !*voice_sel || v.at("name").as_str() == voice_sel || std::string(voice_sel) == "*")
        vs.push_back(&v);
    }
    if (vs.empty()) throw std::runtime_error("pack: no voice matches");
    for (const auto* v : vs) {
      auto f = std::make_unique<StFile>();
      load_st(dir + "/voices/" + v->at("file").as_str(), f.get(), &device_bytes);
      const int lc = (int)v->at("cross_len").as_int();
      if (ncross == 0) ncross = lc;
      if (lc != ncross || lc > 1024) throw std::runtime_error("pack: voice cross_len");
      voice_names.push_back(v->at("name").as_str());
      vf.push_back(std::move(f));
    }
    const int nv = (int)vf.size();
    vstride = (size_t)2 * H * ncross * HD;
    HC(hipMalloc(&cond_all, (size_t)nv * D * sizeof(bf16)));
    HC(hipMalloc(&cross_all, (size_t)NL * nv * vstride * sizeof(bf16)));
    device_bytes += (size_t)nv * D * 2 + (size_t)NL * nv * vstride * 2;
    for (int v = 0; v < nv; v++) {
      HC(hipMemcpy(cond_all + (size_t)v * D, vf[v]->p<bf16>("cond_sum", "BF16", {D}), D * sizeof(bf16),
                   hipMemcpyDeviceToDevice));
      const bf16* kv = vf[v]->p<bf16>("cross_kv", "BF16", {NL, 2, H, ncross, HD});
      for (int l = 0; l < NL; l++)
        HC(hipMemcpy(cross_all + ((size_t)l * nv + v) * vstride, kv + (size_t)l * vstride, vstride * sizeof(bf16),
                     hipMemcpyDeviceToDevice));
    }
    vf.clear();  // copied
  }

  void map_weights() {
    const StFile& f = lmf;
    emb = f.p<bf16>("emb", "BF16", {NQ, CARD + 1, D});
    t1 = f.p<bf16>("text_t1", "BF16", {TEXT_IN, D});
    t2 = f.p<bf16>("text_t2", "BF16", {TEXT_IN, D});
    for (int i = 0; i < NL; i++) {
      const std::string p = "L" + std::to_string(i) + ".";
      L[i].sa_in = f.p<bf16>(p + "sa_in", "BF16", {3 * D, D});
      L[i].sa_out = f.p<bf16>(p + "sa_out", "BF16", {D, D});
      L[i].ca_q = f.p<bf16>(p + "ca_q", "BF16", {D, D});
      L[i].ca_out = f.p<bf16>(p + "ca_out", "BF16", {D, D});
      L[i].ff_in = f.p<bf16>(p + "ff_in", "BF16", {2 * FF, D});
      L[i].ff_out = f.p<bf16>(p + "ff_out", "BF16", {D, FF});
      L[i].nc_w = f.p<bf16>(p + "nc_w", "BF16", {D});
      L[i].nc_b = f.p<bf16>(p + "nc_b", "BF16", {D});
      L[i].n1 = f.p<float>(p + "n1", "F32", {D});
      L[i].n2 = f.p<float>(p + "n2", "F32", {D});
    }
    out_norm = f.p<float>("out_norm", "F32", {D});
    text_linear = f.p<bf16>("text_linear", "BF16", {TEXT_V, D});
    dep_in = f.p<bf16>("dep_in", "BF16", {NSETS * DD, D});
    dep_t1 = f.p<bf16>("dep_text_t1", "BF16", {TEXT_IN, DD});
    dep_t2 = f.p<bf16>("dep_text_t2", "BF16", {TEXT_IN, DD});
    const bf16* dep_emb = f.p<bf16>("dep_emb", "BF16", {NQ - 1, CARD + 1, DD});
    for (int l = 0; l < 4; l++) {
      for (int s = 0; s < NSETS; s++) {
        const std::string p = "D" + std::to_string(l) + ".";
        kd.qkv[s][l] = f.p<bf16>(p + "qkv" + std::to_string(s), "BF16", {3 * DD, DD});
        kd.o[s][l] = f.p<bf16>(p + "o" + std::to_string(s), "BF16", {DD, DD});
        kd.gu[s][l] = f.p<bf16>(p + "gu" + std::to_string(s), "BF16", {2 * 2048, DD});
        kd.down[s][l] = f.p<bf16>(p + "down" + std::to_string(s), "BF16", {DD, 2048});
      }
      kd.n1[l] = f.p<float>("D" + std::to_string(l) + ".n1", "F32", {DD});
      kd.n2[l] = f.p<float>("D" + std::to_string(l) + ".n2", "F32", {DD});
      kd.eps1[l] = 1e-8f;
      kd.eps2[l] = 1e-8f;
    }
    for (int k = 0; k < NQ; k++) {
      kd.hn[k] = nullptr;
      kd.epsh[k] = 1e-8f;
      kd.head[k] = f.p<bf16>("head" + std::to_string(k), "BF16", {CARD, DD});
      kd.emb[k] = k == 0 ? nullptr : dep_emb + (size_t)(k - 1) * (CARD + 1) * DD;
    }
    // Mimi
    const StFile& g = mimf;
    q_first_cb = g.p<float>("q_first_cb", "F32", {CARD, 256});
    q_rest_cb = g.p<float>("q_rest_cb", "F32", {NQ - 1, CARD, 256});
    q_first_proj = g.p<float>("q_first_proj", "F32", {MD, 256});
    q_rest_proj = g.p<float>("q_rest_proj", "F32", {MD, 256});
    up_w = g.p<float>("up_w", "F32", {MD, 4});
    for (int i = 0; i < ML; i++) {
      const std::string p = "T" + std::to_string(i) + ".";
      ML_[i].ln1_w = g.p<float>(p + "ln1_w", "F32", {MD});
      ML_[i].ln1_b = g.p<float>(p + "ln1_b", "F32", {MD});
      ML_[i].ln2_w = g.p<float>(p + "ln2_w", "F32", {MD});
      ML_[i].ln2_b = g.p<float>(p + "ln2_b", "F32", {MD});
      ML_[i].in = g.p<float>(p + "in", "F32", {3 * MD, MD});
      ML_[i].out = g.p<float>(p + "out", "F32", {MD, MD});
      ML_[i].ls1 = g.p<float>(p + "ls1", "F32", {MD});
      ML_[i].ls2 = g.p<float>(p + "ls2", "F32", {MD});
      ML_[i].l1 = g.p<float>(p + "l1", "F32", {MFF, MD});
      ML_[i].l2 = g.p<float>(p + "l2", "F32", {MD, MFF});
    }
    c0_w = g.p<float>("s_c0_w", "F32", {1024, 7 * MD});
    c0_b = g.p<float>("s_c0_b", "F32", {1024});
    const int ratios[4] = {8, 6, 5, 4};
    int C = 1024, T = 2;
    for (int i = 0; i < 4; i++) {
      const std::string p = "s_b" + std::to_string(i) + "_";
      SBlk& b = blk[i];
      b.r = ratios[i];
      b.Ci = C;
      b.Co = C / 2;
      b.Tin = T;
      b.Tout = T * b.r;
      b.tr_w = g.p<float>(p + "tr_w", "F32", {2 * b.r * b.Co, b.Ci});
      b.tr_b = g.p<float>(p + "tr_b", "F32", {b.Co});
      b.ra_w = g.p<float>(p + "ra_w", "F32", {b.Co / 2, 3 * b.Co});
      b.ra_b = g.p<float>(p + "ra_b", "F32", {b.Co / 2});
      b.rb_w = g.p<float>(p + "rb_w", "F32", {b.Co, b.Co / 2});
      b.rb_b = g.p<float>(p + "rb_b", "F32", {b.Co});
      C = b.Co;
      T = b.Tout;
    }
    if (C != 64 || T != FRAME) throw std::runtime_error("pack: SEANet dims");
    cf_w = g.p<float>("s_cf_w", "F32", {1, 3 * 64});
    cf_b = g.p<float>("s_cf_b", "F32", {1});
  }

  template <class T>
  T* dalloc(size_t n) {
    T* p = nullptr;
    HC(hipMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    HC(hipMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    device_bytes += n * sizeof(T);
    return p;
  }
  template <class T>
  T* halloc(size_t n) {
    T* p = nullptr;
    HC(hipHostMalloc((void**)&p, std::max<size_t>(n, 1) * sizeof(T), hipHostMallocDefault));
    std::memset(p, 0, std::max<size_t>(n, 1) * sizeof(T));
    return p;
  }

  void alloc_state() {
    S = B + 1;
    const size_t kvn = (size_t)NL * S * H * CAP * HD;
    kv_k = dalloc<bf16>(kvn);
    kv_v = dalloc<bf16>(kvn);
    d_off = dalloc<int>(S);
    d_cache = dalloc<int>((size_t)S * NK * CT);
    d_delays = dalloc<int>(NK);
    d_initial = dalloc<int>(NK);
    HC(hipMemcpy(d_delays, delays_h, sizeof delays_h, hipMemcpyHostToDevice));
    HC(hipMemcpy(d_initial, initial_h, sizeof initial_h, hipMemcpyHostToDevice));
    d_inp = dalloc<int>((size_t)S * NK);
    d_text = dalloc<int>(S);
    d_text_in = dalloc<int>(S);
    d_frame = dalloc<int>((size_t)S * NK);
    {
      std::vector<int> f((size_t)S * NK, -2);
      HC(hipMemcpy(d_frame, f.data(), f.size() * sizeof(int), hipMemcpyHostToDevice));
      std::vector<int> c((size_t)S * NK * CT, -2);
      HC(hipMemcpy(d_cache, c.data(), c.size() * sizeof(int), hipMemcpyHostToDevice));
    }
    d_voice = dalloc<int>(S);
    d_rowmap = dalloc<int>(S);
    d_moff = dalloc<int>(S);
    d_slots = dalloc<int>(S);
    d_seed = dalloc<unsigned long long>(S);
    d_ctr = dalloc<unsigned long long>(1);
    d_audio = dalloc<long long>((size_t)S * NQ);
    const size_t R = 64;  // activation rows (WMMA tiles read up to 4 x 16 rows)
    d_X = dalloc<bf16>(R * D);
    d_H = dalloc<bf16>(R * D);
    d_QKV = dalloc<bf16>(R * 3 * D);
    d_Q = dalloc<bf16>(R * D);
    d_A = dalloc<bf16>(R * D);
    d_G = dalloc<bf16>(R * FF);
    d_XO = dalloc<bf16>(R * D);
    d_TL = dalloc<bf16>(R * TEXT_V);
    d_P = dalloc<bf16>(R * NSETS * DD);
    d_E0 = dalloc<bf16>(R * DD);
    const size_t kws = kdep_workspace_bytes(64);
    HC(hipMalloc(&d_kws, kws));
    HC(hipMemset(d_kws, 0, kws));
    device_bytes += kws;
    // Mimi state
    const size_t mkv = (size_t)ML * S * MH * MCAP * MHD;
    m_kv_k = dalloc<float>(mkv);
    m_kv_v = dalloc<float>(mkv);
    m_up_partial = dalloc<float>((size_t)S * 2 * MD);
    m_c0_prev = dalloc<float>((size_t)S * 6 * MD);
    m_cf_prev = dalloc<float>((size_t)S * 2 * 64);
    for (int i = 0; i < 4; i++) {
      m_tr_partial[i] = dalloc<float>((size_t)S * blk[i].r * blk[i].Co);
      m_ra_prev[i] = dalloc<float>((size_t)S * 2 * blk[i].Co);
    }
    // Mimi scratch for up to 64 rows
    size_t xmax = 2 * 1024, colmax = 2 * 7 * MD, emax = 2 * 1024, hmax = 0;
    for (int i = 0; i < 4; i++) {
      const SBlk& b = blk[i];
      xmax = std::max(xmax, (size_t)b.Tout * b.Co);
      colmax = std::max({colmax, (size_t)b.Tout * 3 * b.Co, (size_t)b.Tin * 2 * b.r * b.Co});
      emax = std::max(emax, (size_t)b.Tin * b.Ci);
      hmax = std::max(hmax, (size_t)b.Tout * b.Co / 2);
    }
    colmax = std::max(colmax, (size_t)FRAME * 3 * 64);
    m_lat = dalloc<float>(R * MD);
    m_x0 = dalloc<float>(R * xmax);
    m_x1 = dalloc<float>(R * xmax);
    m_col = dalloc<float>(R * colmax);
    m_e = dalloc<float>(R * std::max(emax, hmax));
    m_h = dalloc<float>(R * hmax);
    m_qkv = dalloc<float>(R * 2 * 3 * MD);
    m_q = dalloc<float>(R * 2 * MD);
    m_att = dalloc<float>(R * 2 * MD);
    m_t = dalloc<float>(R * 2 * MD);
    m_f = dalloc<float>(R * 2 * MFF);
    m_pcm = dalloc<float>(R * FRAME);
    m_pcm16 = dalloc<int16_t>(R * FRAME);
    h_text = halloc<int>(S);
    h_text_in = halloc<int>(S);
    h_rowmap = halloc<int>(S);
    h_voice = halloc<int>(S);
    h_slots = halloc<int>(S);
    h_seed = halloc<unsigned long long>(S);
    h_pcm16 = halloc<int16_t>(R * FRAME);
    h_pcmf = halloc<float>(R * FRAME);
    rows.assign(B, Row());
  }

  // ========================================================================================== device programs
  bf16* kvk(int l) { return kv_k + (size_t)l * S * H * CAP * HD; }
  bf16* kvv(int l) { return kv_v + (size_t)l * S * H * CAP * HD; }

  // Backbone over rows 0..b-1 with inputs already in d_inp; writes d_XO (out_norm output) and d_TL (text logits).
  void enq_backbone(int b) {
    hipStream_t s = st;
    const int nv = (int)voice_names.size();
    KL(k_embed, dim3(b), dim3(256), d_inp, emb, t1, t2, cond_all, d_voice, d_X);
    for (int l = 0; l < NL; l++) {
      const LW& w = L[l];
      KL(k_rms, dim3(b), dim3(256), d_X, w.n1, 1e-8f, d_H, D);
      bgemm<D, BG_STORE>(s, w.sa_in, d_H, b, 3 * D, d_QKV, 3 * D, nullptr, 0);
      KL(k_rope_kv, dim3(b, H), dim3(64), d_QKV, d_off, kvk(l), kvv(l), d_Q, b);
      KL((k_attn<true>), dim3(b * H), dim3(128), d_Q, kvk(l), kvv(l), d_off, 0, (size_t)0, d_voice, attn_pbf16, d_A);
      bgemm<D, BG_RESID>(s, w.sa_out, d_A, b, D, nullptr, 0, d_X, D);
      KL(k_ln_bf16, dim3(b), dim3(256), d_X, w.nc_w, w.nc_b, 1e-5f, d_H, D);
      bgemm<D, BG_STORE>(s, w.ca_q, d_H, b, D, d_Q, D, nullptr, 0);
      const bf16* ck = cross_all + (size_t)l * nv * vstride;
      KL((k_attn<false>), dim3(b * H), dim3(128), d_Q, ck, ck + (size_t)H * ncross * HD, d_off, ncross, vstride,
         d_voice, attn_pbf16, d_A);
      bgemm<D, BG_RESID>(s, w.ca_out, d_A, b, D, nullptr, 0, d_X, D);
      KL(k_rms, dim3(b), dim3(256), d_X, w.n2, 1e-8f, d_H, D);
      bgemm<D, BG_GATED>(s, w.ff_in, d_H, b, FF, d_G, FF, nullptr, 0, FF);
      bgemm<FF, BG_RESID>(s, w.ff_out, d_G, b, D, nullptr, 0, d_X, D);
    }
    KL(k_rms, dim3(b), dim3(256), d_X, out_norm, 1e-8f, d_XO, D);
    bgemm<D, BG_STORE>(s, text_linear, d_XO, b, TEXT_V, d_TL, TEXT_V, nullptr, 0);
  }

  void enq_main(int b) {
    hipStream_t s = st;
    KL(k_lm_inputs, dim3(nb((size_t)b * NK)), dim3(256), b, d_off, d_cache, d_delays, d_initial, d_inp);
    enq_backbone(b);
    KL((k_sample_bf16<TEXT_V>), dim3(b), dim3(256), d_TL, d_text, d_seed, d_off, 0x200u, 1.f / temp, topk_text);
    HC(hipMemcpyAsync(h_text, d_text, b * sizeof(int), hipMemcpyDeviceToHost, s));
  }

  void enq_depth(int b) {
    hipStream_t s = st;
    bgemm<D, BG_STORE>(s, dep_in, d_XO, b, NSETS * DD, d_P, NSETS * DD, nullptr, 0);
    KL(k_dep_text, dim3(b), dim3(256), d_text_in, dep_t1, dep_t2, d_E0);
    const int rc = kdep_frame_rows(&kd, b, d_P, d_E0, d_audio, d_kws, d_ctr, d_seed, d_off, temp, topk_audio,
                                   nullptr, s);
    if (rc != 0) throw std::runtime_error("kdep_frame_rows failed: " + std::to_string(rc));
  }

  void enq_post(int b, int use_depth) {
    hipStream_t s = st;
    KL(k_post, dim3(nb(b, 64)), dim3(64), b, use_depth, delay_steps, d_off, d_cache, d_text_in, d_audio, d_delays,
       d_frame);
  }

  float* mkv_k(int l) { return m_kv_k + (size_t)l * S * MH * MCAP * MHD; }
  float* mkv_v(int l) { return m_kv_v + (size_t)l * S * MH * MCAP * MHD; }

  // Mimi decode of one frame for m rows (rowmap[r] = slot; padded rows map to the scratch slot B). Leaves fp32 PCM in
  // m_pcm and s16 in m_pcm16; with to_host, also copies the s16 PCM to h_pcm16.
  void enq_mimi(int m, bool to_host, hipStream_t s_ = nullptr) {
    hipStream_t s = s_ ? s_ : st;
    const int M2 = m * 2;
    KL(k_mimi_q, dim3(m), dim3(256), d_rowmap, d_frame, q_first_cb, q_rest_cb, q_first_proj, q_rest_proj, m_lat);
    KL(k_mimi_up, dim3(nb((size_t)m * MD)), dim3(256), m, d_rowmap, m_lat, up_w, m_up_partial, m_x0);
    for (int l = 0; l < ML; l++) {
      const MLW& w = ML_[l];
      KL(k_ln_f32, dim3(M2), dim3(256), m_x0, w.ln1_w, w.ln1_b, 1e-5f, m_h, MD);
      sgemm(s, M2, 3 * MD, MD, m_h, MD, w.in, MD, m_qkv, 3 * MD, nullptr, 0);
      KL(k_mimi_rope_kv, dim3(M2, MH), dim3(32), d_rowmap, m_qkv, d_moff, mkv_k(l), mkv_v(l), m_q);
      KL(k_mimi_attn, dim3(M2 * MH), dim3(64), d_rowmap, m_q, mkv_k(l), mkv_v(l), d_moff, m_att);
      sgemm(s, M2, MD, MD, m_att, MD, w.out, MD, m_t, MD, nullptr, 0);
      KL(k_resid_ls, dim3(nb((size_t)M2 * MD)), dim3(256), m_x0, m_t, w.ls1, M2 * MD, MD);
      KL(k_ln_f32, dim3(M2), dim3(256), m_x0, w.ln2_w, w.ln2_b, 1e-5f, m_h, MD);
      sgemm(s, M2, MFF, MD, m_h, MD, w.l1, MD, m_f, MFF, nullptr, 0);
      KL(k_gelu, dim3(nb((size_t)M2 * MFF)), dim3(256), m_f, M2 * MFF);
      sgemm(s, M2, MD, MFF, m_f, MFF, w.l2, MFF, m_t, MD, nullptr, 0);
      KL(k_resid_ls, dim3(nb((size_t)M2 * MD)), dim3(256), m_x0, m_t, w.ls2, M2 * MD, MD);
    }
    KL(k_moff_advance, dim3(1), dim3(64), m, d_rowmap, d_moff);
    // SEANet: first conv k7 (512 -> 1024) on [m][2][512]
    KL(k_im2col, dim3(nb((size_t)m * 2 * 7 * MD)), dim3(256), m, d_rowmap, m_x0, m_c0_prev, 2, MD, 7, 0, m_col);
    KL(k_prev_update, dim3(nb((size_t)m * MD)), dim3(256), m, d_rowmap, m_x0, m_c0_prev, 2, MD, 6);
    sgemm(s, M2, 1024, 7 * MD, m_col, 7 * MD, c0_w, 7 * MD, m_x1, 1024, c0_b, 0);
    float* x = m_x1;
    float* y = m_x0;
    for (int i = 0; i < 4; i++) {
      const SBlk& b = blk[i];
      const size_t nin = (size_t)m * b.Tin * b.Ci;
      KL(k_elu, dim3(nb(nin)), dim3(256), x, m_e, nin);
      const int K2 = 2 * b.r;
      sgemm(s, m * b.Tin, K2 * b.Co, b.Ci, m_e, b.Ci, b.tr_w, b.Ci, m_col, K2 * b.Co, nullptr, 0);
      KL(k_fold_tr, dim3(nb((size_t)m * b.Tout * b.Co)), dim3(256), m, d_rowmap, m_col, b.tr_b, m_tr_partial[i],
         b.Tin, b.r, b.Co, y);
      // residual block on y [m][Tout][Co]: y += conv1(elu(conv3(elu(y))))
      KL(k_im2col, dim3(nb((size_t)m * b.Tout * 3 * b.Co)), dim3(256), m, d_rowmap, y, m_ra_prev[i], b.Tout, b.Co, 3,
         1, m_col);
      KL(k_prev_update, dim3(nb((size_t)m * b.Co)), dim3(256), m, d_rowmap, y, m_ra_prev[i], b.Tout, b.Co, 2);
      sgemm(s, m * b.Tout, b.Co / 2, 3 * b.Co, m_col, 3 * b.Co, b.ra_w, 3 * b.Co, m_h, b.Co / 2, b.ra_b, 0);
      const size_t nh = (size_t)m * b.Tout * b.Co / 2;
      KL(k_elu, dim3(nb(nh)), dim3(256), m_h, m_e, nh);
      sgemm(s, m * b.Tout, b.Co, b.Co / 2, m_e, b.Co / 2, b.rb_w, b.Co / 2, y, b.Co, b.rb_b, 1);
      std::swap(x, y);
    }
    // final ELU + conv k3 (64 -> 1)
    KL(k_im2col, dim3(nb((size_t)m * FRAME * 3 * 64)), dim3(256), m, d_rowmap, x, m_cf_prev, FRAME, 64, 3, 1, m_col);
    KL(k_prev_update, dim3(nb((size_t)m * 64)), dim3(256), m, d_rowmap, x, m_cf_prev, FRAME, 64, 2);
    sgemm(s, m * FRAME, 1, 3 * 64, m_col, 3 * 64, cf_w, 3 * 64, m_pcm, 1, cf_b, 0);
    KL(k_pcm16, dim3(nb((size_t)m * FRAME)), dim3(256), m_pcm, m_pcm16, m * FRAME);
    if (to_host) HC(hipMemcpyAsync(h_pcm16, m_pcm16, (size_t)m * FRAME * 2, hipMemcpyDeviceToHost, s));
  }

  hipGraphExec_t capture(std::map<int, hipGraphExec_t>& cache, int key, const std::function<void()>& fn) {
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    hipGraph_t g = nullptr;
    HC(hipStreamBeginCapture(st, hipStreamCaptureModeThreadLocal));
    try {
      fn();
    } catch (...) {
      hipGraph_t tmp = nullptr;
      (void)hipStreamEndCapture(st, &tmp);
      if (tmp) (void)hipGraphDestroy(tmp);
      throw;
    }
    HC(hipStreamEndCapture(st, &g));
    hipGraphExec_t ge = nullptr;
    HC(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    HC(hipGraphDestroy(g));
    cache[key] = ge;
    return ge;
  }
  void run(std::map<int, hipGraphExec_t>& cache, int key, const std::function<void()>& fn) {
    if (!opt.use_graphs) {
      fn();
      HC(hipGetLastError());
      return;
    }
    HC(hipGraphLaunch(capture(cache, key, fn), st));
  }

  void capture_all() {
    if (!opt.use_graphs) return;
    for (int b : kBuckets) {
      if (b > B) break;
      capture(g_main, b, [&] { enq_main(b); });
      capture(g_depth, b, [&] { enq_depth(b); });
      capture(g_post0, b, [&] { enq_post(b, 0); });
      capture(g_post1, b, [&] { enq_post(b, 1); });
      capture(g_mimi, b, [&] { enq_mimi(b, true); });
    }
  }

  // ========================================================================================== admission / reset
  void reset_slots(const std::vector<int>& slots) {
    if (slots.empty()) return;
    hipStream_t s = st;
    const int n = (int)slots.size();
    for (int i = 0; i < n; i++) h_slots[i] = slots[i];
    HC(hipMemcpyAsync(d_slots, h_slots, n * sizeof(int), hipMemcpyHostToDevice, s));
    KL(k_reset_rows, dim3(nb((size_t)n * NK * CT)), dim3(256), d_slots, n, d_off, d_cache, d_moff);
    KL(k_zero_slot_f32, dim3(nb((size_t)n * 2 * MD)), dim3(256), d_slots, n, m_up_partial, (size_t)2 * MD);
    KL(k_zero_slot_f32, dim3(nb((size_t)n * 6 * MD)), dim3(256), d_slots, n, m_c0_prev, (size_t)6 * MD);
    KL(k_zero_slot_f32, dim3(nb((size_t)n * 2 * 64)), dim3(256), d_slots, n, m_cf_prev, (size_t)2 * 64);
    for (int i = 0; i < 4; i++) {
      const size_t tp = (size_t)blk[i].r * blk[i].Co, rp = (size_t)2 * blk[i].Co;
      KL(k_zero_slot_f32, dim3(nb(n * tp)), dim3(256), d_slots, n, m_tr_partial[i], tp);
      KL(k_zero_slot_f32, dim3(nb(n * rp)), dim3(256), d_slots, n, m_ra_prev[i], rp);
    }
    HC(hipMemcpyAsync(d_seed, h_seed, S * sizeof(unsigned long long), hipMemcpyHostToDevice, s));
    HC(hipMemcpyAsync(d_voice, h_voice, S * sizeof(int), hipMemcpyHostToDevice, s));
  }

  // ========================================================================================== scheduler
  void emit(Row& r, int kind, const void* data, size_t n) {
    if (!r.cb) return;
    try {
      r.cb(r.user, kind, data, n);
    } catch (...) {
    }
  }
  void finish(int slot, int kind, const char* msg) {
    Row& r = rows[slot];
    if (!r.active) return;
    for (int& p : pend_slots)
      if (p == slot) p = -1;  // its in-flight PCM must never reach a request admitted into the same slot
    if (kind == KYH_DONE) {
      n_done++;
      emit(r, KYH_DONE, nullptr, (size_t)r.frames * FRAME);
    } else {
      n_err++;
      emit(r, KYH_ERROR, msg, std::strlen(msg));
    }
    r = Row();
    inflight--;
  }

  // Waits for the in-flight Mimi decode (overlap mode) and hands its PCM to the rows.
  void deliver_pending() {
    if (!pend_active) return;
    const double t = prof ? now_s() : 0;
    HC(hipStreamSynchronize(stm));
    const double t1 = prof ? now_s() : 0;
    for (size_t i = 0; i < pend_slots.size(); i++) {
      if (pend_slots[i] < 0) continue;
      Row& r = rows[pend_slots[i]];
      if (!r.active) continue;
      r.frames++;
      n_frames++;
      emit(r, KYH_AUDIO, h_pcm16 + i * FRAME, FRAME);
    }
    pend_active = false;
    pend_slots.clear();
    if (prof) {
      t_mimi += t1 - t;
      t_cb += now_s() - t1;
    }
  }

  // One engine step over all active rows. Returns false when idle.
  bool step() {
    std::vector<int> admitted;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (uint64_t rid : cancels) {
        for (int sl = 0; sl < B; sl++)
          if (rows[sl].active && rows[sl].rid == rid) rows[sl].cancelled = true;
        for (auto it = pending.begin(); it != pending.end(); ++it)
          if (it->rid == rid) {
            Row tmp;
            tmp.cb = it->cb;
            tmp.user = it->user;
            emit(tmp, KYH_ERROR, "cancelled", 9);
            n_err++;
            inflight--;
            pending.erase(it);
            break;
          }
      }
      cancels.clear();
      for (int sl = 0; sl < B; sl++)
        if (rows[sl].active && rows[sl].cancelled) finish(sl, KYH_ERROR, "cancelled");
      for (int sl = 0; sl < B && !pending.empty(); sl++) {
        if (rows[sl].active) continue;
        Req q = std::move(pending.front());
        pending.pop_front();
        Row& r = rows[sl];
        r = Row();
        r.rid = q.rid;
        r.fsm = machine.new_state(q.entries);
        r.cb = q.cb;
        r.user = q.user;
        r.active = true;
        r.t_admit = now_s();
        h_seed[sl] = q.seed;
        h_voice[sl] = q.voice;
        admitted.push_back(sl);
      }
    }
    reset_slots(admitted);
    // end rule (upstream generate): stop once n >= end_step + delay_steps + final_padding. A row's last PCM frame
    // may still be in flight (overlap mode): deliver it before the row's DONE.
    if (pend_active) {
      bool ending = false;
      for (int sl = 0; sl < B; sl++) {
        const Row& r = rows[sl];
        if (r.active && ((r.fsm.end_step >= 0 && r.n >= r.fsm.end_step + delay_steps + final_padding) ||
                         r.n >= opt.max_steps))
          ending = true;
      }
      if (ending) deliver_pending();
    }
    for (int sl = 0; sl < B; sl++) {
      Row& r = rows[sl];
      if (!r.active) continue;
      if (r.fsm.end_step >= 0 && r.n >= r.fsm.end_step + delay_steps + final_padding) finish(sl, KYH_DONE, "");
      else if (r.n >= opt.max_steps) finish(sl, KYH_ERROR, "max_steps");
    }
    int top = 0;
    for (int sl = 0; sl < B; sl++)
      if (rows[sl].active) top = sl + 1;
    if (top == 0) {
      deliver_pending();
      if (!admitted.empty()) HC(hipStreamSynchronize(st));
      return false;
    }
    int n_active = 0;
    for (int sl = 0; sl < B; sl++) n_active += rows[sl].active;
    const bool ov = opt.mimi_overlap && n_active >= overlap_min_rows;
    const int b = pick_bucket(top, B);
    double t0 = prof ? now_s() : 0;
    run(g_main, b, [&] { enq_main(b); });
    HC(hipStreamSynchronize(st));
    double t1 = prof ? now_s() : 0;
    bool use_depth = false;
    for (int sl = 0; sl < b; sl++) {
      Row& r = rows[sl];
      if (!r.active) {
        h_text_in[sl] = machine.ids.pad;
        continue;
      }
      h_text_in[sl] = machine.process(r.n, r.fsm, h_text[sl]);
      if (r.n >= delay_steps) use_depth = true;
    }
    hipStream_t s = st;
    HC(hipMemcpyAsync(d_text_in, h_text_in, b * sizeof(int), hipMemcpyHostToDevice, s));
    double t2 = prof ? now_s() : 0;
    if (use_depth) run(g_depth, b, [&] { enq_depth(b); });
    if (pend_active) HC(hipStreamWaitEvent(st, ev_mimi, 0));  // post rewrites d_frame, read by the in-flight Mimi
    if (use_depth) run(g_post1, b, [&] { enq_post(b, 1); });
    else run(g_post0, b, [&] { enq_post(b, 0); });
    if (prof) HC(hipStreamSynchronize(st));
    double t3 = prof ? now_s() : 0;
    // PCM rows: frame number (n + 1 - max_delay) past the audio delay (upstream: frames[delay_steps:])
    if (ov) {
      HC(hipEventRecord(ev_post, st));
      deliver_pending();  // Mimi of the previous step (overlapped with this step's backbone and depformer)
    } else {
      deliver_pending();
    }
    int m = 0;
    for (int sl = 0; sl < b; sl++)
      if (rows[sl].active && rows[sl].n + 1 - max_delay > delay_steps) h_rowmap[m++] = sl;
    if (m > 0 && ov) {
      const int mb = pick_bucket(m, B);
      for (int i = m; i < mb; i++) h_rowmap[i] = B;
      HC(hipMemcpyAsync(d_rowmap, h_rowmap, mb * sizeof(int), hipMemcpyHostToDevice, stm));
      HC(hipStreamWaitEvent(stm, ev_post, 0));
      if (opt.use_graphs) HC(hipGraphLaunch(capture(g_mimi, mb, [&] { enq_mimi(mb, true); }), stm));
      else enq_mimi(mb, true, stm);
      HC(hipEventRecord(ev_mimi, stm));
      pend_slots.assign(h_rowmap, h_rowmap + m);
      pend_active = true;
    } else if (m > 0) {
      const int mb = pick_bucket(m, B);
      for (int i = m; i < mb; i++) h_rowmap[i] = B;  // scratch slot
      HC(hipMemcpyAsync(d_rowmap, h_rowmap, mb * sizeof(int), hipMemcpyHostToDevice, s));
      run(g_mimi, mb, [&] { enq_mimi(mb, true); });
      HC(hipStreamSynchronize(st));
      double t4 = prof ? now_s() : 0;
      for (int i = 0; i < m; i++) {
        Row& r = rows[h_rowmap[i]];
        r.frames++;
        n_frames++;
        emit(r, KYH_AUDIO, h_pcm16 + (size_t)i * FRAME, FRAME);
      }
      if (prof) {
        t_mimi += t4 - t3;
        t_cb += now_s() - t4;
      }
    } else if (!prof) {
      // keep host/device in lockstep so the staging buffers are free for the next step
      HC(hipStreamSynchronize(st));
    }
    if (prof) {
      t_main += t1 - t0;
      t_fsm += t2 - t1;
      t_depth += t3 - t2;
    }
    for (int sl = 0; sl < b; sl++)
      if (rows[sl].active) {
        rows[sl].n++;
        n_row_steps++;
      }
    n_steps++;
    for (int i = 0; i < 7; i++)
      if (kBuckets[i] == b) bucket_steps[i]++;
    return true;
  }

  void loop() {
    while (true) {
      {
        std::unique_lock<std::mutex> lk(mu);
        bool any = false;
        for (int sl = 0; sl < B; sl++) any |= rows[sl].active;
        cv.wait(lk, [&] { return stop.load() || !pending.empty() || any || !cancels.empty(); });
        if (stop.load()) break;
      }
      try {
        while (step()) {
          if (stop.load()) break;
        }
      } catch (const std::exception& e) {
        last_error = e.what();
        std::fprintf(stderr, "kyh: step failed: %s\n", e.what());
        (void)hipStreamSynchronize(stm);
        pend_active = false;
        pend_slots.clear();
        std::lock_guard<std::mutex> lk(mu);
        for (int sl = 0; sl < B; sl++)
          if (rows[sl].active) finish(sl, KYH_ERROR, "engine error");
        (void)hipStreamSynchronize(st);
      }
    }
    // shutdown: fail everything still open
    std::lock_guard<std::mutex> lk(mu);
    for (int sl = 0; sl < B; sl++)
      if (rows[sl].active) finish(sl, KYH_ERROR, "cancelled");
    while (!pending.empty()) {
      Row tmp;
      tmp.cb = pending.front().cb;
      tmp.user = pending.front().user;
      emit(tmp, KYH_ERROR, "cancelled", 9);
      inflight--;
      pending.pop_front();
    }
  }
};

// ============================================================================================ C API
namespace {
void set_err(char* err, size_t len, const std::string& m) {
  if (err && len) std::snprintf(err, len, "%s", m.c_str());
}
}  // namespace

extern "C" {

int kyh_check_device(int device, char* err, size_t errlen) {
#if defined(__HIP_PLATFORM_AMD__)
  hipDeviceProp_t properties{};
  const hipError_t status = hipGetDeviceProperties(&properties, device);
  if (status != hipSuccess) {
    set_err(err, errlen, std::string("cannot inspect HIP device: ") + hipGetErrorString(status));
    return 0;
  }
  const std::string_view arch_name(properties.gcnArchName);
  const std::string_view arch = arch_name.substr(0, arch_name.find(':'));
  if (arch != "gfx1100" && arch != "gfx1101" && arch != "gfx1102") {
    set_err(err, errlen, "Kyutai HIP requires gfx1100, gfx1101 or gfx1102 (found " + std::string(arch) + ")");
    return 0;
  }
#else
  (void)device;
  (void)err;
  (void)errlen;
#endif
  return 1;
}

kyh_engine* kyh_create(const char* pack_dir, const char* voice, const kyh_options* opt, char* err, size_t errlen) {
  if (!kyh_check_device(opt ? opt->device : 0, err, errlen)) return nullptr;
  kyh_engine* e = new kyh_engine();
  try {
    if (opt) e->opt = *opt;
    if (e->opt.max_rows <= 0) e->opt.max_rows = 64;
    if (e->opt.max_steps <= 0) e->opt.max_steps = 3000;
    e->B = std::min(64, e->opt.max_rows);
    e->prof = std::getenv("KYH_PROFILE") != nullptr;
    // GEMM variants (both batch invariant; fixed at load because graphs are captured once)
    if (const char* v = std::getenv("KYH_BG_MODE")) g_bg_mode = std::atoi(v);
    kdep_set_mode(std::getenv("KYH_KDEP_MODE") ? std::atoi(std::getenv("KYH_KDEP_MODE")) : 1);
    e->attn_pbf16 = std::getenv("KYH_ATTN_PBF16") ? std::atoi(std::getenv("KYH_ATTN_PBF16")) : 0;
    kdep_set_attn_pbf16(e->attn_pbf16);
    HC(hipSetDevice(e->opt.device));
    HC(hipStreamCreateWithFlags(&e->st, hipStreamNonBlocking));
    HC(hipStreamCreateWithFlags(&e->stm, hipStreamNonBlocking));
    HC(hipEventCreateWithFlags(&e->ev_post, hipEventDisableTiming));
    HC(hipEventCreateWithFlags(&e->ev_mimi, hipEventDisableTiming));
    if (const char* v = std::getenv("KYH_MIMI_OVERLAP")) e->opt.mimi_overlap = std::atoi(v);
    if (const char* v = std::getenv("KYH_OVERLAP_MIN_ROWS")) e->overlap_min_rows = std::atoi(v);
    e->load(pack_dir ? pack_dir : "", voice);
    e->alloc_state();
    HC(hipDeviceSynchronize());
    e->capture_all();
    HC(hipDeviceSynchronize());
    e->th = std::thread([e] { e->loop(); });
    return e;
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    delete e;
    return nullptr;
  }
}

void kyh_destroy(kyh_engine* e) {
  if (!e) return;
  {
    std::lock_guard<std::mutex> lk(e->mu);
    e->stop = true;
  }
  e->cv.notify_all();
  if (e->th.joinable()) e->th.join();
  (void)hipDeviceSynchronize();
  for (auto* mp : {&e->g_main, &e->g_depth, &e->g_post0, &e->g_post1, &e->g_mimi})
    for (auto& kv : *mp) (void)hipGraphExecDestroy(kv.second);
  if (e->st) (void)hipStreamDestroy(e->st);
  if (e->stm) (void)hipStreamDestroy(e->stm);
  if (e->ev_post) (void)hipEventDestroy(e->ev_post);
  if (e->ev_mimi) (void)hipEventDestroy(e->ev_mimi);
  // device buffers are released with the process / device reset by the owner; free the big ones explicitly
  for (void* p : {(void*)e->kv_k, (void*)e->kv_v, (void*)e->m_kv_k, (void*)e->m_kv_v, (void*)e->cond_all,
                  (void*)e->cross_all, e->d_kws})
    if (p) (void)hipFree(p);
  delete e;
}

uint64_t kyh_submit(kyh_engine* e, const char* text, size_t len, int has_seed, uint64_t seed, kyh_event_cb cb,
                    void* user, char* err, size_t errlen) {
  return kyh_submit_voice(e, text, len, nullptr, has_seed, seed, cb, user, err, errlen);
}

uint64_t kyh_submit_voice(kyh_engine* e, const char* text, size_t len, const char* voice, int has_seed, uint64_t seed,
                          kyh_event_cb cb, void* user, char* err, size_t errlen) {
  if (!e || !text) {
    set_err(err, errlen, "invalid argument");
    return 0;
  }
  int vi = 0;
  if (voice && *voice) {
    vi = -1;
    for (size_t i = 0; i < e->voice_names.size(); i++)
      if (e->voice_names[i] == voice) vi = (int)i;
    if (vi < 0) {
      set_err(err, errlen, std::string("unknown voice ") + voice);
      return 0;
    }
  }
  kyh_engine::Req q;
  try {
    q.entries = script_to_entries(e->tok, e->machine.ids, e->frame_rate, {std::string(text, len)}, e->multi_speaker,
                                  e->padding_between);
  } catch (const std::exception& ex) {
    set_err(err, errlen, ex.what());
    return 0;
  }
  if (q.entries.empty()) {
    set_err(err, errlen, "input has no words");
    return 0;
  }
  q.rid = e->next_rid++;
  q.cb = cb;
  q.user = user;
  if (has_seed) q.seed = seed;
  else {
    uint64_t z = (uint64_t)std::chrono::steady_clock::now().time_since_epoch().count() ^ (q.rid * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    q.seed = z ^ (z >> 31);
  }
  q.voice = vi;
  q.t_sub = now_s();
  const uint64_t rid = q.rid;
  {
    std::lock_guard<std::mutex> lk(e->mu);
    if (e->stop.load()) {
      set_err(err, errlen, "engine stopped");
      return 0;
    }
    e->pending.push_back(std::move(q));
    e->inflight++;
  }
  e->cv.notify_one();
  return rid;
}

void kyh_cancel(kyh_engine* e, uint64_t rid) {
  if (!e) return;
  {
    std::lock_guard<std::mutex> lk(e->mu);
    e->cancels.push_back(rid);
  }
  e->cv.notify_one();
}

size_t kyh_stats(kyh_engine* e, char* buf, size_t cap) {
  if (!e || !buf || !cap) return 0;
  std::lock_guard<std::mutex> lk(e->mu);
  char tmp[2048];
  const int n = std::snprintf(
      tmp, sizeof tmp,
      "{\"steps\":%llu,\"row_steps\":%llu,\"frames\":%llu,\"done\":%llu,\"errors\":%llu,\"queue\":%zu,"
      "\"inflight\":%d,\"buckets\":[%llu,%llu,%llu,%llu,%llu,%llu,%llu],\"device_bytes\":%zu,"
      "\"prof_s\":{\"main\":%.3f,\"fsm\":%.3f,\"depth_post\":%.3f,\"mimi\":%.3f,\"callbacks\":%.3f},"
      "\"last_error\":\"%s\"}",
      (unsigned long long)e->n_steps, (unsigned long long)e->n_row_steps, (unsigned long long)e->n_frames,
      (unsigned long long)e->n_done, (unsigned long long)e->n_err, e->pending.size(), e->inflight.load(),
      (unsigned long long)e->bucket_steps[0], (unsigned long long)e->bucket_steps[1],
      (unsigned long long)e->bucket_steps[2], (unsigned long long)e->bucket_steps[3],
      (unsigned long long)e->bucket_steps[4], (unsigned long long)e->bucket_steps[5],
      (unsigned long long)e->bucket_steps[6], e->device_bytes, e->t_main, e->t_fsm, e->t_depth, e->t_mimi, e->t_cb,
      e->last_error.c_str());
  const size_t w = std::min(cap - 1, (size_t)std::max(0, n));
  std::memcpy(buf, tmp, w);
  buf[w] = '\0';
  return w;
}

int kyh_inflight(kyh_engine* e) { return e ? e->inflight.load() : 0; }

size_t kyh_info(kyh_engine* e, char* buf, size_t cap) {
  if (!e || !buf || !cap) return 0;
  std::string v = "[";
  for (size_t i = 0; i < e->voice_names.size(); i++) v += (i ? ",\"" : "\"") + e->voice_names[i] + "\"";
  v += "]";
  char tmp[4096];
  const int n = std::snprintf(tmp, sizeof tmp,
                              "{\"revision\":\"%s\",\"max_rows\":%d,\"delay_steps\":%d,\"final_padding\":%d,"
                              "\"temperature\":%.3f,\"cross_len\":%d,\"device_bytes\":%zu,\"voices\":%s}",
                              e->revision.c_str(), e->B, e->delay_steps, e->final_padding, e->temp, e->ncross,
                              e->device_bytes, v.c_str());
  const size_t w = std::min(cap - 1, (size_t)std::max(0, n));
  std::memcpy(buf, tmp, w);
  buf[w] = '\0';
  return w;
}

// ---------------------------------------------------------------------------------- parity / test entry points
int kyh_test_backbone(kyh_engine* e, int rows, int T, const int32_t* inp, float* x_out, float* logits) {
  if (!e || rows < 1 || rows > e->B) return -1;
  try {
    std::lock_guard<std::mutex> lk(e->mu);
    std::vector<int> slots;
    for (int r = 0; r < rows; r++) {
      slots.push_back(r);
      e->h_voice[r] = 0;
      e->h_seed[r] = 0;
    }
    e->reset_slots(slots);
    std::vector<int> offs(rows);
    std::vector<uint16_t> xo((size_t)rows * D), tl((size_t)rows * TEXT_V);
    for (int t = 0; t < T; t++) {
      for (int r = 0; r < rows; r++) offs[r] = t;
      HC(hipMemcpy(e->d_off, offs.data(), rows * sizeof(int), hipMemcpyHostToDevice));
      HC(hipMemcpy(e->d_inp, inp + (size_t)t * rows * NK, (size_t)rows * NK * sizeof(int), hipMemcpyHostToDevice));
      e->enq_backbone(rows);
      HC(hipStreamSynchronize(e->st));
      HC(hipMemcpy(xo.data(), e->d_XO, xo.size() * 2, hipMemcpyDeviceToHost));
      HC(hipMemcpy(tl.data(), e->d_TL, tl.size() * 2, hipMemcpyDeviceToHost));
      for (size_t i = 0; i < xo.size(); i++) {
        const uint32_t u = (uint32_t)xo[i] << 16;
        std::memcpy(&x_out[(size_t)t * rows * D + i], &u, 4);
      }
      for (size_t i = 0; i < tl.size(); i++) {
        const uint32_t u = (uint32_t)tl[i] << 16;
        std::memcpy(&logits[(size_t)t * rows * TEXT_V + i], &u, 4);
      }
    }
    std::vector<int> zero(rows, 0);
    HC(hipMemcpy(e->d_off, zero.data(), rows * sizeof(int), hipMemcpyHostToDevice));
    return 0;
  } catch (const std::exception& ex) {
    e->last_error = ex.what();
    return -2;
  }
}

int kyh_test_mimi(kyh_engine* e, int rows, int T, const int32_t* codes, float* pcm) {
  if (!e || rows < 1 || rows > e->B) return -1;
  try {
    std::lock_guard<std::mutex> lk(e->mu);
    std::vector<int> slots;
    for (int r = 0; r < rows; r++) slots.push_back(r);
    e->reset_slots(slots);
    std::vector<int> fr((size_t)rows * NK, -2);
    for (int r = 0; r < rows; r++) e->h_rowmap[r] = r;
    HC(hipMemcpy(e->d_rowmap, e->h_rowmap, rows * sizeof(int), hipMemcpyHostToDevice));
    for (int t = 0; t < T; t++) {
      for (int r = 0; r < rows; r++)
        for (int q = 0; q < NQ; q++) fr[(size_t)r * NK + 1 + q] = codes[((size_t)t * rows + r) * NQ + q];
      HC(hipMemcpy(e->d_frame, fr.data(), fr.size() * sizeof(int), hipMemcpyHostToDevice));
      e->enq_mimi(rows, false);
      HC(hipStreamSynchronize(e->st));
      HC(hipMemcpy(pcm + (size_t)t * rows * FRAME, e->m_pcm, (size_t)rows * FRAME * sizeof(float),
                   hipMemcpyDeviceToHost));
    }
    std::vector<int> f((size_t)e->S * NK, -2);
    HC(hipMemcpy(e->d_frame, f.data(), f.size() * sizeof(int), hipMemcpyHostToDevice));
    return 0;
  } catch (const std::exception& ex) {
    e->last_error = ex.what();
    return -2;
  }
}

size_t kyh_test_entries(kyh_engine* e, const char* text, char* buf, size_t cap) {
  if (!e || !text || !buf || !cap) return 0;
  const auto es = script_to_entries(e->tok, e->machine.ids, e->frame_rate, {std::string(text)}, e->multi_speaker,
                                    e->padding_between);
  const std::string j = entries_json(es);
  const size_t w = std::min(cap - 1, j.size());
  std::memcpy(buf, j.data(), w);
  buf[w] = '\0';
  return j.size();
}

// Runs the state machine over a fixed token sequence (sampled text tokens) for the entries of `text`; writes the
// output tokens and returns end_step (or -1). Parity with moshi StateMachine.process.
int kyh_test_fsm(kyh_engine* e, const char* text, int T, const int32_t* sampled, int32_t* out) {
  if (!e || !text) return -2;
  const auto es = script_to_entries(e->tok, e->machine.ids, e->frame_rate, {std::string(text)}, e->multi_speaker,
                                    e->padding_between);
  FsmState st = e->machine.new_state(es);
  for (int t = 0; t < T; t++) out[t] = e->machine.process(t, st, sampled[t]);
  return st.end_step;
}

// Sampler check: n draws of the text sampler (top-k + Gumbel-max) from one logit row (fp32 values rounded to bf16 on
// upload); draw j uses seed `seed` and step j. Writes the n sampled ids.
int kyh_test_sample(kyh_engine* e, const float* logits, int n, uint64_t seed, float temp, int topk, int32_t* out) {
  if (!e || n < 1) return -1;
  try {
    std::vector<uint16_t> lb((size_t)n * TEXT_V);
    for (int i = 0; i < TEXT_V; i++) {
      uint32_t u;
      std::memcpy(&u, &logits[i], 4);
      u += 0x7fffu + ((u >> 16) & 1u);
      lb[i] = (uint16_t)(u >> 16);
    }
    for (int j = 1; j < n; j++) std::memcpy(&lb[(size_t)j * TEXT_V], lb.data(), TEXT_V * 2);
    bf16* dl = nullptr;
    int *dout = nullptr, *dstep = nullptr;
    unsigned long long* dseed = nullptr;
    HC(hipMalloc(&dl, lb.size() * 2));
    HC(hipMalloc(&dout, n * 4));
    HC(hipMalloc(&dstep, n * 4));
    HC(hipMalloc(&dseed, n * 8));
    std::vector<int> st(n);
    std::vector<unsigned long long> sd(n, seed);
    for (int j = 0; j < n; j++) st[j] = j;
    HC(hipMemcpy(dl, lb.data(), lb.size() * 2, hipMemcpyHostToDevice));
    HC(hipMemcpy(dstep, st.data(), n * 4, hipMemcpyHostToDevice));
    HC(hipMemcpy(dseed, sd.data(), n * 8, hipMemcpyHostToDevice));
    hipLaunchKernelGGL((k_sample_bf16<TEXT_V>), dim3(n), dim3(256), 0, e->st, dl, dout, dseed, dstep, 0x200u,
                       1.f / temp, topk);
    HC(hipStreamSynchronize(e->st));
    HC(hipMemcpy(out, dout, n * 4, hipMemcpyDeviceToHost));
    (void)hipFree(dl); (void)hipFree(dout); (void)hipFree(dstep); (void)hipFree(dseed);
    return 0;
  } catch (const std::exception& ex) {
    e->last_error = ex.what();
    return -2;
  }
}

const char* kyh_last_error(kyh_engine* e) { return e ? e->last_error.c_str() : ""; }

}  // extern "C"
