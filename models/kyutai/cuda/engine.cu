// Kyutai TTS 1.6B serving engine (see engine.h). Device programs are plain launch sequences; each (program, row
// bucket) is captured once into a CUDA graph and replayed every step.
#include "engine.h"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#include "json_min.h"
#include "kernels.cuh"
#include "pack.h"
#include "text.h"
#include "vc/ar/sched.h"
#include "../pack_names.h"

namespace kyutai {
namespace {

using kyc::bf16;
using Clock = std::chrono::steady_clock;

#define CK(x) ck_cuda((x), #x, __LINE__)
#define CB(x) ck_cublas((x), #x, __LINE__)
void ck_cuda(cudaError_t e, const char* what, int line) {
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorString(e) + " at engine.cu:" +
                             std::to_string(line) + " (" + what + ")");
}
void ck_cublas(cublasStatus_t e, const char* what, int line) {
  if (e != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error("cuBLAS error " + std::to_string((int)e) + " at engine.cu:" + std::to_string(line) +
                             " (" + what + ")");
}

double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

// Y[M,N] (row-major, ldy) = X[M,K] (row-major, ldx) * W[N,K]^T (row-major) (+ beta * Y)
void gemm_bf16(cublasHandle_t h, const bf16* X, int ldx, int M, int K, const bf16* W, int N, bf16* Y, int ldy,
               float beta) {
  const float alpha = 1.f;
  CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, CUDA_R_16BF, K, X, CUDA_R_16BF, ldx, &beta, Y,
                  CUDA_R_16BF, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
// fp32, no TF32 (the reference's Mimi runs fp32 convolutions with TF32 off)
void gemm_f32(cublasHandle_t h, const float* X, int M, int K, const float* W, int N, float* Y, float beta) {
  const float alpha = 1.f;
  CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha, W, CUDA_R_32F, K, X, CUDA_R_32F, K, &beta, Y,
                  CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
// Z[M, N] = X[M,K] * Wt[K,N] (Wt row-major, i.e. ConvTranspose weights [Cin, K*Cout])
void gemm_f32_nn(cublasHandle_t h, const float* X, int M, int K, const float* Wt, int N, float* Z) {
  const float alpha = 1.f, beta = 0.f;
  CB(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha, Wt, CUDA_R_32F, N, X, CUDA_R_32F, K, &beta, Z,
                  CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

struct Cfg {
  int dim, L, H, D, hidden, ctx, Vt, card, n_q, dep_q, Kq, dep_dim, Ld, Hd, Dd, dep_hidden, nw;
  float rope, rms_eps, ln_eps, temp;
  int text_rows, emb_rows, max_delay, CT, delay_steps, final_padding, text_topk, audio_topk;
  std::vector<int> delays, sched;
  TokenIds ids;
  StateMachine machine;
  int padding_between;
  bool multi_speaker;
  double frame_rate;
  int sample_rate, frame_size, mimi_cb;
};

struct LayerW {
  const float *norm1, *lnx_w, *lnx_b, *norm2;
  const bf16 *qkv, *o, *cq, *co, *ffn_in, *ffn_out;
};
struct DepLayerW {
  const float *norm1, *norm2;
  const bf16 *qkv, *o, *ffn_in, *ffn_out;  // stacked [nw][...]
};

struct MConv {
  int cin, cout, k, dil, P;
  const float *w, *b;
  float* state = nullptr;  // [B][P][cin]
};
struct MConvTr {
  int cin, cout, k, s;
  const float *w, *b;
  float* partial = nullptr;  // [B][k-s][cout]
};
struct MLayer {
  const float *ln1_w, *ln1_b, *qkv, *o, *ls1, *ln2_w, *ln2_b, *fc1, *fc2, *ls2;
  float *kc, *vc;  // [B][H][cap][D]
};
struct MOp {
  enum Kind { Conv, ConvTr, Res } kind;
  bool pre_elu = false;
  float alpha = 1.f;
  MConv conv;
  MConvTr tr;
  MConv r1, r2;
  bool r1_elu = false, r2_elu = false;
  float r1_alpha = 1.f, r2_alpha = 1.f;
};

struct Row {
  uint64_t rid = 0;
  int slot = -1;
  FsmState fsm;
  std::shared_ptr<RequestSink> sink;
  uint64_t seed = 0;
  int n = 0;
  int64_t frames = 0;
  double t_submit = 0, t_admit = 0, t_first_pcm = 0;
  bool cancelled = false;
  int voice = 0;
  int pages[8] = {-1, -1, -1, -1, -1, -1, -1, -1};  // paged K/V: physical page per logical page (ring slot / 64)
  bool paused = false;                              // waiting for a K/V page this step
};

struct Pending {
  uint64_t rid;
  std::vector<Entry> entries;
  std::shared_ptr<RequestSink> sink;
  uint64_t seed;
  int voice;
  double t_submit;
};

class EngineImpl final : public Engine {
 public:
  explicit EngineImpl(const EngineOptions& o) : opt_(o) {}
  ~EngineImpl() override {
    try {
      stop();
    } catch (...) {
    }
    for (auto& [k, g] : graphs_) cudaGraphExecDestroy(g);
    for (void* p : allocs_) cudaFree(p);
    for (void* p : host_allocs_) cudaFreeHost(p);
    if (blas_) cublasDestroy(blas_);
    if (blas_m_) cublasDestroy(blas_m_);
  }

  bool init(std::string* err);

  const EngineInfo& info() const override { return info_; }
  uint64_t submit(const SubmitParams& p, std::shared_ptr<RequestSink> sink, std::string* err, int* code) override;
  void cancel(uint64_t rid) override;
  void start() override;
  void stop() override;
  std::string stats_json() const override;
  std::string entries_json(const std::string& text) const override;
  std::string parity(const std::string& dump_dir, int rows, std::string* err) override;
  std::string mimi_parity(const std::string& dump_dir, int rows, std::string* err) override;
  std::string microbench(int iters) override;

 private:
  // ---- setup
  template <class T>
  T* dalloc(size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    CK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    allocs_.push_back(p);
    dev_bytes_ += n * sizeof(T);
    return (T*)p;
  }
  template <class T>
  T* halloc(size_t n) {
    void* p = nullptr;
    CK(cudaHostAlloc(&p, std::max<size_t>(n, 1) * sizeof(T), cudaHostAllocDefault));
    std::memset(p, 0, std::max<size_t>(n, 1) * sizeof(T));
    host_allocs_.push_back(p);
    return (T*)p;
  }
  const void* W(const std::string& name, const char* dtype, int64_t numel = -1) const {
    auto it = wmap_.find(name);
    if (it == wmap_.end()) throw std::runtime_error("pack: missing tensor " + name);
    if (it->second.dtype != dtype) throw std::runtime_error("pack: " + name + " has dtype " + it->second.dtype);
    if (numel >= 0 && it->second.numel != numel)
      throw std::runtime_error("pack: " + name + " has " + std::to_string(it->second.numel) + " elements, want " +
                               std::to_string(numel));
    return it->second.ptr;
  }
  const bf16* Wb(const std::string& n, int64_t numel = -1) const { return (const bf16*)W(n, "BF16", numel); }
  const float* Wf(const std::string& n, int64_t numel = -1) const { return (const float*)W(n, "F32", numel); }
  void load_config(const mj::Value& c);
  void load_weights(std::string* err);
  void build_mimi(const mj::Value& ops);
  void capture_all();

  // bf16 linear: small-M GEMV kernel (decode rows <= 4) else cuBLAS
  void lin(const bf16* X, int ldx, int M, int K, const bf16* W, int N, bf16* Y, int ldy, float beta, cudaStream_t s) {
    if (opt_.gemv && M <= 4 && kyc::gemv_bf16(X, ldx, M, K, W, N, Y, ldy, beta != 0.f, s)) return;
    gemm_bf16(s == sm_ ? blas_m_ : blas_, X, ldx, M, K, W, N, Y, ldy, beta);
  }
  // ---- device programs (enqueue only)
  void prog_main(int b, cudaStream_t s, const int32_t* rmap = nullptr);
  void prog_depth(int b, int n_cb, const int32_t* forced, cudaStream_t s);
  void prog_post(int b, bool use_depth, bool lead, cudaStream_t s, const int32_t* rmap = nullptr);
  bool lead_step_rowmap(const std::vector<Row*>& lr);
  void prog_mimi(int b, cudaStream_t s);
  void replay(const std::string& key, cudaStream_t s);
  void run(const std::string& key, cudaStream_t s, const std::function<void()>& eager);

  // ---- engine thread
  void loop();
  bool step();
  void admit_locked();
  void finish(Row* r, int status, const std::string& msg);
  void deliver_pending();
  void emit_done(Row* r, int status, const std::string& msg);

  EngineOptions opt_;
  EngineInfo info_;
  Cfg c_{};
  int B_ = 64;
  vc::ar::BucketTable buckets_;
  Tokenizer tok_;
  std::string pack_sha_;

  struct WInfo {
    const void* ptr;
    std::string dtype;
    int64_t numel;
  };
  std::unordered_map<std::string, WInfo> wmap_;
  std::vector<void*> allocs_, host_allocs_;
  size_t dev_bytes_ = 0;

  // weights
  const bf16 *emb_, *text_t1_, *text_t2_, *cond_sum_, *text_linear_, *dep_in_, *dep_t1_, *dep_t2_, *dep_emb_,
      *dep_lin_;
  const float* out_norm_;
  std::vector<LayerW> lw_;
  std::vector<DepLayerW> dw_;
  std::vector<const bf16*> voice_kv_;
  std::vector<int> voice_lc_;
  // Mimi weights/state
  const float *q_table_, *q_bias_, *up_w_;
  float* up_partial_;
  int m_dim_ = 512, m_layers_ = 0, m_heads_ = 8, m_cap_ = 250, m_ffn_ = 2048;
  float m_eps_ = 1e-5f, m_rope_ = 10000.f;
  std::vector<MLayer> ml_;
  std::vector<MOp> mops_;
  int32_t* moff_;

  // LM state
  static constexpr int kPpr = 8;  // logical pages per row (500-position ring / 64)
  size_t kv_layer_ = 0;           // elements per layer in kc_/vc_
  int32_t* ptab_ = nullptr;       // [B][8] physical page per logical page (paged mode)
  int32_t* h_ptab_ = nullptr;
  bool ptab_dirty_ = false;
  std::vector<int> free_pages_;
  std::atomic<uint64_t> st_paused_row_steps_{0}, st_kv_evictions_{0};
  std::atomic<uint64_t> st_lead_rowmap_steps_{0};
  std::atomic<uint64_t> st_lead_block_buf_{0}, st_lead_block_nopcm_{0}, st_lead_block_rtf_{0}, st_lead_block_k_{0};
  bf16 *kc_, *vc_, *dkc_, *dvc_;
  int32_t *tok_cache_, *offsets_, *initial_, *delays_, *frame_, *text_raw_, *text_tok_, *audio_tok_, *forced_, *vlc_;
  uint64_t* seeds_;
  const bf16** vptr_;
  uint8_t* adv_mask_;
  float* cross_ws_ = nullptr;
  static constexpr int kLeadMax = 8;  // lead-only steps through the row map for up to 8 new rows
  int32_t* rowmap_ = nullptr;
  int32_t* h_rowmap_ = nullptr;
  // scratch
  bf16 *x_, *h_, *qkv_, *q_, *att_, *ff_, *mid_, *xout_, *tlog_, *dh_, *dhn_, *dqkv_, *datt_, *dff_, *dmid_, *alog_;
  // Mimi scratch
  float *m_lat_, *m_z_, *m_x_, *m_h_, *m_qkv_, *m_att_, *m_tmp_, *m_ff_, *m_xc_, *m_col_, *m_a_, *m_b_, *m_c_;
  int16_t* m_pcm16_;
  int32_t* m_frame_;
  uint8_t* m_mask_;
  size_t m_act_cap_ = 0, m_xc_cap_ = 0, m_col_cap_ = 0, m_z_cap_ = 0;
  // host pinned
  int32_t *h_text_raw_, *h_text_tok_;
  uint8_t *h_adv_mask_, *h_mmask_;
  int16_t* h_pcm16_;

  cudaStream_t s_ = nullptr, sm_ = nullptr;
  cublasHandle_t blas_ = nullptr, blas_m_ = nullptr;
  void *ws_ = nullptr, *ws_m_ = nullptr;
  std::map<std::string, cudaGraphExec_t> graphs_;
  bool captured_ = false;
  cudaEvent_t ev_text_, ev_post_, ev_mimi_;
  // GPU-timed step costs for the lead policy (host wall time would include waiting for the previous step)
  cudaEvent_t ev_m0_, ev_fd0_, ev_fd1_;
  bool full_timing_pending_ = false;
  float last_full_main_ms_ = 0.f;
  bool mimi_ev_valid_ = false;

  // scheduler
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Pending> pending_;
  std::map<int, std::unique_ptr<Row>> rows_;  // slot -> row
  std::set<int> free_;
  std::thread thread_;
  bool stop_ = false, started_ = false, device_lost_ = false;
  long fault_after_steps_ = -1;  // KYUTAI_FAULT_AFTER_STEPS: fault injection for the device-lost path (tests)
  uint64_t next_rid_ = 1;
  std::vector<uint64_t> cancel_req_;
  // Mimi overlap
  struct PendPcm {
    std::vector<std::pair<Row*, int>> rows;
    bool valid = false;
  } pend_;
  std::vector<std::tuple<std::unique_ptr<Row>, int, std::string>> deferred_;
  std::vector<std::unique_ptr<Row>> retired_;  // rows finished while their PCM is still in flight
  std::vector<std::tuple<Row*, int, std::string>> done_now_;
  std::vector<Row> emit_cancelled_pending_;
  double capture_s_ = 0;
  int lead_run_ = 0;
  double t_full_ = -1, t_lead_ = -1, t_step0_ = -1;
  // stats
  std::atomic<uint64_t> st_steps_{0}, st_lead_steps_{0}, st_row_steps_{0}, st_done_{0}, st_failed_{0},
      st_cancelled_{0}, st_rejected_{0};
  std::map<int, uint64_t> st_bucket_;
  std::mt19937_64 seed_rng_{0x4B595554ull};
};

// =================================================================================================== setup
void EngineImpl::load_config(const mj::Value& c) {
  if (!mm_kyutai::pack_format_ok(c.str_or("format", ""))) throw std::runtime_error("pack: unknown format");
  c_.dim = c["dim"].i32();
  c_.L = c["layers"].i32();
  c_.H = c["heads"].i32();
  c_.D = c_.dim / c_.H;
  c_.hidden = c["ffn_hidden"].i32();
  c_.ctx = c["context"].i32();
  c_.rope = (float)c["rope_max_period"].num();
  c_.rms_eps = (float)c["rms_eps"].num();
  c_.ln_eps = (float)c["ln_cross_eps"].num();
  c_.Vt = c["text_card"].i32();
  c_.card = c["card"].i32();
  c_.n_q = c["n_q"].i32();
  c_.dep_q = c["dep_q"].i32();
  c_.Kq = 1 + c_.n_q;
  for (auto& v : c["delays"].a) c_.delays.push_back(v.i32());
  c_.dep_dim = c["dep_dim"].i32();
  c_.Ld = c["dep_layers"].i32();
  c_.Hd = c["dep_heads"].i32();
  c_.Dd = c_.dep_dim / c_.Hd;
  c_.dep_hidden = c["dep_ffn_hidden"].i32();
  c_.nw = c["dep_weights"].i32();
  for (auto& v : c["dep_schedule"].a) c_.sched.push_back(v.i32());
  if (c_.sched.empty())
    for (int k = 0; k < c_.dep_q; ++k) c_.sched.push_back(k);
  c_.delay_steps = c["delay_steps"].i32();
  c_.final_padding = c["final_padding"].i32();
  c_.temp = (float)c["temp"].num();
  c_.text_topk = c["text_topk"].i32();
  c_.audio_topk = c["audio_topk"].i32();
  const auto& t = c["token_ids"];
  c_.ids.card = t["card"].i32();
  c_.ids.new_word = t["new_word"].i32();
  c_.ids.pad = t["pad"].i32();
  c_.ids.main = t["main"].i32();
  c_.ids.other = t["other"].i32();
  c_.ids.zero = t["zero"].i32();
  c_.ids.ungenerated = t["ungenerated"].i32();
  c_.machine.ids = c_.ids;
  c_.machine.initial_padding = c["machine"]["initial_padding"].i32();
  c_.machine.max_padding = c["machine"]["max_padding"].i32();
  c_.machine.second_stream_ahead = c["machine"]["second_stream_ahead"].i32();
  c_.padding_between = c["padding_between"].i32();
  c_.multi_speaker = c["multi_speaker"].b;
  c_.frame_rate = c["frame_rate"].num();
  c_.sample_rate = c["sample_rate"].i32();
  c_.frame_size = c["frame_size"].i32();
  c_.mimi_cb = c["mimi_codebooks"].i32();
  c_.max_delay = *std::max_element(c_.delays.begin(), c_.delays.end());
  c_.CT = c_.max_delay + 2;
  if (c_.D != 128 || c_.Dd != 64 || c_.Kq > 64 || c_.dep_q != c_.n_q || c_.mimi_cb != c_.dep_q)
    throw std::runtime_error("pack: unsupported shape (D=128, Dd=64, Kq<=64, dep_q=n_q=mimi codebooks)");
}

void EngineImpl::load_weights(std::string* err) {
  SafeTensors st;
  const std::string wpath = opt_.pack_dir + "/weights.safetensors";
  if (!st.load(wpath, err)) throw std::runtime_error(*err);
  size_t total = 0;
  for (auto& [n, t] : st.tensors) total += (t.end - t.begin + 255) / 256 * 256;
  uint8_t* base = dalloc<uint8_t>(total);
  size_t off = 0;
  for (auto& [n, t] : st.tensors) {
    const size_t nb = t.end - t.begin;
    CK(cudaMemcpy(base + off, st.ptr(t), nb, cudaMemcpyHostToDevice));
    wmap_[n] = WInfo{base + off, t.dtype, t.numel()};
    off += (nb + 255) / 256 * 256;
  }
}

void EngineImpl::build_mimi(const mj::Value& ops) {
  q_table_ = Wf("m.q_table");
  q_bias_ = Wf("m.q_bias");
  const auto& up = ops[0];
  if (up["op"].str() != "upsample" || up["k"].i32() != 4 || up["stride"].i32() != 2)
    throw std::runtime_error("pack: Mimi upsample shape");
  m_dim_ = up["cin"].i32();
  up_w_ = Wf("m.up_w", (int64_t)m_dim_ * 4 * m_dim_);
  up_partial_ = dalloc<float>((size_t)B_ * 2 * m_dim_);
  const auto& tr = ops[1];
  if (tr["op"].str() != "transformer") throw std::runtime_error("pack: Mimi transformer");
  m_layers_ = tr["layers"].i32();
  m_heads_ = tr["heads"].i32();
  m_cap_ = tr["context"].i32();
  m_ffn_ = tr["ffn"].i32();
  m_eps_ = (float)tr["ln_eps"].num();
  m_rope_ = (float)tr["max_period"].num();
  const int md = m_dim_, mD = m_dim_ / m_heads_;
  for (int i = 0; i < m_layers_; ++i) {
    const std::string p = "m.t" + std::to_string(i) + ".";
    MLayer l;
    l.ln1_w = Wf(p + "ln1_w", md);
    l.ln1_b = Wf(p + "ln1_b", md);
    l.qkv = Wf(p + "qkv", (int64_t)3 * md * md);
    l.o = Wf(p + "o", (int64_t)md * md);
    l.ls1 = Wf(p + "ls1", md);
    l.ln2_w = Wf(p + "ln2_w", md);
    l.ln2_b = Wf(p + "ln2_b", md);
    l.fc1 = Wf(p + "fc1", (int64_t)m_ffn_ * md);
    l.fc2 = Wf(p + "fc2", (int64_t)m_ffn_ * md);
    l.ls2 = Wf(p + "ls2", md);
    l.kc = dalloc<float>((size_t)B_ * m_heads_ * m_cap_ * mD);
    l.vc = dalloc<float>((size_t)B_ * m_heads_ * m_cap_ * mD);
    ml_.push_back(l);
  }
  moff_ = dalloc<int32_t>(B_);
  // SEANet decoder
  auto mk_conv = [&](const mj::Value& o) {
    MConv cv;
    cv.cin = o["cin"].i32();
    cv.cout = o["cout"].i32();
    cv.k = o["k"].i32();
    cv.dil = o["dil"].i32();
    cv.P = (cv.k - 1) * cv.dil;
    cv.w = Wf(o["w"].str(), (int64_t)cv.cout * cv.k * cv.cin);
    cv.b = Wf(o["b"].str(), cv.cout);
    if (cv.P > 0) cv.state = dalloc<float>((size_t)B_ * cv.P * cv.cin);
    return cv;
  };
  int T = 2, C = m_dim_;
  size_t act = (size_t)B_ * T * C, xc = 0, col = 0, z = (size_t)B_ * 4 * m_dim_;
  auto note_conv = [&](const MConv& cv, int Tn) {
    xc = std::max(xc, (size_t)B_ * (cv.P + Tn) * cv.cin);
    col = std::max(col, (size_t)B_ * Tn * cv.k * cv.cin);
    act = std::max(act, (size_t)B_ * Tn * cv.cout);
  };
  bool elu = false;
  float alpha = 1.f;
  for (size_t i = 2; i < ops.size(); ++i) {
    const auto& o = ops[i];
    const std::string kind = o["op"].str();
    if (kind == "elu") {
      elu = true;
      alpha = (float)o["alpha"].num();
      continue;
    }
    MOp op{};
    op.pre_elu = elu;
    op.alpha = alpha;
    elu = false;
    if (kind == "conv") {
      op.kind = MOp::Conv;
      op.conv = mk_conv(o);
      if (op.conv.cin != C) throw std::runtime_error("pack: Mimi conv channel mismatch");
      note_conv(op.conv, T);
      C = op.conv.cout;
    } else if (kind == "convtr") {
      op.kind = MOp::ConvTr;
      MConvTr t;
      t.cin = o["cin"].i32();
      t.cout = o["cout"].i32();
      t.k = o["k"].i32();
      t.s = o["stride"].i32();
      t.w = Wf(o["w"].str(), (int64_t)t.cin * t.k * t.cout);
      t.b = Wf(o["b"].str(), t.cout);
      t.partial = dalloc<float>((size_t)B_ * (t.k - t.s) * t.cout);
      if (t.cin != C || t.k < 2 * t.s - 0 || t.k % t.s) throw std::runtime_error("pack: Mimi convtr shape");
      op.tr = t;
      z = std::max(z, (size_t)B_ * T * t.k * t.cout);
      act = std::max(act, (size_t)B_ * T * t.cin);
      T *= t.s;
      C = t.cout;
      act = std::max(act, (size_t)B_ * T * C);
    } else if (kind == "res") {
      op.kind = MOp::Res;
      const auto& blk = o["block"];
      std::vector<std::pair<bool, float>> pre;
      std::vector<MConv> convs;
      bool e2 = false;
      float a2 = 1.f;
      for (auto& s : blk.a) {
        if (s["op"].str() == "elu") {
          e2 = true;
          a2 = (float)s["alpha"].num();
        } else {
          convs.push_back(mk_conv(s));
          pre.push_back({e2, a2});
          e2 = false;
        }
      }
      if (convs.size() != 2 || convs[0].cin != C || convs[1].cout != C) throw std::runtime_error("pack: Mimi res");
      op.r1 = convs[0];
      op.r2 = convs[1];
      op.r1_elu = pre[0].first;
      op.r1_alpha = pre[0].second;
      op.r2_elu = pre[1].first;
      op.r2_alpha = pre[1].second;
      note_conv(op.r1, T);
      note_conv(op.r2, T);
    } else {
      throw std::runtime_error("pack: unknown Mimi op " + kind);
    }
    mops_.push_back(op);
  }
  if (C != 1 || T != c_.frame_size / 1) {
    if (!(C == 1 && T == c_.frame_size)) throw std::runtime_error("pack: Mimi output shape");
  }
  m_act_cap_ = act;
  m_xc_cap_ = std::max(xc, act);
  m_col_cap_ = std::max(col, act);
  m_z_cap_ = z;
  m_lat_ = dalloc<float>((size_t)B_ * m_dim_);
  m_z_ = dalloc<float>(m_z_cap_);
  const size_t tr_rows = (size_t)B_ * 2;
  m_x_ = dalloc<float>(tr_rows * md);
  m_h_ = dalloc<float>(tr_rows * md);
  m_qkv_ = dalloc<float>(tr_rows * 3 * md);
  m_att_ = dalloc<float>(tr_rows * md);
  m_tmp_ = dalloc<float>(tr_rows * md);
  m_ff_ = dalloc<float>(tr_rows * m_ffn_);
  m_xc_ = dalloc<float>(m_xc_cap_);
  m_col_ = dalloc<float>(m_col_cap_);
  m_a_ = dalloc<float>(m_act_cap_);
  m_b_ = dalloc<float>(m_act_cap_);
  m_c_ = dalloc<float>(m_act_cap_);
  m_pcm16_ = dalloc<int16_t>((size_t)B_ * c_.frame_size);
  m_frame_ = dalloc<int32_t>((size_t)B_ * c_.Kq);
  m_mask_ = dalloc<uint8_t>(B_);
}

bool EngineImpl::init(std::string* err) {
  try {
    B_ = opt_.max_rows;
    if (B_ < 1 || B_ > kyc::kMaxSlots) throw std::runtime_error("max_rows must be 1..64");
    CK(cudaSetDevice(opt_.device));
    std::string text;
    if (!read_file(opt_.pack_dir + "/config.json", &text)) throw std::runtime_error("pack: no config.json");
    const mj::Value cfg = mj::parse(text);
    load_config(cfg);
    if (!tok_.load(opt_.pack_dir + "/tokenizer.model", err)) return false;
    load_weights(err);
    const int dim = c_.dim, L = c_.L;
    emb_ = Wb("emb", (int64_t)c_.n_q * (c_.card + 1) * dim);
    c_.emb_rows = c_.card + 1;
    text_t1_ = Wb("text_t1");
    text_t2_ = Wb("text_t2");
    c_.text_rows = (int)(wmap_["text_t1"].numel / dim);
    if (c_.text_rows != c_.ids.card) throw std::runtime_error("pack: text embedding rows != token card");
    cond_sum_ = Wb("cond_sum", dim);
    out_norm_ = Wf("out_norm", dim);
    text_linear_ = Wb("text_linear", (int64_t)c_.Vt * dim);
    for (int i = 0; i < L; ++i) {
      const std::string p = "l" + std::to_string(i) + ".";
      LayerW w;
      w.norm1 = Wf(p + "norm1", dim);
      w.qkv = Wb(p + "qkv", (int64_t)3 * dim * dim);
      w.o = Wb(p + "o", (int64_t)dim * dim);
      w.lnx_w = Wf(p + "lnx_w", dim);
      w.lnx_b = Wf(p + "lnx_b", dim);
      w.cq = Wb(p + "cq", (int64_t)dim * dim);
      w.co = Wb(p + "co", (int64_t)dim * dim);
      w.norm2 = Wf(p + "norm2", dim);
      w.ffn_in = Wb(p + "ffn_in", (int64_t)2 * c_.hidden * dim);
      w.ffn_out = Wb(p + "ffn_out", (int64_t)c_.hidden * dim);
      lw_.push_back(w);
    }
    const int dd = c_.dep_dim, nw = c_.nw;
    dep_in_ = Wb("dep_in");
    if (wmap_["dep_in"].numel % ((int64_t)dd * dim)) throw std::runtime_error("pack: dep_in");
    dep_t1_ = Wb("dep_text_t1", (int64_t)c_.text_rows * dd);
    dep_t2_ = Wb("dep_text_t2", (int64_t)c_.text_rows * dd);
    dep_emb_ = Wb("dep_emb", (int64_t)(c_.dep_q - 1) * (c_.card + 1) * dd);
    dep_lin_ = Wb("dep_linears", (int64_t)c_.dep_q * c_.card * dd);
    for (int i = 0; i < c_.Ld; ++i) {
      const std::string p = "d" + std::to_string(i) + ".";
      DepLayerW w;
      w.norm1 = Wf(p + "norm1", dd);
      w.norm2 = Wf(p + "norm2", dd);
      w.qkv = Wb(p + "qkv", (int64_t)nw * 3 * dd * dd);
      w.o = Wb(p + "o", (int64_t)nw * dd * dd);
      w.ffn_in = Wb(p + "ffn_in", (int64_t)nw * 2 * c_.dep_hidden * dd);
      w.ffn_out = Wb(p + "ffn_out", (int64_t)nw * c_.dep_hidden * dd);
      dw_.push_back(w);
    }
    // voices
    for (auto& v : cfg["voices"].a) {
      SafeTensors vs;
      if (!vs.load(opt_.pack_dir + "/" + v["file"].str(), err)) throw std::runtime_error(*err);
      const TensorInfo* t = vs.find("cross_kv");
      if (!t || t->dtype != "BF16" || t->shape.size() != 5 || t->shape[0] != L || t->shape[2] != c_.H ||
          t->shape[4] != c_.D)
        throw std::runtime_error("pack: bad voice tensor in " + v["file"].str());
      bf16* d = dalloc<bf16>(t->numel());
      CK(cudaMemcpy(d, vs.ptr(*t), t->end - t->begin, cudaMemcpyHostToDevice));
      voice_kv_.push_back(d);
      voice_lc_.push_back((int)t->shape[3]);
      info_.voices.push_back(v["id"].str());
    }
    if (voice_kv_.empty()) throw std::runtime_error("pack: no voices");
    const std::string dv = cfg.str_or("default_voice", info_.voices[0]);
    for (size_t i = 0; i < info_.voices.size(); ++i)
      if (info_.voices[i] == dv) info_.default_voice = (int)i;
    info_.sample_rate = c_.sample_rate;
    info_.frame_size = c_.frame_size;

    // LM state
    const int B = B_;
    if (opt_.kv_pages > 0) {
      if (c_.ctx > kPpr * kyc::kKvPage) throw std::runtime_error("context exceeds 8 pages");
      // one extra page: the trash page every unallocated logical page points at (rows that do not advance this
      // step write there; nothing ever reads it)
      kv_layer_ = (size_t)(opt_.kv_pages + 1) * c_.H * kyc::kKvPage * c_.D;
      kc_ = dalloc<bf16>((size_t)L * kv_layer_);
      vc_ = dalloc<bf16>((size_t)L * kv_layer_);
      ptab_ = dalloc<int32_t>((size_t)B * kPpr);
      h_ptab_ = halloc<int32_t>((size_t)B * kPpr);
      for (int i = 0; i < B * kPpr; ++i) h_ptab_[i] = opt_.kv_pages;
      CK(cudaMemcpy(ptab_, h_ptab_, (size_t)B * kPpr * 4, cudaMemcpyHostToDevice));
      for (int pg = opt_.kv_pages - 1; pg >= 0; --pg) free_pages_.push_back(pg);
    } else {
      kv_layer_ = (size_t)B * c_.H * c_.ctx * c_.D;
      kc_ = dalloc<bf16>((size_t)L * kv_layer_);
      vc_ = dalloc<bf16>((size_t)L * kv_layer_);
    }
    dkc_ = dalloc<bf16>((size_t)c_.Ld * B * c_.Hd * c_.dep_q * c_.Dd);
    dvc_ = dalloc<bf16>((size_t)c_.Ld * B * c_.Hd * c_.dep_q * c_.Dd);
    tok_cache_ = dalloc<int32_t>((size_t)B * c_.Kq * c_.CT);
    offsets_ = dalloc<int32_t>(B);
    initial_ = dalloc<int32_t>(c_.Kq);
    delays_ = dalloc<int32_t>(c_.Kq);
    {
      std::vector<int32_t> init(c_.Kq, c_.card);
      init[0] = c_.Vt;  // text initial token = text_card (moshi LMModel._get_initial_token)
      CK(cudaMemcpy(initial_, init.data(), init.size() * 4, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(delays_, c_.delays.data(), c_.Kq * 4, cudaMemcpyHostToDevice));
      std::vector<int32_t> tc((size_t)B * c_.Kq * c_.CT, c_.ids.ungenerated);
      CK(cudaMemcpy(tok_cache_, tc.data(), tc.size() * 4, cudaMemcpyHostToDevice));
    }
    frame_ = dalloc<int32_t>((size_t)B * c_.Kq);
    text_raw_ = dalloc<int32_t>(B);
    text_tok_ = dalloc<int32_t>(B);
    audio_tok_ = dalloc<int32_t>((size_t)B * c_.dep_q);
    forced_ = dalloc<int32_t>((size_t)B * c_.dep_q);
    seeds_ = dalloc<uint64_t>(B);
    vptr_ = (const bf16**)dalloc<bf16*>(B);
    vlc_ = dalloc<int32_t>(B);
    {
      std::vector<const bf16*> vp(B, voice_kv_[info_.default_voice]);
      std::vector<int32_t> vl(B, voice_lc_[info_.default_voice]);
      CK(cudaMemcpy(vptr_, vp.data(), B * sizeof(void*), cudaMemcpyHostToDevice));
      CK(cudaMemcpy(vlc_, vl.data(), B * 4, cudaMemcpyHostToDevice));
    }
    adv_mask_ = dalloc<uint8_t>(B);
    cross_ws_ = dalloc<float>((size_t)B * c_.H * 8 * (c_.D + 2));
    rowmap_ = dalloc<int32_t>(B);
    h_rowmap_ = halloc<int32_t>(B);
    x_ = dalloc<bf16>((size_t)B * dim);
    h_ = dalloc<bf16>((size_t)B * dim);
    qkv_ = dalloc<bf16>((size_t)B * 3 * dim);
    q_ = dalloc<bf16>((size_t)B * dim);
    att_ = dalloc<bf16>((size_t)B * dim);
    ff_ = dalloc<bf16>((size_t)B * 2 * c_.hidden);
    mid_ = dalloc<bf16>((size_t)B * c_.hidden);
    xout_ = dalloc<bf16>((size_t)B * dim);
    tlog_ = dalloc<bf16>((size_t)B * c_.Vt);
    dh_ = dalloc<bf16>((size_t)B * dd);
    dhn_ = dalloc<bf16>((size_t)B * dd);
    dqkv_ = dalloc<bf16>((size_t)B * 3 * dd);
    datt_ = dalloc<bf16>((size_t)B * dd);
    dff_ = dalloc<bf16>((size_t)B * 2 * c_.dep_hidden);
    dmid_ = dalloc<bf16>((size_t)B * c_.dep_hidden);
    alog_ = dalloc<bf16>((size_t)(opt_.keep_logits ? c_.dep_q : 1) * B * c_.card);

    build_mimi(cfg["mimi_ops"]);

    h_text_raw_ = halloc<int32_t>(B);
    h_text_tok_ = halloc<int32_t>(B);
    h_adv_mask_ = halloc<uint8_t>(B);
    h_mmask_ = halloc<uint8_t>(B);
    h_pcm16_ = halloc<int16_t>((size_t)B * c_.frame_size);

    CK(cudaStreamCreateWithFlags(&s_, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&sm_, cudaStreamNonBlocking));
    CK(cudaEventCreate(&ev_text_));
    CK(cudaEventCreate(&ev_m0_));
    CK(cudaEventCreate(&ev_fd0_));
    CK(cudaEventCreate(&ev_fd1_));
    CK(cudaEventCreateWithFlags(&ev_post_, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_mimi_, cudaEventDisableTiming));
    // One cuBLAS handle + workspace per stream: graphs bake in the workspace, and the LM and Mimi graphs replay
    // concurrently (initial DECISIONS 12: a shared split-K workspace corrupted the text head).
    const size_t ws = 32u << 20;
    CK(cudaMalloc(&ws_, ws));
    CK(cudaMalloc(&ws_m_, ws));
    allocs_.push_back(ws_);
    allocs_.push_back(ws_m_);
    dev_bytes_ += 2 * ws;
    CB(cublasCreate(&blas_));
    CB(cublasSetStream(blas_, s_));
    CB(cublasSetWorkspace(blas_, ws_, ws));
    CB(cublasCreate(&blas_m_));
    CB(cublasSetStream(blas_m_, sm_));
    CB(cublasSetWorkspace(blas_m_, ws_m_, ws));
    CB(cublasSetMathMode(blas_m_, CUBLAS_PEDANTIC_MATH));

    buckets_.init(opt_.buckets, B);
    if (const char* f = std::getenv("KYUTAI_FAULT_AFTER_STEPS"); f && *f) fault_after_steps_ = std::atol(f);
    for (int s = 0; s < B; ++s) free_.insert(s);
    CK(cudaDeviceSynchronize());
    if (opt_.graphs) capture_all();
    info_.device_bytes = dev_bytes_;
    return true;
  } catch (const std::exception& e) {
    *err = e.what();
    return false;
  }
}

// =================================================================================================== programs
void EngineImpl::prog_main(int b, cudaStream_t s, const int32_t* rmap) {
  const int dim = c_.dim, H = c_.H, D = c_.D, cap = c_.ctx;
  kyc::EmbedArgs ea{offsets_, tok_cache_, initial_, delays_, c_.Kq, c_.CT, c_.n_q, dim, emb_, c_.emb_rows,
                    text_t1_, text_t2_, c_.text_rows, cond_sum_, rmap};
  kyc::embed(ea, b, x_, s);
  const size_t lkv = kv_layer_;
  const int32_t* pt = opt_.kv_pages > 0 ? ptab_ : nullptr;
  for (int l = 0; l < c_.L; ++l) {
    const LayerW& w = lw_[l];
    kyc::rmsnorm(x_, w.norm1, c_.rms_eps, h_, b, dim, s);
    lin(h_, dim, b, dim, w.qkv, 3 * dim, qkv_, 3 * dim, 0.f, s);
    kyc::qkv_rope_store(qkv_, offsets_, H, D, c_.rope, cap, q_, kc_ + l * lkv, vc_ + l * lkv, b, s, pt, kPpr, rmap);
    kyc::attn_ring(q_, kc_ + l * lkv, vc_ + l * lkv, offsets_, H, D, cap, att_, b, s, pt, kPpr, rmap);
    lin(att_, dim, b, dim, w.o, dim, x_, dim, 1.f, s);
    kyc::layernorm_bf16(x_, w.lnx_w, w.lnx_b, c_.ln_eps, h_, b, dim, s);
    lin(h_, dim, b, dim, w.cq, dim, q_, dim, 0.f, s);
    kyc::attn_cross(q_, vptr_, vlc_, l, H, D, att_, b, s, opt_.cross_splitk ? cross_ws_ : nullptr, rmap);
    lin(att_, dim, b, dim, w.co, dim, x_, dim, 1.f, s);
    kyc::rmsnorm(x_, w.norm2, c_.rms_eps, h_, b, dim, s);
    lin(h_, dim, b, dim, w.ffn_in, 2 * c_.hidden, ff_, 2 * c_.hidden, 0.f, s);
    kyc::silu_mul(ff_, c_.hidden, mid_, b, s);
    lin(mid_, c_.hidden, b, c_.hidden, w.ffn_out, dim, x_, dim, 1.f, s);
  }
  kyc::rmsnorm(x_, out_norm_, c_.rms_eps, xout_, b, dim, s);
  lin(xout_, dim, b, dim, text_linear_, c_.Vt, tlog_, c_.Vt, 0.f, s);
  kyc::sample_topk(tlog_, c_.Vt, c_.Vt, c_.text_topk, c_.temp, seeds_, offsets_, 0, nullptr, 0, text_raw_, 1, b, s,
                   rmap);
}

void EngineImpl::prog_depth(int b, int n_cb, const int32_t* forced, cudaStream_t s) {
  const int dim = c_.dim, dd = c_.dep_dim, dh = c_.dep_hidden, Hd = c_.Hd, Dd = c_.Dd;
  const size_t lkv = (size_t)B_ * Hd * c_.dep_q * Dd;
  for (int k = 0; k < n_cb; ++k) {
    const int si = c_.sched[k];
    lin(xout_, dim, b, dim, dep_in_ + (size_t)si * dd * dim, dd, dh_, dd, 0.f, s);
    if (k == 0)
      kyc::dep_embed_add(dh_, text_tok_, 1, dep_t1_, dep_t2_, c_.text_rows, nullptr, dd, b, s);
    else
      kyc::dep_embed_add(dh_, audio_tok_ + (k - 1), c_.dep_q, nullptr, nullptr, c_.text_rows,
                         dep_emb_ + (size_t)(k - 1) * (c_.card + 1) * dd, dd, b, s);
    for (int l = 0; l < c_.Ld; ++l) {
      const DepLayerW& w = dw_[l];
      kyc::rmsnorm(dh_, w.norm1, c_.rms_eps, dhn_, b, dd, s);
      lin(dhn_, dd, b, dd, w.qkv + (size_t)si * 3 * dd * dd, 3 * dd, dqkv_, 3 * dd, 0.f, s);
      kyc::dep_qkv_attn(dqkv_, Hd, Dd, k, c_.dep_q, dkc_ + l * lkv, dvc_ + l * lkv, datt_, b, s);
      lin(datt_, dd, b, dd, w.o + (size_t)si * dd * dd, dd, dh_, dd, 1.f, s);
      kyc::rmsnorm(dh_, w.norm2, c_.rms_eps, dhn_, b, dd, s);
      lin(dhn_, dd, b, dd, w.ffn_in + (size_t)si * 2 * dh * dd, 2 * dh, dff_, 2 * dh, 0.f, s);
      kyc::silu_mul(dff_, dh, dmid_, b, s);
      lin(dmid_, dh, b, dh, w.ffn_out + (size_t)si * dh * dd, dd, dh_, dd, 1.f, s);
    }
    bf16* lg = alog_ + (opt_.keep_logits ? (size_t)k * B_ * c_.card : 0);
    lin(dh_, dd, b, dd, dep_lin_ + (size_t)k * c_.card * dd, c_.card, lg, c_.card, 0.f, s);
    kyc::sample_topk(lg, c_.card, c_.card, c_.audio_topk, c_.temp, seeds_, offsets_, 1 + k,
                     forced ? forced + k : nullptr, c_.dep_q, audio_tok_ + k, c_.dep_q, b, s);
  }
  if (n_cb < c_.dep_q) kyc::fill_tail(audio_tok_, c_.dep_q, n_cb, c_.ids.zero, b, s);
}

void EngineImpl::prog_post(int b, bool use_depth, bool lead, cudaStream_t s, const int32_t* rmap) {
  kyc::PostArgs pa{offsets_,    tok_cache_,     frame_,          text_tok_,    audio_tok_,
                   delays_,     c_.Kq,          c_.CT,           c_.dep_q,     c_.max_delay,
                   c_.delay_steps, c_.ids.zero, c_.ids.ungenerated, use_depth ? 1 : 0, lead ? adv_mask_ : nullptr,
                   rmap};
  kyc::post(pa, b, s);
}

void EngineImpl::prog_mimi(int b, cudaStream_t s) {
  cublasHandle_t hb = blas_m_;
  const int md = m_dim_, mH = m_heads_, mD = m_dim_ / m_heads_;
  // quantizer -> latent [b][512] -> upsample (depthwise ConvTranspose, stride 2) -> [b][2][512]
  kyc::mimi_latent(m_frame_, c_.Kq, 1, q_table_, q_bias_, c_.mimi_cb, c_.card, md, m_lat_, b, s);
  gemm_f32_nn(hb, m_lat_, b, md, up_w_, 4 * md, m_z_);
  kyc::convtr_ola(m_z_, nullptr, 1, 4, 2, md, up_partial_, m_mask_, m_x_, b, s);
  // transformer, T = 2 tokens per row
  const int T = 2, n = b * T;
  for (int l = 0; l < m_layers_; ++l) {
    const MLayer& w = ml_[l];
    kyc::layernorm_f32(m_x_, w.ln1_w, w.ln1_b, m_eps_, m_h_, n, md, s);
    gemm_f32(hb, m_h_, n, md, w.qkv, 3 * md, m_qkv_, 0.f);
    kyc::mimi_attn(m_qkv_, moff_, m_mask_, T, mH, mD, m_rope_, m_cap_, w.kc, w.vc, m_att_, b, s);
    gemm_f32(hb, m_att_, n, md, w.o, md, m_tmp_, 0.f);
    kyc::scale_residual(m_x_, m_tmp_, w.ls1, (size_t)n * md, md, s);
    kyc::layernorm_f32(m_x_, w.ln2_w, w.ln2_b, m_eps_, m_h_, n, md, s);
    gemm_f32(hb, m_h_, n, md, w.fc1, m_ffn_, m_ff_, 0.f);
    kyc::gelu_erf(m_ff_, (size_t)n * m_ffn_, s);
    gemm_f32(hb, m_ff_, n, m_ffn_, w.fc2, md, m_tmp_, 0.f);
    kyc::scale_residual(m_x_, m_tmp_, w.ls2, (size_t)n * md, md, s);
  }
  kyc::mimi_advance(moff_, m_mask_, b, s);
  // SEANet decoder, channel-last [b][T][C]
  float* cur = m_x_;
  float* bufs[3] = {m_a_, m_b_, m_c_};
  auto other = [&](const float* a, const float* bb) {
    for (float* p : bufs)
      if (p != a && p != bb) return p;
    return bufs[0];
  };
  int t = T;
  auto conv = [&](const MConv& cv, bool elu, float alpha, const float* in, const float* res, float* out) {
    kyc::conv_prep(in, cv.state, cv.P, t, cv.cin, elu ? 1 : 0, alpha, m_xc_, b, s);
    const float* A = m_xc_;
    if (cv.k > 1) {
      kyc::im2col(m_xc_, cv.P, t, cv.cin, cv.k, cv.dil, m_col_, b, s);
      A = m_col_;
    }
    kyc::bias_init(out, cv.b, res, (size_t)b * t * cv.cout, cv.cout, s);
    gemm_f32(hb, A, b * t, cv.k * cv.cin, cv.w, cv.cout, out, 1.f);
    kyc::conv_state(m_xc_, cv.P, t, cv.cin, m_mask_, cv.state, b, s);
  };
  for (const MOp& op : mops_) {
    if (op.kind == MOp::Conv) {
      float* out = other(cur, nullptr);
      conv(op.conv, op.pre_elu, op.alpha, cur, nullptr, out);
      cur = out;
    } else if (op.kind == MOp::ConvTr) {
      const MConvTr& tr = op.tr;
      const float* in = cur;
      if (op.pre_elu) {
        float* e = other(cur, nullptr);
        kyc::elu_copy(cur, e, (size_t)b * t * tr.cin, op.alpha, s);
        in = e;
      }
      gemm_f32_nn(hb, in, b * t, tr.cin, tr.w, tr.k * tr.cout, m_z_);
      float* out = other(in, nullptr);
      kyc::convtr_ola(m_z_, tr.b, t, tr.k, tr.s, tr.cout, tr.partial, m_mask_, out, b, s);
      t *= tr.s;
      cur = out;
    } else {
      float* y1 = other(cur, nullptr);
      conv(op.r1, op.r1_elu, op.r1_alpha, cur, nullptr, y1);
      float* y2 = other(cur, y1);
      conv(op.r2, op.r2_elu, op.r2_alpha, y1, cur, y2);
      cur = y2;
    }
  }
  kyc::pcm_to_s16(cur, m_pcm16_, (size_t)b * c_.frame_size, s);
  if (cur != m_c_) CK(cudaMemcpyAsync(m_c_, cur, (size_t)b * c_.frame_size * 4, cudaMemcpyDeviceToDevice, s));
}

void EngineImpl::run(const std::string& key, cudaStream_t s, const std::function<void()>& eager) {
  if (captured_) {
    auto it = graphs_.find(key);
    if (it == graphs_.end()) throw std::runtime_error("graph not captured: " + key);
    CK(cudaGraphLaunch(it->second, s));
  } else {
    eager();
  }
}

void EngineImpl::capture_all() {
  const auto t0 = Clock::now();
  struct Spec {
    std::string key;
    cudaStream_t s;
    std::function<void()> fn;
  };
  std::vector<Spec> specs;
  for (int b : buckets_.list()) {
    const std::string bs = std::to_string(b);
    specs.push_back({"main" + bs, s_, [this, b] { prog_main(b, s_); }});
    specs.push_back({"depth" + bs, s_, [this, b] { prog_depth(b, c_.dep_q, nullptr, s_); }});
    specs.push_back({"depth1_" + bs, s_, [this, b] { prog_depth(b, 1, nullptr, s_); }});
    specs.push_back({"post1_" + bs, s_, [this, b] { prog_post(b, true, false, s_); }});
    specs.push_back({"post0_" + bs, s_, [this, b] { prog_post(b, false, false, s_); }});
    specs.push_back({"postL" + bs, s_, [this, b] { prog_post(b, false, true, s_); }});
    specs.push_back({"postM" + bs, s_, [this, b] { prog_post(b, true, true, s_); }});
    specs.push_back({"mimi" + bs, sm_, [this, b] { prog_mimi(b, sm_); }});
  }
  // lead-only steps over exactly n new rows (gathered through the row map; no padding rows)
  for (int n = 1; n <= std::min(kLeadMax, B_); ++n) {
    const std::string ns = std::to_string(n);
    specs.push_back({"leadM" + ns, s_, [this, n] { prog_main(n, s_, rowmap_); }});
    specs.push_back({"leadP" + ns, s_, [this, n] { prog_post(n, false, false, s_, rowmap_); }});
  }
  // warm-up: cuBLAS heuristics / lazy module loading before capture
  for (auto& sp : specs) sp.fn();
  CK(cudaDeviceSynchronize());
  for (auto& sp : specs) {
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(sp.s, cudaStreamCaptureModeThreadLocal));
    sp.fn();
    CK(cudaStreamEndCapture(sp.s, &g));
    cudaGraphExec_t ge;
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphDestroy(g));
    graphs_[sp.key] = ge;
  }
  CK(cudaDeviceSynchronize());
  // reset every row's state after the warm-up
  {
    std::vector<int32_t> tc((size_t)B_ * c_.Kq * c_.CT, c_.ids.ungenerated);
    CK(cudaMemcpy(tok_cache_, tc.data(), tc.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(offsets_, 0, B_ * 4));
    CK(cudaMemset(moff_, 0, B_ * 4));
  }
  captured_ = true;
  capture_s_ = std::chrono::duration<double>(Clock::now() - t0).count();
}

// =================================================================================================== API
uint64_t EngineImpl::submit(const SubmitParams& p, std::shared_ptr<RequestSink> sink, std::string* err, int* code) {
  *code = 0;
  if (p.text.empty() || p.text.find_first_not_of(" \t\r\n") == std::string::npos) {
    *err = "input must be nonempty text";
    *code = 400;
    return 0;
  }
  const int voice = p.voice < 0 ? info_.default_voice : p.voice;
  if (voice >= (int)voice_kv_.size()) {
    *err = "unknown voice";
    *code = 400;
    return 0;
  }
  std::vector<Entry> entries;
  try {
    entries = script_to_entries(tok_, c_.ids, c_.frame_rate, {p.text}, c_.multi_speaker, c_.padding_between);
  } catch (const std::exception& e) {
    *err = std::string("text: ") + e.what();
    *code = 400;
    return 0;
  }
  if (entries.empty()) {
    *err = "input has no words";
    *code = 400;
    return 0;
  }
  std::lock_guard<std::mutex> lk(mu_);
  if (stop_) {
    *err = device_lost_ ? "device lost" : "engine is stopping";
    *code = device_lost_ ? 505 : 503;
    return 0;
  }
  if ((int)pending_.size() >= opt_.max_queue) {
    ++st_rejected_;
    *err = "queue full";
    *code = 429;
    return 0;
  }
  const uint64_t rid = next_rid_++;
  const uint64_t seed = p.has_seed ? p.seed : seed_rng_();
  pending_.push_back(Pending{rid, std::move(entries), std::move(sink), seed, voice, now_s()});
  cv_.notify_one();
  return rid;
}

void EngineImpl::cancel(uint64_t rid) {
  std::lock_guard<std::mutex> lk(mu_);
  cancel_req_.push_back(rid);
  cv_.notify_one();
}

void EngineImpl::start() {
  std::lock_guard<std::mutex> lk(mu_);
  if (started_) return;
  started_ = true;
  thread_ = std::thread([this] { loop(); });
}

void EngineImpl::stop() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
    cv_.notify_one();
  }
  // Always join: after a device loss the thread has already left its loop (stop_ set by the thread itself), and a
  // joinable std::thread destroyed without join() terminates the process.
  if (thread_.joinable() && thread_.get_id() != std::this_thread::get_id()) thread_.join();
}

std::string EngineImpl::stats_json() const {
  std::ostringstream o;
  std::lock_guard<std::mutex> lk(mu_);
  o << "{\"steps\":" << st_steps_ << ",\"lead_only_steps\":" << st_lead_steps_ << ",\"row_steps\":" << st_row_steps_
    << ",\"completed\":" << st_done_ << ",\"failed\":" << st_failed_ << ",\"cancelled\":" << st_cancelled_
    << ",\"rejected\":" << st_rejected_ << ",\"active\":" << rows_.size() << ",\"queued\":" << pending_.size()
    << ",\"capture_s\":" << capture_s_ << ",\"device_bytes\":" << dev_bytes_ << ",\"kv_pages\":" << opt_.kv_pages
    << ",\"kv_pages_free\":" << free_pages_.size() << ",\"paused_row_steps\":" << st_paused_row_steps_
    << ",\"kv_evictions\":" << st_kv_evictions_ << ",\"lead_block\":{\"buffer\":" << st_lead_block_buf_
    << ",\"no_pcm\":" << st_lead_block_nopcm_ << ",\"rtf\":" << st_lead_block_rtf_ << ",\"max_k\":" << st_lead_block_k_
    << "},\"lead_rowmap_steps\":" << st_lead_rowmap_steps_ << ",\"t_full_ms\":" << t_full_ * 1e3 << ",\"t_lead_ms\":" << t_lead_ * 1e3 << ",\"buckets\":{";
  bool first = true;
  for (auto& [b, n] : st_bucket_) {
    o << (first ? "" : ",") << "\"" << b << "\":" << n;
    first = false;
  }
  o << "}}";
  return o.str();
}

std::string EngineImpl::entries_json(const std::string& text) const {
  auto es = script_to_entries(tok_, c_.ids, c_.frame_rate, {text}, c_.multi_speaker, c_.padding_between);
  std::ostringstream o;
  o << "[";
  for (size_t i = 0; i < es.size(); ++i) {
    o << (i ? ", " : "") << "[[";
    for (size_t j = 0; j < es[i].tokens.size(); ++j) o << (j ? ", " : "") << es[i].tokens[j];
    o << "], " << mj::quote(es[i].text) << ", " << es[i].padding << "]";
  }
  o << "]";
  return o.str();
}

// =================================================================================================== engine thread
void EngineImpl::loop() {
  for (;;) {
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_.wait(lk, [&] { return stop_ || !pending_.empty() || !rows_.empty() || !cancel_req_.empty(); });
      if (stop_) break;
    }
    try {
      while (step()) {
        std::lock_guard<std::mutex> lk(mu_);
        if (stop_) break;
      }
    } catch (const std::exception& e) {
      // Sticky CUDA errors cannot be recovered in-process: fail every row and stop serving (the supervisor
      // restarts the process). Other errors fail the in-flight rows and keep serving.
      fprintf(stderr, "kyutai engine: step failed: %s\n", e.what());
      std::vector<std::unique_ptr<Row>> rows;
      {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& [s, r] : rows_) rows.push_back(std::move(r));
        rows_.clear();
        for (int s = 0; s < B_; ++s) free_.insert(s);
      }
      pend_.valid = false;
      pend_.rows.clear();
      for (auto& [r, st, msg] : deferred_) rows.push_back(std::move(r));
      deferred_.clear();
      retired_.clear();
      done_now_.clear();
      const cudaError_t sticky = cudaDeviceSynchronize();
      // Paged K/V: the failed rows' pages go back to the pool (their slots are reset on the next admission).
      if (opt_.kv_pages > 0) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& r : rows)
          for (int lp = 0; lp < kPpr; ++lp)
            if (r->pages[lp] >= 0) free_pages_.push_back(r->pages[lp]), r->pages[lp] = -1;
        for (int i = 0; i < B_ * kPpr; ++i) h_ptab_[i] = opt_.kv_pages;
        ptab_dirty_ = true;
      }
      if (sticky != cudaSuccess) {
        // A sticky CUDA error cannot be recovered in-process: report the device as lost (the server marks itself
        // unhealthy, drains and exits for the supervisor to restart it) and stop serving.
        for (auto& r : rows) emit_done(r.get(), 505, std::string("device lost: ") + cudaGetErrorString(sticky));
        std::lock_guard<std::mutex> lk(mu_);
        device_lost_ = true;
        stop_ = true;
        break;
      }
      for (auto& r : rows) emit_done(r.get(), 500, std::string("engine error: ") + e.what());
    }
  }
  // stopping: fail queued and active requests
  std::deque<Pending> pend;
  std::vector<std::unique_ptr<Row>> rows;
  {
    std::lock_guard<std::mutex> lk(mu_);
    pend.swap(pending_);
    for (auto& [s, r] : rows_) rows.push_back(std::move(r));
    rows_.clear();
  }
  const int st = device_lost_ ? 505 : 503;
  for (auto& p : pend) p.sink->on_done(st, device_lost_ ? "device lost" : "engine stopped", 0, "{}");
  for (auto& r : rows) emit_done(r.get(), st, device_lost_ ? "device lost" : "engine stopped");
  cudaStreamSynchronize(s_);
  cudaStreamSynchronize(sm_);
}

void EngineImpl::emit_done(Row* r, int status, const std::string& msg) {
  if (status == 0) ++st_done_;
  else if (msg == "cancelled") ++st_cancelled_;
  else ++st_failed_;
  std::ostringstream o;
  o << "{\"steps\":" << r->n << ",\"frames\":" << r->frames << ",\"seed\":" << r->seed
    << ",\"queue_ms\":" << (r->t_admit - r->t_submit) * 1e3
    << ",\"first_audio_ms\":" << (r->t_first_pcm > 0 ? (r->t_first_pcm - r->t_submit) * 1e3 : -1.0)
    << ",\"words\":" << r->fsm.words << "}";
  try {
    r->sink->on_done(status, msg, r->frames * c_.frame_size, o.str());
  } catch (...) {
  }
}

void EngineImpl::admit_locked() {
  kyc::RowResetArgs ra{};
  kyc::ZeroArgs za{};
  int admitted = 0;
  while (!pending_.empty() && !free_.empty()) {
    if (opt_.kv_pages > 0 && (int)free_pages_.size() < (admitted + 1) * opt_.kv_admit_pages) break;
    ++admitted;
    Pending p = std::move(pending_.front());
    pending_.pop_front();
    const int slot = *free_.begin();
    free_.erase(free_.begin());
    auto r = std::make_unique<Row>();
    r->rid = p.rid;
    r->slot = slot;
    r->fsm = c_.machine.new_state(std::move(p.entries));
    r->sink = std::move(p.sink);
    r->seed = p.seed;
    r->voice = p.voice;
    r->t_submit = p.t_submit;
    r->t_admit = now_s();
    ra.slot[ra.n] = slot;
    ra.seed[ra.n] = p.seed;
    ra.vptr[ra.n] = voice_kv_[p.voice];
    ra.vlc[ra.n] = voice_lc_[p.voice];
    ++ra.n;
    za.slot[za.n_slots++] = slot;
    rows_[slot] = std::move(r);
  }
  if (ra.n == 0) return;
  kyc::reset_rows(ra, offsets_, tok_cache_, c_.Kq * c_.CT, c_.ids.ungenerated, seeds_, vptr_, vlc_, s_);
  // Mimi state of the new slots (on the Mimi stream: after the previous decode, before the next)
  auto add = [&](void* base, int64_t per) {
    za.base[za.n_bufs] = (float*)base;
    za.per_slot[za.n_bufs] = per;
    ++za.n_bufs;
  };
  add(up_partial_, 2 * m_dim_);
  add(moff_, 1);
  for (const MOp& op : mops_) {
    if (op.kind == MOp::Conv && op.conv.P) add(op.conv.state, (int64_t)op.conv.P * op.conv.cin);
    if (op.kind == MOp::ConvTr) add(op.tr.partial, (int64_t)(op.tr.k - op.tr.s) * op.tr.cout);
    if (op.kind == MOp::Res) {
      if (op.r1.P) add(op.r1.state, (int64_t)op.r1.P * op.r1.cin);
      if (op.r2.P) add(op.r2.state, (int64_t)op.r2.P * op.r2.cin);
    }
    if (za.n_bufs > 30) throw std::runtime_error("too many Mimi state buffers");
  }
  kyc::zero_multi(za, sm_);
}

void EngineImpl::finish(Row* r, int status, const std::string& msg) {
  // caller holds mu_; the row leaves rows_ and its slot is free for the next admission. Its K/V pages go back to the
  // pool: every later use of them is enqueued after this row's last step on the same stream.
  if (opt_.kv_pages > 0) {
    for (int lp = 0; lp < kPpr; ++lp) {
      if (r->pages[lp] >= 0) free_pages_.push_back(r->pages[lp]);
      r->pages[lp] = -1;
      h_ptab_[r->slot * kPpr + lp] = opt_.kv_pages;
    }
    ptab_dirty_ = true;
  }
  std::unique_ptr<Row> owned = std::move(rows_[r->slot]);
  rows_.erase(r->slot);
  free_.insert(owned->slot);
  bool in_flight = false;
  if (pend_.valid)
    for (auto& [pr, s] : pend_.rows)
      if (pr == r) in_flight = true;
  if (in_flight) {
    deferred_.emplace_back(std::move(owned), status, msg);
    return;
  }
  retired_.push_back(std::move(owned));
  done_now_.emplace_back(retired_.back().get(), status, msg);  // emitted outside the lock by step()
}

void EngineImpl::deliver_pending() {
  if (pend_.valid) {
    CK(cudaEventSynchronize(ev_mimi_));
    const double t = now_s();
    for (auto& [r, slot] : pend_.rows) {
      if (r->cancelled) continue;
      if (r->frames == 0) r->t_first_pcm = t;
      const int64_t begin = r->frames * c_.frame_size;
      r->frames += 1;
      bool ok = false;
      try {
        ok = r->sink->on_audio(h_pcm16_ + (size_t)slot * c_.frame_size, c_.frame_size, begin);
      } catch (...) {
      }
      if (!ok) r->cancelled = true;
    }
    pend_.valid = false;
    pend_.rows.clear();
  }
  auto deferred = std::move(deferred_);
  deferred_.clear();
  for (auto& [r, status, msg] : deferred) emit_done(r.get(), status, msg);
}

bool EngineImpl::step() {
  std::vector<Row*> rows;
  {
    std::lock_guard<std::mutex> lk(mu_);
    for (uint64_t rid : cancel_req_) {
      for (auto& [s, r] : rows_)
        if (r->rid == rid) r->cancelled = true;
      for (auto it = pending_.begin(); it != pending_.end(); ++it)
        if (it->rid == rid) {
          Row tmp;
          tmp.sink = it->sink;
          tmp.t_submit = it->t_submit;
          tmp.t_admit = now_s();
          tmp.seed = it->seed;
          pending_.erase(it);
          emit_cancelled_pending_.push_back(std::move(tmp));
          break;
        }
    }
    cancel_req_.clear();
    std::vector<Row*> fin;
    for (auto& [s, r] : rows_)
      if (r->cancelled) fin.push_back(r.get());
    for (Row* r : fin) finish(r, 499, "cancelled");
    admit_locked();
    fin.clear();
    for (auto& [s, r] : rows_) {
      const FsmState& f = r->fsm;
      if (f.end_step >= 0 && r->n >= f.end_step + c_.delay_steps + c_.final_padding) fin.push_back(r.get());
      else if (r->n >= opt_.max_steps) fin.push_back(r.get());
    }
    for (Row* r : fin) {
      if (r->fsm.end_step >= 0 && r->n >= r->fsm.end_step + c_.delay_steps + c_.final_padding) finish(r, 0, "");
      else finish(r, 500, "max_steps");
    }
    for (auto& [s, r] : rows_) rows.push_back(r.get());
    if (opt_.kv_pages > 0 && !rows.empty()) {
      // Each row writes ring slot n % ctx this step: make sure its logical page has a physical page.
      int waiting = 0;
      for (Row* r : rows) {
        const int lp = (r->n % c_.ctx) >> kyc::kKvPageShift;
        r->paused = false;
        if (r->pages[lp] < 0) {
          if (free_pages_.empty()) {
            r->paused = true;
            ++waiting;
            continue;
          }
          r->pages[lp] = free_pages_.back();
          free_pages_.pop_back();
          h_ptab_[r->slot * kPpr + lp] = r->pages[lp];
          ptab_dirty_ = true;
        }
      }
      if (waiting == (int)rows.size()) {
        // Every row waits for a page (pool too small for these lengths): fail the newest row to free its pages.
        Row* victim = rows[0];
        for (Row* r : rows)
          if (r->t_admit > victim->t_admit) victim = r;
        ++st_kv_evictions_;
        finish(victim, 507, "kv cache pool exhausted");
        rows.erase(std::find(rows.begin(), rows.end(), victim));
      }
    }
  }
  for (auto& tmp : emit_cancelled_pending_) emit_done(&tmp, 499, "cancelled");
  emit_cancelled_pending_.clear();
  for (auto& [r, status, msg] : done_now_) emit_done(r, status, msg);
  done_now_.clear();
  retired_.clear();
  if (rows.empty()) {
    deliver_pending();
    return false;
  }
  const double t_start = now_s();
  const int top = rows.back()->slot + 1;
  const int b = buckets_.bucket_for(top);
  const std::string bs = std::to_string(b);
  // Lead policy (initial P1): while some rows are still in their text lead and every playing row has enough audio
  // buffered at the client, run backbone-only steps that advance only the lead rows.
  std::vector<Row*> lead_rows;
  for (Row* r : rows)
    if (r->n < c_.delay_steps) lead_rows.push_back(r);
  bool lead_only = false;
  // Latency mode: for small batches, run a new request's lead steps back to back (only the new rows, through the
  // row map) as long as every playing row keeps lead_slack_s of buffered audio after the pause.
  const bool latency = opt_.lead_latency && (int)rows.size() <= opt_.lead_latency_max_rows;
  const int max_k = latency ? opt_.lead_latency_max_k : opt_.lead_max_k;
  if (opt_.lead_policy && !lead_rows.empty() && lead_rows.size() < rows.size() && lead_run_ < max_k) {
    lead_only = true;
    const double pause = latency ? (lead_run_ + 1) * std::max(t_lead_, 0.0) : 0.0;
    for (Row* r : rows) {
      if (r->n < c_.delay_steps) continue;
      const double buffered = r->frames * (1.0 / c_.frame_rate) - (t_start - r->t_first_pcm);
      if (!(r->frames > 0 && buffered - pause >= opt_.lead_slack_s)) {
        lead_only = false;
        ++(r->frames > 0 ? st_lead_block_buf_ : st_lead_block_nopcm_);
        break;
      }
    }
    if (lead_only && !latency && t_full_ > 0 && t_lead_ > 0) {
      const double proj = (t_full_ + (lead_run_ + 1) * t_lead_) * c_.frame_rate;
      lead_only = proj <= opt_.lead_rtf_cap;
      if (!lead_only) ++st_lead_block_rtf_;
    }
  } else if (!lead_rows.empty() && lead_rows.size() < rows.size()) {
    ++st_lead_block_k_;
  }
  lead_run_ = lead_only ? lead_run_ + 1 : 0;
  bool any_paused = false;
  for (Row* r : rows) any_paused |= r->paused;

  if (ptab_dirty_) {
    CK(cudaMemcpyAsync(ptab_, h_ptab_, (size_t)B_ * kPpr * 4, cudaMemcpyHostToDevice, s_));
    ptab_dirty_ = false;
  }
  if (lead_only && opt_.lead_rowmap) {
    std::vector<Row*> lr;
    for (Row* r : lead_rows)
      if (!r->paused) lr.push_back(r);
    if (!lr.empty() && (int)lr.size() <= std::min(kLeadMax, B_)) return lead_step_rowmap(lr);
  }
  CK(cudaEventRecord(ev_m0_, s_));
  run("main" + bs, s_, [&] { prog_main(b, s_); });
  CK(cudaMemcpyAsync(h_text_raw_, text_raw_, b * 4, cudaMemcpyDeviceToHost, s_));
  CK(cudaEventRecord(ev_text_, s_));
  deliver_pending();  // the previous step's Mimi decode ran on its stream concurrently with this main pass
  CK(cudaEventSynchronize(ev_text_));
  float main_ms = 0.f;
  CK(cudaEventElapsedTime(&main_ms, ev_m0_, ev_text_));
  if (full_timing_pending_) {  // the previous full step: its main + depformer + bookkeeping on the GPU
    float d_ms = 0.f;
    CK(cudaEventElapsedTime(&d_ms, ev_fd0_, ev_fd1_));
    const double t = (last_full_main_ms_ + d_ms) * 1e-3;
    t_full_ = t_full_ < 0 ? t : 0.8 * t_full_ + 0.2 * t;
    full_timing_pending_ = false;
  }
  for (int i = 0; i < b; ++i) h_text_tok_[i] = c_.ids.pad;
  for (Row* r : rows) {
    if (lead_only && r->n >= c_.delay_steps) continue;
    if (r->paused) continue;
    h_text_tok_[r->slot] = c_.machine.process(r->n, r->fsm, h_text_raw_[r->slot]);
  }
  CK(cudaMemcpyAsync(text_tok_, h_text_tok_, b * 4, cudaMemcpyHostToDevice, s_));
  ++st_steps_;
  if (fault_after_steps_ >= 0 && (long)st_steps_ == fault_after_steps_) kyc::inject_fault(s_);
  {
    std::lock_guard<std::mutex> lk(mu_);
    ++st_bucket_[b];
  }
  if (lead_only) {
    std::memset(h_adv_mask_, 0, b);
    int adv = 0;
    for (Row* r : lead_rows)
      if (!r->paused) h_adv_mask_[r->slot] = 1, ++adv;
    CK(cudaMemcpyAsync(adv_mask_, h_adv_mask_, b, cudaMemcpyHostToDevice, s_));
    run("postL" + bs, s_, [&] { prog_post(b, false, true, s_); });
    for (Row* r : lead_rows)
      if (!r->paused) r->n += 1;
    ++st_lead_steps_;
    st_row_steps_ += adv;
    const double dt = main_ms * 1e-3;
    t_lead_ = t_lead_ < 0 ? dt : 0.8 * t_lead_ + 0.2 * dt;
    t_step0_ = -1;
    return true;
  }
  bool use_depth = false, full_depth = false;
  for (Row* r : rows) {
    use_depth |= r->n >= c_.delay_steps;
    full_depth |= r->n >= c_.delay_steps + c_.max_delay;
  }
  if (full_depth) CK(cudaEventRecord(ev_fd0_, s_));
  if (full_depth) run("depth" + bs, s_, [&] { prog_depth(b, c_.dep_q, nullptr, s_); });
  else if (use_depth) run("depth1_" + bs, s_, [&] { prog_depth(b, 1, nullptr, s_); });
  if (any_paused) {
    // rows waiting for a K/V page keep their offsets, token cache and frame (their step is recomputed later)
    std::memset(h_adv_mask_, 0, b);
    for (Row* r : rows)
      if (!r->paused) h_adv_mask_[r->slot] = 1;
    CK(cudaMemcpyAsync(adv_mask_, h_adv_mask_, b, cudaMemcpyHostToDevice, s_));
    if (use_depth) run("postM" + bs, s_, [&] { prog_post(b, true, true, s_); });
    else run("postL" + bs, s_, [&] { prog_post(b, false, true, s_); });
  } else {
    run((use_depth ? "post1_" : "post0_") + bs, s_, [&] { prog_post(b, use_depth, false, s_); });
  }
  if (full_depth) {
    CK(cudaEventRecord(ev_fd1_, s_));
    last_full_main_ms_ = main_ms;
    full_timing_pending_ = true;
  }
  // PCM for rows whose frame index passes the audio delay (reference: frames[delay_steps:])
  std::vector<std::pair<Row*, int>> pcm_rows;
  for (Row* r : rows)
    if (!r->paused && r->n + 1 - c_.max_delay > c_.delay_steps) pcm_rows.push_back({r, r->slot});
  if (!pcm_rows.empty()) {
    std::memset(h_mmask_, 0, b);
    for (auto& [r, s] : pcm_rows) h_mmask_[s] = 1;
    if (mimi_ev_valid_) CK(cudaStreamWaitEvent(s_, ev_mimi_, 0));  // previous decode still reads its inputs
    CK(cudaMemcpyAsync(m_mask_, h_mmask_, b, cudaMemcpyHostToDevice, s_));
    CK(cudaMemcpyAsync(m_frame_, frame_, (size_t)b * c_.Kq * 4, cudaMemcpyDeviceToDevice, s_));
    CK(cudaEventRecord(ev_post_, s_));
    CK(cudaStreamWaitEvent(sm_, ev_post_, 0));
    run("mimi" + bs, sm_, [&] { prog_mimi(b, sm_); });
    CK(cudaMemcpyAsync(h_pcm16_, m_pcm16_, (size_t)b * c_.frame_size * 2, cudaMemcpyDeviceToHost, sm_));
    CK(cudaEventRecord(ev_mimi_, sm_));
    mimi_ev_valid_ = true;
    pend_.rows = std::move(pcm_rows);
    pend_.valid = true;
    if (!opt_.overlap_mimi) deliver_pending();
  }
  int advanced = 0;
  for (Row* r : rows)
    if (!r->paused) r->n += 1, ++advanced;
    else ++st_paused_row_steps_;
  st_row_steps_ += advanced;
  return true;
}

// A lead-only step over just the new rows: backbone + text sampler for n compact rows whose per-slot state is read
// through the row map, the state machine on the host, then the bookkeeping for those slots. Playing rows do not
// run at all (their next full step continues where they were).
bool EngineImpl::lead_step_rowmap(const std::vector<Row*>& lr) {
  const int n = (int)lr.size();
  const std::string ns = std::to_string(n);
  for (int i = 0; i < n; ++i) h_rowmap_[i] = lr[i]->slot;
  CK(cudaMemcpyAsync(rowmap_, h_rowmap_, n * 4, cudaMemcpyHostToDevice, s_));
  CK(cudaEventRecord(ev_m0_, s_));
  run("leadM" + ns, s_, [&] { prog_main(n, s_, rowmap_); });
  CK(cudaMemcpyAsync(h_text_raw_, text_raw_, n * 4, cudaMemcpyDeviceToHost, s_));
  CK(cudaEventRecord(ev_text_, s_));
  deliver_pending();
  CK(cudaEventSynchronize(ev_text_));
  float main_ms = 0.f;
  CK(cudaEventElapsedTime(&main_ms, ev_m0_, ev_text_));
  for (int i = 0; i < n; ++i) h_text_tok_[i] = c_.machine.process(lr[i]->n, lr[i]->fsm, h_text_raw_[i]);
  CK(cudaMemcpyAsync(text_tok_, h_text_tok_, n * 4, cudaMemcpyHostToDevice, s_));
  run("leadP" + ns, s_, [&] { prog_post(n, false, false, s_, rowmap_); });
  for (Row* r : lr) r->n += 1;
  ++st_steps_;
  ++st_lead_steps_;
  ++st_lead_rowmap_steps_;
  st_row_steps_ += n;
  t_lead_ = t_lead_ < 0 ? main_ms * 1e-3 : 0.8 * t_lead_ + 0.2 * main_ms * 1e-3;
  return true;
}

// =================================================================================================== tools
std::vector<float> read_f32(const std::string& path, size_t n) {
  std::string s;
  if (!read_file(path, &s) || s.size() != n * 4) throw std::runtime_error("bad dump file " + path);
  std::vector<float> v(n);
  std::memcpy(v.data(), s.data(), n * 4);
  return v;
}
std::vector<int32_t> read_i32(const std::string& path, size_t n) {
  std::string s;
  if (!read_file(path, &s) || s.size() != n * 4) throw std::runtime_error("bad dump file " + path);
  std::vector<int32_t> v(n);
  std::memcpy(v.data(), s.data(), n * 4);
  return v;
}
float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
struct Cmp {
  double maxdiff = 0, kl_sum = 0, kl_max = 0;
  int64_t top1 = 0, n = 0;
  void add(const float* ref, const std::vector<float>& mine, int V, float temp) {
    double md = 0;
    int ar = 0, am = 0;
    double mr = -1e30, mm = -1e30;
    for (int i = 0; i < V; ++i) {
      md = std::max(md, (double)std::fabs(ref[i] - mine[i]));
      if (ref[i] > mr) mr = ref[i], ar = i;
      if (mine[i] > mm) mm = mine[i], am = i;
    }
    double zr = 0, zm = 0;
    for (int i = 0; i < V; ++i) {
      zr += std::exp((ref[i] - mr) / temp);
      zm += std::exp((mine[i] - mm) / temp);
    }
    double kl = 0;
    for (int i = 0; i < V; ++i) {
      const double lr = (ref[i] - mr) / temp - std::log(zr);
      const double lm = (mine[i] - mm) / temp - std::log(zm);
      kl += std::exp(lr) * (lr - lm);
    }
    maxdiff = std::max(maxdiff, md);
    top1 += ar == am;
    ++n;
    kl_sum += kl;
    kl_max = std::max(kl_max, kl);
  }
  std::string json() const {
    std::ostringstream o;
    o << "{\"n\":" << n << ",\"maxdiff\":" << maxdiff << ",\"top1_rate\":" << (n ? (double)top1 / n : 0)
      << ",\"kl_mean\":" << (n ? kl_sum / n : 0) << ",\"kl_max\":" << kl_max << "}";
    return o.str();
  }
};

std::string EngineImpl::parity(const std::string& dir, int rows, std::string* err) {
  try {
    std::string ms;
    if (!read_file(dir + "/meta.json", &ms)) throw std::runtime_error("no meta.json in " + dir);
    const mj::Value meta = mj::parse(ms);
    const int S = meta["steps"].i32(), Vt = meta["vt"].i32(), Va = meta["va"].i32();
    if (Vt != c_.Vt || Va != c_.card) throw std::runtime_error("dump vocab mismatch");
    if (rows > B_) throw std::runtime_error("rows > max_rows");
    if (!opt_.keep_logits) throw std::runtime_error("parity needs keep_logits");
    auto tl = read_f32(dir + "/text_logits.f32", (size_t)S * Vt);
    auto al = read_f32(dir + "/audio_logits.f32", (size_t)S * 32 * Va);
    auto at = read_i32(dir + "/audio_tok.i32", (size_t)S * 32);
    auto fo = read_i32(dir + "/fsm_out.i32", S);
    // fresh rows 0..rows-1, default voice
    kyc::RowResetArgs ra{};
    for (int i = 0; i < rows; ++i) {
      ra.slot[ra.n] = i;
      ra.seed[ra.n] = 1;
      ra.vptr[ra.n] = voice_kv_[info_.default_voice];
      ra.vlc[ra.n] = voice_lc_[info_.default_voice];
      ++ra.n;
    }
    kyc::reset_rows(ra, offsets_, tok_cache_, c_.Kq * c_.CT, c_.ids.ungenerated, seeds_, vptr_, vlc_, s_);
    if (opt_.kv_pages > 0) {  // give each probe row all of its logical pages (scattered on purpose)
      if (opt_.kv_pages < rows * kPpr) throw std::runtime_error("parity in paged mode needs kv_pages >= rows * 8");
      for (int i = 0; i < rows; ++i)
        for (int lp = 0; lp < kPpr; ++lp) h_ptab_[i * kPpr + lp] = (lp * rows + i * 7 + 3) % (rows * kPpr);
      CK(cudaMemcpy(ptab_, h_ptab_, (size_t)B_ * kPpr * 4, cudaMemcpyHostToDevice));
    }
    Cmp ct, ca;
    std::vector<uint16_t> hb((size_t)std::max(Vt, Va));
    std::vector<float> mine;
    std::vector<int32_t> tt(rows), ff((size_t)rows * c_.dep_q);
    for (int s = 0; s < S; ++s) {
      prog_main(rows, s_);
      CK(cudaMemcpyAsync(hb.data(), tlog_, Vt * 2, cudaMemcpyDeviceToHost, s_));
      CK(cudaStreamSynchronize(s_));
      mine.resize(Vt);
      for (int i = 0; i < Vt; ++i) mine[i] = bf2f(hb[i]);
      ct.add(tl.data() + (size_t)s * Vt, mine, Vt, c_.temp);
      for (int i = 0; i < rows; ++i) tt[i] = fo[s];
      CK(cudaMemcpyAsync(text_tok_, tt.data(), rows * 4, cudaMemcpyHostToDevice, s_));
      const int ncb = meta["n_cb"][s].i32();
      if (ncb > 0) {
        for (int i = 0; i < rows; ++i)
          for (int k = 0; k < c_.dep_q; ++k) ff[(size_t)i * c_.dep_q + k] = at[(size_t)s * 32 + k];
        CK(cudaMemcpyAsync(forced_, ff.data(), ff.size() * 4, cudaMemcpyHostToDevice, s_));
        prog_depth(rows, ncb == c_.dep_q ? c_.dep_q : ncb, forced_, s_);
        for (int k = 0; k < ncb; ++k) {
          CK(cudaMemcpyAsync(hb.data(), alog_ + (size_t)k * B_ * c_.card, Va * 2, cudaMemcpyDeviceToHost, s_));
          CK(cudaStreamSynchronize(s_));
          mine.resize(Va);
          for (int i = 0; i < Va; ++i) mine[i] = bf2f(hb[i]);
          ca.add(al.data() + ((size_t)s * 32 + k) * Va, mine, Va, c_.temp);
        }
        prog_post(rows, true, false, s_);
      } else {
        prog_post(rows, false, false, s_);
      }
    }
    CK(cudaStreamSynchronize(s_));
    return "{\"rows\":" + std::to_string(rows) + ",\"steps\":" + std::to_string(S) + ",\"text\":" + ct.json() +
           ",\"audio\":" + ca.json() + "}";
  } catch (const std::exception& e) {
    *err = e.what();
    return "";
  }
}

std::string EngineImpl::mimi_parity(const std::string& dir, int rows, std::string* err) {
  try {
    std::string ms;
    if (!read_file(dir + "/meta.json", &ms)) throw std::runtime_error("no meta.json in " + dir);
    const mj::Value meta = mj::parse(ms);
    const int T = meta["mimi_frames"].i32(), F = meta["frame_size"].i32();
    auto codes = read_i32(dir + "/mimi_codes.i32", (size_t)T * 32);
    auto ref = read_f32(dir + "/mimi_pcm.f32", (size_t)T * F);
    kyc::ZeroArgs za{};
    for (int i = 0; i < rows; ++i) za.slot[za.n_slots++] = i;
    auto add = [&](void* base, int64_t per) {
      za.base[za.n_bufs] = (float*)base;
      za.per_slot[za.n_bufs] = per;
      ++za.n_bufs;
    };
    add(up_partial_, 2 * m_dim_);
    add(moff_, 1);
    for (const MOp& op : mops_) {
      if (op.kind == MOp::Conv && op.conv.P) add(op.conv.state, (int64_t)op.conv.P * op.conv.cin);
      if (op.kind == MOp::ConvTr) add(op.tr.partial, (int64_t)(op.tr.k - op.tr.s) * op.tr.cout);
      if (op.kind == MOp::Res) {
        if (op.r1.P) add(op.r1.state, (int64_t)op.r1.P * op.r1.cin);
        if (op.r2.P) add(op.r2.state, (int64_t)op.r2.P * op.r2.cin);
      }
    }
    kyc::zero_multi(za, sm_);
    std::vector<uint8_t> mask(rows, 1);
    CK(cudaMemcpyAsync(m_mask_, mask.data(), rows, cudaMemcpyHostToDevice, sm_));
    std::vector<int32_t> fr((size_t)rows * c_.Kq, 0);
    std::vector<float> out0((size_t)T * F), outl((size_t)T * F);
    for (int t = 0; t < T; ++t) {
      for (int i = 0; i < rows; ++i)
        for (int k = 0; k < 32; ++k) fr[(size_t)i * c_.Kq + 1 + k] = codes[(size_t)t * 32 + k];
      CK(cudaMemcpyAsync(m_frame_, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice, sm_));
      prog_mimi(rows, sm_);
      CK(cudaMemcpyAsync(out0.data() + (size_t)t * F, m_c_, F * 4, cudaMemcpyDeviceToHost, sm_));
      CK(cudaMemcpyAsync(outl.data() + (size_t)t * F, m_c_ + (size_t)(rows - 1) * F, F * 4, cudaMemcpyDeviceToHost,
                         sm_));
      CK(cudaStreamSynchronize(sm_));
    }
    auto snr = [&](const std::vector<float>& o, double* maxd) {
      double se = 0, sr = 0;
      *maxd = 0;
      for (size_t i = 0; i < o.size(); ++i) {
        const double d = (double)o[i] - ref[i];
        se += d * d;
        sr += (double)ref[i] * ref[i];
        *maxd = std::max(*maxd, std::fabs(d));
      }
      return 10 * std::log10(sr / std::max(se, 1e-30));
    };
    double m0, ml;
    const double s0 = snr(out0, &m0), sl = snr(outl, &ml);
    std::ostringstream o;
    o << "{\"rows\":" << rows << ",\"frames\":" << T << ",\"snr_db_row0\":" << s0 << ",\"maxdiff_row0\":" << m0
      << ",\"snr_db_last\":" << sl << ",\"maxdiff_last\":" << ml << "}";
    return o.str();
  } catch (const std::exception& e) {
    *err = e.what();
    return "";
  }
}

std::string EngineImpl::microbench(int iters) {
  std::ostringstream o;
  cudaEvent_t a, z;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&z));
  o << "{";
  bool first = true;
  for (int b : buckets_.list()) {
    const std::string bs = std::to_string(b);
    for (const char* p : {"main", "depth", "depth1_", "post1_", "mimi"}) {
      const std::string key = p + bs;
      cudaStream_t s = std::string(p) == "mimi" ? sm_ : s_;
      run(key, s, [&] {
        if (std::string(p) == "main") prog_main(b, s);
        else if (std::string(p) == "depth") prog_depth(b, c_.dep_q, nullptr, s);
        else if (std::string(p) == "depth1_") prog_depth(b, 1, nullptr, s);
        else if (std::string(p) == "post1_") prog_post(b, true, false, s);
        else prog_mimi(b, s);
      });
      CK(cudaStreamSynchronize(s));
      CK(cudaEventRecord(a, s));
      for (int i = 0; i < iters; ++i)
        run(key, s, [&] {
          if (std::string(p) == "main") prog_main(b, s);
          else if (std::string(p) == "depth") prog_depth(b, c_.dep_q, nullptr, s);
          else if (std::string(p) == "depth1_") prog_depth(b, 1, nullptr, s);
          else if (std::string(p) == "post1_") prog_post(b, true, false, s);
          else prog_mimi(b, s);
        });
      CK(cudaEventRecord(z, s));
      CK(cudaEventSynchronize(z));
      float ms = 0;
      CK(cudaEventElapsedTime(&ms, a, z));
      o << (first ? "" : ",") << "\"" << key << "\":" << ms / iters;
      first = false;
    }
  }
  o << "}";
  cudaEventDestroy(a);
  cudaEventDestroy(z);
  // leave a clean state
  CK(cudaMemset(offsets_, 0, B_ * 4));
  CK(cudaMemset(moff_, 0, B_ * 4));
  CK(cudaDeviceSynchronize());
  return o.str();
}

}  // namespace

std::unique_ptr<Engine> Engine::create(const EngineOptions& opt, std::string* err) {
  auto e = std::make_unique<EngineImpl>(opt);
  if (!e->init(err)) return nullptr;
  return e;
}

}  // namespace kyutai
