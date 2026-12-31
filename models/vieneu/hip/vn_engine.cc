// VieNeu-TTS v3 Turbo HIP engine. See vn_engine.h. Compiled as HIP (host code + kernel wrappers).
#include "vn_engine.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string_view>
#include <thread>

#include "../../../kernels/hip/vieneu/vn_codec.h"
#include "../../../kernels/hip/vieneu/vn_lm.h"
#include "vn_pack.h"

namespace vnh {
namespace {

using vn::bf16_t;
using Clock = std::chrono::steady_clock;

#define VN_CHECK(x)                                                                          \
  do {                                                                                       \
    hipError_t e_ = (x);                                                                     \
    if (e_ != hipSuccess) {                                                                  \
      throw std::runtime_error(std::string(#x) + ": " + hipGetErrorString(e_));             \
    }                                                                                        \
  } while (0)

double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

constexpr int kRowBuckets[] = {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 56, 64, 80, 96, 128};
constexpr int kCodecBuckets[] = {1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128};

struct CodecLayer {
  float *n1w, *n1b, *inp, *outp, *ls1, *n2w, *n2b, *ff1, *ff2, *ls2;
  size_t ring_offset;  // bytes from the start of a slot's history
};
struct CodecStage {
  int din = 0, dout = 0, layers = 0, context = 0, tpf = 0, C = 0, layer_stride = 0;
  float *in_w = nullptr, *out_w = nullptr;
  std::vector<CodecLayer> l;
};

struct Req {
  int64_t id = 0;
  Request r;
  int T = 0;
  int slot = -1;
  int cap = 0;
  std::vector<int32_t> codes;  // frames * 16
  int frames = 0;              // generated
  int decoded = 0;             // frames handed to the codec
  int inflight = 0;            // frames in the codec call in flight
  bool gen_done = false;       // EOS / cap seen (or cancelled)
  std::atomic<bool> cancelled{false};
  bool codec_fresh = true;     // first codec call resets the codec slot
  bool done = false;
  double t_submit = 0, t_first_audio = 0;
};

class HipEngine final : public Engine {
 public:
  ~HipEngine() override;
  bool init(const EngineConfig& cfg, std::string* err);

  int64_t submit(Request&& r, std::string* err) override;
  void cancel(int64_t id) override;
  std::string stats_json() override;
  const std::vector<VoiceInfo>& voices() const override { return voices_; }
  std::string meta(const std::string& key) const override {
    auto it = pack_->meta().find(key);
    return it == pack_->meta().end() ? std::string() : it->second;
  }
  const EngineConfig& config() const override { return cfg_; }

  int test_prefill(const int32_t* rows, int T, int voice, float* hidden768) override;
  int test_frames(int n, const Sampling& s, uint64_t seed, int32_t* codes, int32_t* eos, float* hidden) override;
  int test_codec(const int32_t* codes, int n, float* pcm) override;
  int test_frames_tf(int n, const int32_t* forced, float* logits, int32_t* eos, float* hidden) override;
  int bench(int R, int pos0, int iters, double* out) override;

 private:
  // ---- setup
  template <class T>
  T* dalloc(size_t n) {
    void* p = nullptr;
    VN_CHECK(hipMalloc(&p, n * sizeof(T)));
    VN_CHECK(hipMemset(p, 0, n * sizeof(T)));
    allocs_.push_back(p);
    return static_cast<T*>(p);
  }
  template <class T>
  T* hpin(size_t n) {
    void* p = nullptr;
    VN_CHECK(hipHostMalloc(&p, n * sizeof(T), hipHostMallocDefault));
    std::memset(p, 0, n * sizeof(T));
    pins_.push_back(p);
    return static_cast<T*>(p);
  }
  const TensorView* need(const std::string& name, const char* dtype, std::initializer_list<int64_t> shape);
  bf16_t* up_bf16(const std::string& name, std::initializer_list<int64_t> shape);
  float* up_f32(const std::string& name, std::initializer_list<int64_t> shape);
  void load_weights();
  void alloc_state();
  hipError_t ensure_history(int slot);
  void record_frame(int R);
  void record_codec(int Rc);
  int row_bucket(int n) const;
  int codec_bucket(int n) const;

  // ---- scheduler
  void run();
  void admit();
  void prefill(const std::vector<Req*>& batch);
  void lm_tick();
  void launch_frame();
  void process_frame();
  void maybe_codec(bool force);
  void launch_codec(const std::vector<Req*>& rows);
  void finish_codec();
  void finalize(Req* q, int status, const std::string& msg);
  void sync_slot_params();

  EngineConfig cfg_;
  std::unique_ptr<Pack> pack_;
  std::vector<VoiceInfo> voices_;
  std::vector<void*> allocs_, pins_;
  hipStream_t ls_ = nullptr, cs_ = nullptr;
  hipEvent_t lev_ = nullptr, cev_ = nullptr;
  float eps_ = 1e-6f, ln_eps_ = 1e-5f;
  int S_ = 64, scratch_ = 64, P_ = 1024, K_ = 4;
  int rep_window_ = 64;

  // LM weights
  bf16_t *text_emb_ = nullptr, *text_head_ = nullptr, *audio_emb_ = nullptr, *anchors_ = nullptr;
  struct BbLayer { bf16_t *in_norm, *qkv, *q_norm, *k_norm, *o, *post_norm, *gate_up, *down; };
  BbLayer bb_[vn::kL];
  bf16_t* bb_norm_ = nullptr;
  bf16_t *pe_, *ad_n1_, *ad_qkv_, *ad_qn_, *ad_kn_, *ad_o_, *ad_n2_, *ad_gu_, *ad_down_, *ad_norm_;
  float* rope_cs_ = nullptr;
  int pack_max_pos_ = 0;

  // LM state (slot-indexed; slot S_ = scratch)
  uint8_t **history_ = nullptr, **h_history_ = nullptr;
  size_t history_bytes_ = 0;
  bf16_t *lkc_, *lvc_, *h_slot_;
  int *nframe_, *cap_, *pos_slot_, *slot_anchor_, *top_k_, *counts_, *ring_;
  float *temp_, *top_p_, *pen_;
  uint64_t* seed_;
  // frame buffers (rows)
  int *slot_of_, *pos_of_, *status_, *codes_;
  bf16_t *xl_, *nl_, *qkvl_, *ol_, *fl_, *hl_, *xb_, *nb_, *qkvb_, *ob_, *fb_;
  float *logits_, *tlogits_;
  int* t_force_ = nullptr;   // test-only teacher forcing (eager frames, never in a captured graph)
  float* t_dump_ = nullptr;
  // prefill buffers
  int Mmax_ = 4096;
  int *p_ids_, *p_anchor_, *p_slot_, *p_pos_, *p_last_, *p_lslot_;
  bf16_t *p_x_, *p_n_, *p_qkv_, *p_o_, *p_f_;
  // host mirrors
  int *h_slot_of_, *h_codes_, *h_status_;
  int *h_codes2_[2] = {nullptr, nullptr}, *h_status2_[2] = {nullptr, nullptr};
  hipEvent_t lev2_[2] = {nullptr, nullptr};
  struct Inflight {
    std::vector<Req*> rows;
    int buf;
  };
  std::deque<Inflight> lm_q_;
  int lm_buf_ = 0;
  struct SlotParams { int nframe, cap, pos, anchor, top_k; float temp, top_p, pen; uint64_t seed; };
  std::vector<SlotParams> sp_;
  vn::SlotSet *h_sets_ = nullptr, *d_sets_ = nullptr;
  std::vector<int> dirty_slots_;
  std::map<int, hipGraphExec_t> frame_graphs_;

  // codec
  CodecStage cst_[4];
  float *rlfq_ = nullptr, *q_out_w_ = nullptr, *q_out_b_ = nullptr;
  float fc_ = 0.f;
  int *c_codes_, *c_nvalid_, *c_slot_, *c_reset_, *c_off_;
  float *c_emb_, *c_x0_, *c_pa_, *c_pb_, *c_hs_, *c_y_, *c_qkv_, *c_Q_, *c_O_, *c_f_, *c_so_, *c_pcm_;
  int *hc_codes_, *hc_nvalid_, *hc_slot_, *hc_reset_;
  float* hc_pcm_;
  std::map<int, hipGraphExec_t> codec_graphs_;
  std::vector<Req*> c_rows_;  // rows of the call in flight
  int c_R_ = 0;
  bool c_inflight_ = false;
  bool codec_due_ = false;

  // scheduling
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Req*> pending_;
  std::map<int64_t, Req*> live_;
  std::vector<Req*> slot_req_;   // slot -> request (LM or codec still busy)
  std::vector<Req*> active_;     // generating rows, in row order
  bool active_changed_ = true;
  int cur_R_ = 0;
  int64_t next_id_ = 1;
  bool running_ = true;
  std::thread thr_;
  uint64_t tick_ = 0;
  // stats
  std::atomic<uint64_t> st_frames_{0}, st_ticks_{0}, st_codec_calls_{0}, st_prefills_{0}, st_done_{0};
  double st_t_lm_ = 0, st_t_prefill_ = 0, st_t_codec_wait_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------
const TensorView* HipEngine::need(const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) {
  const TensorView* t = pack_->find(name);
  if (!t) throw std::runtime_error("pack: missing tensor " + name);
  if (t->dtype != dtype) throw std::runtime_error("pack: " + name + " dtype " + t->dtype + " != " + dtype);
  std::vector<int64_t> want(shape);
  if (!want.empty() && t->shape != want) {
    std::string got;
    for (auto d : t->shape) got += std::to_string(d) + ",";
    throw std::runtime_error("pack: " + name + " shape [" + got + "] unexpected");
  }
  return t;
}
bf16_t* HipEngine::up_bf16(const std::string& name, std::initializer_list<int64_t> shape) {
  const TensorView* t = need(name, "BF16", shape);
  bf16_t* d = dalloc<bf16_t>(t->bytes / 2);
  VN_CHECK(hipMemcpy(d, t->data, t->bytes, hipMemcpyHostToDevice));
  return d;
}
float* HipEngine::up_f32(const std::string& name, std::initializer_list<int64_t> shape) {
  const TensorView* t = need(name, "F32", shape);
  float* d = dalloc<float>(t->bytes / 4);
  VN_CHECK(hipMemcpy(d, t->data, t->bytes, hipMemcpyHostToDevice));
  return d;
}

void HipEngine::load_weights() {
  using namespace vn;
  Json cfg;
  std::string jerr;
  if (!json_parse(meta("config"), &cfg, &jerr)) throw std::runtime_error("pack config: " + jerr);
  eps_ = static_cast<float>(cfg.num("rms_eps", 1e-6));
  rep_window_ = static_cast<int>(cfg.num("rep_window", 64));
  if (rep_window_ != kRepWin) throw std::runtime_error("pack rep_window != 64 (kernel constant)");
  text_emb_ = up_bf16("lm.text_emb", {kTV, kH});
  text_head_ = up_bf16("lm.text_head", {kTVP, kH});
  audio_emb_ = up_bf16("lm.audio_emb", {kNVQ, kAV, kH});
  for (int l = 0; l < kL; ++l) {
    const std::string p = "lm.bb." + std::to_string(l) + ".";
    bb_[l].in_norm = up_bf16(p + "in_norm", {kH});
    bb_[l].qkv = up_bf16(p + "qkv", {kQKV, kH});
    bb_[l].q_norm = up_bf16(p + "q_norm", {kHD});
    bb_[l].k_norm = up_bf16(p + "k_norm", {kHD});
    bb_[l].o = up_bf16(p + "o", {kH, kH});
    bb_[l].post_norm = up_bf16(p + "post_norm", {kH});
    bb_[l].gate_up = up_bf16(p + "gate_up", {2 * kFF, kH});
    bb_[l].down = up_bf16(p + "down", {kH, kFF});
  }
  bb_norm_ = up_bf16("lm.bb.norm", {kH});
  pe_ = up_bf16("lm.ad.pe", {kLocalPos, kH});
  ad_n1_ = up_bf16("lm.ad.norm1", {kH});
  ad_qkv_ = up_bf16("lm.ad.qkv", {kAQKV, kH});
  ad_qn_ = up_bf16("lm.ad.q_norm", {kAHD});
  ad_kn_ = up_bf16("lm.ad.k_norm", {kAHD});
  ad_o_ = up_bf16("lm.ad.o", {kH, kH});
  ad_n2_ = up_bf16("lm.ad.norm2", {kH});
  ad_gu_ = up_bf16("lm.ad.gate_up", {2 * kAFF, kH});
  ad_down_ = up_bf16("lm.ad.down", {kH, kAFF});
  ad_norm_ = up_bf16("lm.ad.norm", {kH});
  const TensorView* cs = need("lm.rope_cs", "F32", {});
  pack_max_pos_ = static_cast<int>(cs->shape.at(0));
  if (cs->shape.size() != 2 || cs->shape[1] != 64 || pack_max_pos_ < cfg_.max_pos)
    throw std::runtime_error("pack lm.rope_cs must be [>= max_pos][64]");
  rope_cs_ = dalloc<float>(cs->bytes / 4);
  VN_CHECK(hipMemcpy(rope_cs_, cs->data, cs->bytes, hipMemcpyHostToDevice));
  if (pack_->find("lm.anchors")) {
    const TensorView* a = need("lm.anchors", "BF16", {});
    anchors_ = dalloc<bf16_t>(a->bytes / 2);
    VN_CHECK(hipMemcpy(anchors_, a->data, a->bytes, hipMemcpyHostToDevice));
  }
  // voices
  Json vj;
  if (!meta("voices").empty() && json_parse(meta("voices"), &vj, &jerr)) {
    for (const Json& v : vj.a) {
      VoiceInfo vi;
      vi.name = v.str("name");
      vi.anchor = static_cast<int>(v.num("anchor", -1));
      if (const Json* rc = v.get("ref_codes"))
        for (const Json& fr : rc->a)
          for (const Json& c : fr.a) vi.ref_codes.push_back(static_cast<int32_t>(c.n));
      voices_.push_back(std::move(vi));
    }
  }
  // codec
  const Json* cc = cfg.get("codec");
  if (!cc) throw std::runtime_error("pack config has no codec");
  ln_eps_ = static_cast<float>(cc->num("ln_eps", 1e-5));
  fc_ = static_cast<float>(cc->num("fc", 0.0));
  const Json* stages = cc->get("stages");
  if (!stages || stages->a.size() != 4) throw std::runtime_error("codec: 4 stages expected");
  rlfq_ = up_f32("codec.rlfq", {vnc::kNQ, vnc::kCB, vnc::kRvq});
  q_out_w_ = up_f32("codec.q_out_w", {vnc::kCodeDim, vnc::kRvq});
  q_out_b_ = up_f32("codec.q_out_b", {vnc::kCodeDim});
  for (int s = 0; s < 4; ++s) {
    const Json& j = stages->a[s];
    CodecStage& st = cst_[s];
    st.din = static_cast<int>(j.num("din", 0));
    st.dout = static_cast<int>(j.num("dout", 0));
    st.layers = static_cast<int>(j.num("layers", 0));
    st.context = static_cast<int>(j.num("context", 0));
    st.tpf = static_cast<int>(j.num("tpf", 0));
    const std::string p = "codec.s" + std::to_string(s) + ".";
    st.in_w = up_f32(p + "in", {vnc::kD, st.din});
    st.out_w = up_f32(p + "out", {st.dout, vnc::kD});
    for (int l = 0; l < st.layers; ++l) {
      const std::string q = p + std::to_string(l) + ".";
      CodecLayer L{};
      L.n1w = up_f32(q + "n1_w", {vnc::kD});
      L.n1b = up_f32(q + "n1_b", {vnc::kD});
      L.inp = up_f32(q + "in_proj", {3 * vnc::kD, vnc::kD});
      L.outp = up_f32(q + "out_proj", {vnc::kD, vnc::kD});
      L.ls1 = up_f32(q + "ls1", {vnc::kD});
      L.n2w = up_f32(q + "n2_w", {vnc::kD});
      L.n2b = up_f32(q + "n2_b", {vnc::kD});
      L.ff1 = up_f32(q + "ff1", {vnc::kFF, vnc::kD});
      L.ff2 = up_f32(q + "ff2", {vnc::kD, vnc::kFF});
      L.ls2 = up_f32(q + "ls2", {vnc::kD});
      st.l.push_back(L);
    }
  }
}

// Captured graphs keep the table address. Publish each entry once on the LM stream
// before prefill. sync_slot_params() completes before any codec work for that slot.
hipError_t HipEngine::ensure_history(int slot) {
  if (h_history_[slot]) return hipSuccess;
  uint8_t* data = nullptr;
  const hipError_t rc = hipMalloc(&data, history_bytes_);
  if (rc != hipSuccess) return rc;
  allocs_.push_back(data);
  h_history_[slot] = data;
  VN_CHECK(hipMemsetAsync(data, 0, history_bytes_, ls_));
  VN_CHECK(hipMemcpyAsync(history_ + slot, h_history_ + slot, sizeof(data), hipMemcpyHostToDevice, ls_));
  return hipSuccess;
}

void HipEngine::alloc_state() {
  using namespace vn;
  const int S1 = S_ + 1;
  history_ = dalloc<uint8_t*>(S1);
  h_history_ = hpin<uint8_t*>(S1);
  // Each slot holds full-length BF16 backbone K and V, then the FP32 codec K/V pairs.
  history_bytes_ = 2 * sizeof(bf16_t) * kL * kNKV * P_ * kHD;
  lkc_ = dalloc<bf16_t>(static_cast<size_t>(S1) * kAH * kLocalPos * kAHD);
  lvc_ = dalloc<bf16_t>(static_cast<size_t>(S1) * kAH * kLocalPos * kAHD);
  h_slot_ = dalloc<bf16_t>(static_cast<size_t>(S1) * kH);
  nframe_ = dalloc<int>(S1);
  cap_ = dalloc<int>(S1);
  pos_slot_ = dalloc<int>(S1);
  slot_anchor_ = dalloc<int>(S1);
  top_k_ = dalloc<int>(S1);
  temp_ = dalloc<float>(S1);
  top_p_ = dalloc<float>(S1);
  pen_ = dalloc<float>(S1);
  seed_ = dalloc<uint64_t>(S1);
  counts_ = dalloc<int>(static_cast<size_t>(S1) * kNVQ * kAV);
  ring_ = dalloc<int>(static_cast<size_t>(S1) * kNVQ * kRepWin);
  const int R = S_;
  slot_of_ = dalloc<int>(R);
  pos_of_ = dalloc<int>(R);
  status_ = dalloc<int>(R);
  codes_ = dalloc<int>(R * kNVQ);
  xl_ = dalloc<bf16_t>(2 * R * kH);
  nl_ = dalloc<bf16_t>(2 * R * kH);
  qkvl_ = dalloc<bf16_t>(2 * R * kAQKV);
  ol_ = dalloc<bf16_t>(2 * R * kH);
  fl_ = dalloc<bf16_t>(2 * R * kAFF);
  hl_ = dalloc<bf16_t>(2 * R * kH);
  xb_ = dalloc<bf16_t>(R * kH);
  nb_ = dalloc<bf16_t>(R * kH);
  qkvb_ = dalloc<bf16_t>(R * kQKV);
  ob_ = dalloc<bf16_t>(R * kH);
  fb_ = dalloc<bf16_t>(R * kFF);
  logits_ = dalloc<float>(R * kAV);
  tlogits_ = dalloc<float>(R * kTVP);
  Mmax_ = cfg_.max_prefill_tokens;
  p_ids_ = dalloc<int>(static_cast<size_t>(Mmax_) * 17);
  p_anchor_ = dalloc<int>(Mmax_);
  p_slot_ = dalloc<int>(Mmax_);
  p_pos_ = dalloc<int>(Mmax_);
  p_last_ = dalloc<int>(S1);
  p_lslot_ = dalloc<int>(S1);
  p_x_ = dalloc<bf16_t>(static_cast<size_t>(Mmax_) * kH);
  p_n_ = dalloc<bf16_t>(static_cast<size_t>(Mmax_) * kH);
  p_qkv_ = dalloc<bf16_t>(static_cast<size_t>(Mmax_) * kQKV);
  p_o_ = dalloc<bf16_t>(static_cast<size_t>(Mmax_) * kH);
  p_f_ = dalloc<bf16_t>(static_cast<size_t>(Mmax_) * kFF);
  h_slot_of_ = hpin<int>(R);
  h_codes_ = hpin<int>(R * kNVQ);
  h_status_ = hpin<int>(R);
  for (int b = 0; b < 2; ++b) {
    h_codes2_[b] = hpin<int>(R * kNVQ);
    h_status2_[b] = hpin<int>(R);
  }
  sp_.assign(S1, SlotParams{0, 0, 0, -1, 25, 1.f, 1.f, 1.f, 0});
  h_sets_ = hpin<vn::SlotSet>(S1);
  d_sets_ = dalloc<vn::SlotSet>(S1);
  // codec
  const int Rc = S_, K = K_;
  for (int s = 0; s < 4; ++s) {
    CodecStage& st = cst_[s];
    const int T = K * st.tpf;
    st.C = st.context + T;
    st.layer_stride = vnc::kHeads * st.C * vnc::kHd;
    for (auto& L : st.l) {
      L.ring_offset = history_bytes_;
      history_bytes_ += 2 * sizeof(float) * st.layer_stride;
    }
  }
  const size_t M3 = static_cast<size_t>(Rc) * K * cst_[3].tpf;  // tokens at the last stage
  c_codes_ = dalloc<int>(static_cast<size_t>(Rc) * K * vnc::kNQ);
  c_nvalid_ = dalloc<int>(Rc);
  c_slot_ = dalloc<int>(Rc);
  c_reset_ = dalloc<int>(Rc);
  c_off_ = dalloc<int>(4 * S1);
  c_emb_ = dalloc<float>(static_cast<size_t>(Rc) * K * vnc::kRvq);
  c_x0_ = dalloc<float>(static_cast<size_t>(Rc) * K * vnc::kCodeDim);
  c_pa_ = dalloc<float>(M3 * 384);
  c_pb_ = dalloc<float>(M3 * 384);
  c_hs_ = dalloc<float>(M3 * vnc::kD);
  c_y_ = dalloc<float>(M3 * vnc::kD);
  c_qkv_ = dalloc<float>(M3 * 3 * vnc::kD);
  c_Q_ = dalloc<float>(M3 * vnc::kD);
  c_O_ = dalloc<float>(M3 * vnc::kD);
  c_f_ = dalloc<float>(M3 * vnc::kFF);
  c_so_ = dalloc<float>(M3 * 768);
  c_pcm_ = dalloc<float>(static_cast<size_t>(Rc) * K * vnc::kSamplesPerFrame);
  hc_codes_ = hpin<int>(static_cast<size_t>(Rc) * K * vnc::kNQ);
  hc_nvalid_ = hpin<int>(Rc);
  hc_slot_ = hpin<int>(Rc);
  hc_reset_ = hpin<int>(Rc);
  hc_pcm_ = hpin<float>(static_cast<size_t>(Rc) * K * vnc::kSamplesPerFrame);
  allocs_.reserve(allocs_.size() + S1);
  VN_CHECK(ensure_history(scratch_));  // graph padding
  VN_CHECK(ensure_history(0));         // first request and direct test hooks
}

int HipEngine::row_bucket(int n) const {
  for (int b : kRowBuckets)
    if (b >= n && b <= S_) return b;
  return S_;
}
int HipEngine::codec_bucket(int n) const {
  for (int b : kCodecBuckets)
    if (b >= n && b <= S_) return b;
  return S_;
}

#define VK(x) VN_CHECK(x)

// One LM frame for R rows (slot_of_[0..R)): local decoder + sampler + bookkeeping + backbone step.
void HipEngine::record_frame(int R) {
  using namespace vn;
  hipStream_t s = ls_;
  SampState st{temp_, top_k_, top_p_, pen_, seed_, nframe_, counts_, ring_, t_force_, t_dump_};
  auto G = [&](const bf16_t* x, int ldx, int m, const bf16_t* w, int n, int k, void* y, int ldy, int epi, int nwk,
               const bf16_t* r = nullptr, int ldr = 0, const bf16_t* nw = nullptr, int nmode = 0) {
    GemmArgs a{x, ldx, m, w, n, k, y, ldy, r, ldr, nw, eps_, nmode};
    VK(gemm_bf16(s, a, epi, nwk));
  };
  const bool F = cfg_.fuse_norm;  // RMSNorm fused into the next GEMM's prologue (bit-identical, fewer kernels)
  const int ma = cfg_.rms_mode_ad, mb = cfg_.rms_mode_bb;
  for (int c = 0; c < kNVQ; ++c) {
    const int S = c == 0 ? 2 : 1, M = R * S;
    VK(embed_local(s, c, R, slot_of_, h_slot_, codes_, text_emb_, audio_emb_, pe_, xl_));
    if (F) {
      G(xl_, kH, M, ad_qkv_, kAQKV, kH, qkvl_, kAQKV, EPI_BF16, 4, nullptr, 0, ad_n1_, ma);
    } else {
      VK(rmsnorm(s, xl_, kH, ad_n1_, nl_, kH, M, kH, eps_, ma, nullptr, nullptr));
      G(nl_, kH, M, ad_qkv_, kAQKV, kH, qkvl_, kAQKV, EPI_BF16, 4);
    }
    VK(attn_local(s, qkvl_, R, c, slot_of_, ad_qn_, ad_kn_, lkc_, lvc_, ol_, eps_, ma));
    G(ol_, kH, M, ad_o_, kH, kH, xl_, kH, EPI_RESID, 4, xl_, kH);
    if (F) {
      G(xl_, kH, M, ad_gu_, kAFF, kH, fl_, kAFF, EPI_SWIGLU, 4, nullptr, 0, ad_n2_, ma);
    } else {
      VK(rmsnorm(s, xl_, kH, ad_n2_, nl_, kH, M, kH, eps_, ma, nullptr, nullptr));
      G(nl_, kH, M, ad_gu_, kAFF, kH, fl_, kAFF, EPI_SWIGLU, 4);
    }
    G(fl_, kAFF, M, ad_down_, kH, kAFF, xl_, kH, EPI_RESID, 8, xl_, kH);
    // heads read the final-normed rows: fused, each head GEMM normalises its own rows of xl_
    const bf16_t* hx = F ? xl_ : hl_;
    const bf16_t* hn = F ? ad_norm_ : nullptr;
    if (!F) VK(rmsnorm(s, xl_, kH, ad_norm_, hl_, kH, M, kH, eps_, ma, nullptr, nullptr));
    if (c == 0) {
      G(hx, 2 * kH, R, text_head_, kTVP, kH, tlogits_, kTVP, EPI_F32R, 4, nullptr, 0, hn, ma);
      G(hx + kH, 2 * kH, R, audio_emb_, kAV, kH, logits_, kAV, EPI_F32R, 4, nullptr, 0, hn, ma);
    } else {
      G(hx, kH, R, audio_emb_ + static_cast<size_t>(c) * kAV * kH, kAV, kH, logits_, kAV, EPI_F32R, 4, nullptr, 0, hn,
        ma);
    }
    VK(sample(s, logits_, R, slot_of_, st, c, codes_));
  }
  VK(frame_end(s, tlogits_, R, slot_of_, nframe_, cap_, pos_slot_, pos_of_, P_, status_, scratch_));
  VK(embed_frame(s, codes_, R, slot_of_, text_emb_, audio_emb_, anchors_, slot_anchor_, xb_));
  for (int l = 0; l < kL; ++l) {
    const BbLayer& L = bb_[l];
    if (F) {
      G(xb_, kH, R, L.qkv, kQKV, kH, qkvb_, kQKV, EPI_BF16, 4, nullptr, 0, L.in_norm, mb);
    } else {
      VK(rmsnorm(s, xb_, kH, L.in_norm, nb_, kH, R, kH, eps_, mb, nullptr, nullptr));
      G(nb_, kH, R, L.qkv, kQKV, kH, qkvb_, kQKV, EPI_BF16, 4);
    }
    VK(attn_backbone(s, qkvb_, R, slot_of_, pos_of_, l, L.q_norm, L.k_norm, history_, P_, ob_, rope_cs_, 0, eps_));
    G(ob_, kH, R, L.o, kH, kH, xb_, kH, EPI_RESID, 4, xb_, kH);
    if (F) {
      G(xb_, kH, R, L.gate_up, kFF, kH, fb_, kFF, EPI_SWIGLU, 4, nullptr, 0, L.post_norm, mb);
    } else {
      VK(rmsnorm(s, xb_, kH, L.post_norm, nb_, kH, R, kH, eps_, mb, nullptr, nullptr));
      G(nb_, kH, R, L.gate_up, kFF, kH, fb_, kFF, EPI_SWIGLU, 4);
    }
    G(fb_, kFF, R, L.down, kH, kFF, xb_, kH, EPI_RESID, 8, xb_, kH);
  }
  VK(rmsnorm(s, xb_, kH, bb_norm_, h_slot_, kH, R, kH, eps_, mb, nullptr, slot_of_));
}

// One codec call for Rc rows, K frames each (c_nvalid_ valid), all four stages.
void HipEngine::record_codec(int Rc) {
  using namespace vnc;
  hipStream_t s = cs_;
  const int K = K_, S1 = S_ + 1;
  VK(reset_rows(s, Rc, c_slot_, c_reset_, c_off_, 4, S1));
  VK(rlfq_sum(s, c_codes_, Rc, K, rlfq_, c_emb_));
  VK(sgemm(s, c_emb_, kRvq, Rc * K, q_out_w_, kCodeDim, kRvq, c_x0_, kCodeDim, E_BIAS, q_out_b_, nullptr, 0));
  VK(patch_decode(s, c_x0_, Rc * K, kCodeDim / 4, 4, c_pa_));
  const float* cur = c_pa_;
  for (int si = 0; si < 4; ++si) {
    CodecStage& st = cst_[si];
    const int T = K * st.tpf, M = Rc * T;
    VK(sgemm(s, cur, st.din, M, st.in_w, kD, st.din, c_hs_, kD, E_NONE, nullptr, nullptr, 0));
    StageCall sc{Rc, T, st.tpf, st.C, st.context, st.layer_stride, c_slot_, c_nvalid_, c_off_ + si * S1, fc_,
                 history_, 0};
    for (auto& L : st.l) {
      sc.ring_offset = L.ring_offset;
      VK(layernorm(s, c_hs_, M, L.n1w, L.n1b, c_y_, ln_eps_));
      VK(sgemm(s, c_y_, kD, M, L.inp, 3 * kD, kD, c_qkv_, 3 * kD, E_NONE, nullptr, nullptr, 0));
      VK(qkv_rope_ring(s, c_qkv_, sc, c_Q_));
      VK(ring_attn(s, c_Q_, sc, c_O_));
      VK(sgemm(s, c_O_, kD, M, L.outp, kD, kD, c_hs_, kD, E_RESID_SCALE, L.ls1, c_hs_, kD));
      VK(layernorm(s, c_hs_, M, L.n2w, L.n2b, c_y_, ln_eps_));
      VK(sgemm(s, c_y_, kD, M, L.ff1, kFF, kD, c_f_, kFF, E_GELU, nullptr, nullptr, 0));
      VK(sgemm(s, c_f_, kFF, M, L.ff2, kD, kFF, c_hs_, kD, E_RESID_SCALE, L.ls2, c_hs_, kD));
    }
    VK(advance(s, sc, c_off_ + si * S1));
    VK(sgemm(s, c_hs_, kD, M, st.out_w, st.dout, kD, c_so_, st.dout, E_NONE, nullptr, nullptr, 0));
    if (si < 3) {
      float* nxt = (cur == c_pa_) ? c_pb_ : c_pa_;
      VK(patch_decode(s, c_so_, M, st.dout / 2, 2, nxt));
      cur = nxt;
    }
  }
  VK(to_mono(s, c_so_, Rc, K, c_pcm_));
}

bool HipEngine::init(const EngineConfig& cfg, std::string* err) {
  cfg_ = cfg;
  if (const char* e = std::getenv("VNH_FUSE_NORM")) cfg_.fuse_norm = std::atoi(e) != 0;
  try {
    S_ = cfg.max_rows;
    scratch_ = S_;
    P_ = cfg.max_pos;
    K_ = cfg.codec_frames;
    if (S_ < 1 || S_ > 128 || K_ < 1 || K_ > 8 || P_ < 64) throw std::runtime_error("bad engine config");
    hipDeviceProp_t properties{};
    VN_CHECK(hipGetDeviceProperties(&properties, cfg.device));
    const std::string_view name(properties.gcnArchName);
    const auto arch = name.substr(0, name.find(':'));
    if (arch != "gfx1100" && arch != "gfx1101" && arch != "gfx1102" && arch != "gfx1103" &&
        arch != "gfx1150" && arch != "gfx1151" && arch != "gfx1200" && arch != "gfx1201") {
      throw std::runtime_error(
          "VieNeu HIP requires gfx1100, gfx1101, gfx1102, gfx1103, gfx1150, gfx1151, gfx1200, or gfx1201 (found " +
          std::string(arch) + ")");
    }
    pack_ = Pack::open(cfg.pack_path, err);
    if (!pack_) return false;
    VN_CHECK(hipSetDevice(cfg.device));
    VN_CHECK(hipStreamCreateWithFlags(&ls_, hipStreamNonBlocking));
    VN_CHECK(hipStreamCreateWithFlags(&cs_, hipStreamNonBlocking));
    VN_CHECK(hipEventCreateWithFlags(&lev_, hipEventDisableTiming));
    VN_CHECK(hipEventCreateWithFlags(&cev_, hipEventDisableTiming));
    for (auto& e : lev2_) VN_CHECK(hipEventCreateWithFlags(&e, hipEventDisableTiming));
    load_weights();
    alloc_state();
    // scratch slot: neutral sampling params
    sp_[scratch_] = SlotParams{0, 1 << 30, 0, -1, 25, 1.f, 1.f, 1.f, 0};
    for (int i = 0; i <= S_; ++i) dirty_slots_.push_back(i);
    sync_slot_params();
    VN_CHECK(hipStreamSynchronize(ls_));
    // capture one graph per row bucket (LM) and per codec bucket
    for (int b : kRowBuckets) {
      if (b > S_) break;
      hipGraph_t g;
      VN_CHECK(hipStreamBeginCapture(ls_, hipStreamCaptureModeThreadLocal));
      record_frame(b);
      VN_CHECK(hipStreamEndCapture(ls_, &g));
      hipGraphExec_t ge;
      VN_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
      VN_CHECK(hipGraphDestroy(g));
      frame_graphs_[b] = ge;
    }
    if (frame_graphs_.find(S_) == frame_graphs_.end()) {
      hipGraph_t g;
      VN_CHECK(hipStreamBeginCapture(ls_, hipStreamCaptureModeThreadLocal));
      record_frame(S_);
      VN_CHECK(hipStreamEndCapture(ls_, &g));
      hipGraphExec_t ge;
      VN_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
      VN_CHECK(hipGraphDestroy(g));
      frame_graphs_[S_] = ge;
    }
    for (int b : kCodecBuckets) {
      if (b > S_) break;
      hipGraph_t g;
      VN_CHECK(hipStreamBeginCapture(cs_, hipStreamCaptureModeThreadLocal));
      record_codec(b);
      VN_CHECK(hipStreamEndCapture(cs_, &g));
      hipGraphExec_t ge;
      VN_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
      VN_CHECK(hipGraphDestroy(g));
      codec_graphs_[b] = ge;
    }
    if (codec_graphs_.find(S_) == codec_graphs_.end()) {
      hipGraph_t g;
      VN_CHECK(hipStreamBeginCapture(cs_, hipStreamCaptureModeThreadLocal));
      record_codec(S_);
      VN_CHECK(hipStreamEndCapture(cs_, &g));
      hipGraphExec_t ge;
      VN_CHECK(hipGraphInstantiate(&ge, g, nullptr, nullptr, 0));
      VN_CHECK(hipGraphDestroy(g));
      codec_graphs_[S_] = ge;
    }
    slot_req_.assign(S_ + 1, nullptr);
  } catch (const std::exception& e) {
    *err = e.what();
    return false;
  }
  thr_ = std::thread([this] { run(); });
  return true;
}

HipEngine::~HipEngine() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    running_ = false;
  }
  cv_.notify_all();
  if (thr_.joinable()) thr_.join();
  for (auto& [b, g] : frame_graphs_) (void)hipGraphExecDestroy(g);
  for (auto& [b, g] : codec_graphs_) (void)hipGraphExecDestroy(g);
  if (ls_) (void)hipStreamSynchronize(ls_);
  if (cs_) (void)hipStreamSynchronize(cs_);
  for (void* p : allocs_) (void)hipFree(p);
  for (void* p : pins_) (void)hipHostFree(p);
  if (lev_) (void)hipEventDestroy(lev_);
  if (cev_) (void)hipEventDestroy(cev_);
  for (auto& e : lev2_)
    if (e) (void)hipEventDestroy(e);
  if (ls_) (void)hipStreamDestroy(ls_);
  if (cs_) (void)hipStreamDestroy(cs_);
  for (auto& [id, q] : live_) delete q;
  for (Req* q : pending_) delete q;
}

void HipEngine::sync_slot_params() {
  if (dirty_slots_.empty()) return;
  std::sort(dirty_slots_.begin(), dirty_slots_.end());
  dirty_slots_.erase(std::unique(dirty_slots_.begin(), dirty_slots_.end()), dirty_slots_.end());
  const int n = static_cast<int>(dirty_slots_.size());
  for (int i = 0; i < n; ++i) {
    const SlotParams& p = sp_[dirty_slots_[i]];
    h_sets_[i] = vn::SlotSet{dirty_slots_[i], p.nframe, p.cap, p.pos, p.anchor, p.top_k, p.temp, p.top_p, p.pen, 0,
                             p.seed};
  }
  dirty_slots_.clear();
  VN_CHECK(hipMemcpyAsync(d_sets_, h_sets_, n * sizeof(vn::SlotSet), hipMemcpyHostToDevice, ls_));
  vn::SlotArrays a{nframe_, cap_, pos_slot_, slot_anchor_, top_k_, temp_, top_p_, pen_, seed_};
  VN_CHECK(vn::set_slots(ls_, n, d_sets_, a));
  VN_CHECK(hipStreamSynchronize(ls_));
}

// Prefill a batch of new requests (slots already assigned). Eager launches on the LM stream.
void HipEngine::prefill(const std::vector<Req*>& batch) {
  using namespace vn;
  const double t0 = now_s();
  hipStream_t s = ls_;
  std::vector<int> ids, anc, slot, pos, last, lslot;
  for (Req* q : batch) {
    const int base = static_cast<int>(slot.size());
    ids.insert(ids.end(), q->r.rows.begin(), q->r.rows.end());
    for (int t = 0; t < q->T; ++t) {
      anc.push_back(q->r.voice >= 0 ? voices_.at(q->r.voice).anchor : -1);
      slot.push_back(q->slot);
      pos.push_back(t);
    }
    last.push_back(base + q->T - 1);
    lslot.push_back(q->slot);
  }
  const int M = static_cast<int>(slot.size()), nb = static_cast<int>(batch.size());
  VN_CHECK(hipMemcpyAsync(p_ids_, ids.data(), ids.size() * 4, hipMemcpyHostToDevice, s));
  VN_CHECK(hipMemcpyAsync(p_anchor_, anc.data(), M * 4, hipMemcpyHostToDevice, s));
  VN_CHECK(hipMemcpyAsync(p_slot_, slot.data(), M * 4, hipMemcpyHostToDevice, s));
  VN_CHECK(hipMemcpyAsync(p_pos_, pos.data(), M * 4, hipMemcpyHostToDevice, s));
  VN_CHECK(hipMemcpyAsync(p_last_, last.data(), nb * 4, hipMemcpyHostToDevice, s));
  VN_CHECK(hipMemcpyAsync(p_lslot_, lslot.data(), nb * 4, hipMemcpyHostToDevice, s));
  // zero the sampler history of the new slots
  for (Req* q : batch)
    VN_CHECK(hipMemsetAsync(counts_ + static_cast<size_t>(q->slot) * kNVQ * kAV, 0, kNVQ * kAV * 4, s));
  auto G = [&](const bf16_t* x, int ldx, int m, const bf16_t* w, int n, int k, void* y, int ldy, int epi, int nwk,
               const bf16_t* r = nullptr, int ldr = 0) {
    GemmArgs a{x, ldx, m, w, n, k, y, ldy, r, ldr};
    VN_CHECK(gemm_bf16(s, a, epi, nwk));
  };
  VN_CHECK(embed_rows(s, p_ids_, M, text_emb_, audio_emb_, anchors_, p_anchor_, p_x_));
  for (int l = 0; l < kL; ++l) {
    const BbLayer& L = bb_[l];
    VN_CHECK(rmsnorm(s, p_x_, kH, L.in_norm, p_n_, kH, M, kH, eps_, cfg_.rms_mode_bb, nullptr, nullptr));
    G(p_n_, kH, M, L.qkv, kQKV, kH, p_qkv_, kQKV, EPI_BF16, 4);
    VN_CHECK(attn_backbone(s, p_qkv_, M, p_slot_, p_pos_, l, L.q_norm, L.k_norm, history_, P_, p_o_, rope_cs_, 1, eps_));
    VN_CHECK(attn_backbone(s, p_qkv_, M, p_slot_, p_pos_, l, L.q_norm, L.k_norm, history_, P_, p_o_, rope_cs_, 2, eps_));
    G(p_o_, kH, M, L.o, kH, kH, p_x_, kH, EPI_RESID, 4, p_x_, kH);
    VN_CHECK(rmsnorm(s, p_x_, kH, L.post_norm, p_n_, kH, M, kH, eps_, cfg_.rms_mode_bb, nullptr, nullptr));
    G(p_n_, kH, M, L.gate_up, kFF, kH, p_f_, kFF, EPI_SWIGLU, 4);
    G(p_f_, kFF, M, L.down, kH, kFF, p_x_, kH, EPI_RESID, 8, p_x_, kH);
  }
  VN_CHECK(rmsnorm(s, p_x_, kH, bb_norm_, h_slot_, kH, nb, kH, eps_, cfg_.rms_mode_bb, p_last_, p_lslot_));
  for (Req* q : batch) {
    SlotParams& p = sp_[q->slot];
    p.nframe = 0;
    p.cap = q->cap;
    p.pos = q->T - 1;
    p.anchor = q->r.voice >= 0 ? voices_.at(q->r.voice).anchor : -1;
    p.top_k = std::max(0, std::min(q->r.sampling.top_k, kAV));
    p.temp = q->r.sampling.temperature;
    p.top_p = q->r.sampling.top_p;
    p.pen = q->r.sampling.rep_penalty;
    p.seed = q->r.seed;
    dirty_slots_.push_back(q->slot);
  }
  sync_slot_params();  // synchronizes the LM stream
  st_prefills_ += batch.size();
  st_t_prefill_ += now_s() - t0;
}

int64_t HipEngine::submit(Request&& r, std::string* err) {
  if (r.rows.empty() || r.rows.size() % 17) {
    *err = "prompt rows must be [T][17]";
    return 0;
  }
  const int T = static_cast<int>(r.rows.size() / 17);
  if (T + 2 > P_ || T > Mmax_) {
    *err = "prompt too long (" + std::to_string(T) + " tokens)";
    return 0;
  }
  if (r.voice >= static_cast<int>(voices_.size())) {
    *err = "unknown voice";
    return 0;
  }
  const Sampling& s = r.sampling;
  if (!(s.temperature >= 0.f) || !(s.top_p > 0.f && s.top_p <= 1.f) || !(s.rep_penalty > 0.f) ||
      !std::isfinite(s.temperature) || !std::isfinite(s.rep_penalty)) {
    *err = "invalid sampling settings";
    return 0;
  }
  Req* q = new Req();
  q->T = T;
  q->cap = std::max(0, std::min(r.max_frames, P_ - T - 1));
  q->r = std::move(r);
  q->t_submit = now_s();
  std::lock_guard<std::mutex> lk(mu_);
  if (!running_) {
    delete q;
    *err = "engine stopped";
    return 0;
  }
  q->id = next_id_++;
  live_[q->id] = q;
  pending_.push_back(q);
  cv_.notify_one();
  return q->id;
}

void HipEngine::cancel(int64_t id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = live_.find(id);
  if (it != live_.end()) it->second->cancelled = true;
}

void HipEngine::finalize(Req* q, int status, const std::string& msg) {
  if (q->done) return;
  q->done = true;
  if (q->r.on_done) q->r.on_done(status, msg, q->frames);
  if (q->slot >= 0) slot_req_[q->slot] = nullptr;
  q->slot = -1;
  // A cancelled row is dropped at once, while the frame launched ahead still lists it.
  for (auto& f : lm_q_) std::replace(f.rows.begin(), f.rows.end(), q, static_cast<Req*>(nullptr));
  st_done_++;
  std::lock_guard<std::mutex> lk(mu_);
  live_.erase(q->id);
  delete q;
}

void HipEngine::admit() {
  std::vector<Req*> batch;
  int tokens = 0;
  {
    std::lock_guard<std::mutex> lk(mu_);
    while (!pending_.empty() && static_cast<int>(batch.size()) < cfg_.max_admit) {
      Req* q = pending_.front();
      if (q->cancelled) {
        pending_.pop_front();
        batch.push_back(q);  // finalized below (no slot)
        continue;
      }
      int free_slot = -1;
      for (int i = 0; i < S_; ++i)
        if (!slot_req_[i]) {
          bool taken = false;
          for (Req* b : batch)
            if (b->slot == i) taken = true;
          if (!taken) { free_slot = i; break; }
        }
      if (free_slot < 0) break;
      if (tokens + q->T > Mmax_ && !batch.empty()) break;
      pending_.pop_front();
      q->slot = free_slot;
      tokens += q->T;
      batch.push_back(q);
    }
  }
  std::vector<Req*> go;
  for (size_t bi = 0; bi < batch.size(); ++bi) {
    Req* q = batch[bi];
    if (q->cancelled) {
      q->slot = -1;
      finalize(q, 1, "cancelled");
      continue;
    }
    const hipError_t rc = ensure_history(q->slot);
    if (rc == hipErrorOutOfMemory) {
      // Leave the slot unassigned and the worker available to existing requests.
      (void)hipGetLastError();
      bool busy = !go.empty();
      for (Req* held : slot_req_) busy = busy || held;
      if (busy) {  // no memory for one more slot: the rest wait for a slot in use to free
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t j = batch.size(); j-- > bi;) {
          batch[j]->slot = -1;
          pending_.push_front(batch[j]);
        }
        break;
      }
      q->slot = -1;
      finalize(q, 2, std::string("hipMalloc for slot history: ") + hipGetErrorString(rc));
      continue;
    }
    VN_CHECK(rc);
    slot_req_[q->slot] = q;
    go.push_back(q);
  }
  if (go.empty()) return;
  prefill(go);
  for (Req* q : go) {
    if (q->cap == 0) {
      q->gen_done = true;
    } else {
      active_.push_back(q);
      active_changed_ = true;
    }
  }
}

// One scheduler step of the LM: launch the next frame for the current rows (if any), then read back the oldest
// frame in flight once run_ahead + 1 frames are queued (or when no rows are left). With run_ahead = 1 the GPU
// already runs frame n + 1 while the host appends frame n's codes; a row that finished in frame n runs one extra
// frame whose codes are dropped (its slot state is reset at the next admission).
void HipEngine::lm_tick() {
  const size_t depth = static_cast<size_t>(std::max(0, std::min(cfg_.run_ahead, 1))) + 1;
  if (!active_.empty() && lm_q_.size() < depth) launch_frame();
  if (!lm_q_.empty() && (lm_q_.size() >= depth || active_.empty())) process_frame();
}

void HipEngine::launch_frame() {
  const int n = static_cast<int>(active_.size());
  const int R = row_bucket(n);
  if (active_changed_ || R != cur_R_) {
    for (int i = 0; i < R; ++i) h_slot_of_[i] = i < n ? active_[i]->slot : scratch_;
    VN_CHECK(hipMemcpyAsync(slot_of_, h_slot_of_, R * 4, hipMemcpyHostToDevice, ls_));
    // the copy reads the pinned buffer asynchronously: keep it stable until the stream passed it
    VN_CHECK(hipStreamSynchronize(ls_));
    active_changed_ = false;
    cur_R_ = R;
  }
  VN_CHECK(hipGraphLaunch(frame_graphs_.at(R), ls_));
  const int b = lm_buf_;
  lm_buf_ ^= 1;
  VN_CHECK(hipMemcpyAsync(h_codes2_[b], codes_, n * vn::kNVQ * 4, hipMemcpyDeviceToHost, ls_));
  VN_CHECK(hipMemcpyAsync(h_status2_[b], status_, n * 4, hipMemcpyDeviceToHost, ls_));
  VN_CHECK(hipEventRecord(lev2_[b], ls_));
  lm_q_.push_back(Inflight{active_, b});
}

void HipEngine::process_frame() {
  const double t0 = now_s();
  Inflight f = std::move(lm_q_.front());
  lm_q_.pop_front();
  VN_CHECK(hipEventSynchronize(lev2_[f.buf]));
  ++tick_;
  st_ticks_++;
  bool removed = false;
  const int n = static_cast<int>(f.rows.size());
  for (int i = 0; i < n; ++i) {
    Req* q = f.rows[i];
    if (!q || q->gen_done) continue;  // finished or dropped in an earlier frame: this was its run-ahead frame
    const int32_t* c = h_codes2_[f.buf] + i * vn::kNVQ;
    q->codes.insert(q->codes.end(), c, c + vn::kNVQ);
    q->frames++;
    st_frames_++;
    if (q->r.on_frame) q->r.on_frame(c);
    if (h_status2_[f.buf][i] || q->cancelled) {
      q->gen_done = true;
      removed = true;
    }
  }
  if (removed) {
    std::vector<Req*> keep;
    keep.reserve(active_.size());
    for (Req* q : active_)
      if (!q->gen_done) keep.push_back(q);
    active_.swap(keep);
    active_changed_ = true;
  }
  st_t_lm_ += now_s() - t0;
}

void HipEngine::launch_codec(const std::vector<Req*>& rows) {
  using namespace vnc;
  const int n = static_cast<int>(rows.size());
  const int Rc = codec_bucket(n);
  for (int i = 0; i < Rc; ++i) {
    int* cd = hc_codes_ + static_cast<size_t>(i) * K_ * kNQ;
    if (i < n) {
      Req* q = rows[i];
      const int k = std::min(K_, q->frames - q->decoded);
      std::memcpy(cd, q->codes.data() + static_cast<size_t>(q->decoded) * kNQ, k * kNQ * 4);
      std::memset(cd + k * kNQ, 0, (K_ - k) * kNQ * 4);
      hc_nvalid_[i] = k;
      hc_slot_[i] = q->slot;
      hc_reset_[i] = q->codec_fresh ? 1 : 0;
      q->codec_fresh = false;
      q->inflight = k;
    } else {
      std::memset(cd, 0, K_ * kNQ * 4);
      hc_nvalid_[i] = 0;
      hc_slot_[i] = scratch_;
      hc_reset_[i] = 0;
    }
  }
  VN_CHECK(hipMemcpyAsync(c_codes_, hc_codes_, static_cast<size_t>(Rc) * K_ * kNQ * 4, hipMemcpyHostToDevice, cs_));
  VN_CHECK(hipMemcpyAsync(c_nvalid_, hc_nvalid_, Rc * 4, hipMemcpyHostToDevice, cs_));
  VN_CHECK(hipMemcpyAsync(c_slot_, hc_slot_, Rc * 4, hipMemcpyHostToDevice, cs_));
  VN_CHECK(hipMemcpyAsync(c_reset_, hc_reset_, Rc * 4, hipMemcpyHostToDevice, cs_));
  VN_CHECK(hipGraphLaunch(codec_graphs_.at(Rc), cs_));
  VN_CHECK(hipMemcpyAsync(hc_pcm_, c_pcm_, static_cast<size_t>(n) * K_ * kSamplesPerFrame * 4, hipMemcpyDeviceToHost,
                          cs_));
  VN_CHECK(hipEventRecord(cev_, cs_));
  c_rows_ = rows;
  c_R_ = Rc;
  c_inflight_ = true;
  st_codec_calls_++;
}

void HipEngine::finish_codec() {
  if (!c_inflight_) return;
  const double t0 = now_s();
  VN_CHECK(hipEventSynchronize(cev_));
  st_t_codec_wait_ += now_s() - t0;
  c_inflight_ = false;
  const int n = static_cast<int>(c_rows_.size());
  const size_t stride = static_cast<size_t>(K_) * vnc::kSamplesPerFrame;
  std::vector<Req*> rows;
  rows.swap(c_rows_);
  for (int i = 0; i < n; ++i) {
    Req* q = rows[i];
    const int k = q->inflight;
    q->inflight = 0;
    q->decoded += k;
    if (!q->cancelled && k > 0 && q->r.on_audio) {
      if (q->t_first_audio == 0) q->t_first_audio = now_s();
      q->r.on_audio(hc_pcm_ + i * stride, k * vnc::kSamplesPerFrame);
    }
  }
  for (Req* q : rows) {
    if (q->gen_done && q->decoded >= q->frames) finalize(q, q->cancelled ? 1 : 0, q->cancelled ? "cancelled" : "");
  }
}

// Decide whether to start a codec call now (vendor cadence: every K ticks, plus the lead-in call for a row without
// audio once it has `leadin` frames); finished rows are flushed at once.
void HipEngine::maybe_codec(bool force) {
  if (c_inflight_) {
    if (!cfg_.async_codec || force || hipEventQuery(cev_) == hipSuccess) {
      finish_codec();
    } else {
      if (force || (tick_ % K_ == 0)) codec_due_ = true;
      return;
    }
  }
  bool trigger = force || codec_due_ || (tick_ % K_ == 0);
  std::vector<Req*> rows;
  for (int s = 0; s < S_; ++s) {
    Req* q = slot_req_[s];
    if (!q) continue;
    const int pend = q->frames - q->decoded;
    if (q->cancelled && q->gen_done && pend >= 0 && !q->inflight) {
      // a cancelled row needs no more audio: drop it at once
      finalize(q, 1, "cancelled");
      continue;
    }
    if (pend <= 0) {
      if (q->gen_done && !q->inflight) finalize(q, 0, "");
      continue;
    }
    if (q->decoded == 0 && pend >= cfg_.leadin) trigger = true;
    if (q->gen_done) trigger = true;
    rows.push_back(q);
  }
  if (!trigger || rows.empty()) return;
  codec_due_ = false;
  launch_codec(rows);
  if (!cfg_.async_codec) finish_codec();
}

void HipEngine::run() {
  try {
    VN_CHECK(hipSetDevice(cfg_.device));
    for (;;) {
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] {
          if (!running_) return true;
          if (!pending_.empty()) return true;
          return !active_.empty() || !lm_q_.empty() || c_inflight_ || std::any_of(slot_req_.begin(), slot_req_.end(),
                                                                [](Req* q) { return q != nullptr; });
        });
        if (!running_) break;
      }
      admit();
      if (!active_.empty() || !lm_q_.empty()) {
        const uint64_t t = tick_;
        lm_tick();
        if (tick_ != t) maybe_codec(false);
      } else {
        // no LM work: flush codec work (finished rows) and wait for the call in flight
        if (c_inflight_) finish_codec();
        maybe_codec(true);
        if (c_inflight_) finish_codec();
      }
    }
    if (c_inflight_) finish_codec();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "vieneu-hip engine thread died: %s\n", e.what());
    std::vector<Req*> all;
    {
      std::lock_guard<std::mutex> lk(mu_);
      running_ = false;
      for (auto& [id, q] : live_) all.push_back(q);
      pending_.clear();
    }
    for (Req* q : all) finalize(q, 2, e.what());
  }
}

std::string HipEngine::stats_json() {
  char buf[512];
  std::snprintf(buf, sizeof buf,
                "{\"ticks\":%llu,\"frames\":%llu,\"codec_calls\":%llu,\"prefills\":%llu,\"done\":%llu,"
                "\"t_lm_s\":%.3f,\"t_prefill_s\":%.3f,\"t_codec_wait_s\":%.3f,\"active\":%zu}",
                (unsigned long long)st_ticks_.load(), (unsigned long long)st_frames_.load(),
                (unsigned long long)st_codec_calls_.load(), (unsigned long long)st_prefills_.load(),
                (unsigned long long)st_done_.load(), st_t_lm_, st_t_prefill_, st_t_codec_wait_, active_.size());
  return buf;
}

// ---------------------------------------------------------------------------------------------------------------
// Test hooks (engine idle).
int HipEngine::test_prefill(const int32_t* rows, int T, int voice, float* hidden768) {
  try {
    Req q;
    q.T = T;
    q.slot = 0;
    q.cap = P_ - T - 1;
    q.r.rows.assign(rows, rows + 17 * T);
    q.r.voice = voice;
    prefill({&q});
    std::vector<bf16_t> h(vn::kH);
    VN_CHECK(hipMemcpy(h.data(), h_slot_, vn::kH * 2, hipMemcpyDeviceToHost));
    for (int i = 0; i < vn::kH; ++i) {
      uint32_t u = static_cast<uint32_t>(h[i]) << 16;
      std::memcpy(&hidden768[i], &u, 4);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_prefill: %s\n", e.what());
    return -1;
  }
}

int HipEngine::test_frames(int n, const Sampling& s, uint64_t seed, int32_t* codes, int32_t* eos, float* hidden) {
  try {
    SlotParams& p = sp_[0];
    p.top_k = s.top_k;
    p.temp = s.temperature;
    p.top_p = s.top_p;
    p.pen = s.rep_penalty;
    p.seed = seed;
    p.cap = 1 << 30;
    dirty_slots_.push_back(0);
    sync_slot_params();
    h_slot_of_[0] = 0;
    VN_CHECK(hipMemcpyAsync(slot_of_, h_slot_of_, 4, hipMemcpyHostToDevice, ls_));
    cur_R_ = 0;
    active_changed_ = true;
    std::vector<bf16_t> h(vn::kH);
    std::vector<float> tl(vn::kTVP);
    for (int f = 0; f < n; ++f) {
      VN_CHECK(hipGraphLaunch(frame_graphs_.at(1), ls_));
      VN_CHECK(hipStreamSynchronize(ls_));
      VN_CHECK(hipMemcpy(codes + f * vn::kNVQ, codes_, vn::kNVQ * 4, hipMemcpyDeviceToHost));
      VN_CHECK(hipMemcpy(tl.data(), tlogits_, vn::kTVP * 4, hipMemcpyDeviceToHost));
      int bi = 0;
      for (int j = 1; j < vn::kTV; ++j)
        if (tl[j] > tl[bi]) bi = j;
      eos[f] = bi == vn::kSGE;
      VN_CHECK(hipMemcpy(h.data(), h_slot_, vn::kH * 2, hipMemcpyDeviceToHost));
      for (int i = 0; i < vn::kH; ++i) {
        uint32_t u = static_cast<uint32_t>(h[i]) << 16;
        std::memcpy(&hidden[static_cast<size_t>(f) * vn::kH + i], &u, 4);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_frames: %s\n", e.what());
    return -1;
  }
}

int HipEngine::test_codec(const int32_t* codes, int n, float* pcm) {
  try {
    Req q;
    q.slot = 0;
    q.codes.assign(codes, codes + static_cast<size_t>(n) * 16);
    q.frames = n;
    q.codec_fresh = true;
    int out = 0;
    while (q.decoded < q.frames) {
      launch_codec({&q});
      VN_CHECK(hipEventSynchronize(cev_));
      c_inflight_ = false;
      c_rows_.clear();
      std::memcpy(pcm + static_cast<size_t>(out) * vnc::kSamplesPerFrame, hc_pcm_,
                  static_cast<size_t>(q.inflight) * vnc::kSamplesPerFrame * 4);
      out += q.inflight;
      q.decoded += q.inflight;
      q.inflight = 0;
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_codec: %s\n", e.what());
    return -1;
  }
}

// Teacher-forced frames on slot 0 (after test_prefill): the sampler emits forced[f][16] and dumps the raw logits
// [n][16][1024]; frames run eagerly (record_frame outside capture) with the test pointers set.
int HipEngine::test_frames_tf(int n, const int32_t* forced, float* logits, int32_t* eos, float* hidden) {
  try {
    int* dforce = nullptr;
    float* ddump = nullptr;
    VN_CHECK(hipMalloc(&dforce, static_cast<size_t>(S_ + 1) * vn::kNVQ * 4));
    VN_CHECK(hipMalloc(&ddump, static_cast<size_t>(vn::kNVQ) * vn::kAV * 4));
    SlotParams& p = sp_[0];
    p.top_k = 0; p.temp = 0.f; p.top_p = 1.f; p.pen = 1.f; p.seed = 0; p.cap = 1 << 30;
    dirty_slots_.push_back(0);
    sync_slot_params();
    h_slot_of_[0] = 0;
    VN_CHECK(hipMemcpyAsync(slot_of_, h_slot_of_, 4, hipMemcpyHostToDevice, ls_));
    cur_R_ = 0;
    active_changed_ = true;
    t_force_ = dforce;
    t_dump_ = ddump;
    std::vector<vn::bf16_t> h(vn::kH);
    std::vector<float> tl(vn::kTVP);
    for (int f = 0; f < n; ++f) {
      VN_CHECK(hipMemcpy(dforce, forced + static_cast<size_t>(f) * vn::kNVQ, vn::kNVQ * 4, hipMemcpyHostToDevice));
      record_frame(1);
      VN_CHECK(hipStreamSynchronize(ls_));
      VN_CHECK(hipMemcpy(logits + static_cast<size_t>(f) * vn::kNVQ * vn::kAV, ddump, vn::kNVQ * vn::kAV * 4,
                         hipMemcpyDeviceToHost));
      VN_CHECK(hipMemcpy(tl.data(), tlogits_, vn::kTVP * 4, hipMemcpyDeviceToHost));
      int bi = 0;
      for (int j = 1; j < vn::kTV; ++j)
        if (tl[j] > tl[bi]) bi = j;
      eos[f] = bi == vn::kSGE;
      VN_CHECK(hipMemcpy(h.data(), h_slot_, vn::kH * 2, hipMemcpyDeviceToHost));
      for (int i = 0; i < vn::kH; ++i) {
        uint32_t u = static_cast<uint32_t>(h[i]) << 16;
        std::memcpy(&hidden[static_cast<size_t>(f) * vn::kH + i], &u, 4);
      }
    }
    t_force_ = nullptr;
    t_dump_ = nullptr;
    (void)hipFree(dforce);
    (void)hipFree(ddump);
    return 0;
  } catch (const std::exception& e) {
    t_force_ = nullptr;
    t_dump_ = nullptr;
    std::fprintf(stderr, "test_frames_tf: %s\n", e.what());
    return -1;
  }
}

// S0 microbench (engine idle): mean ms per LM frame-graph replay for bucket R with every row at position ~pos0,
// and per codec-graph replay for R rows x K valid frames. out[0] = LM ms, out[1] = codec ms.
int HipEngine::bench(int R, int pos0, int iters, double* out) {
  try {
    if (R < 1 || R > S_) throw std::runtime_error("invalid benchmark rows");
    for (int i = 0; i < R; ++i) VN_CHECK(ensure_history(i));
    const int Rb = row_bucket(R), Rc = codec_bucket(R);
    for (int i = 0; i < Rb; ++i) {
      sp_[i < R ? i : scratch_] = SlotParams{0, 1 << 30, pos0, -1, 25, 0.8f, 0.95f, 1.2f, 1234ull + i};
      dirty_slots_.push_back(i < R ? i : scratch_);
    }
    sync_slot_params();
    for (int i = 0; i < Rb; ++i) h_slot_of_[i] = i < R ? i : scratch_;
    VN_CHECK(hipMemcpy(slot_of_, h_slot_of_, Rb * 4, hipMemcpyHostToDevice));
    cur_R_ = 0;
    active_changed_ = true;
    hipEvent_t a, b;
    VN_CHECK(hipEventCreate(&a));
    VN_CHECK(hipEventCreate(&b));
    VN_CHECK(hipGraphLaunch(frame_graphs_.at(Rb), ls_));  // warm
    VN_CHECK(hipEventRecord(a, ls_));
    for (int i = 0; i < iters; ++i) VN_CHECK(hipGraphLaunch(frame_graphs_.at(Rb), ls_));
    VN_CHECK(hipEventRecord(b, ls_));
    VN_CHECK(hipEventSynchronize(b));
    float ms = 0;
    VN_CHECK(hipEventElapsedTime(&ms, a, b));
    out[0] = ms / iters;
    for (int i = 0; i < Rc; ++i) {
      std::memset(hc_codes_ + static_cast<size_t>(i) * K_ * vnc::kNQ, 0, K_ * vnc::kNQ * 4);
      hc_nvalid_[i] = i < R ? K_ : 0;
      hc_slot_[i] = i < R ? i : scratch_;
      hc_reset_[i] = 1;
    }
    VN_CHECK(hipMemcpyAsync(c_codes_, hc_codes_, static_cast<size_t>(Rc) * K_ * vnc::kNQ * 4, hipMemcpyHostToDevice, cs_));
    VN_CHECK(hipMemcpyAsync(c_nvalid_, hc_nvalid_, Rc * 4, hipMemcpyHostToDevice, cs_));
    VN_CHECK(hipMemcpyAsync(c_slot_, hc_slot_, Rc * 4, hipMemcpyHostToDevice, cs_));
    VN_CHECK(hipMemcpyAsync(c_reset_, hc_reset_, Rc * 4, hipMemcpyHostToDevice, cs_));
    VN_CHECK(hipGraphLaunch(codec_graphs_.at(Rc), cs_));
    for (int i = 0; i < Rc; ++i) hc_reset_[i] = 0;
    VN_CHECK(hipMemcpyAsync(c_reset_, hc_reset_, Rc * 4, hipMemcpyHostToDevice, cs_));
    VN_CHECK(hipEventRecord(a, cs_));
    for (int i = 0; i < iters; ++i) VN_CHECK(hipGraphLaunch(codec_graphs_.at(Rc), cs_));
    VN_CHECK(hipEventRecord(b, cs_));
    VN_CHECK(hipEventSynchronize(b));
    VN_CHECK(hipEventElapsedTime(&ms, a, b));
    out[1] = ms / iters;
    (void)hipEventDestroy(a);
    (void)hipEventDestroy(b);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench: %s\n", e.what());
    return -1;
  }
}

}  // namespace

std::unique_ptr<Engine> Engine::create(const EngineConfig& cfg, std::string* err) {
  auto e = std::make_unique<HipEngine>();
  if (!e->init(cfg, err)) return nullptr;
  return e;
}

}  // namespace vnh

// ---------------------------------------------------------------------------------------------------------------
// C test ABI (ctypes parity harness and the lane's direct-load bench; not part of multimodal.h). Compiled only into
// the standalone tools/build_vnh.sh library (-DVNH_EXPORT_TEST_ABI), never into libmultimodal (no extra ABI symbols).
#if defined(VNH_EXPORT_TEST_ABI)
extern "C" {
struct vnh_handle {
  std::unique_ptr<vnh::Engine> e;
};
__attribute__((visibility("default"))) void* vnh_open(const char* pack, int max_rows, int max_pos, int async_codec,
                                                      int rms_bb, int rms_ad, char* err, int errlen) {
  vnh::EngineConfig c;
  c.pack_path = pack;
  c.max_rows = max_rows;
  c.max_pos = max_pos;
  c.async_codec = async_codec != 0;
  c.rms_mode_bb = rms_bb;
  c.rms_mode_ad = rms_ad;
  std::string e;
  auto eng = vnh::Engine::create(c, &e);
  if (!eng) {
    std::snprintf(err, errlen, "%s", e.c_str());
    return nullptr;
  }
  auto* h = new vnh_handle{std::move(eng)};
  return h;
}
__attribute__((visibility("default"))) void vnh_close(void* h) { delete static_cast<vnh_handle*>(h); }
__attribute__((visibility("default"))) int vnh_test_prefill(void* h, const int32_t* rows, int T, int voice,
                                                            float* out) {
  return static_cast<vnh_handle*>(h)->e->test_prefill(rows, T, voice, out);
}
__attribute__((visibility("default"))) int vnh_test_frames(void* h, int n, float temp, int top_k, float top_p,
                                                           float pen, uint64_t seed, int32_t* codes, int32_t* eos,
                                                           float* hidden) {
  vnh::Sampling s{temp, top_k, top_p, pen};
  return static_cast<vnh_handle*>(h)->e->test_frames(n, s, seed, codes, eos, hidden);
}
__attribute__((visibility("default"))) int vnh_test_frames_tf(void* h, int n, const int32_t* forced, float* logits,
                                                              int32_t* eos, float* hidden) {
  return static_cast<vnh_handle*>(h)->e->test_frames_tf(n, forced, logits, eos, hidden);
}
__attribute__((visibility("default"))) int vnh_bench(void* h, int R, int pos0, int iters, double* out) {
  return static_cast<vnh_handle*>(h)->e->bench(R, pos0, iters, out);
}
__attribute__((visibility("default"))) int vnh_test_codec(void* h, const int32_t* codes, int n, float* pcm) {
  return static_cast<vnh_handle*>(h)->e->test_codec(codes, n, pcm);
}
// Blocking synthesis through the scheduler (thread-safe; call from many threads for batching tests).
// Returns frames generated (>= 0) or -1. pcm gets min(total, max_samples) samples; codes gets min(frames, max_frames).
__attribute__((visibility("default"))) int vnh_synth(void* h, const int32_t* rows, int T, int voice, float temp,
                                                     int top_k, float top_p, float pen, uint64_t seed, int max_frames,
                                                     float* pcm, int max_samples, int* n_samples, int32_t* codes,
                                                     int max_codes_frames, double* t_first, double* t_total) {
  auto* hd = static_cast<vnh_handle*>(h);
  struct St {
    std::mutex m;
    std::condition_variable cv;
    bool done = false;
    int status = 0, frames = 0, ns = 0, nf = 0;
    double t0 = 0, t1 = 0, t2 = 0;
  } st;
  st.t0 = vnh::now_s();
  vnh::Request r;
  r.rows.assign(rows, rows + 17 * T);
  r.voice = voice;
  r.sampling = vnh::Sampling{temp, top_k, top_p, pen};
  r.seed = seed;
  r.max_frames = max_frames;
  r.on_audio = [&](const float* p, int n) {
    if (st.t1 == 0) st.t1 = vnh::now_s();
    const int k = std::max(0, std::min(n, max_samples - st.ns));
    if (pcm && k) std::memcpy(pcm + st.ns, p, k * 4);
    st.ns += n;
  };
  r.on_frame = [&](const int32_t* c) {
    if (codes && st.nf < max_codes_frames) std::memcpy(codes + st.nf * 16, c, 64);
    st.nf++;
  };
  r.on_done = [&](int status, const std::string&, int frames) {
    std::lock_guard<std::mutex> lk(st.m);
    st.status = status;
    st.frames = frames;
    st.t2 = vnh::now_s();
    st.done = true;
    st.cv.notify_all();
  };
  std::string err;
  if (!hd->e->submit(std::move(r), &err)) return -1;
  std::unique_lock<std::mutex> lk(st.m);
  st.cv.wait(lk, [&] { return st.done; });
  if (n_samples) *n_samples = std::min(st.ns, max_samples);
  if (t_first) *t_first = st.t1 > 0 ? st.t1 - st.t0 : -1;
  if (t_total) *t_total = st.t2 - st.t0;
  return st.status == 0 ? st.frames : -1;
}
__attribute__((visibility("default"))) int vnh_stats(void* h, char* out, int len) {
  std::string s = static_cast<vnh_handle*>(h)->e->stats_json();
  std::snprintf(out, len, "%s", s.c_str());
  return 0;
}
}
#endif  // VNH_EXPORT_TEST_ABI
