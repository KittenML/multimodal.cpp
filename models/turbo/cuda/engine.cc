// Turbo CUDA engine. See engine.h.
#include "engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <nlohmann/json.hpp>

#include "common.h"
#include "pack.h"
#include "perth.h"
#include "s3gen.h"
#include "tokenizer.h"
#include "turbo_t3.h"
#include "multimodal.h"

namespace turbo {

namespace {

constexpr int kStartTok = 6561;
constexpr int kStopTok = 6562;
constexpr int kHeadPad = 6592;
constexpr int kD = 1024;
constexpr int kMaxL = 2048;      // T3 attended positions (prefix + suffix), t3_kernels.cuh MAXL
constexpr int kPage = 64;
constexpr size_t kPageBytes = (size_t)kPage * kD * 4 * 2 * 24;  // K and V, 24 layers

double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct Req {
  uint64_t id = 0;
  std::string text;
  std::vector<int32_t> text_tokens;
  Sampling s;
  DoneFn done;
  std::atomic<bool> cancelled{false};
  int slot = -1;
  std::vector<int> speech;  // sampled tokens (incl. a final stop token if any)
  std::vector<float> mel;   // flow output, [80][Tm]
  std::chrono::steady_clock::time_point t0;
  Result res;
};

}  // namespace

struct Engine::Impl {
  EngineConfig cfg;
  Engine* owner;
  std::unique_ptr<Pack> pack;
  std::unique_ptr<Gpt2Tokenizer> tok;
  std::unique_ptr<S3Gen> s3;   // flow stage (render thread)
  std::unique_ptr<S3Gen> voc;  // HiFT stage (vocoder thread), own stream and handles
  std::unique_ptr<Perth> perth;
  void* t3 = nullptr;
  float* head_w = nullptr;
  float* head_b = nullptr;
  int prefix_len = 0;
  int max_suffix = 0;
  int max_text = 0;

  mutable std::mutex mu;
  std::condition_variable cv_decode, cv_render, cv_voc, cv_post;
  std::deque<std::shared_ptr<Req>> pending;      // submitted, waiting for a slot
  std::deque<std::shared_ptr<Req>> render_q;     // T3 done
  std::deque<std::shared_ptr<Req>> voc_q;        // flow done (mel)
  std::deque<std::shared_ptr<Req>> post_q;       // vocoded
  std::unordered_map<uint64_t, std::shared_ptr<Req>> live;
  std::vector<std::shared_ptr<Req>> slots;       // decode thread only
  std::atomic<bool> stop{false};
  std::thread th_decode, th_render, th_voc, th_post;
  std::string fatal;  // a device error stops the engine (sticky)

  // stats
  std::atomic<uint64_t> n_done{0}, n_failed{0}, n_cancelled{0}, n_rejected{0}, n_steps{0}, n_preempt{0};
  std::atomic<uint64_t> step_rows{0};
  std::atomic<uint64_t> render_batches{0}, render_rows{0};
  std::atomic<int> decoding{0};  // rows in T3 slots
  double enc_ms = 0, est_ms = 0, hift_ms = 0, perth_ms = 0;  // render/post threads (guarded by mu)

  Impl(const EngineConfig& c, Engine* o) : cfg(c), owner(o) {}

  void load() {
    TB_CUDA(cudaSetDevice(cfg.device));
    // desc.pack is either the FP32 pack directory or the Chatterbox Turbo GGUF shared with the GGML route
    const std::string& pd = cfg.pack_dir;
    const bool gguf = pd.size() > 5 && pd.compare(pd.size() - 5, 5, ".gguf") == 0;
    pack.reset(new Pack(gguf ? pd : pd + "/turbo-x-f32.safetensors"));
    if (gguf) tok.reset(new Gpt2Tokenizer(Gpt2Tokenizer::FromText{}, pack->tokenizer_json()));
    else tok.reset(new Gpt2Tokenizer(pd + "/tokenizer/tokenizer.json"));
    // ---- T3 weights (device copies owned by the pack) ----
    const HostTensor& hw = pack->f32("t3.head.w");
    TB_CHECK(hw.shape.size() == 2 && hw.shape[0] == 6563 && hw.shape[1] == kD, "t3.head.w must be [6563, 1024]");
    {
      std::vector<float> wt((size_t)kD * kHeadPad, 0.f), bt(kHeadPad, 0.f);
      const float* w = reinterpret_cast<const float*>(hw.data);
      for (int v = 0; v < 6563; ++v)
        for (int d = 0; d < kD; ++d) wt[(size_t)d * kHeadPad + v] = w[(size_t)v * kD + d];
      const HostTensor& hb = pack->f32("t3.head.b");
      std::memcpy(bt.data(), hb.data, hb.bytes);
      TB_CUDA(cudaMalloc(&head_w, wt.size() * 4));
      TB_CUDA(cudaMalloc(&head_b, bt.size() * 4));
      TB_CUDA(cudaMemcpy(head_w, wt.data(), wt.size() * 4, cudaMemcpyHostToDevice));
      TB_CUDA(cudaMemcpy(head_b, bt.data(), bt.size() * 4, cudaMemcpyHostToDevice));
    }
    std::vector<uint64_t> ptrs;
    auto P = [&](const std::string& n) { ptrs.push_back((uint64_t)(uintptr_t)pack->dev(n)); };
    const bool q8 = cfg.t3_q8 && cfg.t3_cublas == 0 && pack->has("t3.h.0.attn.q8");
    const bool text_q8 = q8 && pack->has("t3.text_emb.q8");
    P("t3.wpe");
    if (text_q8) ptrs.push_back(0);
    else P("t3.text_emb");
    P("t3.speech_emb");
    P("t3.ln_f.w");
    P("t3.ln_f.b");
    ptrs.push_back((uint64_t)(uintptr_t)head_w);
    ptrs.push_back((uint64_t)(uintptr_t)head_b);
    std::vector<uint64_t> q8p;
    for (int l = 0; l < 24; ++l) {
      const std::string p = "t3.h." + std::to_string(l) + ".";
      for (const char* n : {"ln_1.w", "ln_1.b", "attn.w", "attn.b", "proj.w", "proj.b", "ln_2.w", "ln_2.b", "fc.w",
                            "fc.b", "fcp.w", "fcp.b"}) {
        const std::string s(n);
        if (q8 && s.size() > 2 && s.compare(s.size() - 2, 2, ".w") == 0 && s != "ln_1.w" && s != "ln_2.w") {
          ptrs.push_back(0);  // Q8_0 copy below instead of the FP32 matrix
          q8p.push_back((uint64_t)(uintptr_t)pack->dev_raw(p + s.substr(0, s.size() - 2) + ".q8"));
        } else {
          P(p + s);
        }
      }
    }
    if (q8) TB_CHECK(pack->get("t3.h.0.attn.q8").shape == std::vector<int64_t>({3 * kD, kD}), "t3 c_attn layout");
    else TB_CHECK(pack->f32("t3.h.0.attn.w").shape == std::vector<int64_t>({kD, 3 * kD}), "t3 c_attn layout");
    const HostTensor& pre = pack->f32("t3.prefix");
    TB_CHECK(pre.shape.size() == 2 && pre.shape[1] == kD, "t3.prefix must be [P, 1024]");
    prefix_len = (int)pre.shape[0];
    max_suffix = kMaxL - prefix_len;
    max_text = std::min(max_suffix - 1 - cfg.max_new, cfg.max_rows - 1);
    TB_CHECK(max_text >= 32, "T3 geometry leaves no room for text");
    const int pages = (int)std::max<double>(16.0, cfg.kv_gib * (1ull << 30) / (double)kPageBytes);
    if (!std::getenv("TURBO_T3_CUBLAS"))  // the T3 engine (shared C ABI with the HIP lane) reads its switch here
      setenv("TURBO_T3_CUBLAS", std::to_string(cfg.t3_cublas).c_str(), 1);
    t3 = t3_create(ptrs.data(), (int)ptrs.size(), cfg.max_slots, max_suffix, cfg.max_rows, pages);
    TB_CHECK(t3, std::string("t3_create: ") + t3_last_error());
    if (q8) TB_CHECK(t3_set_q8(t3, q8p.data(), (int)q8p.size()) == 0, std::string("t3_set_q8: ") + t3_last_error());
    if (text_q8) t3_set_text_q8(t3, pack->dev_raw("t3.text_emb.q8"));
    t3_set_graphs(t3, cfg.graphs ? 1 : 0);
    TB_CUDA(cudaStreamSynchronize(nullptr));  // the weights are on the card before the prefix is computed from them
    TB_CHECK(t3_set_prefix(t3, reinterpret_cast<const float*>(pre.data), prefix_len) == 0,
             std::string("t3_set_prefix: ") + t3_last_error());
    // ---- render + watermark ----
    // stream priorities (render-bound pipeline): flow highest, then vocoder + Perth, T3 decode lowest
    auto envi = [](const char* n, int d) { const char* v = std::getenv(n); return v ? std::atoi(v) : d; };
    s3.reset(new S3Gen(*pack, envi("TURBO_FLOW_PRIO", 2), 1));
    voc.reset(new S3Gen(*pack, envi("TURBO_VOC_PRIO", 1), 2));
    if (cfg.watermark) perth.reset(new Perth(*pack, envi("TURBO_VOC_PRIO", 1)));
    slots.assign(cfg.max_slots, nullptr);
    pack->release_host();  // every tensor is on the device now: the 2 GB of mapped pages leave the RSS
    th_decode = std::thread([this] { decode_loop(); });
    th_render = std::thread([this] { render_loop(); });
    th_voc = std::thread([this] { voc_loop(); });
    th_post = std::thread([this] { post_loop(); });
  }

  void finish(const std::shared_ptr<Req>& r, int status, const std::string& err) {
    r->res.status = status;
    r->res.error = err;
    {
      std::lock_guard<std::mutex> lk(mu);
      live.erase(r->id);
    }
    if (status == 0) n_done++;
    else if (status == MM_ERR_CANCELLED) n_cancelled++;
    else n_failed++;
    owner->inflight_--;
    if (r->done) r->done(r->id, std::move(r->res));
  }

  // ------------------------------------------------------------------ decode thread
  void decode_loop() {
    cudaSetDevice(cfg.device);
    std::vector<int> out(3 * (cfg.max_slots + 8));
    while (!stop) {
      // admit
      {
        std::unique_lock<std::mutex> lk(mu);
        bool any_active = std::any_of(slots.begin(), slots.end(), [](auto& s) { return s != nullptr; });
        if (!any_active && pending.empty())
          cv_decode.wait(lk, [&] { return stop.load() || !pending.empty(); });
        if (stop) break;
        while (!pending.empty()) {
          auto r = pending.front();
          if (r->cancelled) {
            pending.pop_front();
            lk.unlock();
            finish(r, MM_ERR_CANCELLED, "cancelled");
            lk.lock();
            continue;
          }
          int s = -1;
          for (int i = 0; i < cfg.max_slots; ++i)
            if (!slots[i]) { s = i; break; }
          if (s < 0) break;
          const int rc = t3_admit(t3, s, r->text_tokens.data(), (int)r->text_tokens.size(), r->s.temperature,
                                  r->s.top_k, r->s.top_p, r->s.repetition_penalty, r->s.seed, cfg.max_new);
          if (rc == 1) break;  // KV pool full: wait for a release
          pending.pop_front();
          if (rc != 0) {
            lk.unlock();
            finish(r, MM_ERR_INTERNAL, std::string("t3_admit: ") + t3_last_error());
            lk.lock();
            continue;
          }
          r->slot = s;
          r->speech.clear();
          r->res.t_admit_ms = ms_since(r->t0);
          slots[s] = r;
        }
      }
      // cancelled rows leave at the step boundary
      for (int i = 0; i < cfg.max_slots; ++i)
        if (slots[i] && slots[i]->cancelled) {
          t3_release(t3, i);
          auto r = slots[i];
          slots[i] = nullptr;
          finish(r, MM_ERR_CANCELLED, "cancelled");
        }
      int nact = 0;
      for (auto& sl : slots) nact += sl != nullptr;
      decoding = nact;
      if (!nact) continue;
      const int n = t3_step(t3, out.data(), (int)out.size() / 3);
      if (n < 0) {
        fail_all(std::string("t3_step: ") + t3_last_error());
        return;
      }
      n_steps++;
      step_rows += n;
      for (int k = 0; k < n; ++k) {
        const int s = out[3 * k], tk = out[3 * k + 1], dn = out[3 * k + 2];
        if (s < 0 || s >= cfg.max_slots || !slots[s]) continue;
        auto& r = slots[s];
        if (tk == -2) {  // preempted (KV pool exhausted): restart from scratch later, same seed -> same tokens
          n_preempt++;
          auto rr = r;
          slots[s] = nullptr;
          std::lock_guard<std::mutex> lk(mu);
          pending.push_front(rr);
          continue;
        }
        if (tk >= 0) r->speech.push_back(tk);
        if (dn) {
          t3_release(t3, s);
          auto rr = r;
          slots[s] = nullptr;
          rr->res.t_decode_done_ms = ms_since(rr->t0);
          {
            std::lock_guard<std::mutex> lk(mu);
            render_q.push_back(rr);
          }
          cv_render.notify_one();
        }
      }
    }
  }

  void fail_all(const std::string& why) {
    std::vector<std::shared_ptr<Req>> all;
    {
      std::lock_guard<std::mutex> lk(mu);
      fatal = why;
      for (auto& kv : live) all.push_back(kv.second);
      pending.clear();
      render_q.clear();
      voc_q.clear();
      post_q.clear();
      stop = true;
    }
    cv_render.notify_all();
    cv_voc.notify_all();
    cv_post.notify_all();
    for (auto& r : all) finish(r, MM_ERR_DEVICE_LOST, why);
  }

  // ------------------------------------------------------------------ render thread
  void render_loop() {
    cudaSetDevice(cfg.device);
    while (true) {
      std::vector<std::shared_ptr<Req>> batch;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_render.wait(lk, [&] { return stop.load() || !render_q.empty(); });
        if (stop) return;
        if (cfg.render_wait_ms > 0 && (int)render_q.size() < cfg.render_min && decoding.load() > 0) {
          const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(cfg.render_wait_ms);
          cv_render.wait_until(lk, until, [&] {
            return stop.load() || (int)render_q.size() >= cfg.render_min || decoding.load() == 0;
          });
          if (stop) return;
        }
        while (!render_q.empty() && (int)batch.size() < cfg.render_batch) {
          batch.push_back(render_q.front());
          render_q.pop_front();
        }
      }
      std::vector<RenderJob> jobs(batch.size());
      std::vector<RenderJob*> jp;
      std::vector<std::shared_ptr<Req>> keep;
      for (size_t i = 0; i < batch.size(); ++i) {
        auto& r = batch[i];
        if (r->cancelled) {
          finish(r, MM_ERR_CANCELLED, "cancelled");
          continue;
        }
        RenderJob& j = jobs[keep.size()];
        for (int t : r->speech)
          if (t < 6561) j.tokens.push_back(t);  // drop start/stop (reference: speech_tokens[speech_tokens < 6561])
        j.seed = r->s.seed;
        r->res.n_speech_tokens = (int)j.tokens.size();
        jp.push_back(&j);
        keep.push_back(r);
      }
      if (jp.empty()) continue;
      RenderStats st;
      try {
        s3->flow(jp, &st);
      } catch (const std::exception& e) {
        fail_all(std::string("render: ") + e.what());
        return;
      }
      render_batches++;
      render_rows += jp.size();
      {
        std::lock_guard<std::mutex> lk(mu);
        enc_ms += st.encoder_ms;
        est_ms += st.estimator_ms;
        for (size_t i = 0; i < keep.size(); ++i) {
          keep[i]->mel = std::move(jp[i]->mel);
          voc_q.push_back(keep[i]);
        }
      }
      cv_voc.notify_one();
    }
  }

  // ------------------------------------------------------------------ vocoder thread (HiFT)
  void voc_loop() {
    cudaSetDevice(cfg.device);
    while (true) {
      std::shared_ptr<Req> r;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_voc.wait(lk, [&] { return stop.load() || !voc_q.empty(); });
        if (stop) return;
        r = voc_q.front();
        voc_q.pop_front();
      }
      if (r->cancelled) {
        finish(r, MM_ERR_CANCELLED, "cancelled");
        continue;
      }
      RenderJob j;
      j.mel = std::move(r->mel);
      j.seed = r->s.seed;
      RenderStats st;
      try {
        voc->vocode(j, &st);
      } catch (const std::exception& e) {
        fail_all(std::string("vocoder: ") + e.what());
        return;
      }
      {
        std::lock_guard<std::mutex> lk(mu);
        hift_ms += st.hift_ms;
        r->res.wav = std::move(j.wav);
        r->res.t_render_done_ms = ms_since(r->t0);
        post_q.push_back(r);
      }
      cv_post.notify_one();
    }
  }

  // ------------------------------------------------------------------ post thread
  void post_loop() {
    cudaSetDevice(cfg.device);
    while (true) {
      std::shared_ptr<Req> r;
      {
        std::unique_lock<std::mutex> lk(mu);
        cv_post.wait(lk, [&] { return stop.load() || !post_q.empty(); });
        if (stop) return;
        r = post_q.front();
        post_q.pop_front();
      }
      if (r->cancelled) {
        finish(r, MM_ERR_CANCELLED, "cancelled");
        continue;
      }
      try {
        if (perth && r->s.watermark) {
          perth->apply(r->res.wav, 24000);
          std::lock_guard<std::mutex> lk(mu);
          perth_ms += perth->last_ms;
        }
      } catch (const std::exception& e) {
        fail_all(std::string("perth: ") + e.what());
        return;
      }
      const auto& w = r->res.wav;
      r->res.pcm.resize(w.size());
      bool finite = true;
      for (size_t i = 0; i < w.size(); ++i) {
        if (!std::isfinite(w[i])) finite = false;
        const double v = std::nearbyint((double)w[i] * 32768.0);
        r->res.pcm[i] = (int16_t)std::min(32767.0, std::max(-32768.0, v));
      }
      r->res.t_post_done_ms = ms_since(r->t0);
      if (!finite || w.empty()) finish(r, MM_ERR_SPEECH_GENERATION_FAILED, "empty or nonfinite audio");
      else finish(r, 0, "");
    }
  }

  int submit(uint64_t id, const std::string& text, const Sampling& s, DoneFn done, std::string* err) {
    if (!fatal.empty()) {
      *err = "engine stopped after a device error: " + fatal;
      return MM_ERR_DEVICE_LOST;
    }
    if (!(s.temperature > 0.f && s.temperature < 100.f) || !(s.top_p > 0.f && s.top_p <= 1.f) || s.top_k < 1 ||
        s.top_k > 6563 || !(s.repetition_penalty > 0.f && s.repetition_penalty < 100.f)) {
      *err = "invalid sampling settings";
      return MM_ERR_INVALID_REQUEST;
    }
    auto r = std::make_shared<Req>();
    r->id = id;
    r->text = text;
    r->text_tokens = tok->encode(punc_norm(text));
    if ((int)r->text_tokens.size() > max_text) {
      *err = "text is " + std::to_string(r->text_tokens.size()) + " tokens; this model accepts at most " +
             std::to_string(max_text);
      return MM_ERR_REQUEST_TOO_LARGE;
    }
    if (r->text_tokens.empty()) {
      *err = "empty text";
      return MM_ERR_INVALID_INPUT;
    }
    r->s = s;
    r->done = std::move(done);
    r->t0 = std::chrono::steady_clock::now();
    r->res.n_text_tokens = (int)r->text_tokens.size();
    {
      std::lock_guard<std::mutex> lk(mu);
      if ((int)pending.size() >= cfg.max_queue) {
        n_rejected++;
        *err = "queue full";
        return MM_ERR_OVERLOADED;
      }
      if (live.count(id)) {
        *err = "duplicate id";
        return MM_ERR_INVALID_ARGUMENT;
      }
      live[id] = r;
      pending.push_back(r);
      owner->inflight_++;
    }
    cv_decode.notify_one();
    return 0;
  }

  void cancel(uint64_t id) {
    std::lock_guard<std::mutex> lk(mu);
    auto it = live.find(id);
    if (it != live.end()) it->second->cancelled = true;
    cv_decode.notify_one();
  }

  void shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu);
      stop = true;
    }
    cv_decode.notify_all();
    cv_render.notify_all();
    cv_voc.notify_all();
    cv_post.notify_all();
    if (th_decode.joinable()) th_decode.join();
    if (th_render.joinable()) th_render.join();
    if (th_voc.joinable()) th_voc.join();
    if (th_post.joinable()) th_post.join();
    std::vector<std::shared_ptr<Req>> rest;
    {
      std::lock_guard<std::mutex> lk(mu);
      for (auto& kv : live) rest.push_back(kv.second);
    }
    for (auto& r : rest) finish(r, MM_ERR_CANCELLED, "engine shut down");
    if (t3) t3_destroy(t3);
    t3 = nullptr;
    cudaFree(head_w);
    cudaFree(head_b);
  }
};

Engine::Engine(const EngineConfig& cfg) : p_(new Impl(cfg, this)) { p_->load(); }
Engine::~Engine() {
  if (p_) p_->shutdown();
}
int Engine::submit(uint64_t id, const std::string& text, const Sampling& s, DoneFn done, std::string* err) {
  return p_->submit(id, text, s, std::move(done), err);
}
void Engine::cancel(uint64_t id) { p_->cancel(id); }
std::vector<int32_t> Engine::tokenize(const std::string& text) const { return p_->tok->encode(punc_norm(text)); }
std::vector<float> Engine::t3_profile(int n, int iters) {
  std::vector<float> ms(8, 0.f);
  if (::t3_profile(p_->t3, n, iters, ms.data()) != 0) return {};
  return ms;
}
size_t Engine::device_bytes() const {
  size_t f = 0, t = 0;
  cudaMemGetInfo(&f, &t);
  return t - f;
}
std::string Engine::stats_json() const {
  nlohmann::json j;
  std::lock_guard<std::mutex> lk(p_->mu);
  j["done"] = p_->n_done.load();
  j["failed"] = p_->n_failed.load();
  j["cancelled"] = p_->n_cancelled.load();
  j["rejected"] = p_->n_rejected.load();
  j["steps"] = p_->n_steps.load();
  j["preempted"] = p_->n_preempt.load();
  j["mean_rows_per_step"] = p_->n_steps ? (double)p_->step_rows / (double)p_->n_steps : 0.0;
  j["render_batches"] = p_->render_batches.load();
  j["render_rows"] = p_->render_rows.load();
  const double rr = p_->render_rows ? (double)p_->render_rows : 1.0;
  j["encoder_ms_per_row"] = p_->enc_ms / rr;
  j["estimator_ms_per_row"] = p_->est_ms / rr;
  j["hift_ms_per_row"] = p_->hift_ms / rr;
  j["perth_ms_per_row"] = p_->perth_ms / rr;
  j["pending"] = p_->pending.size();
  j["render_queue"] = p_->render_q.size();
  j["vocoder_queue"] = p_->voc_q.size();
  j["post_queue"] = p_->post_q.size();
  j["inflight"] = inflight_.load();
  j["prefix_len"] = p_->prefix_len;
  j["max_text_tokens"] = p_->max_text;
  if (!p_->fatal.empty()) j["fatal"] = p_->fatal;
  return j.dump();
}

}  // namespace turbo
