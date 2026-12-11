#include "engine.h"

#include "multimodal.h"

#include <fcntl.h>
#if defined(__GLIBC__) || defined(__ANDROID__)
#include <malloc.h>
#endif
#if defined(__ANDROID__)
#include <dlfcn.h>
#endif
#include <sys/mman.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif
#include <sys/stat.h>
#include <unistd.h>

#include "models/turbo/gguf_read.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sstream>
#include <stdexcept>

namespace vc::turbo_cpu {

double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

Engine::~Engine() {
  shutdown();
  if (t3_) vct3_destroy(t3_);
  if (gguf_map_) munmap(gguf_map_, gguf_len_);
  if (r_) vcr_destroy(r_);
  if (r_busy_) vcr_destroy(r_busy_);
}

void Engine::load(const EngineOptions& opt) {
  opt_ = opt;
#if defined(__linux__)
  // Before any weight is allocated: with THP=always (S25 kernel) the heap's sparse 2 MiB ranges were backed by whole
  // huge pages (~240 MiB of the 1,041 MiB peak). Measured on the S25: no speed cost (1-user window p95 1,980-2,118 ms
  // vs 1,987-2,015 ms with THP), identical audio.
  if (opt.thp_off) prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0);
#endif
  std::string err;
  pack_ = Pack::open(opt.pack, &err);
  if (!pack_) throw std::runtime_error(err);
  const Pack& pk = *pack_;
  if (pk.meta("format").kind != Json::Null && pk.meta("format").kind == Json::Str &&
      pk.meta("format").s != "multimodal-turbo-cpu-pack" && !pk.is_gguf())
    throw std::runtime_error("not a multimodal turbo-cpu pack");
  if (pk.is_gguf()) opt_.t3_gguf = opt.pack;  // one GGUF: T3 straight from it (Q8_0), the rest rebuilt by pack_gguf.cc
  tok_.load(pk);
  const Json& m = pk.meta("t3");
  const int L = m.i("n_layer"), H = m.i("n_head"), ff = m.i("d_ff");
  d_ = m.i("d_model");
  start_ = m.i("start_token", 6561);
  stop_tok_ = m.i("stop_token", 6562);
  oov_ = m.i("speech_oov", 6561);
  max_gen_ = m.i("max_gen_len", 1000);
  sil_ = pk.meta("flow").i("sil_token", 4299);
  const int prefix_rows = m.i("prefix_rows");
  if (opt.t3_cpus.empty() || opt.render_cpus.empty()) throw std::runtime_error("t3_cpus and render_cpus are required");
  if (opt.cap < max_gen_ + 2) throw std::runtime_error("slot cap below max_gen_len");
  t3_ = vct3_create(L, d_, H, ff, prefix_rows + opt.cap, static_cast<int>(opt.t3_cpus.size()), opt.t3_cpus.data());
  if (!t3_) throw std::runtime_error("vct3_create failed");
  if (!opt_.t3_gguf.empty()) {
    load_t3_gguf(L, ff, prefix_rows);
  } else {
    for (int i = 0; i < L; ++i) {
      const std::string p = "t3.h." + std::to_string(i) + ".";
      auto f = [&](const char* n) -> const Tensor& { return pk.need(p + n, "F32"); };
      const Tensor *t[12] = {&f("ln1_w"), &f("ln1_b"), &f("attn_w"), &f("attn_b"), &f("aproj_w"), &f("aproj_b"),
                             &f("ln2_w"), &f("ln2_b"), &f("fc_w"), &f("fc_b"), &f("mproj_w"), &f("mproj_b")};
      if (t[2]->numel() != static_cast<int64_t>(d_) * 3 * d_ || t[8]->numel() != static_cast<int64_t>(d_) * ff)
        throw std::runtime_error("t3 layer shape");
      if (vct3_set_layer(t3_, i, t[0]->f32(), t[1]->f32(), t[2]->f32(), t[3]->f32(), t[4]->f32(), t[5]->f32(),
                         t[6]->f32(), t[7]->f32(), t[8]->f32(), t[9]->f32(), t[10]->f32(), t[11]->f32()) != 0)
        throw std::runtime_error("vct3_set_layer failed");
      for (auto* x : t) pk.release(*x);  // packed copies are authoritative; drop the file pages
    }
    const Tensor& wpe = pk.need("t3.wpe", "F32");
    const Tensor& se = pk.need("t3.speech_emb", "F32");
    const Tensor& hw = pk.need("t3.head_w", "F32");
    const Tensor& hb = pk.need("t3.head_b", "F32");
    const int n_vocab = static_cast<int>(hw.shape[0]);
    if (vct3_set_globals(t3_, wpe.f32(), static_cast<int>(wpe.shape[0]), pk.need("t3.lnf_w", "F32", d_).f32(),
                         pk.need("t3.lnf_b", "F32", d_).f32(), se.f32(), static_cast<int>(se.shape[0]), hw.f32(),
                         hb.f32(), n_vocab) != 0)
      throw std::runtime_error("vct3_set_globals failed");
    pk.release(wpe);
    pk.release(hw);
    speech_emb_ = se.f32();
    const Tensor& te = pk.need("t3.text_emb", "F32");
    text_emb_ = te.f32();
    n_text_vocab_ = static_cast<int>(te.shape[0]);
    const Tensor& pre = pk.need("t3.prefix", "F32", static_cast<int64_t>(prefix_rows) * d_);
    if (vct3_set_prefix(t3_, pre.f32(), prefix_rows) != 0) throw std::runtime_error("vct3_set_prefix failed");
  }
  if (opt.t3_int8 && vct3_enable_int8(t3_) != 0) throw std::runtime_error("t3_int8 needs an aarch64 CPU with dotprod");
  if (vct3_slots_init(t3_, opt.slots, opt.cap) != 0) throw std::runtime_error("vct3_slots_init failed");
  for (int i = opt.slots - 1; i >= 0; --i) free_slots_.push_back(i);
  r_ = vcr_create(static_cast<int>(opt.render_cpus.size()), opt.render_cpus.data());
  if (!opt.render_cpus_busy.empty())
    r_busy_ = vcr_create(static_cast<int>(opt.render_cpus_busy.size()), opt.render_cpus_busy.data());
  if (opt.render_bf16 && (vcr_set_bf16(r_, 1) != 0 || (r_busy_ && vcr_set_bf16(r_busy_, 1) != 0)))
    throw std::runtime_error("render_bf16 needs an aarch64 CPU with BF16");
  flow_.load(pk);
  hift_.load(pk);
  marks_ = pk.meta("perth").kind != Json::Null;
  if (marks_) perth_.load(pk);
#if defined(__GLIBC__)
  if (pk.is_gguf()) malloc_trim(0);  // return the freed GGUF rebuild copies (heap, not file pages) to the OS
#elif defined(__ANDROID__) && defined(M_PURGE)
  // bionic: release the allocator's cached free blocks (same purpose); mallopt is API 26+, the library targets 24
  if (pk.is_gguf())
    if (auto* mo = reinterpret_cast<int (*)(int, int)>(dlsym(RTLD_DEFAULT, "mallopt"))) mo(M_PURGE, 0);
#endif
  t3_th_ = std::thread([this] { t3_loop(); });
  render_th_ = std::thread([this] { render_loop(); });
}

// Every T3 tensor from the Chatterbox Turbo GGUF (audio.cpp names): the four layer matrices and the speech head stay
// Q8_0 (q8_panel.h, bit-identical to FP32 on the dequantised weights, 1.0625 B/weight streamed per token instead of
// 4); norms and biases are F32; wpe / speech_emb are dequantised once; text_emb rows are dequantised per request.
void Engine::load_t3_gguf(int L, int ff, int prefix_rows) {
  const int fd = ::open(opt_.t3_gguf.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) throw std::runtime_error("cannot open t3_gguf " + opt_.t3_gguf);
  struct stat sb {};
  if (fstat(fd, &sb) != 0) { ::close(fd); throw std::runtime_error("cannot stat t3_gguf"); }
  gguf_len_ = static_cast<size_t>(sb.st_size);
  void* map = mmap(nullptr, gguf_len_, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (map == MAP_FAILED) throw std::runtime_error("mmap failed: " + opt_.t3_gguf);
  gguf_map_ = map;
  const turbo_gguf::File g = turbo_gguf::parse(static_cast<const uint8_t*>(map), gguf_len_);
  auto T = [&](const std::string& n, uint32_t type, int64_t numel) -> const uint8_t* {
    const turbo_gguf::Tensor& t = g.at(n);
    if (t.type != type || t.numel() != numel) throw std::runtime_error("t3_gguf: unexpected type/shape of " + n);
    return t.data;
  };
  auto F = [&](const std::string& n, int64_t numel) { return reinterpret_cast<const float*>(T(n, 0, numel)); };
  const int64_t d = d_;
  static const uintptr_t pg = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
  auto drop = [&](const std::string& n) {  // file pages of a tensor already repacked (peak RSS = one layer, not 321 MB)
    const turbo_gguf::Tensor& t = g.at(n);
    const uintptr_t a = (reinterpret_cast<uintptr_t>(t.data) + pg - 1) & ~(pg - 1);
    const uintptr_t z = (reinterpret_cast<uintptr_t>(t.data) + static_cast<size_t>(t.numel()) / 32 * 34) & ~(pg - 1);
    if (z > a) madvise(reinterpret_cast<void*>(a), z - a, MADV_DONTNEED);
  };
  for (int i = 0; i < L; ++i) {
    const std::string b = "t3/blk." + std::to_string(i) + ".";
    if (vct3_set_layer_q8(t3_, i, F(b + "attn_norm.weight", d), F(b + "attn_norm.bias", d),
                          T(b + "attn_qkv.weight", 8, 3 * d * d), F(b + "attn_qkv.bias", 3 * d),
                          T(b + "attn_output.weight", 8, d * d), F(b + "attn_output.bias", d),
                          F(b + "ffn_norm.weight", d), F(b + "ffn_norm.bias", d),
                          T(b + "ffn_fc.weight", 8, d * ff), F(b + "ffn_fc.bias", ff),
                          T(b + "ffn_proj.weight", 8, d * ff), F(b + "ffn_proj.bias", d)) != 0)
      throw std::runtime_error("vct3_set_layer_q8 failed");
    for (const char* m : {"attn_qkv.weight", "attn_output.weight", "ffn_fc.weight", "ffn_proj.weight"}) drop(b + m);
  }
  const std::vector<float> wpe = turbo_gguf::dequant(g.at("t3/wpe.weight"));
  speech_emb_own_ = turbo_gguf::dequant(g.at("t3/speech_emb.weight"));
  const turbo_gguf::Tensor& hw = g.at("t3/speech_head.weight");
  if (hw.type != 8 || hw.shape.size() != 2 || hw.shape[1] != d) throw std::runtime_error("t3_gguf: speech_head");
  const int n_vocab = static_cast<int>(hw.shape[0]);
  const int n_pos = static_cast<int>(wpe.size() / d), n_semb = static_cast<int>(speech_emb_own_.size() / d);
  if (vct3_set_globals(t3_, wpe.data(), n_pos, F("t3/output_norm.weight", d), F("t3/output_norm.bias", d),
                       speech_emb_own_.data(), n_semb, nullptr, F("t3/speech_head.bias", n_vocab), n_vocab) != 0 ||
      vct3_set_head_q8(t3_, hw.data, F("t3/speech_head.bias", n_vocab), n_vocab) != 0)
    throw std::runtime_error("vct3_set_globals (t3_gguf) failed");
  // vct3 keeps its own copy of speech_emb; the engine only needs the start-token row for the prompt
  start_row_.assign(speech_emb_own_.begin() + static_cast<size_t>(start_) * d, speech_emb_own_.begin() + static_cast<size_t>(start_ + 1) * d);
  std::vector<float>().swap(speech_emb_own_);
  speech_emb_ = nullptr;
  const turbo_gguf::Tensor& te = g.at("t3/text_emb.weight");
  if (te.type != 8 || te.shape.size() != 2 || te.shape[1] != d) throw std::runtime_error("t3_gguf: text_emb");
  text_q8_ = te.data;
  n_text_vocab_ = static_cast<int>(te.shape[0]);
  int64_t P = 0, D = 0;
  const std::vector<float> pre = turbo_gguf::t3_prefix(g, &P, &D);
  if (P != prefix_rows || D != d) throw std::runtime_error("t3_gguf: prefix rows differ from the pack");
  if (vct3_set_prefix(t3_, pre.data(), prefix_rows) != 0) throw std::runtime_error("vct3_set_prefix failed");
  madvise(gguf_map_, gguf_len_, MADV_DONTNEED);  // matrices are repacked; text_emb rows page back in on use
}

bool Engine::prepare(const std::string& text, std::vector<int32_t>* tokens, std::string* err) const {
  std::string normed;
  if (!tok_.punc_norm(text, &normed)) { *err = "input is not valid UTF-8"; return false; }
  if (!tok_.encode(normed, tokens)) { *err = "input is not valid UTF-8"; return false; }
  if (tokens->empty()) { *err = "input has no tokens"; return false; }
  if (static_cast<int>(tokens->size()) > max_text_tokens()) {
    *err = "input is too long (" + std::to_string(tokens->size()) + " tokens; max " + std::to_string(max_text_tokens()) + ")";
    return false;
  }
  for (int32_t t : *tokens)
    if (t < 0 || t >= n_text_vocab_) { *err = "token out of the text vocabulary"; return false; }
  return true;
}

void Engine::rows(const std::vector<int32_t>& text, std::vector<float>* out) const {
  out->resize((text.size() + 1) * d_);
  for (size_t i = 0; i < text.size(); ++i) {
    float* o = out->data() + i * d_;
    if (text_q8_) {  // Q8_0 row: d_/32 blocks of {f16 scale; int8 q[32]}, dequantised like turbo_gguf::dequant
      const uint8_t* blk = text_q8_ + static_cast<size_t>(text[i]) * (d_ / 32) * 34;
      for (int b = 0; b < d_ / 32; ++b, blk += 34) {
        uint16_t h;
        std::memcpy(&h, blk, 2);
        const float sc = turbo_gguf::f16_to_f32(h);
        for (int j = 0; j < 32; ++j) o[32 * b + j] = sc * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
      }
    } else {
      std::memcpy(o, text_emb_ + static_cast<size_t>(text[i]) * d_, sizeof(float) * d_);
    }
  }
  std::memcpy(out->data() + text.size() * d_, speech_emb_ ? speech_emb_ + static_cast<size_t>(start_) * d_ : start_row_.data(),
              sizeof(float) * d_);
}

vct3_sampling Engine::sampling(uint64_t seed) const {
  vct3_sampling s{};
  s.temperature = 0.8f;
  s.top_k = 1000;
  s.top_p = 0.95f;
  s.repetition_penalty = 1.2f;
  s.max_new_tokens = max_gen_;
  s.start_token = start_;
  s.stop_token = stop_tok_;
  s.seed = seed;
  return s;
}

std::vector<int32_t> Engine::flow_tokens(const std::vector<int32_t>& speech) const {
  std::vector<int32_t> t;
  for (int32_t x : speech)
    if (x < oov_) t.push_back(x);
  t.insert(t.end(), {sil_, sil_, sil_});
  return t;
}

void Engine::render(const std::vector<int32_t>& speech, uint64_t seed, bool watermark, std::vector<float>* wav,
                    vcr* team) {
  vcr* const r_ = team ? team : this->r_;  // shadows the member: every stage below runs on the chosen team
  const std::vector<int32_t> ft = flow_tokens(speech);
  Rng r1(seed, 1), r2(seed, 2);
  std::vector<float> mel;
  static const bool prof = std::getenv("MM_TURBO_PROFILE") != nullptr;
  const double t0 = prof ? now_s() : 0.0;
  const int T2 = flow_.infer(r_, ft.data(), static_cast<int>(ft.size()), nullptr, &r1, &mel);
  if (T2 <= 0) throw std::runtime_error("flow produced no frames");
  const double t1 = prof ? now_s() : 0.0;
  std::vector<float> w;
  hift_.infer(r_, mel.data(), T2, &r2, &w);
  const double t2 = prof ? now_s() : 0.0;
  if (watermark && marks_) perth_.apply(r_, w, wav);  // a pack without Perth tensors serves unmarked audio
  else wav->swap(w);
  if (prof)
    std::fprintf(stderr, "{\"render_profile\":{\"flow_ms\":%.1f,\"hift_ms\":%.1f,\"perth_ms\":%.1f,\"mel_frames\":%d,\"threads\":%d}}\n",
                 (t1 - t0) * 1e3, (t2 - t1) * 1e3, (now_s() - t2) * 1e3, T2, vcr_threads(r_));
}

void Engine::submit(const std::shared_ptr<Job>& job) {
  job->t_submit = now_s();
  {
    std::lock_guard<std::mutex> g(mu_);
    if (stop_) {
      job->on_done(MM_ERR_SERVICE_UNAVAILABLE, "engine is shutting down");
      return;
    }
    pending_.push_back(job);
    ++inflight_;
  }
  cv_.notify_one();
}

void Engine::cancel(uint64_t id) {
  std::lock_guard<std::mutex> g(mu_);
  for (auto& j : pending_) if (j->id == id) j->cancelled = true;
  for (auto& j : active_) if (j->id == id) j->cancelled = true;
  for (auto& j : render_q_) if (j->id == id) j->cancelled = true;
  cv_.notify_one();
}

void Engine::finish(const std::shared_ptr<Job>& j, int32_t status, const std::string& msg) {
  --inflight_;
  if (status == MM_ERR_CANCELLED) ++n_cancel_;
  else ++n_done_;
  if (j->on_done) j->on_done(status, msg);
}

void Engine::t3_loop() {
  std::vector<float> rws;
  for (;;) {
    std::vector<std::shared_ptr<Job>> admit, dropped;
    {
      std::unique_lock<std::mutex> g(mu_);
      cv_.wait(g, [&] { return stop_ || !pending_.empty() || !active_.empty(); });
      if (stop_) break;
      // drop cancelled requests (pending and active)
      for (auto it = pending_.begin(); it != pending_.end();)
        if ((*it)->cancelled) { dropped.push_back(*it); it = pending_.erase(it); } else ++it;
      for (auto it = active_.begin(); it != active_.end();)
        if ((*it)->cancelled) { dropped.push_back(*it); it = active_.erase(it); } else ++it;
      while (!pending_.empty() && !free_slots_.empty()) {
        auto j = pending_.front();
        pending_.pop_front();
        j->slot = free_slots_.back();
        free_slots_.pop_back();
        admit.push_back(j);
      }
    }
    for (auto& j : dropped) {
      if (j->slot >= 0) {
        vct3_slot_free(t3_, j->slot);
        std::lock_guard<std::mutex> g(mu_);
        free_slots_.push_back(j->slot);
        j->slot = -1;
      }
      finish(j, MM_ERR_CANCELLED, "cancelled");
    }
    std::vector<std::shared_ptr<Job>> done;
    for (auto& j : admit) {
      j->t_t3_start = now_s();
      rows(j->text_tokens, &rws);
      const vct3_sampling s = j->sampling_override.value_or(sampling(j->seed));
      const int rc = vct3_slot_admit(t3_, j->slot, rws.data(), static_cast<int>(j->text_tokens.size()) + 1, &s);
      if (rc < 0) {
        {
          std::lock_guard<std::mutex> g(mu_);
          free_slots_.push_back(j->slot);
          j->slot = -1;
        }
        finish(j, MM_ERR_SPEECH_GENERATION_FAILED, "T3 admit failed (" + std::to_string(rc) + ")");
        continue;
      }
      if (rc == 1) done.push_back(j);
      else {
        std::lock_guard<std::mutex> g(mu_);
        active_.push_back(j);
      }
    }
    std::vector<std::shared_ptr<Job>> act;
    {
      std::lock_guard<std::mutex> g(mu_);
      act = active_;
    }
    if (!act.empty()) {
      std::vector<int> ids(act.size()), fin(act.size(), 0);
      for (size_t i = 0; i < act.size(); ++i) ids[i] = act[i]->slot;
      const int rc = vct3_slots_step(t3_, ids.data(), static_cast<int>(ids.size()), fin.data());
      ++n_steps_;
      n_rows_ += act.size();
      std::lock_guard<std::mutex> g(mu_);
      for (size_t i = 0; i < act.size(); ++i) {
        if (rc != 0 || fin[i]) {
          active_.erase(std::find(active_.begin(), active_.end(), act[i]));
          if (rc != 0) {
            act[i]->speech.clear();
            act[i]->t3_failed = true;
          }
          done.push_back(act[i]);
        }
      }
    }
    for (auto& j : done) {
      std::vector<int32_t> out(opt_.cap + 2);
      const int n = vct3_slot_tokens(t3_, j->slot, out.data(), static_cast<int>(out.size()));
      j->speech.assign(out.begin(), out.begin() + std::max(n, 0));
      j->t_t3_end = now_s();
      const bool failed = n < 0 || j->t3_failed;
      if (n < 0) vct3_slot_free(t3_, j->slot);
      {
        std::lock_guard<std::mutex> g(mu_);
        free_slots_.push_back(j->slot);
        j->slot = -1;
        if (!failed) render_q_.push_back(j);
      }
      if (failed) finish(j, MM_ERR_SPEECH_GENERATION_FAILED, "T3 decode failed");
      else rcv_.notify_one();
    }
  }
}

void Engine::render_loop() {
  for (;;) {
    std::shared_ptr<Job> j;
    {
      std::unique_lock<std::mutex> g(mu_);
      rcv_.wait(g, [&] { return stop_ || !render_q_.empty(); });
      if (stop_) break;
      j = render_q_.front();
      render_q_.pop_front();
    }
    if (j->cancelled) { finish(j, MM_ERR_CANCELLED, "cancelled"); continue; }
    j->t_render_start = now_s();
    vcr* team = r_;
    if (r_busy_) {
      std::lock_guard<std::mutex> g(mu_);
      if (!active_.empty() || !pending_.empty()) team = r_busy_;
    }
    if (team == r_busy_) ++n_render_busy_;
    std::vector<float> wav;
    try {
      render(j->speech, j->seed, j->watermark, &wav, team);
    } catch (const std::exception& e) {
      finish(j, MM_ERR_SPEECH_GENERATION_FAILED, e.what());
      continue;
    }
    j->t_render_end = now_s();
    static const bool prof = std::getenv("MM_TURBO_PROFILE") != nullptr;
    if (prof)
      std::fprintf(stderr, "{\"t3_profile\":{\"queue_ms\":%.1f,\"t3_ms\":%.1f,\"tokens\":%zu,\"render_wait_ms\":%.1f,\"text_tokens\":%zu}}\n",
                   (j->t_t3_start - j->t_submit) * 1e3, (j->t_t3_end - j->t_t3_start) * 1e3, j->speech.size(),
                   (j->t_render_start - j->t_t3_end) * 1e3, j->text_tokens.size());
    if (j->cancelled) { finish(j, MM_ERR_CANCELLED, "cancelled"); continue; }
    if (j->on_audio) j->on_audio(std::move(wav));
    finish(j, MM_OK, "");
  }
}

void Engine::shutdown() {
  std::vector<std::shared_ptr<Job>> left;
  {
    std::lock_guard<std::mutex> g(mu_);
    if (stop_) return;
    stop_ = true;
  }
  cv_.notify_all();
  rcv_.notify_all();
  if (t3_th_.joinable()) t3_th_.join();
  if (render_th_.joinable()) render_th_.join();
  {
    std::lock_guard<std::mutex> g(mu_);
    left.insert(left.end(), pending_.begin(), pending_.end());
    left.insert(left.end(), active_.begin(), active_.end());
    left.insert(left.end(), render_q_.begin(), render_q_.end());
    pending_.clear();
    active_.clear();
    render_q_.clear();
  }
  for (auto& j : left) finish(j, MM_ERR_CANCELLED, "shutdown");
}

std::string Engine::stats_json() const {
  std::ostringstream o;
  std::lock_guard<std::mutex> g(mu_);
  o << "{\"inflight\":" << inflight_.load() << ",\"pending\":" << pending_.size() << ",\"decoding\":" << active_.size()
    << ",\"render_queue\":" << render_q_.size() << ",\"completed\":" << n_done_.load() << ",\"cancelled\":"
    << n_cancel_.load() << ",\"t3_steps\":" << n_steps_.load() << ",\"t3_rows\":" << n_rows_.load()
    << ",\"render_busy_team\":" << n_render_busy_.load() << ",\"slots\":" << opt_.slots << ",\"free_slots\":" << free_slots_.size() << "}";
  return o.str();
}

}  // namespace vc::turbo_cpu
