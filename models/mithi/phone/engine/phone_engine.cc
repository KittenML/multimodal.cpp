// phone_engine.cc - mithi::Engine for phones (Android arm64 NEON; also builds on x86 for parity): the mithi-phone
// backend of the shared "mithi" plugin. Text in, 24 kHz PCM out, no Python:
//   native front end (phone/frontend: Maya normaliser, misaki-C++ with the spaCy en_core_web_sm port, Mithi glue,
//   IndicBERT SentencePiece; espeak-ng only in the out-of-process GPL helper multimodal-gpl-g2p)
//   -> the initial native model stages (phone/src/mithi_e2e.cpp: IndicBERT, KV-cached writer with the torch-CPU
//   sampler replay, decode(), text encoder, SineGen/STFT, tts08 NEON decoder) = Mithi.synthesize().
// Phones run one request at a time (one slot); the request's OpenMP team is pinned to the configured CPUs.
//
// Pack layout (tools/make_phone_pack.sh): manifest.json, mithi_small.msw, mithi_decoder_fp32_arch.json,
// mithi_decoder_fp32.bin, fe_assets/ (vocab.json, kokoro_config.json, indic_encoder/{spiece.model,old2new.npy}),
// mithi_fe_data/ (misaki lexicons, spaCy tables + weights), espeak-ng-data/; the helper path is an option because
// on Android it is extracted with the app's native libraries.
#define MITHI_E2E_NO_MAIN
#include "../src/mithi_e2e.cpp"

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

#include "mithi/engine.h"
#include "mithi_fe.h"
#include "nlohmann/json.hpp"

#if defined(__ANDROID__) || defined(__GLIBC__)
#include <malloc.h>  // mallopt / malloc_trim (no such header on Apple platforms)
#endif

namespace mithi {

namespace {

using nlohmann::json;

void release_free_heap() {
#if defined(__ANDROID__)
#if __ANDROID_API__ >= 28 && defined(M_PURGE)
  mallopt(M_PURGE, 0);  // bionic: API 28+ (the android-arm64 preset targets API 24, where this is a no-op)
#endif
#elif defined(__GLIBC__)
  malloc_trim(0);
#endif
}

struct Job {
  uint64_t id;
  Request req;
  DoneFn done;
};

// The pack's own copy of the GPL G2P helper, else the one the release package installs beside the server.
std::string default_gpl_helper(const std::string& pack) {
  const std::string own = pack + "/multimodal-gpl-g2p";
  std::error_code ec;
  if (std::filesystem::exists(own, ec)) return own;
  const auto server = std::filesystem::read_symlink("/proc/self/exe", ec);
  return ec ? own : (server.parent_path() / "multimodal-gpl-g2p").string();
}

class PhoneEngine final : public Engine {
 public:
  bool init(const EngineConfig& cfg, const json& opt, std::string* err) {
    cfg_ = cfg;
    const std::string& P = cfg.pack_dir;
    std::ifstream mf(P + "/manifest.json");
    if (!mf) { *err = "mithi-phone: no manifest.json in " + P; return false; }
    std::stringstream ss;
    ss << mf.rdbuf();
    man_ = json::parse(ss.str(), nullptr, false);
    if (man_.is_discarded()) { *err = "mithi-phone: bad manifest.json"; return false; }
    for (auto& v : man_["voices"]) voices_.push_back(v.get<std::string>());
    for (auto& l : man_["writer_langs"]) wlangs_.push_back(l.get<std::string>());
    for (auto& p : man_["pause_ids"]) pause_ids_.push_back(p.get<int>());
    breath_id_ = man_.value("breath_id", 7);
    const json& s = man_["settings"];
    temp_ = s.value("writer_temp", 0.7f);
    top_p_ = s.value("writer_top_p", 1.0f);
    voicing_temp_ = s.value("voicing_temp", 0.f);
    edge_max_ = s.value("edge_max", 2);
    pitch_shift_ = s.value("pitch_shift", 0.6);
    seed_ = s.value("seed", 0L);
    max_ps_ = s.value("max_phonemes_per_piece", 400);
    threads_ = opt.value("threads", 2);
    cpus_ = opt.value("cpus_list", std::string());
    if (cpus_.empty() && !cfg.cpus.empty()) {
      for (size_t i = 0; i < cfg.cpus.size(); ++i) cpus_ += (i ? "," : "") + std::to_string(cfg.cpus[i]);
    }
    auto_ = opt.value("auto", true);
    mfe::FrontEndConfig fc{P + "/fe_assets", P + "/mithi_fe_data", opt.value("gpl_helper", default_gpl_helper(P)),
                           P + "/espeak-ng-data"};
    // Front end first: its init parses ~20 MB of JSON tables; the parse DOMs are freed before the model weights are
    // allocated, so the two peaks do not stack (s010 VmHWM 692 MiB with the opposite order).
    if (!fe_.init(fc, err)) return false;
    release_free_heap();  // hand the front end's freed JSON parse buffers back to the OS before the weights load
    if (std::getenv("MITHI_FE_INIT_LOG")) std::fprintf(stderr, "[mithi-phone] after front end VmHWM %ld kB VmRSS %ld kB\n", mb::proc_kb("VmHWM:"), mb::proc_kb("VmRSS:"));
    // X tier: exact direct fp32 conv (tts08's ARM latency mode would pick Winograd, SNR 51.5 dB; initial D7).
    // The caller's environment wins (setenv overwrite = 0).
    setenv("KITTEN_FP32_CONV1D_DIRECT", opt.value("conv1d_direct", std::string("1")).c_str(), 0);
    try {
      std::unique_ptr<GgufPack> gguf;
      std::optional<DecoderSource> source;
      std::string decoder = P + "/mithi_decoder_fp32.bin";
      if (cfg.weights.empty()) {
        load_msw(P + "/mithi_small.msw", g_w);
      } else {
        decoder = cfg.weights;
        gguf = std::make_unique<GgufPack>(decoder);
        load_gguf_small(*gguf, g_w);
        source.emplace(decoder, gguf.get());
      }
      bert_.init();
      wenc_.init();
      wdec_.init();
      tenc_.init();
      // memory_mode option: "latency" (initial measured default) | "low" (tts08 low-memory mode; same direct conv)
      const std::string mm = opt.value("memory_mode", std::string(std::getenv("MITHI_PHONE_MEMORY_MODE") ? std::getenv("MITHI_PHONE_MEMORY_MODE") : "latency"));
      dec_ = std::make_unique<InferenceModel>(P + "/mithi_decoder_fp32_arch.json", decoder,
                                              mm == "low" ? InferenceMemoryMode::LowMemory : mm == "extreme" ? InferenceMemoryMode::ExtremeLowMemory : InferenceMemoryMode::Latency);
    } catch (const std::exception& e) {
      *err = std::string("mithi-phone: load: ") + e.what();
      return false;
    }
    if (std::getenv("MITHI_FE_INIT_LOG")) std::fprintf(stderr, "[mithi-phone] after model VmHWM %ld kB VmRSS %ld kB\n", mb::proc_kb("VmHWM:"), mb::proc_kb("VmRSS:"));
    worker_ = std::thread([this] { loop(); });
    return true;
  }

  bool submit(const Request& r, DoneFn done, uint64_t* id, int* http, std::string* code, std::string* msg) override {
    std::string lang = r.lang.empty() ? cfg_.default_lang : r.lang;
    std::string voice = r.voice.empty() ? cfg_.default_voice : r.voice;
    if (std::find(wlangs_.begin(), wlangs_.end(), lang) == wlangs_.end() ||
        std::find(mfe::MithiFrontEnd::languages().begin(), mfe::MithiFrontEnd::languages().end(), lang) ==
            mfe::MithiFrontEnd::languages().end()) {
      *http = 400; *code = "invalid_language"; *msg = "unsupported language " + lang;
      return false;
    }
    if (std::find(voices_.begin(), voices_.end(), voice) == voices_.end()) {
      *http = 400; *code = "voice_not_found"; *msg = "unknown voice " + voice;
      return false;
    }
    if (mfe::strip(mfe::from_utf8(r.text)).empty()) {
      *http = 400; *code = "invalid_input"; *msg = "empty text";
      return false;
    }
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_) { *http = 503; *code = "service_unavailable"; *msg = "shutting down"; return false; }
    Job j{++next_id_, r, std::move(done)};
    j.req.lang = lang;
    j.req.voice = voice;
    *id = j.id;
    q_.push_back(std::move(j));
    cv_.notify_one();
    return true;
  }

  void cancel(uint64_t id) override {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto it = q_.begin(); it != q_.end(); ++it)
      if (it->id == id) {
        DoneFn d = std::move(it->done);
        q_.erase(it);
        d(499, "cancelled", "cancelled", Result{});
        return;
      }
    if (running_ == id) cancel_running_ = true;  // checked between pieces
  }

  std::string info_json() const override {
    return json({{"backend", "mithi-phone-native"}, {"voices", voices_}, {"languages", wlangs_}, {"threads", threads_},
                 {"cpus", cpus_}, {"frontend", "native (maya_norm + misaki-C++ + espeak-ng helper)"}}).dump();
  }
  std::string stats_json() const override {
    return json({{"completed", completed_.load()}, {"failed", failed_.load()}}).dump();
  }
  void shutdown() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      for (auto& j : q_) j.done(499, "cancelled", "shutdown", Result{});
      q_.clear();
      cv_.notify_all();
    }
    if (worker_.joinable()) worker_.join();
  }
  ~PhoneEngine() override { shutdown(); }

  // Mithi.synthesize(text, lang, voice, seed) on this thread (CLI / parity tools call it directly)
  bool synthesize(const Request& r, Result* out, std::string* err) {
    const long seed = r.seed ? static_cast<long>(*r.seed) : seed_;
    const float temp = r.writer_temp ? *r.writer_temp : temp_, top_p = r.top_p ? *r.top_p : top_p_;
    const double t0 = mb::now_s();
    std::vector<mfe::U32> pieces;
    if (!fe_.split_text(mfe::from_utf8(r.text), r.lang, max_ps_, &pieces, err)) return false;
    std::vector<float> audio;
    json tj = json::array();
    double fe_s = mb::now_s() - t0;
    for (size_t pi = 0; pi < pieces.size(); ++pi) {
      if (cancel_running_) { *err = "cancelled"; return false; }
      if (pi) audio.insert(audio.end(), static_cast<size_t>(0.15 * 24000), 0.f);
      json st;
      std::vector<float> a;
      std::vector<int> dec_ids;
      std::vector<std::array<int, 12>> codes;
      if (!synth_sentence(pieces[pi], r.lang, r.voice, seed, temp, top_p, &a, &dec_ids, &codes, &st, err)) return false;
      fe_s += st.value("frontend_s", 0.0);
      tj.push_back(st);
      audio.insert(audio.end(), a.begin(), a.end());
      if (cfg_.trace) { out->dec_ids.push_back(dec_ids); out->codes.push_back(codes); }
    }
    out->pcm.resize(audio.size());
    for (size_t i = 0; i < audio.size(); ++i) {
      float x = std::min(1.f, std::max(-1.f, audio[i]));
      double v = std::nearbyint(static_cast<double>(x) * 32768.0);
      out->pcm[i] = static_cast<int16_t>(std::min(32767.0, std::max(-32768.0, v)));
    }
    last_f32_ = std::move(audio);
    out->timing_json = json({{"total_s", mb::now_s() - t0}, {"frontend_s", fe_s}, {"pieces", tj},
                             {"audio_s", out->pcm.size() / 24000.0}, {"vmhwm_kb", mb::proc_kb("VmHWM:")}}).dump();
    return true;
  }
  const std::vector<float>& last_f32() const { return last_f32_; }

  // Writer-only (the quality protocol Mithi tier A): split_text -> per piece front end + IndicBERT + writer read/sample + edge clamp,
  // no decoder. Same calls as synth_sentence up to the codes.
  bool writer_codes(const Request& r, std::vector<std::vector<int>>* dec_out,
                    std::vector<std::vector<std::array<int, 12>>>* codes_out, std::string* err) {
    const long seed = r.seed ? static_cast<long>(*r.seed) : seed_;
    omp_set_num_threads(threads_);  // called on the caller's thread (not the worker): bound its OpenMP team too
    std::vector<mfe::U32> pieces;
    if (!fe_.split_text(mfe::from_utf8(r.text), r.lang, max_ps_, &pieces, err)) return false;
    for (auto& piece : pieces) {
      mfe::Products p;
      if (!fe_.run(piece, r.lang, &p, err)) return false;
      const int n_words = static_cast<int>(mfe::split_ws(mfe::join(p.words, U" ")).size());
      const bool has_words = p.n_groups == static_cast<int>(p.words.size());
      std::vector<float> wv;
      if (has_words) {
        auto hs = bert_.run(p.sp_ids);
        wv.assign(static_cast<size_t>(n_words) * 768, 0.f);
        std::vector<float> cnt(n_words, 0.f);
        for (size_t t = 0; t < p.sp_owner.size(); ++t) {
          const int w = p.sp_owner[t];
          if (w < 0) continue;
          for (int c = 0; c < 768; ++c) wv[static_cast<size_t>(w) * 768 + c] += hs[t * 768 + c];
          cnt[w] += 1.f;
        }
        for (int w = 0; w < n_words; ++w)
          for (int c = 0; c < 768; ++c) wv[static_cast<size_t>(w) * 768 + c] /= std::max(cnt[w], 1.f);
      }
      const int spk = static_cast<int>(std::find(voices_.begin(), voices_.end(), r.voice) - voices_.begin());
      const int li = static_cast<int>(std::find(wlangs_.begin(), wlangs_.end(), r.lang) - wlangs_.begin());
      auto H = wenc_.run(p.ids, p.tok_word, has_words, wv, spk, li);
      TorchCPURng rng(static_cast<uint64_t>(seed));
      std::array<float, NK> ht, tp;
      for (int k = 0; k < NK; ++k) { ht[k] = (k >= 1 && k <= 3) ? voicing_temp_ : -1.f; tp[k] = k == 12 ? 1.0f : top_p_; }
      std::vector<int> dec_ids;
      std::vector<std::array<int, 12>> codes;
      wdec_.sample(H, static_cast<int>(p.ids.size()), p.ids, pause_ids_, breath_id_, temp_, ht, tp, threads_, rng, dec_ids, codes);
      codes.front()[0] = std::min(codes.front()[0], edge_max_);
      codes.back()[0] = std::min(codes.back()[0], edge_max_);
      dec_out->push_back(dec_ids);
      codes_out->push_back(codes);
    }
    return true;
  }
  mfe::MithiFrontEnd& frontend() { return fe_; }

 private:
  bool synth_sentence(const mfe::U32& text, const std::string& lang, const std::string& voice, long seed, float temp,
                      float top_p, std::vector<float>* audio, std::vector<int>* dec_ids_out,
                      std::vector<std::array<int, 12>>* codes_out, json* st, std::string* err) {
    double ts[8];
    ts[0] = mb::now_s();
    mfe::Products p;
    if (!fe_.run(text, lang, &p, err)) return false;
    ts[1] = mb::now_s();
    const int n_words = static_cast<int>(mfe::split_ws(mfe::join(p.words, U" ")).size());
    const bool has_words = p.n_groups == static_cast<int>(p.words.size());
    std::vector<float> wv;
    if (has_words) {
      auto hs = bert_.run(p.sp_ids);
      wv.assign(static_cast<size_t>(n_words) * 768, 0.f);
      std::vector<float> cnt(n_words, 0.f);
      for (size_t t = 0; t < p.sp_owner.size(); ++t) {
        const int w = p.sp_owner[t];
        if (w < 0) continue;
        for (int c = 0; c < 768; ++c) wv[static_cast<size_t>(w) * 768 + c] += hs[t * 768 + c];
        cnt[w] += 1.f;
      }
      for (int w = 0; w < n_words; ++w)
        for (int c = 0; c < 768; ++c) wv[static_cast<size_t>(w) * 768 + c] /= std::max(cnt[w], 1.f);
    }
    ts[2] = mb::now_s();
    const int spk = static_cast<int>(std::find(voices_.begin(), voices_.end(), voice) - voices_.begin());
    const int li = static_cast<int>(std::find(wlangs_.begin(), wlangs_.end(), lang) - wlangs_.begin());
    auto H = wenc_.run(p.ids, p.tok_word, has_words, wv, spk, li);
    TorchCPURng rng(static_cast<uint64_t>(seed));
    std::array<float, NK> ht, tp;
    for (int k = 0; k < NK; ++k) { ht[k] = (k >= 1 && k <= 3) ? voicing_temp_ : -1.f; tp[k] = k == 12 ? 1.0f : top_p; }
    std::vector<int> dec_ids;
    std::vector<std::array<int, 12>> codes;
    wdec_.sample(H, static_cast<int>(p.ids.size()), p.ids, pause_ids_, breath_id_, temp, ht, tp, threads_, rng, dec_ids, codes);
    ts[3] = mb::now_s();
    codes.front()[0] = std::min(codes.front()[0], edge_max_);
    codes.back()[0] = std::min(codes.back()[0], edge_max_);
    std::vector<int> dur;
    std::vector<float> f0, en;
    decode_codes(codes, dur, f0, en);
    const float ps = static_cast<float>(std::pow(2.0, pitch_shift_ / 12.0));
    for (float& v : f0) v = v * ps;
    auto te = tenc_.run(dec_ids);
    int T = 0;
    for (int d : dur) T += d;
    std::vector<float> asr(static_cast<size_t>(T) * 512);
    for (int i = 0, t = 0; i < static_cast<int>(dur.size()); ++i)
      for (int r = 0; r < dur[i]; ++r, ++t) std::memcpy(&asr[static_cast<size_t>(t) * 512], &te[static_cast<size_t>(i) * 512], 512 * 4);
    ts[4] = mb::now_s();
    int F = 0;
    auto har = har_source(f0, rng, F);
    ts[5] = mb::now_s();
    const Ten& pack = W("pack." + voice);
    const int pack_rows = pack.dims[0], pack_w = static_cast<int>(pack.n / static_cast<size_t>(pack.dims[0]));
    int row = std::min(static_cast<int>(p.ps.size()), pack_rows) - 1;
    if (row < 0) row += pack_rows;  // Python index -1 (empty phoneme string) = the last row
    std::vector<float> style(pack.f.begin() + static_cast<size_t>(row) * pack_w,
                             pack.f.begin() + static_cast<size_t>(row) * pack_w + 128);
    std::unordered_map<std::string, ModelIOTensor> in;
    in["asr"] = ModelIOTensor(asr.data(), {T, 512});
    in["f0"] = ModelIOTensor(f0.data(), {2 * T, 1});
    in["n"] = ModelIOTensor(en.data(), {2 * T, 1});
    in["style_dec"] = ModelIOTensor(style.data(), std::vector<int>{1, 1, 128});
    in["har"] = ModelIOTensor(har.data(), {F, 22});
    auto o = dec_->forward(in);
    const ModelIOTensor& a = o.at("t_audio");
    audio->assign(a.begin(), a.end());
    ts[6] = mb::now_s();
    *dec_ids_out = dec_ids;
    *codes_out = codes;
    *st = {{"frontend_s", ts[1] - ts[0]}, {"bert_s", ts[2] - ts[1]}, {"writer_s", ts[3] - ts[2]},
           {"textenc_s", ts[4] - ts[3]}, {"source_s", ts[5] - ts[4]}, {"decoder_s", ts[6] - ts[5]},
           {"n_ps", p.ps.size()}, {"n_ids", p.ids.size()}, {"has_words", has_words}};
    return true;
  }

  void loop() {
    if (!cpus_.empty()) mb::pin_process(cpus_);
    omp_set_num_threads(threads_);
    if (auto_) {
      int dyn = 0;
      mb::auto_config(threads_, dyn);
      if (dyn && !kt_dynamic_chunks()) kt_dynamic_chunks_setting().store(dyn);
    }
    for (;;) {
      Job j;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return stop_ || !q_.empty(); });
        if (stop_ && q_.empty()) return;
        j = std::move(q_.front());
        q_.pop_front();
        running_ = j.id;
        cancel_running_ = false;
      }
      Result r;
      std::string err;
      bool ok = false;
      try {
        ok = synthesize(j.req, &r, &err);
      } catch (const std::exception& e) {
        err = e.what();
      }
      {
        std::lock_guard<std::mutex> lk(mu_);
        running_ = 0;
      }
      if (ok) { ++completed_; j.done(200, "", "", std::move(r)); }
      else if (err == "cancelled") j.done(499, "cancelled", "cancelled", Result{});
      else { ++failed_; j.done(500, "speech_generation_failed", err, Result{}); }
    }
  }

  EngineConfig cfg_;
  json man_;
  std::vector<std::string> voices_, wlangs_;
  std::vector<int> pause_ids_;
  int breath_id_ = 7, edge_max_ = 2, max_ps_ = 400, threads_ = 2;
  float temp_ = 0.7f, top_p_ = 1.f, voicing_temp_ = 0.f;
  double pitch_shift_ = 0.6;
  long seed_ = 0;
  std::string cpus_;
  bool auto_ = true;
  Bert bert_;
  WriterEnc wenc_;
  WriterDec wdec_;
  TextEnc tenc_;
  std::unique_ptr<InferenceModel> dec_;
  mfe::MithiFrontEnd fe_;
  std::vector<float> last_f32_;
  std::thread worker_;
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<Job> q_;
  bool stop_ = false;
  uint64_t next_id_ = 0, running_ = 0;
  std::atomic<bool> cancel_running_{false};
  std::atomic<long> completed_{0}, failed_{0};
};

}  // namespace

// The phone backend provides the CPU entry point of the shared plugin on Android builds (MM_MITHI_NO_CPU skips
// mithi-cpu's x86 engine there). options_json keys: threads (2), cpus_list ("6,7"), auto (true), gpl_helper (path).
std::unique_ptr<Engine> create_phone_engine(const EngineConfig& cfg, const std::string& options_json, std::string* err) {
  auto opt = json::parse(options_json.empty() ? "{}" : options_json, nullptr, false);
  if (opt.is_discarded()) opt = json::object();
  auto e = std::make_unique<PhoneEngine>();
  if (!e->init(cfg, opt, err)) return nullptr;
  return e;
}

#ifdef MITHI_PHONE_IS_CPU_ENGINE
// The shared plugin passes only EngineConfig to the CPU entry point. Phone mapping of its fields: cpus -> the pinned
// CPUs and the OpenMP team size (default 2 threads, unpinned); helper_python -> the path of the out-of-process GPL
// G2P helper multimodal-gpl-g2p when it is not the x86 default "python3" (else <pack>/multimodal-gpl-g2p).
std::unique_ptr<Engine> Engine::create(const EngineConfig& cfg, std::string* err) {
  json o = json::object();
  if (!cfg.cpus.empty()) o["threads"] = static_cast<int>(cfg.cpus.size());
  if (!cfg.helper_python.empty() && cfg.helper_python != "python3") o["gpl_helper"] = cfg.helper_python;
  return create_phone_engine(cfg, o.dump(), err);
}
#endif

bool phone_writer_codes(Engine* e, const Request& r, std::vector<std::vector<int>>* dec_ids,
                        std::vector<std::vector<std::array<int, 12>>>* codes, std::string* err) {
  auto* p = dynamic_cast<PhoneEngine*>(e);
  if (!p) { *err = "not a phone engine"; return false; }
  return p->writer_codes(r, dec_ids, codes, err);
}

// Direct (synchronous) access for the CLI and parity tools.
bool phone_synthesize(Engine* e, const Request& r, Result* out, std::vector<float>* f32, std::string* err) {
  auto* p = dynamic_cast<PhoneEngine*>(e);
  if (!p) { *err = "not a phone engine"; return false; }
  if (!p->synthesize(r, out, err)) return false;
  if (f32) *f32 = p->last_f32();
  return true;
}

}  // namespace mithi
