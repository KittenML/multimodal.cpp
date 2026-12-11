// Multimodal.cpp IndicConformer 600M CPU engine: internal C++ API.
//
// Used by the Multimodal.cpp plugin (plugin_cpu.cc) and by the engine's own C ABI (mm_indic.h, for tools and parity
// harnesses). One Engine owns one set of ONNX Runtime sessions (CPU EP, FP32, MLAS) built once and shared by every
// caller thread; per-request state lives on the caller's stack. Languages are loaded on first use (the shared
// encoder, CTC and RNNT graphs are loaded once; a language adds its 257-column CTC head and RNNT joint output).
#pragma once

#include <onnxruntime_cxx_api.h>

#include <atomic>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "fbank.h"
#include "mm_indic.h"

namespace vc::indic::cpu {

enum class ErrKind { Internal, Language, Head, TooShort, Cancelled };

struct EngineError : std::runtime_error {
  ErrKind kind;
  EngineError(ErrKind k, const std::string &m) : std::runtime_error(m), kind(k) {}
};

// Per-language tables and heads (vc_pack/{vocab,mask}_<lang>.txt, ctc_<lang>.onnx, assets/joint_post_net_<lang>.onnx).
struct Lang {
  std::string code;
  std::vector<std::string> vocab;  // 257 pieces
  std::vector<int64_t> mask;       // CTC columns of the language (257 of 5633)
  std::unique_ptr<Ort::Session> ctc_fast, jpost, jpost_dyn;
  Ort::Session *jpost_blk = nullptr;
};

enum Head { kCtc = 0, kRnnt = 1 };

class Engine {
 public:
  static constexpr int kBlank = 256, kSos = 256, kMaxSymbols = 10, kHidden = 640, kLayers = 2;
  static constexpr int kDModel = 1024, kMel = 80;
  static constexpr int kMinSamples = 257;  // the vendor's 256-sample reflect pad needs n > 256

  explicit Engine(const mm_indic_config &cfg);  // throws std::runtime_error
  ~Engine();
  Engine(const Engine &) = delete;
  Engine &operator=(const Engine &) = delete;

  const std::string &default_language() const { return default_lang_; }
  int default_head() const { return ctc_ ? kCtc : kRnnt; }
  bool has_head(int head) const { return head == kCtc ? ctc_ != nullptr : dec_ != nullptr; }
  bool has_native_frontend() const { return fbank_ != nullptr; }
  // The language's tables, loading them on first use; throws EngineError(Language) if the pack does not hold it.
  const Lang &language(const std::string &code);
  bool pack_has_language(const std::string &code) const;
  int64_t ptable_max_frames() const { return ptable_max_frames_; }

  // Full request from mono 16 kHz float PCM (int16 / 32768 exactly for 16-bit input). `run` may be null; its
  // SetTerminate() stops a running request (EngineError(Cancelled) is not raised here: ORT's error propagates and
  // the caller, who set the flag, classifies it). stats: MM_INDIC_NSTATS doubles (see mm_indic.h), may be null.
  std::string transcribe(const float *pcm, size_t n, const Lang &lang, int head, const Ort::RunOptions *run,
                         double *stats, int frontend_helpers = 0);
  std::string transcribe_features(const float *feats, int64_t F, int64_t valid, const Lang &lang, int head,
                                  const Ort::RunOptions *run, double *stats, double t0, double t_fe);
  std::vector<float> features(const float *pcm, size_t n, int64_t *valid, int frontend_helpers = 0) const;
  // Logical CPUs the frontend may borrow (the ORT pool's cores: idle while the frontend runs before the encoder).
  void set_frontend_cpus(std::vector<int> cpus) { frontend_cpus_ = std::move(cpus); }
  int frontend_cpu_count() const { return (int)frontend_cpus_.size(); }
  std::vector<float> encode(const float *feats, int64_t F, int64_t valid, int64_t &T, const Ort::RunOptions *run);

  void pin_caller() const;

 private:
  Ort::SessionOptions opts(int threads, bool pinned = false) const;
  std::unique_ptr<Ort::Session> load(const std::string &path, int threads, bool pinned = false);
  std::unique_ptr<Lang> load_language(const std::string &code);
  std::string ctc_decode(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run,
                         double *stats);
  std::vector<int> ctc_ids_vendor(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run);
  bool ctc_ids_fast(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run,
                    std::vector<int> &path);
  std::string rnnt_decode(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run,
                          double *stats);

  mm_indic_config cfg_{};
  std::string assets_, default_lang_, encoder_path_;
  std::vector<std::string> preload_;
  std::shared_ptr<Ort::Env> envp_;  // declared before the sessions, so it is destroyed after them
  std::unique_ptr<Ort::Session> encoder_, encoder_stock_, ctc_, dec_, jenc_, jpred_, jpre_, jpre_dyn_;
  Ort::Session *jpre_blk_ = nullptr;
  std::mutex stock_mu_, lang_mu_;
  std::map<std::string, std::unique_ptr<Lang>> langs_;
  std::vector<int> cores_;  // [0] = calling thread, [1..] = encoder intra-op threads
  int64_t ptable_max_frames_ = 0;
  std::unique_ptr<vc::NemoFbank> fbank_;
  std::vector<int> frontend_cpus_;
  Ort::MemoryInfo mem_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
};

}  // namespace vc::indic::cpu
