// models/whisper/hip/engine_api.h: the C++ interface of the Whisper HIP engine (engine.cc) used by the Multimodal.cpp
// plugin (plugin_hip.cc) and by the lane's parity C ABI (vcwhisper.h). Internal to models/whisper/hip.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vcwh {

struct Options {
  std::string model_path;   // whisper.cpp ggml fp16 file (byte-identical weights to the whisper.cpp arm)
  std::string tokens_path;  // optional JSON from tools/whisper_tokens.py; empty = the built-in table (same values)
  int device = 0;
  int max_active = 16;      // requests decoding at once (memory: ~55 MB of cross + self K/V each); others queue
  int mel_threads = 2;      // host threads computing the log-mel front end (off the caller's thread)
  long max_seconds = 3600;  // longest input accepted
  bool overlap = false;     // encoder on its own thread/stream, concurrent with decoder steps (env VCW_OVERLAP overrides).
                            // Off: on the 7800X3D XTX node it cost 20% at c16/c64 (19.2 vs 24.1 req/s, any stream priority)
};

// Per-request decoding prompt: <|startoftranscript|> <|lang|> <|task|> <|notimestamps|>.
struct Prompt {
  std::string language = "en";  // Whisper language code ("en", "de", ...)
  bool translate = false;
  // 5 = transcribe(beam_size=5) (X tier, the registered reference); 1 = transcribe(beam_size=None), i.e. openai-whisper's
  // GreedyDecoder at temperature 0 (argmax after the same logit filters; the T3 row compared with greedy engines).
  int beam_size = 5;
};

struct Result {
  enum Status { kOk = 0, kCancelled = 1, kInvalid = 2, kTooLong = 3, kFailed = 4 };
  Status status = kOk;
  std::string text;   // the transcript (transcribe()'s stripped text) or the error message
  double timings_ms[6] = {0, 0, 0, 0, 0, 0};  // queue, mel, encode, decode, total, n_tokens
  double audio_ms = 0;
};

using DoneFn = std::function<void(uint64_t job, const Result&)>;

class Engine {
 public:
  virtual ~Engine() = default;
  // Asynchronous transcription of 16 kHz mono float PCM (int16 / 32768 for PCM16 input, as the reference loader).
  // Returns a job id (> 0). `done` runs exactly once, on an engine thread (it must not block); also after cancel()
  // and at shutdown (status kCancelled). Invalid input completes synchronously through `done`.
  virtual uint64_t submit(std::vector<float> pcm, const Prompt& prompt, DoneFn done) = 0;
  // Idempotent. Device work for the job stops at the next decoder step boundary.
  virtual void cancel(uint64_t job) = 0;
  // Blocking convenience wrapper (parity C ABI and CLI).
  virtual Result transcribe(std::vector<float> pcm, const Prompt& prompt) = 0;
  virtual bool language_known(const std::string& code) const = 0;
  virtual std::string stats_json() = 0;
  virtual uint64_t device_bytes() const = 0;  // device memory this engine holds (hipMemGetInfo delta at load)
  // Cancels every job (each still gets its `done`) and stops the threads. Called by the destructor too.
  virtual void shutdown() = 0;
};

// Throws std::runtime_error with a message on failure.
std::unique_ptr<Engine> create(const Options& opt);

}  // namespace vcwh
