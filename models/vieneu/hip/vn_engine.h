// VieNeu-TTS v3 Turbo HIP engine: continuous-batching LM (bf16, one hipGraph per row bucket for
// the whole frame: 16-step local decoder + fused vendor_stream sampler + EOS/bookkeeping + 12-layer backbone step)
// and the MOSS-Audio-Tokenizer-Nano streaming decoder (fp32 ring-KV, one hipGraph per row bucket), driven by one
// C++ scheduler thread. No Python. Input: prompt rows ([T][17] ids, vendor _build_prompt_2d); output: float mono
// 48 kHz PCM through callbacks.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace vnh {

struct EngineConfig {
  std::string pack_path;
  int device = 0;
  int max_rows = 64;            // LM/codec slots (continuous batch width)
  int max_pos = 1024;           // backbone K/V positions per slot (prompt + frames)
  int codec_frames = 4;         // K: frames per codec call (vendor decode_frames)
  int leadin = 2;               // a row without audio yet gets a codec call at this many frames (vendor leadin)
  bool async_codec = true;      // codec graph on its own stream, overlapping the next LM frames
  int rms_mode_bb = 0;          // backbone RMSNorm rounding (0: two roundings, HF Qwen3RMSNorm)
  int rms_mode_ad = 0;          // acoustic decoder nn.RMSNorm rounding (0: two, 1: one)
  int max_prefill_tokens = 4096;
  int max_admit = 64;           // requests prefilled per tick
  int run_ahead = 1;            // LM frames launched before the previous frame's codes are read back (0 or 1)
  bool fuse_norm = false;       // RMSNorm in the next GEMM prologue: bit-identical but SLOWER on gfx1100 (S0 B=1 2.63 -> 3.50 ms; env VNH_FUSE_NORM=1 on)
};

struct Sampling {
  float temperature = 0.8f;
  int top_k = 25;
  float top_p = 0.95f;
  float rep_penalty = 1.2f;
};

struct Request {
  std::vector<int32_t> rows;  // [T][17] prompt ids (column 0 text, 1..16 audio; pad 1024)
  int voice = -1;             // speaker-anchor index in the pack (-1: none)
  Sampling sampling;
  uint64_t seed = 0;
  int max_frames = 300;
  // Engine thread callbacks. on_audio: float mono 48 kHz, in order. on_done: exactly once, last.
  std::function<void(const float* pcm, int n)> on_audio;
  std::function<void(int status, const std::string& msg, int frames)> on_done;  // status 0 ok, 1 cancelled, 2 error
  std::function<void(const int32_t* codes16)> on_frame;  // optional: each generated frame's 16 codes (tests)
};

struct VoiceInfo {
  std::string name;
  int anchor = -1;
  std::vector<int32_t> ref_codes;  // [n][16] reference codes appended to the prompt (may be empty)
};

class Engine {
 public:
  static std::unique_ptr<Engine> create(const EngineConfig& cfg, std::string* err);
  virtual ~Engine() = default;
  virtual int64_t submit(Request&& r, std::string* err) = 0;  // > 0 id, or 0 with err
  virtual void cancel(int64_t id) = 0;
  virtual std::string stats_json() = 0;
  virtual const std::vector<VoiceInfo>& voices() const = 0;
  virtual std::string meta(const std::string& key) const = 0;
  virtual const EngineConfig& config() const = 0;

  // Synchronous test hooks; only while no request is in flight.
  // Prefill rows into slot 0 and return its last hidden (bf16 values as float).
  virtual int test_prefill(const int32_t* rows, int T, int voice, float* hidden768) = 0;
  // Run n frames on slot 0 (after test_prefill) with the given sampling; codes [n][16], eos [n], hidden [n][768].
  virtual int test_frames(int n, const Sampling& s, uint64_t seed, int32_t* codes, int32_t* eos, float* hidden) = 0;
  // Stream-decode codes [n][16] from a reset codec slot 0, K frames per call; pcm [n * 3840].
  virtual int test_codec(const int32_t* codes, int n, float* pcm) = 0;
  // Teacher-forced frames on slot 0: emit forced codes [n][16], return raw codebook logits [n][16][1024].
  virtual int test_frames_tf(int n, const int32_t* forced, float* logits, int32_t* eos, float* hidden) = 0;
  // S0 microbench: out[0] = ms per LM frame replay (bucket of R rows at position ~pos0), out[1] = ms per codec call.
  virtual int bench(int R, int pos0, int iters, double* out) = 0;
};

}  // namespace vnh
