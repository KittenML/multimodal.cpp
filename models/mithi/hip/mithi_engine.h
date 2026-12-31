// Mithi v1 Flash native engine for HIP (RX 7900 XTX, gfx1100), fp32 compute (X tier: bf16-stored weights widened
// exactly, every value of the checkpoint is bf16).
//
// Two stages, each with its own HIP stream, so they overlap on the device and can be driven by two host threads:
//   Writer: IndicBERT word vectors + writer.read (prefill, per admitted piece) and the KV-cached, cross-request batched
//           prosody writer (one HIP graph per step over every slot; the token queue, breath insertion and the 13 depth
//           heads with the torch-exact multinomial sampler all run on the device; the host polls `done`).
//   Tail:   decode() of the codes (host, float64 as numpy), the Kokoro text encoder and the iSTFTNet decoder/generator for
//           a batch of finished pieces packed along time (the Kokoro HIP kernels), with the SineGen noise drawn
//           exactly as torch.randn on this device would (Philox seed, offset 4*draws + 4).
// The text front end is NOT here: pieces come from the out-of-process helper (helper/mithi_fe_helper.py).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mithi_hip {

struct Options {
  std::string pack_dir;       // mithi.safetensors + mithi.json (tools/export_pack.py)
  std::string weights;        // or the published GGUF, with manifest.json in pack_dir
  int device = 0;
  int rows = 64;              // writer slots (pieces written at once)
  int tmax = 768;             // max decoder tokens per piece (incl. breaths)
  int smax = 512;             // max encoder tokens per piece
  int tail_arena_mb = 4096;   // tail scratch arena
  int tail_microbatch = 8;    // pieces per decoder pass inside one tail call
  int conv_mode = 2;          // 0 = rocBLAS per tap, 2 = k_conv_v2 (kokoro-hip default on HIP)
  bool graphs = false;        // HIP graph for the writer step (split kernels); the fused step is one launch: eager
  int graph_steps = 4;        // writer steps per graph launch (a WSL2 graph launch costs ~0.3 ms)
  int writer_kernel = 1;      // 1 = fused per-row step kernel, 0 = split kernels (split-K GEMMs + attention + heads)
  int prof = 0;               // 1 = keep stage timings (last_profile)
};

// One front-end piece (one writer sentence), exactly what mithi_tts.Mithi.synth_sentence computes before any model.
struct Piece {
  std::vector<int> ids;        // phoneme ids incl. the 0 at both ends
  int nps = 0;                 // len(phoneme string): voice row = min(nps, rows) - 1
  std::vector<int> tok_word;   // per token: word index or -1
  bool words_ok = false;       // word groups == words (else phonemes only, no IndicBERT)
  std::vector<int> bert_ids;   // [CLS] pieces [SEP], remapped to the trimmed table
  std::vector<int> bert_owner; // word index per bert id (-1 for CLS/SEP)
  int n_words = 0;
};

struct WriterOut {
  uint64_t tag = 0;
  std::vector<int> dec_ids;    // decoder tokens incl. inserted breaths
  std::vector<int> codes13;    // T x 13 absolute codes (NAMES order)
  int draws = 0;               // multinomial calls (Philox offset / 4)
  bool overflow = false;       // hit tmax (truncated)
  int64_t admitted_ns = 0, done_ns = 0;
  int steps = 0;
};

struct TailIn {
  uint64_t tag = 0;
  std::vector<int> dec_ids;
  std::vector<int> codes13;
  int draws = 0;
  int voice = 0;               // voice index
  int nps = 0;
  uint64_t seed = 0;
};

class Model;

class Engine {
 public:
  static std::unique_ptr<Engine> create(const Options& o, std::string* err);
  ~Engine();

  // ---- meta
  const std::vector<std::string>& voices() const;
  const std::vector<std::string>& langs() const;          // writer languages (WRITER_LANGS)
  int lang_index(const std::string& l) const;             // -1 if not a writer language
  std::string info_json() const;
  void bind_thread() const;                               // hipSetDevice on the calling thread
  // device memory in use / total (hipMemGetInfo) and the bytes this engine allocated itself
  void memory(uint64_t* used, uint64_t* total, uint64_t* engine_bytes) const;
  uint64_t tail_arena_peak() const;                       // high-water mark of the tail scratch arena (bytes)

  // ---- writer stage (call from ONE thread)
  int writer_free() const;                                // free slots
  int writer_active() const;
  // Prefill + slot init for one piece; returns false (and *err) when it does not fit (too long) or no slot is free.
  bool writer_admit(uint64_t tag, const Piece& p, int voice, int lang, uint64_t seed, std::string* err);
  void writer_step(int n);                                // n graph replays (async)
  std::string writer_profile(int n);                      // n eager steps with per-group event timing (JSON, ms)
  void writer_poll(std::vector<WriterOut>* done);         // syncs the writer stream; collects finished rows
  void writer_cancel(uint64_t tag);                       // frees the row of tag (no output)
  // Lower bound on the steps every live row still needs (a step consumes at most one encoder token): no row can
  // finish before this many more steps, so the host may skip polling until then.
  int writer_min_remaining() const;

  // ---- tail stage (call from ONE thread, may differ from the writer's)
  // audio[i] = float PCM of piece i (not clipped; the caller concatenates pieces and clips).
  void tail(const std::vector<TailIn>& in, std::vector<std::vector<float>>* audio, std::string* err);

  std::string last_profile() const;

  // ---- verification hooks (tools/mithi_cli): torch-exact RNG probes
  void probe_exponential(uint64_t seed, int ndraw, std::vector<float>* expo, std::vector<float>* uni);
  void probe_randn(uint64_t seed, uint64_t off, uint64_t n, std::vector<float>* out);
  // writer.read output H (S x 384) of one piece (prefill only)
  void probe_read(const Piece& p, int voice, int lang, std::vector<float>* H);
  // decode(): per token durations and the 2T-frame F0 (pitch-shifted) and energy curves, from codes13
  void decode_codes(const std::vector<int>& codes13, std::vector<int>* dur, std::vector<float>* f0, std::vector<float>* en) const;

 private:
  Engine() = default;
  struct Impl;
  std::unique_ptr<Impl> d_;
};

// float32 -> int16 as the board worker: clip(rint(x * 32768), -32768, 32767), little-endian bytes appended.
void to_pcm16(const float* x, size_t n, std::vector<uint8_t>* out);

}  // namespace mithi_hip
