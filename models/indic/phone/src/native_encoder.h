// Multimodal.cpp IndicConformer native CPU/ARM engine: NeMo FastConformer encoder + CTC head
// written directly on the core fp32 kernel library (kernels/cpu: packed GEMM, NEON 6x16 tile, dynamic-task thread
// pool) and the lane 8x12 NEON GEMM (kernels/cpu/indic). No ONNX Runtime on this path.
//
// Numerics (X tier, FP32 class): every GEMM output is one fp32 FMA chain in a fixed k order (core contract),
// elementwise math uses the portable exp/sigmoid (vc/numerics/portable_math.h), and every reduction has a
// fixed order, so the arm64 build and the x86-64 build give the same bits for the same input, independent
// of the thread count and of the GEMM path (8x12 or 6x16). It is NOT bit-identical to ORT/MLAS (different
// summation order): quality is gated by transcript identity against the vendor reference (gate E), not assumed.
//
// Threading: the ThreadPool pins the thread that CONSTRUCTS NativeAsr as worker 0, so construct it on the thread
// that will call transcribe*() (the plugin does this on its own worker thread). Not thread-safe: one caller.
#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace indic_phone {

struct NativeConfig {
  std::string assets;   // pack dir: assets/ (vendor tensor files) and vc_pack/{vcn_index.txt,vcn_small.bin,fbank.bin,vocab_<lang>.txt}
  std::string lang = "hi";  // head loaded at construction (others load lazily on first use)
  int threads = 8;
  std::string cores;    // optional cpu list for the pool ("7,6,0,1,..."); entry 0 = the constructing thread
  int spin_us = 300;
  int gemm = 0;         // 0 = default (8x12 on AArch64, core 6x16 elsewhere), 12 or 16 to force one; same bits
#if defined(__ANDROID__)
  int position_cache_frames = 0;  // 0 keeps the full cache. Smaller values pack longer clips on demand.
#endif
  bool profile = false; // stage timers (profile_json)
  // ggml backend only (models/indic/ggml): GGUF file in `assets`, GGML device, cached position span, BLAS on CPU.
  std::string gguf;
  int device_kind = 3;  // mm_device_kind
  int device = 0;
  int position_frames = 320;
  bool blas = true;
  bool house_gemm = true;
  bool fuse_linears = false; // ggml backend on a GPU: q|k|v and conv pw1 a|gate as one GEMM each (weights concatenated at load)
  bool flash_attn = false;   // ggml backend on a GPU: rel-pos attention as ggml_flash_attn_ext, the position term as its F16 mask
  bool f16_weights = false;  // ggml backend on a GPU or BLAS CPU: store the encoder linears as F16 (converted from the F32 GGUF at load)
  int partial_ms = 0;  // streaming input: re-transcribe the audio so far every partial_ms of new audio (0 = final only)  // ggml backend on x86 AVX2 CPUs: per-layer linears on the house 6x16 GEMM (kernels/cpu)
};

// Typed failures (the plugin maps them to mm_status codes).
struct NativeError : std::runtime_error {
  enum Code { kPack, kAudioTooShort, kAudioTooLong, kLanguage, kCancelled, kDecoder };
  Code code;
  NativeError(Code c, const std::string& m) : std::runtime_error(m), code(c) {}
};

struct TranscribeOptions {
  std::string lang;                           // "" = NativeConfig::lang
  std::string decoder = "ctc";                // "ctc" | "rnnt"
  const std::atomic<bool>* cancel = nullptr;  // checked between encoder layers and decoder steps
  bool tokens = false;                        // fill TranscribeResult::tokens (CTC/RNNT token spans)
};

struct TokenSpan {
  std::string piece;  // vocab piece (U+2581 = word start)
  int64_t f0, f1;     // encoder frames [f0, f1) (80 ms each)
};

struct TranscribeResult {
  std::string text;
  double frontend_ms = 0, encoder_ms = 0, decode_ms = 0, total_ms = 0;
  int64_t frames = 0;  // encoder frames T
  uint64_t enc_hash = 0;  // FNV-1a of the encoder output bits (cross-device identity check)
  std::vector<TokenSpan> tokens;
  std::string language;  // the language decoded ("" = the requested one)
};

class NativeAsr {
 public:
  explicit NativeAsr(const NativeConfig& c);  // throws NativeError(kPack) / std::exception
  ~NativeAsr();
  // Mono float samples at 16 kHz in [-1, 1). int16 input: x = s / 32768 (exact) gives identical results.
  TranscribeResult transcribe_f32(const float* x, size_t n, const TranscribeOptions& o);
  // Legacy harness entry (int16 PCM, default language, CTC). stats: [0] frontend ms, [1] encoder ms, [2] decode ms,
  // [3] total ms, [4] encoder frames.
  std::string transcribe(const int16_t* pcm, size_t n, double* stats);
  // Encoder only (tests): feats [80 x F] mel-major; returns [T x 1024] time-major.
  std::vector<float> encode(const float* feats, int64_t F, int64_t valid, int64_t* T);
  std::vector<std::string> languages() const;  // languages with a CTC head + vocab in the pack
  bool has_rnnt(const std::string& lang) const;
  std::string profile_json() const;
  int threads() const;
  const std::vector<int>& cpus() const;
  uint64_t weight_bytes() const;  // fp32 bytes of the indexed tensors (packed copies are the same size)
  bool gemm12() const;
  const char* kernel() const { return gemm12() ? "8x12" : "6x16"; }
  uint64_t device_bytes() const { return 0; }
  uint64_t last_hash = 0;   // FNV-1a of the last encoder output
  static constexpr bool kDetectsLanguage = false;  // language "auto"
  static constexpr int64_t kMaxFrames = 1024;   // encoder frames covered by the precomputed P tables (81.9 s)

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace indic_phone
