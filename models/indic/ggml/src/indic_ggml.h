// IndicConformer 600M on GGML (backend `ggml` of the indic-conformer plugin): one GGUF file
// (tools/convert_nemo_gguf.py from the publisher's public NeMo archive) holds the frontend constants, the
// FastConformer encoder, the multilingual CTC head, the RNNT prediction network and the per-language joints. The
// encoder (and the CTC / joint-encoder projections) run as one GGML graph on the CPU, CUDA, HIP or Metal backend;
// the NeMo filterbank and the greedy CTC / RNNT decoders run on the host. Same public surface as NativeAsr
// (phone/src/native_encoder.h), so phone_backend.cc serves both.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "native_encoder.h"

namespace indic_ggml {

using indic_phone::NativeConfig;
using indic_phone::NativeError;
using indic_phone::TranscribeOptions;
using indic_phone::TranscribeResult;

class GgmlAsr {
 public:
  explicit GgmlAsr(const NativeConfig& c);  // throws NativeError(kPack) / std::exception
  ~GgmlAsr();
  TranscribeResult transcribe_f32(const float* x, size_t n, const TranscribeOptions& o);
  std::vector<std::string> languages() const;
  bool has_rnnt(const std::string& lang) const;
  std::string profile_json() const;
  int threads() const;
  const std::vector<int>& cpus() const;
  uint64_t weight_bytes() const;
  uint64_t device_bytes() const;  // weights + compute buffers on a GPU backend, 0 on the CPU backend
  const char* kernel() const;     // the GGML backend name
  // Longest input: 400 s (5000 encoder frames), the ONNX backend's limit, so that one recording is cut at the same
  // length by either. Positions beyond the cached span are computed per request; attention memory grows with T^2.
  static constexpr bool kDetectsLanguage = true;  // language "auto": CTC block mass over the 22 languages
  static constexpr int64_t kMaxFrames = 5000;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace indic_ggml
