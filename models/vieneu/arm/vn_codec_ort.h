// models/vieneu/arm/vn_codec_ort.h: MOSS-Audio-Tokenizer-Nano streaming decoder on ONNX Runtime.
// The vendor fp32 `decode_step` graph with only the attention-cache LENGTHS made symbolic (tools/codec_dyn.py: no
// node, weight or data change), so a stream starts with empty caches that grow by the new positions instead of
// attending over 500-1600 padded slots on every call. PCM vs the vendor graph: max |diff| 2.1e-6 (initial).
// Not thread-safe per stream; one Codec serves streams sequentially (single-stream phone backend).
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vc::vieneu {

class OrtCodec {
 public:
  struct Stream;  // per-request codec state
  struct StreamDel { void operator()(Stream* s) const; };
  using StreamPtr = std::unique_ptr<Stream, StreamDel>;
  ~OrtCodec();
  // dir: pack directory with codec/moss_audio_tokenizer_decode_step_dyn.onnx (+ shared .data) and codec_spec.txt.
  // Threads of the ORT intra-op pool inherit the calling thread's CPU affinity.
  static std::unique_ptr<OrtCodec> open(const std::string& dir, int threads, std::string* err);
  StreamPtr new_stream() const;
  // Decodes n frames (n x 16 codes, frame-major) continuing `s`; appends mono float PCM (mean of the 2 channels,
  // cut to audio_lengths), 3840 samples per frame. Returns false with *err on an ORT failure (never throws).
  bool decode(Stream& s, const int32_t* codes, int n, std::vector<float>* mono, std::string* err) const;

 private:
  OrtCodec() = default;
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace vc::vieneu
