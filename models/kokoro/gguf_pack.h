// models/kokoro/gguf_pack.h: the Kokoro GGUF pack, the one weight file every Kokoro route reads.
// The pack is audio.cpp's kokoro_tts GGUF layout (tools/kokoro_gguf.py): publisher state-dict tensors "kokoro.<i>"
// named by the "kokoro.tensor_names" array, plus embedded files (config.json, voices/<id>.bin, g2p/*.json). The
// kokoro-ggml route (GGML graph) loads it unchanged; the hand-kernel fast paths derive their layouts from the same
// tensors at load time: weight_norm folded as torch._weight_norm, convolutions re-ordered, LSTM biases summed.
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace mm_kokoro {

class Gguf {
 public:
  // Maps the file read-only. Returns nullptr and sets *error on a malformed or non-Kokoro GGUF.
  static std::unique_ptr<Gguf> open(const std::string& path, std::string* error);
  ~Gguf();
  Gguf(const Gguf&) = delete;
  Gguf& operator=(const Gguf&) = delete;

  // Embedded file bytes (a view into the mapping), e.g. "config.json", "voices/af_heart.bin".
  bool file(std::string_view name, std::string_view* out) const;
  const std::vector<std::string>& file_names() const { return file_names_; }

  bool has(const std::string& name) const;
  // Publisher tensor in torch order as F32, widened or dequantized when needed. False when absent.
  bool tensor(const std::string& name, std::vector<int64_t>* shape, std::vector<float>* data) const;
  // Drops the mapped pages from RSS (after the load; data stays readable, it pages in again on access).
  void release_pages() const;

  struct Info {
    std::vector<int64_t> shape;  // torch order
    uint32_t type = 0;           // GGML tensor type
    uint64_t offset = 0;         // into the mapping
  };

 private:
  Gguf() = default;
  const uint8_t* base_ = nullptr;
  size_t size_ = 0;
  std::vector<std::pair<std::string, Info>> tensors_;  // sorted by name
  std::vector<std::string> file_names_;
  std::vector<uint64_t> file_offsets_;  // n + 1, relative to files_data_
  uint64_t files_data_ = 0, files_bytes_ = 0;
};

// tts08 CPU route (cpu-avx2, cpu-neon, vcn-arm64): the tensor the W1X1 file models/kokoro/cpu/tools/kokoro_convert.py
// writes under `w1x1_name`, built from the publisher tensors. False when the name is not part of the Kokoro graph.
bool cpu_tensor(const Gguf& g, const std::string& w1x1_name, std::vector<int32_t>* shape, std::vector<uint8_t>* bytes);

// GPU routes (vck-cuda, vck-hip): the tensors models/kokoro/cuda/tools/export_weights.py writes, in its order and at
// its 256-byte aligned offsets. Appends the .idx text to *idx, calls sink(offset, data, count) per tensor (may be
// empty) and returns the .bin size. The mapped pages are dropped as it goes, so a pass costs one tensor of memory.
size_t gpu_export(const Gguf& g, std::string* idx, const std::function<void(size_t, const float*, size_t)>& sink);

}  // namespace mm_kokoro
