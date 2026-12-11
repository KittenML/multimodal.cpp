// The Kokoro-82M plugin picks a backend from lanes.json. Each backend lives in its own subdirectory.
//   cpu/   cpu-avx2   x86 CPU, Ryzen 5 3600                            MM_KOKORO_HAS_CPU
//   cuda/  vck-cuda   NVIDIA RTX 3060                                   MM_KOKORO_HAS_CUDA
//   hip/   vck-hip    AMD RX 7900 XTX                                  MM_KOKORO_HAS_HIP
//   arm/   vcn-arm64  Android arm64 phones                              MM_KOKORO_HAS_ARM
// The pack loader, KModel/KPipeline glue and PCM helpers below are shared; frontend/ is the out-of-process misaki
// helper pool (GPL-isolated). Changes only through the layout file's log.
#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "vc/model.h"

namespace mm_kokoro {

constexpr int32_t kSampleRate = 24000;
constexpr int kStyleRows = 510;  // voice pack rows (one per phoneme count), 256 floats each
constexpr int kStyleDim = 256;

// The model pack (a directory):
//   kokoro.bin + kokoro.idx   weights (models/kokoro/python/export_weights.py), weight_norm folded
//   config.json               the upstream config (vocab)
//   voices/<name>.f32         510 x 256 float32 little-endian voice packs (upstream voices/<name>.pt)
//   manifest.json             {"revision": "...", "files": {"<relative path>": "<sha256>"}}
struct Pack {
  std::string dir, revision;
  std::vector<std::pair<std::u32string, int>> vocab;  // sorted by symbol
  std::vector<std::string> voice_names;               // id = index + 1
  std::vector<std::vector<float>> voices;             // kStyleRows * kStyleDim each
  int default_voice = 1;
};

constexpr size_t kMaxBlends = 256;  // blended voices a loaded model keeps (capacity is reserved at load)

// Loads config.json vocab and every voices/*.f32; verifies manifest SHA-256 when verify is set. A path ending in
// ".gguf" is the GGUF pack (gguf_pack.h): embedded config.json and voices/<id>.bin, "<path>.sha256" when verifying.

vc::Status load_pack(const std::string& dir, bool verify, const std::string& default_voice, Pack* out);

// Voice name or blend ("af_heart+af_bella", "af_heart(1)+jf_alpha(0.5)": audio.cpp syntax, finite weights >= 0
// normalised by their sum) -> 1-based voice id. A new blend is appended to the pack (thread-safe; existing ids and
// their tables never move). The first voice decides the language.
vc::Status resolve_voice(Pack* pack, const std::string& expr, uint64_t* id);

// Kokoro language codes (the voice-name prefix) and their tags; request_language maps a request "language" to a code.
constexpr std::pair<char, const char*> kLanguages[] = {
    {'a', "en-us"}, {'b', "en-gb"}, {'e', "es"}, {'f', "fr-fr"}, {'h', "hi"},
    {'i', "it"}, {'j', "ja"}, {'p', "pt-br"}, {'z', "zh"},
};
inline const char* language_label(char code) {
  for (const auto& [prefix, label] : kLanguages)
    if (prefix == code) return label;
  return "";
}
inline std::string request_language(std::string name, const std::string& default_language) {
  for (auto& c : name)
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  if (name == "en" && (default_language == "a" || default_language == "b")) return default_language;
  for (const auto& [prefix, label] : kLanguages) {
    const std::string_view tag(label), primary = tag.substr(0, tag.find('-'));  // "fr" and "pt" name fr-fr, pt-br
    if (name == tag || name == primary || (name.size() == 1 && name.front() == prefix)) return std::string(1, prefix);
  }
  return {};
}

// KModel semantics: ids = [0] + [vocab[p] for p in phonemes if p in vocab] + [0]; style row = len(phonemes) - 1
// (code points, capped at 509).
void phonemes_to_ids(const Pack& pack, const std::string& phonemes_utf8, std::vector<int>* ids, int* style_row);

// float32 -> int16 exactly as the board worker: clip(rint(float64(x) * 32768), -32768, 32767), little-endian.
void to_pcm16(const float* x, size_t n, std::vector<uint8_t>* out);
// 44-byte RIFF/WAVE header for mono 16-bit PCM at 24 kHz (data_bytes = 0xFFFFFFFF for an open-ended stream).
std::vector<uint8_t> wav_header(uint32_t data_bytes);

// Backend factories, one per lane directory (defined only when that directory's backend.cmake enables it).
vc::Status make_cpu_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);   // cpu/
vc::Status make_cuda_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);  // cuda/
vc::Status make_hip_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);   // hip/
vc::Status make_arm_instance(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out);   // arm/

}  // namespace mm_kokoro
