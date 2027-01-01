#pragma once

#include <ggml-backend.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string_view>

namespace mm_supertonic3 {

struct SynthesisOptions {
  std::string_view language;
  std::string_view voice = "M1";
  int steps = 8;
  float speed = 1.05f;
  float silence_seconds = 0.3f;
  std::size_t chunk_characters = 0;
  uint64_t seed = 0;
};

struct CustomStyle {
  std::span<const float> duration;
  std::span<const float> text;
};

class Synthesizer {
 public:
  static constexpr int kSampleRate = 44100;
  using AudioSink = std::function<void(std::span<const float>)>;
  using Stop = std::function<bool()>;

  // Backends must outlive the synthesizer. Call synthesize serially per instance.
  Synthesizer(const std::filesystem::path& pack, ggml_backend_t cpu, ggml_backend_t accelerator = nullptr);
  ~Synthesizer();

  void synthesize(std::string_view text, const SynthesisOptions& options, const AudioSink& audio,
                  const Stop& stop = {}, const CustomStyle* custom_style = nullptr);

 private:
  class State;
  std::unique_ptr<State> state_;
};

}  // namespace mm_supertonic3
