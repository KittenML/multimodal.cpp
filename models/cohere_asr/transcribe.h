#pragma once

#include "word_timing.h"

#include <ggml-backend.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace mm_cohere_asr {

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

class Transcriber {
 public:
  // checkpoint is the publisher checkpoint SHA-256 the converter recorded in the pack.
  Transcriber(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  ~Transcriber();
  // Transcribes one chunk of at most 35 seconds. beams is the beam search width, 1 to 8. One beam decodes greedily.
  // `progress`, when set, receives the transcript decoded so far after every generated token; with a wider beam, the
  // part every candidate transcript shares. With `timing`, also returns the timing heads' scores for the chunk.
  std::string run(std::span<const float> pcm, std::string_view language, std::string_view mode, int beams = 1,
                  const std::function<bool()>& cancelled = {},
                  const std::function<void(std::string_view)>& progress = {}, TimingScores* timing = nullptr);
  // Runs only the encoder blocks the timing heads read, then the heads, on one chunk (forced alignment).
  TimingScores score(std::span<const float> pcm, const std::function<bool()>& cancelled = {});
  // Times the words of `text`, the transcript of one chunk, with that chunk's timing scores.
  Alignment time_words(std::string_view text, std::string_view language, const TimingScores& chunk);
  // Prepares forced alignment of `text` to a recording split into `chunks` chunks; each chunk's scores are then
  // added in order.
  std::unique_ptr<TextAligner> aligner(std::string_view text, std::string_view language, int chunks);
  static void validate_options(std::string_view language, std::string_view mode);

 private:
  class Model;
  std::unique_ptr<Model> model_;
};

}  // namespace mm_cohere_asr
