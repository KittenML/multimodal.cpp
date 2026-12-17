#pragma once

#include <ggml-backend.h>

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace mm_cohere_asr {

inline constexpr size_t kChunkBatch = 4;

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

class Transcriber {
 public:
  // checkpoint is the publisher checkpoint SHA-256 the converter recorded in the pack.
  Transcriber(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  ~Transcriber();
  // beams is the beam search width, 1 to 8. One beam decodes greedily. `progress`, when set, receives the transcript
  // decoded so far after every generated token; with a wider beam, the part every candidate transcript shares.
  std::string run(std::span<const float> pcm, std::string_view language, std::string_view mode, int beams = 1,
                  const std::function<bool()>& cancelled = {},
                  const std::function<void(std::string_view)>& progress = {});
  std::vector<std::string> run_batch(std::span<const std::span<const float>> chunks,
                                     std::string_view language, std::string_view mode,
                                     const std::function<bool()>& cancelled = {});
  static void validate_options(std::string_view language, std::string_view mode);

 private:
  class Model;
  std::unique_ptr<Model> model_;
};

}  // namespace mm_cohere_asr
