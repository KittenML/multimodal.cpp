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

using Backend = std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)>;

inline constexpr size_t kChunkBatch = 4;

class Transcriber {
 public:
  // checkpoint is the publisher checkpoint SHA-256 the converter recorded in the pack.
  Transcriber(const std::filesystem::path& path, int threads, Backend accelerator, std::string_view checkpoint);
  ~Transcriber();
  // `progress`, when set, receives the transcript decoded so far after every generated token.
  std::string run(std::span<const float> pcm, std::string_view language,
                  std::string_view mode, const std::function<bool()>& cancelled = {},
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
