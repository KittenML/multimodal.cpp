#pragma once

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
  Transcriber(const std::filesystem::path& path, int threads, Backend accelerator);
  ~Transcriber();
  std::string run(std::span<const float> pcm, std::string_view language,
                  std::string_view mode, const std::function<bool()>& cancelled = {});
  static void validate_options(std::string_view language, std::string_view mode);

 private:
  class Model;
  std::unique_ptr<Model> model_;
};

}  // namespace mm_cohere_asr
