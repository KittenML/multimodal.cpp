#pragma once

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace mm_cohere_asr {

class Transcriber {
 public:
  Transcriber(const std::filesystem::path& path, int threads);
  ~Transcriber();
  std::string run(std::span<const float> pcm, std::string_view language,
                  std::string_view mode, const std::function<bool()>& cancelled = {});
  static void validate_options(std::string_view language, std::string_view mode);

 private:
  class Model;
  std::unique_ptr<Model> model_;
};

}  // namespace mm_cohere_asr
