#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vc::media {

struct QwenImageTokens {
  std::vector<int32_t> ids;
  size_t system_tokens;
  std::vector<size_t> reference_offsets;
};

class QwenImageTokenizer {
 public:
  explicit QwenImageTokenizer(const std::filesystem::path& tokenizer_path);
  ~QwenImageTokenizer();
  QwenImageTokens text_to_image(std::string_view prompt, std::span<const size_t> reference_slots = {}) const;
  std::vector<int32_t> tokenize(std::string_view text) const;
  // Byte-level BPE decode; added (special) tokens are skipped.
  std::string decode(std::span<const int32_t> ids) const;

 private:
  struct Vocabulary;
  std::unique_ptr<Vocabulary> vocabulary_;
};

}  // namespace vc::media
