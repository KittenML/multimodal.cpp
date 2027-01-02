#pragma once

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "../cohere_asr/pack_file.h"

namespace mm_tiny_voca {

class Pack {
 public:
  static constexpr const char* checkpoint_sha256 =
      "ebb22871524c5732520fb1652e6aefcec708a7452e83bdd00adcf6181db5ef70";
  static constexpr const char* source_revision = "5fe06641d0afecb3c04bc9faca2cf64d9b2b1600";

  Pack(const std::filesystem::path& path, ggml_backend_t backend);
  ~Pack();
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;

  // Publisher checkpoint keys are looked up under their converter prefixes.
  ggml_tensor* model(const std::string& publisher_key) const;
  ggml_tensor* g2p(const std::string& publisher_key) const;
  ggml_tensor* find_model(const std::string& publisher_key) const;
  ggml_tensor* find_g2p(const std::string& publisher_key) const;

  // Returns a copy: GGUF's string pointer remains owned by gguf_ and is not exposed.
  std::string text(const char* key) const;
  std::string dizione_table(std::string_view name) const;
  uint32_t sampling_rate() const { return sampling_rate_; }
  ggml_context* context() const { return ctx_; }

 private:
  ggml_tensor* find_f32(const std::string& name) const;

  // file_ outlives gguf_, and gguf_ outlives ctx_ and its opaque tensor objects.
  std::unique_ptr<mm_cohere_asr::PackFile> file_;
  gguf_context* gguf_ = nullptr;
  ggml_context* ctx_ = nullptr;
  ggml_backend_buffer_t buffer_ = nullptr;
  uint32_t sampling_rate_ = 0;
};

}  // namespace mm_tiny_voca
