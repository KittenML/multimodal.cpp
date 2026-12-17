#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace mm_cohere_asr {

struct DecoderEmbedding {
  int hidden_size;
  int vocab_size;
  unsigned residual_stream_scale;
  double feed_forward_residual_scale;
  std::string tokenizer_json;
  std::vector<uint16_t> bf16;
};

// Loads the tied decoder embedding from a converter v1 pack.
DecoderEmbedding load_decoder_embedding(const std::filesystem::path& path);

}  // namespace mm_cohere_asr
