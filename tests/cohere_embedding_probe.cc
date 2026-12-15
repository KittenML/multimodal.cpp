#include "gguf_pack.h"

#include <algorithm>
#include <bit>
#include <exception>
#include <string>
#include <iostream>
#include <iterator>

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  try {
    const auto embedding = mm_cohere_asr::load_decoder_embedding(argv[1]);
    std::cout << embedding.hidden_size << ' ' << embedding.vocab_size << ' '
              << embedding.residual_stream_scale << ' ' << embedding.feed_forward_residual_scale;
    std::vector<int32_t> tokens;
    std::transform(argv + 2, argv + argc, std::back_inserter(tokens),
                   [](const char* value) { return std::stoi(value); });
    for (const auto value : mm_cohere_asr::lookup_decoder_embedding(embedding, tokens)) {
      std::cout << ' ' << std::bit_cast<uint32_t>(value);
    }
    std::cout << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
