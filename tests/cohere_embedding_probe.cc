#include "gguf_pack.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  try {
    const auto embedding = mm_cohere_asr::load_decoder_embedding(argv[1]);
    std::cout << embedding.hidden_size << ' ' << embedding.vocab_size << ' '
              << embedding.residual_stream_scale << ' ' << embedding.feed_forward_residual_scale;
    for (const auto word : embedding.bf16) std::cout << ' ' << word;
    std::cout << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
