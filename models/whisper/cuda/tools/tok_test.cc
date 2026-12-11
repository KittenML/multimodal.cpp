// Tokenizer parity check (CPU only): reads UTF-8 lines, prints one JSON array of token ids per line using the plugin's
// BPE encoder (tokenizer.cc), and round-trips decode. Compare with tok_check.py (openai-whisper's tiktoken encoder).
// Build: g++ -O2 -std=c++17 -I.. tok_test.cc ../tokenizer.cc -lz -o tok_test ; run: tok_test <pack_dir> < lines.txt
#include <iostream>
#include <string>

#include "tokenizer.h"

int main(int argc, char** argv) {
  vcw::Tokenizer t;
  std::string err;
  if (argc < 2 || !t.load(argv[1], &err)) { std::cerr << "load: " << err << "\n"; return 1; }
  std::string line;
  while (std::getline(std::cin, line)) {
    auto ids = t.encode(line);
    std::cout << "[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "]\t" << (t.decode(ids) == line ? "RT" : "NORT") << "\n";
  }
  return 0;
}
