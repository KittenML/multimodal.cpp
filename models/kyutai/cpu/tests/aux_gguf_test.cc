#include "st.h"

#include <cstring>
#include <iostream>
#include <stdexcept>

using mm_kyutai::SafeTensors;

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: aux_gguf_test ORIGINAL.safetensors CONVERTED.gguf [INVALID.gguf ...]\n";
    return 2;
  }
  try {
    const SafeTensors original(argv[1]);
    const SafeTensors converted(argv[2], SafeTensors::Format::KyutaiAuxGguf);
    if (original.all().size() != 33 || converted.all().size() != 33)
      throw std::runtime_error("expected 33 auxiliary tensors");
    for (const auto& [name, before] : original.all()) {
      const auto& after = converted.get(name);
      if (before.dtype != after.dtype || before.shape != after.shape || before.nbytes != after.nbytes ||
          std::memcmp(before.data, after.data, before.nbytes) != 0)
        throw std::runtime_error("tensor differs: " + name);
    }
    for (int i = 3; i < argc; ++i) {
      try {
        const SafeTensors invalid(argv[i], SafeTensors::Format::KyutaiAuxGguf);
      } catch (const std::runtime_error& error) {
        std::cout << error.what() << '\n';
        continue;
      }
      throw std::runtime_error(std::string("accepted malformed GGUF: ") + argv[i]);
    }
    std::cout << "All 33 auxiliary tensors are byte-identical\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
