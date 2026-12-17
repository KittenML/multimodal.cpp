// vc-gguf-quantize IN.gguf OUT.gguf TYPE [--keep NAME_PART]... [--threads N]
// Block-quantizes the 2-D F32/F16/BF16 matrices of a GGUF (for example a FLUX text encoder to Q4_K) and copies
// every other tensor and every metadata key unchanged. See gguf_quantize.h for the exact rule.
#include "gguf_quantize.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <exception>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s IN.gguf OUT.gguf TYPE [--keep NAME_PART]... [--threads N]\n", argv[0]);
    return 2;
  }
  ggml_type type = GGML_TYPE_COUNT;
  for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
    const char* name = ggml_type_name(ggml_type(t));
    // Case-insensitive match without POSIX strcasecmp, which MSVC lacks.
    if (name && std::equal(name, name + std::strlen(name), argv[3], argv[3] + std::strlen(argv[3]),
                           [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); }))
      type = ggml_type(t);
  }
  if (type == GGML_TYPE_COUNT) {
    std::fprintf(stderr, "unknown GGML type %s\n", argv[3]);
    return 2;
  }
  std::vector<std::string> keep;
  int threads = int(std::thread::hardware_concurrency());
  for (int i = 4; i < argc; ++i) {
    const std::string flag = argv[i];
    if (i + 1 >= argc) { std::fprintf(stderr, "%s needs a value\n", flag.c_str()); return 2; }
    if (flag == "--keep") keep.emplace_back(argv[++i]);
    else if (flag == "--threads") threads = std::stoi(argv[++i]);
    else { std::fprintf(stderr, "unknown option %s\n", flag.c_str()); return 2; }
  }
  try {
    const auto summary = vc::media::quantize_gguf(argv[1], argv[2], type, keep, threads);
    std::printf("%s: %lld tensors %s, %lld kept, %llu -> %llu data bytes\n", argv[2], (long long)summary.quantized,
                ggml_type_name(type), (long long)summary.kept, (unsigned long long)summary.bytes_in,
                (unsigned long long)summary.bytes_out);
  } catch (const std::exception& error) {
    std::fprintf(stderr, "vc-gguf-quantize: %s\n", error.what());
    return 1;
  }
  return 0;
}
