// The GGML TTS watermark loader must find its metadata in a GGUF laid out like the published Chatterbox Turbo files.
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "../models/ggml_tts/perth.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

namespace {
void put(std::string& s, const void* p, size_t n) { s.append(static_cast<const char*>(p), n); }
void u32(std::string& s, uint32_t v) { put(s, &v, 4); }
void u64(std::string& s, uint64_t v) { put(s, &v, 8); }
void str(std::string& s, const std::string& v) { u64(s, v.size()); s += v; }
}  // namespace

int main() {
  const std::vector<float> w(16, 0.1f), b(4, 0.1f);  // one 4 -> 4 channel conv, kernel 1
  const std::vector<int32_t> g = {1, 4, 4, 1, 0, 1};
  std::string head = "GGUF", data;
  u32(head, 3); u64(head, 3); u64(head, 1);
  str(head, "voicecpp.perth"); u32(head, 8); str(head, R"({"subband":4,"n_fft":16,"win":16,"hop":4})");
  const auto tensor = [&](const char* name, uint32_t type, const void* p, uint64_t n) {
    str(head, name); u32(head, 1); u64(head, n); u32(head, type); u64(head, data.size());
    put(data, p, n * 4);
    data.resize((data.size() + 31) / 32 * 32);
  };
  tensor("perth.c0_w", 0, w.data(), w.size());
  tensor("perth.c0_b", 0, b.data(), b.size());
  tensor("perth.c0_g", 26, g.data(), g.size());
  head.resize((head.size() + 31) / 32 * 32);
  const char* path = "mm_perth_gguf_test.gguf";
  std::ofstream(path, std::ios::binary) << head << data;

  vc::ggml_tts::Perth perth;
  std::string error;
  const bool ok = perth.load(path, &error);
  std::remove(path);
  CHECK(error.empty());
  CHECK(ok && perth.loaded());
  std::vector<float> in(2400), out;
  for (size_t i = 0; i < in.size(); ++i) in[i] = static_cast<float>(i % 48) / 48.0f - 0.5f;
  perth.apply(in, &out, 1);
  CHECK(out.size() == in.size() && out != in);
  return 0;
}
