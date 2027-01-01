// Runs each seeded generator of the engines with the C++ library it is built with, and prints a hash and the time.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static uint64_t fnv(const void* p, size_t n) {
  uint64_t h = 14695981039346656037ull;
  const auto* b = static_cast<const unsigned char*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
static void dump(const char* dir, const char* name, const void* p, size_t n) {
  if (!dir) return;
  const std::string path = std::string(dir) + "/" + name + ".bin";
  if (FILE* f = std::fopen(path.c_str(), "wb")) { std::fwrite(p, 1, n, f); std::fclose(f); }
}
template <class T, class Make>
static void run(const char* dir, const char* name, size_t n, Make make) {
  std::vector<T> out(n);
  double best = 1e30;
  for (int r = 0; r < 7; ++r) {
    const auto t0 = std::chrono::steady_clock::now();
    make(out);
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::printf("%-22s hash %016llx time %8.3f ms  first", name, (unsigned long long)fnv(out.data(), n * sizeof(T)), best);
  for (int i = 0; i < 4; ++i) { uint32_t u; std::memcpy(&u, &out[i], 4); std::printf(" %08x", u); }
  std::printf("\n");
  dump(dir, name, out.data(), n * sizeof(T));
}

int main(int argc, char** argv) {
  const char* dir = argc > 1 ? argv[1] : nullptr;
  constexpr size_t N = size_t(1) << 20;
  run<float>(dir, "normal_mt64", N, [](auto& out) {  // FLUX, Z-Image, Ideogram, MiniMax-H3
    std::mt19937_64 random(42);
    std::normal_distribution<float> normal;
    for (auto& v : out) v = normal(random);
  });
  run<float>(dir, "normal_seed_seq", N, [](auto& out) {  // Wan, Qwen-Image
    std::seed_seq sequence{uint32_t(42), uint32_t(0)};
    std::mt19937 random(sequence);
    std::normal_distribution<float> normal;
    for (auto& v : out) v = normal(random);
  });
  run<float>(dir, "normal_mt32", N, [](auto& out) {  // Cohere dither
    std::mt19937 random(48000);
    std::normal_distribution<float> normal;
    for (auto& v : out) v = normal(random);
  });
  run<float>(dir, "uniform_float", N, [](auto& out) {  // OmniVoice
    std::mt19937 random(42);
    std::uniform_real_distribution<float> uniform(1.0e-6F, 1.0F - 1.0e-6F);
    for (auto& v : out) v = uniform(random);
  });
  run<int32_t>(dir, "discrete", 20000, [](auto& out) {  // Qwen3-TTS (CPU), Drama 3, KittenTTS 2
    std::mt19937 weights_from(7), random(42);
    std::vector<double> weights(50);
    for (auto& v : out) {
      for (auto& w : weights) w = double(weights_from() >> 8) / 16777216.0;
      std::discrete_distribution<size_t> choice(weights.begin(), weights.end());
      v = int32_t(choice(random));
    }
  });
}
