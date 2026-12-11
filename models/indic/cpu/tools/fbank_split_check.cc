// fbank_split_check: the native filterbank with the per-frame work split over 1..5 threads must be bit-identical to
// the single-thread result (frames are independent; normalisation stays serial). Usage: fbank_split_check
// <vc_pack/fbank.bin> wav... ; exit 0 = identical on every file and split.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

#include "fbank.h"

static std::vector<float> read_wav(const char *path) {
  std::ifstream f(path, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  size_t p = 12;
  while (p + 8 <= b.size()) {
    uint32_t sz;
    std::memcpy(&sz, b.data() + p + 4, 4);
    if (!std::memcmp(b.data() + p, "data", 4)) {
      std::vector<float> s(sz / 2);
      for (size_t i = 0; i < s.size(); ++i) {
        int16_t v;
        std::memcpy(&v, b.data() + p + 8 + 2 * i, 2);
        s[i] = (float)v / 32768.f;
      }
      return s;
    }
    p += 8 + sz + (sz & 1);
  }
  return {};
}

int main(int argc, char **argv) {
  if (argc < 3) return 2;
  vc::NemoFbank fb(argv[1]);
  const int cpus[4] = {-1, -1, -1, -1};
  int bad = 0, n = 0;
  for (int i = 2; i < argc; ++i) {
    auto x = read_wav(argv[i]);
    int64_t v0 = 0;
    auto ref = fb.compute(x.data(), x.size(), &v0, nullptr, 0);
    for (int h = 1; h <= 4; ++h) {
      int64_t v = 0;
      auto got = fb.compute(x.data(), x.size(), &v, cpus, h);
      const bool same = v == v0 && got.size() == ref.size() && !std::memcmp(got.data(), ref.data(), ref.size() * 4);
      bad += !same;
      ++n;
      if (!same) std::printf("DIFF %s helpers=%d\n", argv[i], h);
    }
  }
  std::printf("%s: %d/%d splits bit-identical\n", bad ? "FAIL" : "PASS", n - bad, n);
  return bad ? 1 : 0;
}
