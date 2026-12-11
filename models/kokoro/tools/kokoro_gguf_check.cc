// kokoro_gguf_check: compares the tensors the fast paths derive from the GGUF pack (gguf_pack.cc) with the legacy
// converter outputs: the CPU W1X1 file (kokoro_convert.py) and the GPU kokoro.bin/.idx (export_weights.py).
//   kokoro_gguf_check PACK.gguf [--w1x1 kokoro_fp32.bin] [--gpu DIR/kokoro]
// Prints one JSON line per set: tensors, missing, shape mismatches, values, exactly equal values, max |diff| and the
// largest relative difference. Exit 1 on a missing tensor or a shape mismatch.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../gguf_pack.h"

namespace {

struct Stat {
  size_t tensors = 0, missing = 0, shape = 0, values = 0, equal = 0;
  double max_abs = 0, max_rel = 0;
  std::string worst;
  void add(const std::string& name, const float* a, const float* b, size_t n) {
    ++tensors;
    for (size_t i = 0; i < n; ++i) {
      ++values;
      if (std::memcmp(a + i, b + i, 4) == 0) { ++equal; continue; }
      const double d = std::fabs(double(a[i]) - double(b[i]));
      const double r = d / std::max(1e-30, std::fabs(double(b[i])));
      if (d > max_abs) { max_abs = d; worst = name; }
      max_rel = std::max(max_rel, r);
    }
  }
  void print(const char* set) const {
    std::printf("{\"set\":\"%s\",\"tensors\":%zu,\"missing\":%zu,\"shape_mismatch\":%zu,\"values\":%zu,\"equal\":%zu,"
                "\"max_abs\":%.3e,\"max_rel\":%.3e,\"worst\":\"%s\"}\n",
                set, tensors, missing, shape, values, equal, max_abs, max_rel, worst.c_str());
  }
};

std::vector<char> slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: kokoro_gguf_check PACK.gguf [--w1x1 FILE] [--gpu BASE]\n");
    return 2;
  }
  std::string err, w1x1, gpu;
  for (int i = 2; i + 1 < argc; i += 2) {
    if (!std::strcmp(argv[i], "--w1x1")) w1x1 = argv[i + 1];
    if (!std::strcmp(argv[i], "--gpu")) gpu = argv[i + 1];
  }
  auto g = mm_kokoro::Gguf::open(argv[1], &err);
  if (!g) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 2;
  }
  bool bad = false;
  if (!w1x1.empty()) {
    const std::vector<char> f = slurp(w1x1);
    Stat st;
    uint32_t n = 0;
    std::memcpy(&n, f.data() + 8, 4);
    for (uint32_t i = 0; i < n; ++i) {
      const char* e = f.data() + 12 + size_t(i) * 80;
      const std::string name(e, strnlen(e, 64));
      uint64_t off;
      uint32_t nbytes;
      std::memcpy(&off, e + 64, 8);
      std::memcpy(&nbytes, e + 72, 4);
      uint16_t nd;
      std::memcpy(&nd, f.data() + off + 2, 2);
      std::vector<int32_t> shape(nd), got_shape;
      std::memcpy(shape.data(), f.data() + off + 4, size_t(nd) * 4);
      std::vector<uint8_t> got;
      if (!mm_kokoro::cpu_tensor(*g, name, &got_shape, &got)) { ++st.missing; std::fprintf(stderr, "missing %s\n", name.c_str()); continue; }
      const size_t count = (nbytes - 4 - size_t(nd) * 4) / 4;
      if (got_shape != shape || got.size() != count * 4) { ++st.shape; std::fprintf(stderr, "shape %s\n", name.c_str()); continue; }
      st.add(name, reinterpret_cast<const float*>(got.data()), reinterpret_cast<const float*>(f.data() + off + 4 + size_t(nd) * 4), count);
    }
    st.print("cpu_w1x1");
    bad |= st.missing || st.shape;
  }
  if (!gpu.empty()) {
    const std::vector<char> bin = slurp(gpu + ".bin");
    std::ifstream fidx(gpu + ".idx");
    std::stringstream ss;
    ss << fidx.rdbuf();
    std::string text;
    std::vector<char> mine(mm_kokoro::gpu_export(*g, &text, {}), 0);
    text.clear();
    mm_kokoro::gpu_export(*g, &text, [&](size_t off, const float* d, size_t n) { std::memcpy(mine.data() + off, d, n * 4); });
    Stat st;
    std::map<std::string, std::pair<std::string, size_t>> ref, got;  // name -> (dims, offset)
    auto parse = [](const std::string& t, std::map<std::string, std::pair<std::string, size_t>>* m) {
      std::istringstream in(t);
      std::string line;
      while (std::getline(in, line)) {
        if (line.empty()) continue;
        const size_t a = line.find(' '), b = line.rfind(' ');
        (*m)[line.substr(0, a)] = {line.substr(a + 1, b - a - 1), std::stoull(line.substr(b + 1))};
      }
    };
    parse(ss.str(), &ref);
    parse(text, &got);
    for (const auto& [name, r] : ref) {
      auto it = got.find(name);
      if (it == got.end()) { ++st.missing; std::fprintf(stderr, "missing %s\n", name.c_str()); continue; }
      if (it->second.first != r.first) { ++st.shape; std::fprintf(stderr, "shape %s\n", name.c_str()); continue; }
      size_t count = 1;
      std::istringstream dims(r.first);
      int nd;
      dims >> nd;
      for (int k = 0; k < nd; ++k) { size_t d; dims >> d; count *= d; }
      st.add(name, reinterpret_cast<const float*>(mine.data() + it->second.second), reinterpret_cast<const float*>(bin.data() + r.second), count);
    }
    st.print("gpu_export");
    std::printf("{\"set\":\"gpu_layout\",\"same_idx\":%s,\"bin_bytes\":%zu,\"ref_bin_bytes\":%zu}\n",
                text == ss.str() ? "true" : "false", mine.size(), bin.size());
    bad |= st.missing || st.shape;
  }
  return bad ? 1 : 0;
}
