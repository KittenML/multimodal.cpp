// models/vieneu/cuda/tools/perth_cli.cc: watermark f32 blocks with the native Perth port (parity/timing tool).
//   perth_cli <dir with perth.bin + libsoxr.so.0> <in.f32> <out.f32> <block_samples>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "../vn_perth.h"
namespace vn { extern double g_prof[6]; }

int main(int argc, char** argv) {
  if (argc < 5) return 1;
  vn::Perth p;
  const std::string e = p.load(argv[1]);
  if (!e.empty()) {
    std::fprintf(stderr, "perth: %s\n", e.c_str());
    return 2;
  }
  std::ifstream f(argv[2], std::ios::binary | std::ios::ate);
  const size_t n = (size_t)f.tellg() / 4;
  f.seekg(0);
  std::vector<float> x(n);
  f.read(reinterpret_cast<char*>(x.data()), (std::streamsize)(n * 4));
  const size_t B = (size_t)std::atoi(argv[4]);
  std::vector<float> out;
  double ms = 0;
  int nb = 0;
  for (size_t o = 0; o < n; o += B) {
    std::vector<float> blk(x.begin() + o, x.begin() + std::min(n, o + B));
    const auto t0 = std::chrono::steady_clock::now();
    p.apply(blk, 48000);
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    ++nb;
    out.insert(out.end(), blk.begin(), blk.end());
  }
  std::ofstream(argv[3], std::ios::binary).write(reinterpret_cast<const char*>(out.data()), out.size() * 4);
  std::printf("{\"blocks\":%d,\"ms_per_block\":%.3f,\"resample_in\":%.2f,\"stft\":%.2f,\"conv\":%.2f,\"istft\":%.2f,\"resample_out\":%.2f}\n", nb, ms / nb, vn::g_prof[0]/nb, vn::g_prof[1]/nb, vn::g_prof[2]/nb, vn::g_prof[3]/nb, vn::g_prof[4]/nb);
  return 0;
}
