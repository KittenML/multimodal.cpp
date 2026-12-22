// The AST front end against values from torchaudio and the publisher's feature extractor, and its GELU.
#include "../models/ast_audioset/frontend.h"
#include "../models/ast_audioset/gelu.h"

#include "mm_test.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <vector>

namespace {

// The same signal the reference values were computed from: two tones and reproducible noise.
std::vector<float> signal(int rate, int n) {
  std::vector<float> out(n);
  uint32_t state = 1;
  for (int i = 0; i < n; ++i) {
    state = state * 1103515245u + 12345u;
    const float noise = static_cast<float>((state >> 16) % 2001) / 1000.f - 1.f;
    const double t = static_cast<double>(i) / rate, turn = 2 * std::numbers::pi;
    out[i] = static_cast<float>(0.3 * std::sin(turn * 440 * t) + 0.2 * std::sin(turn * 3000 * t)) + 0.05f * noise;
  }
  return out;
}

struct Pixel { int frame, mel; float value; };
struct Sample { int index; float value; };

// The value of one spectrogram cell, read back from a patch that covers it (cells up to mel 125, frame 1015).
float cell(const std::vector<float>& patches, int frame, int mel) {
  using namespace mm_ast;
  const int f = std::min(mel / kStride, kFreqPatches - 1), t = std::min(frame / kStride, kTimePatches - 1);
  return patches[static_cast<size_t>((f * kTimePatches + t) * kPatch * kPatch + (mel - f * kStride) * kPatch +
                                     (frame - t * kStride))];
}

}  // namespace

TEST(spectrogram_matches_publisher) {
  const std::vector<Pixel> expected = {
      {0, 0, -0.691213f},    {0, 125, 0.613173f}, {1, 17, -0.252985f},   {10, 33, 0.022490f},  {50, 64, -0.036146f},
      {97, 5, -0.783297f},   {97, 125, 0.320911f}, {98, 0, 0.467032f},    {1015, 125, 0.467032f},
  };
  std::vector<float> patches(static_cast<size_t>(mm_ast::kPatches) * mm_ast::kPatch * mm_ast::kPatch);
  mm_ast::patches(signal(16000, 16000), -4.2677393f, 4.5689974f, patches.data());
  for (const auto& p : expected) CHECK(std::fabs(cell(patches, p.frame, p.mel) - p.value) < 2e-3f);
}

TEST(resampling_matches_torchaudio) {
  const std::vector<Sample> from48 = {{0, 0.010948f}, {1, 0.213525f}, {7, 0.468667f}, {800, -0.005149f},
                                    {1599, -0.240811f}},
                            from44 = {{0, 0.012078f}, {1, 0.207340f}, {7, 0.487282f}, {800, 0.016902f},
                                      {1599, -0.228992f}};
  const auto a = mm_ast::resample_16k(signal(48000, 4800), 48000);
  const auto b = mm_ast::resample_16k(signal(44100, 4410), 44100);
  CHECK(a.size() == 1600);
  CHECK(b.size() == 1600);
  for (const auto& s : from48) CHECK(std::fabs(a[s.index] - s.value) < 1e-4f);
  for (const auto& s : from44) CHECK(std::fabs(b[s.index] - s.value) < 1e-4f);
  // A rate that shares no factor with 16 kHz needs one filter phase per output sample.
  const auto c = mm_ast::resample_16k(signal(44101, 4410), 44101);
  CHECK(c.size() == 1600);
  for (int i : {1, 7}) CHECK(std::fabs(c[i] - b[i]) < 1e-3f);
}

TEST(gelu_matches_libm) {
  std::vector<float> in;
  for (int i = -12000; i <= 12000; ++i) in.push_back(static_cast<float>(i) * 0.001f);
  std::vector<float> out(in.size());
  mm_ast::gelu_erf(in.data(), out.data(), static_cast<int64_t>(in.size()));
  for (size_t i = 0; i < in.size(); ++i) {
    const double x = in[i], exact = 0.5 * x * (1 + std::erf(x / std::numbers::sqrt2));
    CHECK(std::fabs(out[i] - exact) <= 5e-7 * std::max(1.0, std::fabs(x)));
  }
}

int main() { return vctest::run_all(); }
