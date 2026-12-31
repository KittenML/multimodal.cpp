// FLUX.2 Klein host logic against diffusers 0.43.0: the sigma schedule and the reference preprocessing.
#include "flux2_klein.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "FAIL %s\n", what);
  ++failures;
}

void schedule(int64_t tokens, int steps, std::vector<float> custom, const std::vector<float>& expected, const char* what) {
  const auto sigmas = vc::media::flux2_klein_sigmas(custom, steps, tokens);
  bool ok = sigmas.size() == expected.size();
  for (size_t i = 0; ok && i < sigmas.size(); ++i) ok = std::fabs(sigmas[i] - expected[i]) < 2e-7f;
  check(ok, what);
}

vc::media::QwenImage21Reference image(int width, int height) {
  vc::media::QwenImage21Reference result{{width, height}, std::vector<uint8_t>(size_t(width) * height * 4, 255)};
  for (int y = 0; y < height; ++y)
    for (int x = 0; x < width; ++x) result.rgba[(size_t(y) * width + x) * 4] = uint8_t(x);
  return result;
}

}  // namespace

int main() {
  schedule(4096, 4, {}, {1, 0.96738404f, 0.908143938f, 0.767199934f, 0}, "1024x1024, 4 steps");
  schedule(1024, 8, {}, {1, 0.981072187f, 0.956922293f, 0.925043285f, 0.881017804f, 0.816270113f, 0.711666524f, 0.514044821f, 0},
           "512x512, 8 steps");
  schedule(16384, 4, {}, {1, 0.986985564f, 0.961947262f, 0.893915355f, 0}, "2048x2048 (above 4300 tokens)");
  schedule(4096, 1, {}, {1, 0}, "one step");
  schedule(4096, 3, {1.0f, 0.6f, 0.3f}, {1, 0.937172055f, 0.809952974f, 0}, "custom sigmas");

  // Small images are only cropped to multiples of 16, around the centre.
  const auto cropped = vc::media::flux2_klein_reference(image(90, 70));
  check(cropped.extent.width == 80 && cropped.extent.height == 64, "crop size");
  check(cropped.rgba[0] == 5 && cropped.rgba.size() == 80 * 64 * 4, "centre crop offset");
  // Above 1 MP the publisher resizes to 1365x768 first, then crops.
  const auto resized = vc::media::flux2_klein_reference(image(1920, 1080));
  check(resized.extent.width == 1360 && resized.extent.height == 768, "1080p reference");
  for (const auto& [width, height] : {std::pair{63, 64}, std::pair{64, 520}}) {
    try {
      vc::media::flux2_klein_reference(image(width, height));
      check(false, "a too small or too narrow reference must be rejected");
    } catch (const std::invalid_argument&) {
    }
  }
  // An inpainting stretches the picture to multiples of 16 as the publisher does, so no column of it is lost.
  const auto stretched = vc::media::flux2_klein_reference(image(90, 70), true);
  check(stretched.extent.width == 80 && stretched.extent.height == 64 && stretched.rgba[0] < 3, "stretched picture");
  // The mask follows its picture at any size, across and down: a picture red over its left (or top) third, and a mask
  // white over the same part. Their edges are compared along every seventh row (or column).
  for (const auto& [width, height] : {std::pair{1000, 750}, std::pair{1920, 1080}, std::pair{500, 375}, std::pair{100, 100}}) {
    for (const bool down : {false, true}) {
      auto source = image(width, height), mask = image(width, height);
      for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
          const size_t at = (size_t(y) * width + x) * 4;
          const uint8_t third = (down ? y < height / 3 : x < width / 3) ? 255 : 0;
          source.rgba[at] = third, source.rgba[at + 1] = source.rgba[at + 2] = 0;
          mask.rgba[at] = mask.rgba[at + 1] = mask.rgba[at + 2] = third;
        }
      const auto reference = vc::media::flux2_klein_reference(source, true);
      for (const auto& [wide_as, tall_as] : {std::pair{0, 0}, std::pair{1024, 1024}, std::pair{1024, 576}, std::pair{512, 768}}) {
        const int w = wide_as ? wide_as : reference.extent.width, h = tall_as ? tall_as : reference.extent.height;
        const auto repaint = vc::media::flux2_klein_repaint(source, reference.extent, mask, w, h);
        const auto& shown = repaint.picture.rgba.empty() ? reference.rgba : repaint.picture.rgba;
        bool together = repaint.mask.size() == size_t(w) * h && shown.size() == size_t(w) * h * 4;
        const int along = down ? h : w;
        for (int line = 0; together && line < (down ? w : h); line += 7) {
          const auto at = [&](int i) { return down ? size_t(i) * w + line : size_t(line) * w + i; };
          int red = 0, marked = 0;
          while (red < along && shown[at(red) * 4] >= 128) ++red;
          while (marked < along && repaint.mask[at(marked)] >= 128) ++marked;
          together = std::abs(red - marked) <= 1;
        }
        check(together, "the mask covers the same part of the picture");
      }
    }
  }
  // Without a size the output is the first reference's, scaled down to 2048 a side (a 3000x500 one becomes 2048 wide).
  const auto wide = vc::media::flux2_klein_default_size(vc::media::flux2_klein_reference(image(3000, 500)).extent);
  check(wide.width == 2048 && wide.height % 16 == 0 && wide.height >= 64 && wide.height <= 2048, "wide default size");
  const auto kept = vc::media::flux2_klein_default_size({1360, 768});
  check(kept.width == 1360 && kept.height == 768, "default size within the limit");
  return failures ? 1 : 0;
}
