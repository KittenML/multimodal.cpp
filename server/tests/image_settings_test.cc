// The settings of the image models that are plain arithmetic: Qwen-Image's own noise schedule and picture size,
// and the size MiniMax-H3 generates a request at.
#include "minimax_h3_preprocess.h"
#include "qwen_image_21.h"
#include "qwen_image_21_pipeline.h"

#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

using namespace vc::media;

int main() {
  bool ok = true;
  const auto check = [&](bool passed, const char* what) {
    std::printf("%s %s\n", passed ? "PASS" : "FAIL", what);
    ok &= passed;
  };

  constexpr int64_t kTokens = 32 * 32;  // 512x512
  const auto even = qwen_image_21_sigmas(kTokens, 5);
  const std::vector<float> spelled_out{1.0f, 0.8f, 0.6f, 0.4f, 0.2f}, own{1.0f, 0.9f, 0.75f, 0.5f, 0.25f};
  check(even.size() == 6 && even.back() == 0, "five steps have five noise levels and a final zero");
  check(qwen_image_21_sigmas(kTokens, 12, spelled_out) == even, "sigmas set the number of steps, and the even list is the default");
  const auto changed = qwen_image_21_sigmas(kTokens, 5, own);
  check(changed.size() == even.size() && changed != even, "other sigmas give another schedule for the same number of steps");
  bool refused = false;
  try {
    qwen_image_21_sigmas(kTokens, 2, std::vector<float>{0.5f, 1.0f});
  } catch (const std::invalid_argument&) {
    refused = true;
  }
  check(refused, "rising sigmas are refused");

  // Turbo's scheduler neither shifts nor stretches: its sigmas and the even steps come out as given.
  const std::vector<float> fixed{1.0f, 0.978453f, 0.414568f};
  check(qwen_image_21_sigmas(kTokens, 3, fixed, false) == std::vector<float>{1.0f, 0.978453f, 0.414568f, 0.0f} &&
            qwen_image_21_sigmas(kTokens, 4, {}, false) == std::vector<float>{1.0f, 0.75f, 0.5f, 0.25f, 0.0f},
        "without the shift, sigmas and even steps stay as they are");

  const auto output = [](QwenImage21Extent reference, int width, int height, int max_side = 2752) {
    const auto size = qwen_image_21_output_extent(reference, max_side);
    return size.width == width && size.height == height;
  };
  check(output({1024, 1024}, 1024, 1024) && output({512, 384}, 512, 384), "a picture that fits keeps its size");
  check(output({1248, 832}, 1248, 832) && output({2720, 1536}, 2720, 1536), "an edit keeps the publisher's size");
  check(output({4096, 512}, 2752, 320) && output({512, 4096}, 320, 2752), "a side above 2752 shrinks to it");
  check(output({4096, 32}, 2752, 32), "no side falls below 32");
  check(output({1248, 832}, 1024, 672, 1024) && output({832, 1248}, 672, 1024, 1024),
        "under the base limits a long picture shrinks to 1024");
  check(qwen_image_21_limits("CPU").side == 1024 && qwen_image_21_limits("MTL0").latent_tokens == 16384 &&
            qwen_image_21_limits("ROCm0").output_resolution == 1024 && !qwen_image_21_limits("CPU").long_prompts,
        "other devices than NVIDIA's keep the base limits");

  // {height, width}
  using Canvas = std::pair<int64_t, int64_t>;
  check(minimax_h3_canvas(2048, 2048, 4194304) == Canvas{2048, 2048}, "MiniMax-H3: a size that reaches the area stays");
  check(minimax_h3_canvas(768, 4096, 4194304) == Canvas{896, 4736}, "MiniMax-H3: 4096x768 grows past 4096 a side");
  check(minimax_h3_canvas(768, 4096, 1048576) == Canvas{768, 4096}, "MiniMax-H3: a smaller area leaves 4096x768 alone");
  check(minimax_h3_canvas(77, 100, 1024) == Canvas{64, 96}, "MiniMax-H3: sides are multiples of 32");
  return ok ? 0 : 1;
}
