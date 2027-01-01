// MOSS-Image with every transformer block left out, which its settings allow. Needs the converted weights: set
// MM_MOSS_GGUF_DIR to the folder of the bf16 files (tools/convert_moss_image_gguf.py).
#include "moss_image.h"

#include <ggml-backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

int main() {
  const char* folder = std::getenv("MM_MOSS_GGUF_DIR");
  ggml_backend_load_all();
  ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
  if (!folder || !gpu) {
    std::puts("SKIP needs a GPU and MM_MOSS_GGUF_DIR");
    return 77;
  }
  try {
    const std::string at = std::string(folder) + "/moss-image-sft-";
    vc::media::MossImage model(at + "bf16.gguf", at + "text-encoder-bf16.gguf", at + "text-encoder-bf16.gguf",
                               at + "vae-f32.gguf", gpu);
    std::vector<int> all(42);
    std::iota(all.begin(), all.end(), 0);
    const auto text = model.encode(model.tokenize("a kite"));
    const std::vector<float> latent(128 * 4 * 4, 0.5f);
    for (const auto& skip : {std::vector<int>{}, all}) {
      const auto velocity = model.velocity(latent, 64, 64, 500.0f, text, skip);
      const bool finite = std::all_of(velocity.begin(), velocity.end(), [](float v) { return std::isfinite(v); });
      std::printf("%s velocity without %zu blocks\n", finite ? "PASS" : "FAIL", skip.size());
      if (!finite) return 1;
    }
    vc::media::MossImageRequest request;
    request.prompt = "a kite";
    request.width = request.height = 64;
    request.steps = 2;
    request.uncond_skip_layers = request.slg_layers = all;
    request.slg_scale = 1.0f;
    const auto output = model.generate(request);
    std::printf("PASS picture with every block left out of both extra branches, %zu bytes\n", output.rgb.size());
  } catch (const std::exception& error) {
    std::printf("FAIL %s\n", error.what());
    return 1;
  }
  return 0;
}
