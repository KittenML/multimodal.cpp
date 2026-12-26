// The Real-ESRGAN engine against a plain implementation of its two networks, on small random weights. The picture is
// tall enough for several strips of the upsampling layers and has sides that no tile divides.
#include "real_esrgan.h"

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

struct Plane {  // [height][width][channels]
  int w, h, c;
  std::vector<float> v;
  Plane(int width, int height, int channels) : w(width), h(height), c(channels), v(size_t(width) * height * channels) {}
  float& at(int x, int y, int n) { return v[(size_t(y) * w + x) * c + n]; }
  float at(int x, int y, int n) const { return v[(size_t(y) * w + x) * c + n]; }
};

struct Weights {
  std::map<std::string, std::vector<float>> values;
  std::map<std::string, std::vector<int64_t>> shapes;  // in ggml's order
  std::mt19937 random{1};

  void add(const std::string& name, std::vector<int64_t> shape, float scale, float offset = 0) {
    size_t count = 1;
    for (const auto side : shape) count *= size_t(side);
    std::uniform_real_distribution<float> uniform(-scale, scale);
    auto& out = values[name];
    out.resize(count);
    for (auto& x : out) x = offset + uniform(random);
    shapes[name] = std::move(shape);
  }
  void conv(const std::string& name, int inputs, int outputs, float bias = 0) {
    add(name + ".weight", {3, 3, inputs, outputs}, 0.9f / std::sqrt(float(inputs) * 9));
    add(name + ".bias", {outputs}, 0.02f, bias);
  }
};

Plane apply(const Weights& weights, const std::string& name, const Plane& in) {
  const auto& kernel = weights.values.at(name + ".weight");
  const auto& bias = weights.values.at(name + ".bias");
  const int outputs = int(bias.size());
  Plane out(in.w, in.h, outputs);
  for (int y = 0; y < in.h; ++y)
    for (int x = 0; x < in.w; ++x)
      for (int o = 0; o < outputs; ++o) {
        float sum = bias[o];
        for (int i = 0; i < in.c; ++i) {
          const float* k = &kernel[(size_t(o) * in.c + i) * 9];
          for (int dy = 0; dy < 3; ++dy)
            for (int dx = 0; dx < 3; ++dx) {
              const int sx = x + dx - 1, sy = y + dy - 1;
              if (sx >= 0 && sy >= 0 && sx < in.w && sy < in.h) sum += k[dy * 3 + dx] * in.at(sx, sy, i);
            }
        }
        out.at(x, y, o) = sum;
      }
  return out;
}

void leaky(Plane& p) {
  for (auto& x : p.v) x = x < 0 ? x * 0.2f : x;
}

Plane join(const Plane& a, const Plane& b) {
  Plane out(a.w, a.h, a.c + b.c);
  for (int y = 0; y < a.h; ++y)
    for (int x = 0; x < a.w; ++x) {
      for (int n = 0; n < a.c; ++n) out.at(x, y, n) = a.at(x, y, n);
      for (int n = 0; n < b.c; ++n) out.at(x, y, a.c + n) = b.at(x, y, n);
    }
  return out;
}

Plane twice(const Plane& in) {  // nearest neighbour
  Plane out(in.w * 2, in.h * 2, in.c);
  for (int y = 0; y < out.h; ++y)
    for (int x = 0; x < out.w; ++x)
      for (int n = 0; n < in.c; ++n) out.at(x, y, n) = in.at(x / 2, y / 2, n);
  return out;
}

Plane rrdbnet(const Weights& weights, const Plane& image, int blocks) {
  auto x = apply(weights, "conv_first", image);
  const auto features = x;
  for (int b = 0; b < blocks; ++b) {
    const auto entry = x;
    for (int r = 1; r <= 3; ++r) {
      const auto name = "body." + std::to_string(b) + ".rdb" + std::to_string(r) + ".conv";
      auto dense = x;
      for (int k = 1; k <= 4; ++k) {
        auto grown = apply(weights, name + std::to_string(k), dense);
        leaky(grown);
        dense = join(dense, grown);
      }
      const auto last = apply(weights, name + "5", dense);
      for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += 0.2f * last.v[i];
    }
    for (size_t i = 0; i < x.v.size(); ++i) x.v[i] = entry.v[i] + 0.2f * x.v[i];
  }
  const auto trunk = apply(weights, "conv_body", x);
  x = features;
  for (size_t i = 0; i < x.v.size(); ++i) x.v[i] += trunk.v[i];
  for (const char* name : {"conv_up1", "conv_up2"}) {
    x = apply(weights, name, twice(x));
    leaky(x);
  }
  x = apply(weights, "conv_hr", x);
  leaky(x);
  return apply(weights, "conv_last", x);
}

Plane srvgg(const Weights& weights, const Plane& image, int convs) {
  auto x = image;
  for (int i = 0; i <= convs; ++i) {
    x = apply(weights, "body." + std::to_string(2 * i), x);
    const auto& slope = weights.values.at("body." + std::to_string(2 * i + 1) + ".weight");
    for (size_t p = 0; p < x.v.size(); ++p)
      if (x.v[p] < 0) x.v[p] *= slope[p % x.c];
  }
  x = apply(weights, "body." + std::to_string(2 * (convs + 1)), x);
  Plane out(image.w * 4, image.h * 4, 3);
  for (int y = 0; y < out.h; ++y)
    for (int px = 0; px < out.w; ++px)
      for (int n = 0; n < 3; ++n)
        out.at(px, y, n) = x.at(px / 4, y / 4, n * 16 + (y % 4) * 4 + px % 4) + image.at(px / 4, y / 4, n);
  return out;
}

void write(const Weights& weights, const std::string& path, const char* network, int scale, const char* size_key, int size,
           bool half) {
  ggml_init_params params{size_t(64) << 20, nullptr, false};
  const std::unique_ptr<ggml_context, decltype(&ggml_free)> context(ggml_init(params), &ggml_free);
  const std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_empty(), &gguf_free);
  gguf_set_val_str(file.get(), "general.architecture", "realesrgan");
  gguf_set_val_str(file.get(), "realesrgan.network", network);
  gguf_set_val_u32(file.get(), "realesrgan.scale", uint32_t(scale));
  gguf_set_val_u32(file.get(), size_key, uint32_t(size));
  for (const auto& [name, data] : weights.values) {
    const auto& shape = weights.shapes.at(name);
    const bool kernel = shape.size() == 4;
    ggml_tensor* t = ggml_new_tensor(context.get(), half && kernel ? GGML_TYPE_F16 : GGML_TYPE_F32, int(shape.size()), shape.data());
    ggml_set_name(t, name.c_str());
    if (t->type == GGML_TYPE_F16) ggml_fp32_to_fp16_row(data.data(), static_cast<ggml_fp16_t*>(t->data), int64_t(data.size()));
    else std::copy(data.begin(), data.end(), static_cast<float*>(t->data));
    gguf_add_tensor(file.get(), t);
  }
  if (!gguf_write_to_file(file.get(), path.c_str(), false)) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(1);
  }
}

}  // namespace

int main() {
  ggml_backend_load_all();
  std::vector<std::string> devices;
  if (ggml_backend_dev_by_name("CPU")) devices.push_back("CPU");
  if (ggml_backend_dev_by_name("CUDA0")) devices.push_back("CUDA0");
  if (devices.empty()) return 77;
  const auto folder = std::filesystem::temp_directory_path() / "mm-real-esrgan-test";
  std::filesystem::create_directories(folder);
  constexpr int width = 45, height = 75, blocks = 2, convs = 3;

  std::mt19937 random(7);
  vc::media::SrImage image;
  image.width = width;
  image.height = height;
  image.bytes.resize(size_t(width) * height * 3);
  for (auto& byte : image.bytes) byte = uint8_t(random() % 256);

  int failures = 0;
  for (const char* network : {"rrdbnet4", "rrdbnet2", "srvgg"}) {
    const bool dense = network[0] == 'r';
    const int scale = std::string(network) == "rrdbnet2" ? 2 : 4;
    const int w = scale == 2 ? width - 1 : width, h = scale == 2 ? height - 1 : height;  // 2x takes even sides
    auto input = image;
    input.width = w;
    input.height = h;
    input.bytes.clear();
    for (int y = 0; y < h; ++y)
      input.bytes.insert(input.bytes.end(), image.bytes.begin() + size_t(y) * width * 3,
                         image.bytes.begin() + (size_t(y) * width + w) * 3);

    Weights weights;
    if (dense) {
      weights.conv("conv_first", scale == 2 ? 12 : 3, 64);
      for (int b = 0; b < blocks; ++b)
        for (int r = 1; r <= 3; ++r)
          for (int k = 1; k <= 5; ++k)
            weights.conv("body." + std::to_string(b) + ".rdb" + std::to_string(r) + ".conv" + std::to_string(k),
                         64 + 32 * (k - 1), k == 5 ? 64 : 32);
      for (const char* name : {"conv_body", "conv_up1", "conv_up2", "conv_hr"}) weights.conv(name, 64, 64);
      weights.conv("conv_last", 64, 3, 0.5f);
    } else {
      for (int i = 0; i <= convs + 1; ++i) {
        weights.conv("body." + std::to_string(2 * i), i == 0 ? 3 : 64, i == convs + 1 ? 48 : 64);
        if (i <= convs) weights.add("body." + std::to_string(2 * i + 1) + ".weight", {64}, 0.2f, 0.25f);
      }
    }

    // The network's input: RGB in [0, 1], with a 2x model's pixels moved into 12 channels.
    Plane plane(scale == 2 ? w / 2 : w, scale == 2 ? h / 2 : h, scale == 2 ? 12 : 3);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        for (int n = 0; n < 3; ++n) {
          const float value = float(input.bytes[(size_t(y) * w + x) * 3 + n]) / 255.0f;
          if (scale == 2) plane.at(x / 2, y / 2, n * 4 + (y % 2) * 2 + x % 2) = value;
          else plane.at(x, y, n) = value;
        }
    const auto reference = dense ? rrdbnet(weights, plane, blocks) : srvgg(weights, plane, convs);

    for (const bool half : {false, true}) {
      const auto path = (folder / (std::string(network) + (half ? "-f16.gguf" : "-f32.gguf"))).string();
      write(weights, path, dense ? "rrdbnet" : "srvgg", scale, dense ? "realesrgan.blocks" : "realesrgan.convs",
            dense ? blocks : convs, half);
      for (const auto& device : devices) {
        vc::media::RealEsrgan model(path, "", device, 3);
        const auto out = model.upscale(input, {});
        if (out.width != reference.w || out.height != reference.h || out.channels != 3) {
          std::printf("%s %s: %dx%d, expected %dx%d\n", path.c_str(), device.c_str(), out.width, out.height, reference.w, reference.h);
          ++failures;
          continue;
        }
        int worst = 0, off = 0;
        for (size_t i = 0; i < out.bytes.size(); ++i) {
          const float value = std::clamp(reference.v[i], 0.0f, 1.0f) * 255.0f;
          const int difference = std::abs(int(out.bytes[i]) - int(std::nearbyint(value)));
          worst = std::max(worst, difference);
          off += difference > 0;
        }
        // CPU kernels compute in FP32. The GPU's take TF32 or F16 inputs.
        const int allowed = device == "CPU" ? 1 : 3;
        std::printf("%-8s %s %-5s: largest difference %d, %.4f %% of values differ\n", network, half ? "f16" : "f32",
                    device.c_str(), worst, 100.0 * off / out.bytes.size());
        failures += worst > allowed;
        // repeats runs the network again on its own result; outscale is the size of the final one
        vc::media::SrOptions twice;
        twice.repeats = 2;
        const bool same = model.upscale(input, twice).bytes == model.upscale(out, {}).bytes;
        twice.outscale = 3;
        const auto sized = model.upscale(input, twice);
        if (!same || sized.width != input.width * 3 || sized.height != input.height * 3) {
          std::printf("%s %s: repeats differs from two runs, or outscale from the input's size\n", path.c_str(), device.c_str());
          ++failures;
        }
      }
    }
  }
  std::filesystem::remove_all(folder);
  return failures != 0;
}
