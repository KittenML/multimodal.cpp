#include "qwen_image_edit.h"

#include "qwen_image_21_noise.h"
#include "qwen_image_edit_parts.h"
#include "qwen_image_tokenizer.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace vc::media {
namespace {

constexpr int64_t kConditionArea = 384 * 384, kPictureArea = 1024 * 1024;
constexpr int kSystemTokens = 64;  // of the template before the user's turn: not passed to the transformer
constexpr int32_t kImagePad = 151655;
constexpr size_t kLongestPrompt = 4096;       // tokens, the pictures' included
constexpr size_t kCardRoom = size_t(6) << 30;  // beside the transformer's weights: graph memory, VAE, kernels
// A Mac's GPU has part of one memory: the 4-bit transformer fits a 16 GB one with this much beside it.
constexpr size_t kMacRoom = size_t(2) << 30;
constexpr std::array<float, 16> kMean{-0.7571f, -0.7089f, -0.9113f, 0.1075f,  -0.1745f, 0.9653f,  -0.1517f, 1.5508f,
                                      0.4134f,  -0.0715f, 0.5517f,  -0.3632f, -0.1922f, -0.9497f, 0.2503f,  -0.2921f};
constexpr std::array<float, 16> kDeviation{2.8184f, 1.4541f, 2.3275f, 2.6558f, 1.2196f, 1.7708f, 2.6052f, 2.0743f,
                                           3.2687f, 2.1526f, 2.8652f, 1.5579f, 1.6382f, 1.1253f, 2.8251f, 1.9160f};
constexpr std::string_view kSystemPrompt =
    "<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), "
    "then explain how the user's text instruction should alter or modify the image. Generate a new image that meets the "
    "user's requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n"
    "<|im_start|>user\n";

// [width, height, 3] planes of the colours, each (value / 255 - mean) / deviation.
std::vector<float> planes(const std::vector<uint8_t>& rgba, std::array<float, 3> mean, std::array<float, 3> deviation) {
  const size_t pixels = rgba.size() / 4;
  std::vector<float> result(pixels * 3);
  for (size_t channel = 0; channel < 3; ++channel)
    for (size_t p = 0; p < pixels; ++p)
      result[channel * pixels + p] = (float(rgba[p * 4 + channel]) / 255.0f - mean[channel]) / deviation[channel];
  return result;
}

struct Patches {
  std::vector<float> values;  // [1176, rows x columns], in blocks of 2 x 2
  int rows, columns;
};

// The publisher's Qwen2-VL image processor: a bicubic resize to multiples of 28 pixels, then 14 x 14 patches with the
// picture repeated over the two frames that the patch convolution covers.
Patches patches_of(const QwenImage21Reference& picture) {
  const auto side = [](int value) { return std::max(1, int(std::nearbyint(value / 28.0))) * 28; };
  int width = side(picture.extent.width), height = side(picture.extent.height);
  constexpr double kMost = 12845056, kLeast = 3136;
  const double pixels = double(picture.extent.width) * picture.extent.height;
  if (double(width) * height > kMost) {
    const double beta = std::sqrt(pixels / kMost);
    width = std::max(28, int(std::floor(picture.extent.width / beta / 28)) * 28);
    height = std::max(28, int(std::floor(picture.extent.height / beta / 28)) * 28);
  } else if (double(width) * height < kLeast) {
    const double beta = std::sqrt(kLeast / pixels);
    width = int(std::ceil(picture.extent.width * beta / 28)) * 28;
    height = int(std::ceil(picture.extent.height * beta / 28)) * 28;
  }
  const auto resized = qwen_image_21_resize_rgba(picture, {width, height}, true);
  const auto image = planes(resized, {0.48145466f, 0.4578275f, 0.40821073f}, {0.26862954f, 0.26130258f, 0.27577711f});
  Patches result;
  result.rows = height / 14, result.columns = width / 14;
  result.values.resize(size_t(result.rows) * result.columns * 1176);
  const size_t plane = size_t(width) * height;
  size_t at = 0;
  for (int group = 0; group < result.rows * result.columns / 4; ++group)
    for (int cell = 0; cell < 4; ++cell) {
      const int row = group / (result.columns / 2) * 2 + cell / 2;
      const int column = group % (result.columns / 2) * 2 + cell % 2;
      for (size_t channel = 0; channel < 3; ++channel)
        for (int frame = 0; frame < 2; ++frame)
          for (int y = 0; y < 14; ++y)
            for (int x = 0; x < 14; ++x)
              result.values[at++] = image[channel * plane + size_t(row * 14 + y) * width + size_t(column * 14 + x)];
    }
  return result;
}

// Latent [width, height, 16] to tokens [token][64] (channel, row in the patch, column in the patch) and back.
void pack(const std::vector<float>& latent, int width, int height, std::vector<float>& tokens) {
  const size_t plane = size_t(width) * height;
  for (int row = 0; row < height / 2; ++row)
    for (int column = 0; column < width / 2; ++column)
      for (int channel = 0; channel < 16; ++channel)
        for (int cell = 0; cell < 4; ++cell)
          tokens.push_back((latent[channel * plane + size_t(row * 2 + cell / 2) * width + column * 2 + cell % 2] -
                            kMean[channel]) / kDeviation[channel]);
}

std::vector<float> unpack(const std::vector<float>& tokens, int width, int height) {
  const size_t plane = size_t(width) * height;
  std::vector<float> latent(plane * 16);
  size_t at = 0;
  for (int row = 0; row < height / 2; ++row)
    for (int column = 0; column < width / 2; ++column)
      for (int channel = 0; channel < 16; ++channel)
        for (int cell = 0; cell < 4; ++cell)
          latent[channel * plane + size_t(row * 2 + cell / 2) * width + column * 2 + cell % 2] =
              tokens[at++] * kDeviation[channel] + kMean[channel];
  return latent;
}

}  // namespace

QwenImage21Extent qwen_image_edit_extent(QwenImage21Extent source, int64_t area) {
  const double ratio = double(source.width) / source.height;
  double width = std::sqrt(double(area) * ratio), height = width / ratio;
  width = std::max(1.0, std::nearbyint(width / 32)) * 32;
  height = std::max(1.0, std::nearbyint(height / 32)) * 32;
  return {int(width), int(height)};
}

std::vector<float> qwen_image_edit_sigmas(std::span<const float> custom, int steps, int64_t tokens) {
  std::vector<double> sigmas(custom.begin(), custom.end());
  if (sigmas.empty())
    for (int i = 0; i < steps; ++i)
      sigmas.push_back(steps == 1 ? 1.0 : 1.0 + (1.0 / steps - 1.0) * double(i) / (steps - 1));
  const double slope = (0.9 - 0.5) / (8192 - 256);
  const double shift = std::exp(double(tokens) * slope + 0.5 - slope * 256);
  for (auto& sigma : sigmas) sigma = shift / (shift + (1.0 / sigma - 1.0));
  const double scale = (1.0 - sigmas.back()) / (1.0 - 0.02);
  std::vector<float> result;
  for (const double sigma : sigmas) result.push_back(float(scale > 0 ? 1.0 - (1.0 - sigma) / scale : sigma));
  result.push_back(0.0f);
  return result;
}

struct QwenImageEdit::Model {
  Model(const std::filesystem::path& transformer_file, const std::filesystem::path& text_file,
        const std::filesystem::path& vae_file, const std::filesystem::path& tokenizer_file, ggml_backend* backend,
        QwenImageEditOptions choices)
      : device(backend), tokenizer(tokenizer_file), vae(vae_file, backend), conditioner(text_file, backend),
        transformer(transformer_file, backend), options(choices) {}

  size_t room() const {
    if (device.cpu()) return SIZE_MAX;
    const size_t free = device.free();
    return options.budget_bytes ? std::min(free, options.budget_bytes) : free;
  }

  edit::Device device;
  QwenImageTokenizer tokenizer;
  edit::Vae vae;
  edit::Conditioner conditioner;
  edit::Transformer transformer;
  QwenImageEditOptions options;
  std::mutex mutex;
};

QwenImageEdit::QwenImageEdit(const std::filesystem::path& transformer, const std::filesystem::path& text_encoder,
                             const std::filesystem::path& vae, const std::filesystem::path& tokenizer,
                             ggml_backend* backend, QwenImageEditOptions options)
    : model_(std::make_unique<Model>(transformer, text_encoder, vae, tokenizer, backend, options)) {}
QwenImageEdit::~QwenImageEdit() = default;

QwenImageEditOutput QwenImageEdit::generate(const QwenImageEditRequest& request,
                                            const std::function<void()>& check_cancel,
                                            QwenImageEditTrace* trace) const {
  auto& m = *model_;
  const std::lock_guard lock(m.mutex);
  const auto check = [&] {
    if (check_cancel) check_cancel();
  };
  if (request.references.empty()) throw std::invalid_argument("Qwen Image Edit needs at least one picture to edit");
  if (request.steps < 1) throw std::invalid_argument("Qwen Image Edit needs at least one step");
  if (!request.sigmas.empty() && request.sigmas.size() != size_t(request.steps))
    throw std::invalid_argument("Qwen Image Edit needs one sigma for each step");
  for (const auto& picture : request.references)
    if (picture.extent.width < 1 || picture.extent.height < 1 ||
        picture.rgba.size() != size_t(picture.extent.width) * picture.extent.height * 4)
      throw std::invalid_argument("Qwen Image Edit got a picture whose size does not match its pixels");

  QwenImageEditOutput output;
  const auto shape = qwen_image_edit_extent(request.references.back().extent, kPictureArea);
  output.width = request.width ? request.width : shape.width / 16 * 16;
  output.height = request.height ? request.height : shape.height / 16 * 16;
  output.steps = request.steps;
  if (output.width < 16 || output.height < 16 || output.width % 16 || output.height % 16)
    throw std::invalid_argument("Qwen Image Edit sizes are multiples of 16 pixels");

  // The pictures: alpha set aside, one size for the language model and one for the VAE.
  struct Picture {
    Patches patches;
    std::vector<float> pixels;
    QwenImage21Extent size;
  };
  std::vector<Picture> pictures;
  for (const auto& reference : request.references) {
    check();
    QwenImage21Reference opaque = reference;
    for (size_t i = 3; i < opaque.rgba.size(); i += 4) opaque.rgba[i] = 255;
    const auto condition = qwen_image_edit_extent(reference.extent, kConditionArea);
    const auto size = qwen_image_edit_extent(reference.extent, kPictureArea);
    Picture picture;
    picture.patches = patches_of({condition, qwen_image_21_resize_rgba(opaque, condition)});
    picture.pixels = planes(qwen_image_21_resize_rgba(opaque, size), {0.5f, 0.5f, 0.5f}, {0.5f, 0.5f, 0.5f});
    picture.size = size;
    pictures.push_back(std::move(picture));
  }

  // The prompt and the negative prompt, each read with the same pictures.
  const bool guided = request.guidance_scale > 1.0f && request.negative_prompt.has_value();
  std::vector<std::string_view> texts{request.prompt};
  if (guided) texts.push_back(*request.negative_prompt);
  struct Tokens {
    std::vector<int32_t> ids;
    std::vector<size_t> starts;  // of each picture's run of image tokens
  };
  std::vector<Tokens> prompts;
  for (const auto text : texts) {
    std::string whole(kSystemPrompt);
    for (size_t i = 0; i < pictures.size(); ++i)
      whole += "Picture " + std::to_string(i + 1) + ": <|vision_start|><|image_pad|><|vision_end|>";
    Tokens tokens;
    size_t picture = 0;
    for (const auto id : m.tokenizer.tokenize(whole)) {
      if (id != kImagePad) {
        tokens.ids.push_back(id);
        continue;
      }
      if (picture >= pictures.size()) throw std::invalid_argument("Qwen Image Edit prompt has an extra image token");
      const auto& patches = pictures[picture++].patches;
      tokens.starts.push_back(tokens.ids.size());
      tokens.ids.insert(tokens.ids.end(), size_t(patches.rows) * patches.columns / 4, kImagePad);
    }
    for (const auto id : m.tokenizer.tokenize(std::string(text) + "<|im_end|>\n<|im_start|>assistant\n")) {
      if (id == kImagePad) throw std::invalid_argument("Qwen Image Edit prompts cannot name the image token");
      tokens.ids.push_back(id);
    }
    if (tokens.ids.size() > kLongestPrompt)
      throw std::invalid_argument("the prompt and pictures take " + std::to_string(tokens.ids.size()) +
                                  " tokens; Qwen Image Edit reads at most " + std::to_string(kLongestPrompt));
    prompts.push_back(std::move(tokens));
  }

  check();
  if (!m.conditioner.loaded()) {
    m.device.release_memory();
    if (!m.conditioner.load(m.room())) {
      m.transformer.unload();
      if (!m.conditioner.load(m.room()))
        throw std::runtime_error("the Qwen Image Edit text encoder does not fit on the device");
    }
  }
  std::vector<std::vector<float>> states;
  for (const auto& picture : pictures) {
    check();
    states.push_back(m.conditioner.see(m.device, picture.patches.values, picture.patches.rows, picture.patches.columns));
  }
  std::vector<std::vector<float>> embeds;
  for (const auto& prompt : prompts) {
    check();
    std::vector<edit::Conditioner::Picture> placed;
    for (size_t i = 0; i < pictures.size(); ++i)
      placed.push_back({prompt.starts[i], pictures[i].patches.rows / 2, pictures[i].patches.columns / 2, &states[i]});
    auto read = m.conditioner.read(m.device, prompt.ids, placed);
    read.erase(read.begin(), read.begin() + kSystemTokens * 3584);
    embeds.push_back(std::move(read));
  }
  if (trace) {
    for (const auto& picture : pictures) trace->patches.push_back(picture.patches.values);
    trace->vision = states;
    trace->prompt_embeds = embeds;
  }

  // The references' latents after the target's noise in one sequence.
  std::vector<edit::Grid> grids{{output.height / 16, output.width / 16}};
  std::vector<float> references;
  for (const auto& picture : pictures) {
    check();
    const auto latent = m.vae.encode(m.device, picture.pixels, picture.size.width, picture.size.height);
    pack(latent, picture.size.width / 8, picture.size.height / 8, references);
    grids.push_back({picture.size.height / 16, picture.size.width / 16});
  }
  if (trace) trace->reference_latents = references;
  const size_t samples = size_t(grids[0].rows) * grids[0].columns * 64;
  std::vector<float> latents;
  if (!request.noise.empty()) {
    if (request.noise.size() != samples) throw std::invalid_argument("Qwen Image Edit noise has the wrong size");
    latents.assign(request.noise.begin(), request.noise.end());
  } else {
    latents = qwen_image_21_noise(request.seed, request.references, samples);
  }

  if (!m.transformer.loaded()) {
    m.device.release_memory();
    auto* registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(m.device.backend));
    const size_t beside = registry && std::string_view(ggml_backend_reg_name(registry)) == "MTL" ? kMacRoom : kCardRoom;
    const bool tight = !m.device.cpu() && m.room() < m.transformer.bytes() + beside;
    if (tight) m.conditioner.unload();
    m.transformer.load(m.device, beside, m.options.lend_blocks, m.options.budget_bytes);
  }
  const auto sigmas = qwen_image_edit_sigmas(request.sigmas, request.steps, int64_t(grids[0].rows) * grids[0].columns);
  m.transformer.schedule(m.device, std::span(sigmas).first(sigmas.size() - 1));
  std::vector<std::shared_ptr<edit::Transformer::Pass>> passes;
  for (const auto& embed : embeds)
    passes.push_back(m.transformer.build(m.device, grids, int(embed.size() / 3584)));

  std::vector<float> sequence(latents);
  sequence.insert(sequence.end(), references.begin(), references.end());
  if (request.step_done) request.step_done(0, request.steps);
  for (int step = 0; step < request.steps; ++step) {
    std::copy(latents.begin(), latents.end(), sequence.begin());
    auto velocity = m.transformer.run(m.device, *passes[0], step, sequence, embeds[0], check_cancel);
    if (guided) {
      const auto negative = m.transformer.run(m.device, *passes[1], step, sequence, embeds[1], check_cancel);
      // Guidance, then each token brought back to the length of the prompt's prediction.
      for (size_t token = 0; token < velocity.size(); token += 64) {
        std::array<float, 64> guided_values;
        double with_prompt = 0, with_guidance = 0;
        for (size_t i = 0; i < 64; ++i) {
          const float positive = velocity[token + i];
          guided_values[i] = negative[token + i] + request.guidance_scale * (positive - negative[token + i]);
          with_prompt += double(positive) * positive;
          with_guidance += double(guided_values[i]) * guided_values[i];
        }
        const float factor = float(std::sqrt(with_prompt / with_guidance));
        for (size_t i = 0; i < 64; ++i) velocity[token + i] = guided_values[i] * factor;
      }
    }
    if (trace && step == 0) trace->velocity = velocity;
    const float change = sigmas[size_t(step) + 1] - sigmas[size_t(step)];
    for (size_t i = 0; i < latents.size(); ++i) latents[i] += change * velocity[i];
    if (request.step_done) request.step_done(step + 1, request.steps);
  }
  passes.clear();

  check();
  const auto latent = unpack(latents, output.width / 8, output.height / 8);
  std::vector<float> pixels;
  try {
    pixels = m.vae.decode(m.device, latent, output.width, output.height);
  } catch (const std::runtime_error&) {
    m.transformer.unload();
    m.conditioner.unload();
    m.device.release_memory();
    pixels = m.vae.decode(m.device, latent, output.width, output.height);
  }
  const size_t count = size_t(output.width) * output.height;
  output.rgb.resize(count * 3);
  for (size_t channel = 0; channel < 3; ++channel)
    for (size_t p = 0; p < count; ++p)
      output.rgb[p * 3 + channel] =
          uint8_t(std::nearbyint(std::clamp(pixels[channel * count + p] * 0.5f + 0.5f, 0.0f, 1.0f) * 255.0f));
  output.latents = std::move(latents);
  return output;
}

}  // namespace vc::media
