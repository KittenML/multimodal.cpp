// The WeSpeaker front end against torchaudio, and its CPU kernels against the same network on ggml ops.
#include "../models/cohere_asr/cpu_backend.h"
#include "../models/wespeaker/cpu.h"
#include "../models/wespeaker/diarize.h"
#include "../models/wespeaker/fbank.h"
#include "../models/wespeaker/model.h"

#include "vc/platform/cpu_features.h"
#include "vc/registry.h"

#include "mm_test.h"

#include <gguf.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <numbers>
#include <string>
#include <vector>

namespace {

using mm_wespeaker::kBlock;

struct Random {
  uint32_t state = 1;
  float operator()() {  // uniform in [-1, 1]
    state = state * 1103515245u + 12345u;
    return static_cast<float>((state >> 16) % 2001) / 1000.f - 1.f;
  }
};

// A pack of the checkpoint's shapes with random weights.
void write_pack(const std::filesystem::path& path, ggml_type weights = GGML_TYPE_F32) {
  Random random;
  gguf_context* gguf = gguf_init_empty();
  ggml_context* context = ggml_init({size_t{64} << 20, nullptr, false});
  gguf_set_val_str(gguf, "general.architecture", "wespeaker_resnet");
  const auto add = [&](const std::string& name, int64_t a, int64_t b, int64_t c, int64_t d, float base, float spread) {
    ggml_tensor* t = ggml_new_tensor_4d(context, GGML_TYPE_F32, a, b, c, d);
    ggml_set_name(t, name.c_str());
    for (int64_t i = 0; i < ggml_nelements(t); ++i) static_cast<float*>(t->data)[i] = base + spread * random();
    if (weights != GGML_TYPE_F32 && b * c * d > 1 && name.ends_with(".weight")) {  // convolution and head weights, as the converter
      ggml_tensor* half = ggml_new_tensor_4d(context, weights, a, b, c, d);
      ggml_set_name(half, name.c_str());
      const auto* from = static_cast<const float*>(t->data);
      if (weights == GGML_TYPE_F16) ggml_fp32_to_fp16_row(from, static_cast<ggml_fp16_t*>(half->data), ggml_nelements(t));
      else ggml_fp32_to_bf16_row(from, static_cast<ggml_bf16_t*>(half->data), ggml_nelements(t));
      t = half;
    }
    gguf_add_tensor(gguf, t);
  };
  const auto conv = [&](const std::string& conv_name, const std::string& norm, int in, int out, int k) {
    add(conv_name + ".weight", k, k, in, out, 0.f, 1.7f / std::sqrt(static_cast<float>(k * k * in)));
    add(norm + ".weight", out, 1, 1, 1, 1.f, 0.2f);
    add(norm + ".bias", out, 1, 1, 1, 0.f, 0.2f);
    add(norm + ".running_mean", out, 1, 1, 1, 0.f, 0.2f);
    add(norm + ".running_var", out, 1, 1, 1, 1.f, 0.2f);
  };
  conv("conv1", "bn1", 1, 32, 3);
  int in = 32;
  const int blocks[] = {3, 4, 6, 3};
  for (int stage = 0; stage < 4; ++stage) {
    const int out = 32 << stage;
    for (int i = 0; i < blocks[stage]; ++i) {
      const std::string p = "layer" + std::to_string(stage + 1) + "." + std::to_string(i) + ".";
      conv(p + "conv1", p + "bn1", in, out, 3);
      conv(p + "conv2", p + "bn2", out, out, 3);
      if (in != out) conv(p + "shortcut.0", p + "shortcut.1", in, out, 1);
      in = out;
    }
  }
  add("seg_1.weight", 5120, 256, 1, 1, 0.f, 0.02f);
  add("seg_1.bias", 256, 1, 1, 1, 0.f, 0.1f);
  const auto utf8 = path.u8string();
  gguf_write_to_file(gguf, reinterpret_cast<const char*>(utf8.c_str()), false);
  gguf_free(gguf);
  ggml_free(context);
}

}  // namespace

TEST(fbank_matches_torchaudio) {
  // 800 samples of a 440 Hz tone and noise; the values are torchaudio.compliance.kaldi.fbank's, mean subtracted.
  Random random;
  std::vector<float> pcm(800);
  for (size_t i = 0; i < pcm.size(); ++i) {
    pcm[i] = static_cast<float>(0.3 * std::sin(2 * std::numbers::pi * 440 * static_cast<double>(i) / 16000)) +
             0.05f * random();
  }
  struct Value { int frame, mel; float value; };
  const std::vector<Value> expected = {{0, 0, -1.994904f}, {0, 20, 0.538948f}, {0, 79, 0.167273f},  {1, 5, 0.733110f},
                                       {1, 40, -0.239901f}, {2, 12, -0.019842f}, {2, 63, 0.164701f}};
  const auto features = mm_wespeaker::fbank(pcm);
  CHECK(features.size() == 3 * mm_wespeaker::kMels);
  for (const auto& e : expected) CHECK(std::fabs(features[e.frame * mm_wespeaker::kMels + e.mel] - e.value) < 2e-3f);
}

#if defined(__x86_64__) || defined(_M_X64)
TEST(avx2_and_avx512_kernels_agree) {
  if (!mm_wespeaker::cpu_kernels() || !vc::platform::cpu_features().avx512f) return;
  Random random;
  const int in = 32, out = 32, h = 3;
  std::vector<float> weights(static_cast<size_t>(out) * in * 9), bias(out);
  for (auto& w : weights) w = random();
  for (auto& b : bias) b = random();
  for (const int stride : {1, 2}) {
    for (const int w : {1, 2, 5, 6, 7, 23, 24, 25, 61}) {  // around both tile widths
      const int out_h = (h - 1) / stride + 1, out_w = (w - 1) / stride + 1;
      std::vector<float> x_data(2 * (h + 3) * (w + 3) * kBlock), r_data(2 * (out_h + 3) * (out_w + 3) * kBlock);
      std::vector<float> a(r_data.size()), b(r_data.size());
      const mm_wespeaker::Map x{x_data.data(), 2, h, w}, residual{r_data.data(), 2, out_h, out_w};
      for (int block = 0; block < 2; ++block) {
        for (int r = 0; r < h; ++r) {
          for (int c = 0; c < w * kBlock; ++c) x.at(block, r, 0)[c] = random();
        }
      }
      for (auto& v : r_data) v = random();
      const mm_wespeaker::Conv conv{in, out, 3, stride, weights.data(), bias.data()};
      for (int block = 0; block < 2; ++block) {
        mm_wespeaker::avx2_kernels().conv(conv, x, {a.data(), 2, out_h, out_w}, &residual, true, block, 0, out_h);
        mm_wespeaker::avx512_kernels().conv(conv, x, {b.data(), 2, out_h, out_w}, &residual, true, block, 0, out_h);
      }
      CHECK(a == b);  // one FMA chain per output in the same order
      if (stride == 1) {  // winograd: the same products in the same order, whatever the chunk width
        std::vector<float> wide(static_cast<size_t>(out) * in * 16), scratch(mm_wespeaker::kScratch);
        for (auto& v : wide) v = random();
        const mm_wespeaker::Conv patch{in, out, 3, 1, wide.data(), bias.data()};
        std::fill(a.begin(), a.end(), 0.f);
        std::fill(b.begin(), b.end(), 0.f);
        for (const auto* kernels : {&mm_wespeaker::avx2_kernels(), &mm_wespeaker::avx512_kernels()}) {
          const mm_wespeaker::Map y{kernels == &mm_wespeaker::avx2_kernels() ? a.data() : b.data(), 2, out_h, out_w};
          for (int row = 0; row < (out_h + 1) / 2; ++row) {
            for (int chunk = 0; chunk * kernels->tiles < (out_w + 1) / 2; ++chunk) {
              kernels->winograd(patch, x, y, &residual, true, 0, 2, row, chunk, scratch.data());
            }
          }
        }
        CHECK(a == b);
      }
      if (w < 2) continue;
      std::vector<float> one(4 * 2 * kBlock * h);
      float* p = one.data();
      const size_t n = 2 * kBlock * h;
      mm_wespeaker::avx2_kernels().statistics(x, p, p + n);
      mm_wespeaker::avx512_kernels().statistics(x, p + 2 * n, p + 3 * n);
      CHECK(std::equal(p, p + 2 * n, p + 2 * n));
    }
  }
}
#endif

TEST(cpu_kernels_match_ggml) {
  if (!mm_wespeaker::cpu_kernels()) return;
  if (ggml_backend_t probe = mm_cohere_asr::init_cpu_backend()) {
    ggml_backend_free(probe);
  } else {
    std::printf("skipped: no ggml CPU backend module next to the test\n");
    return;
  }
  const auto path = std::filesystem::temp_directory_path() / "mm_wespeaker_test.gguf";
  for (const ggml_type weights : {GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16}) {
    write_pack(path, weights);
    mm_wespeaker::Model native(path, nullptr, 3);
    // A GPU has its own convolution kernels, so check them too where there is one.
    std::vector<std::unique_ptr<mm_wespeaker::Model>> references;
    if (ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
      ggml_backend_t backend = ggml_backend_dev_init(gpu, nullptr);
      if (!mm_wespeaker::supports(backend)) {  // the model would run on the CPU: nothing to compare
        ggml_backend_free(backend);
        std::printf("skipped: this GPU has no MEAN\n");
      } else {
        try {
          references.push_back(std::make_unique<mm_wespeaker::Model>(path, backend, 1));
        } catch (const std::runtime_error& error) {
          if (weights != GGML_TYPE_BF16) throw;
          std::printf("skipped: %s\n", error.what());
        }
      }
    }
    // ggml's CPU has no BF16 convolution: BF16 is checked against the same random weights in F32.
    if (weights == GGML_TYPE_BF16) write_pack(path);
    references.push_back(std::make_unique<mm_wespeaker::Model>(path, mm_cohere_asr::init_cpu_backend(), 1));
    Random random;
    for (const int frames : {9, 10, 17, 31, 98, 200}) {  // odd widths and both ends of the row tiles
      std::vector<float> features(static_cast<size_t>(frames) * mm_wespeaker::kMels);
      for (auto& v : features) v = 3 * random();
      const auto a = native.embed(features);
      for (const auto& reference : references) {
        const auto b = reference->embed(features);
        double dot = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
          dot += static_cast<double>(a[i]) * b[i];
          aa += static_cast<double>(a[i]) * a[i];
          bb += static_cast<double>(b[i]) * b[i];
        }
        CHECK(a.size() == mm_wespeaker::kEmbedding);
        // 16-bit weights and products against the CPU's F32 arithmetic agree less closely.
        const bool f32 = weights == GGML_TYPE_F32;
        CHECK(dot / std::sqrt(aa * bb) > (f32 ? 0.99999 : 0.999));
        double length = f32 ? 1e-3 : 2e-2;
#if defined(__APPLE__)
        // Where the GPU has tensor cores (Apple M5 and newer), ggml runs Metal's convolutions on them, less exactly:
        // the embedding's length is up to 0.3 % off, its direction is not.
        if (f32 && references.size() == 2 && &reference == &references.front()) length = 5e-3;
#endif
        CHECK(std::fabs(std::sqrt(aa) - std::sqrt(bb)) < length * std::sqrt(bb));
      }
    }
    // Diarization embeds several windows in one graph.
    std::vector<float> three(size_t{3} * 150 * mm_wespeaker::kMels);
    for (auto& v : three) v = 3 * random();
    for (const auto& reference : references) {
      const auto together = reference->embed(three, 3);
      CHECK(together.size() == size_t{3} * mm_wespeaker::kEmbedding);
      for (size_t w = 0; w < 3; ++w) {
        const auto first = three.begin() + static_cast<ptrdiff_t>(w * 150 * mm_wespeaker::kMels);
        const auto alone = reference->embed(std::vector<float>(first, first + 150 * mm_wespeaker::kMels));
        double dot = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < alone.size(); ++i) {
          const double one = alone[i], batched = together[w * mm_wespeaker::kEmbedding + i];
          dot += one * batched;
          aa += one * one;
          bb += batched * batched;
        }
        // A GPU's 16-bit products can round differently in a batch.
        CHECK(dot / std::sqrt(aa * bb) > (weights == GGML_TYPE_F32 ? 0.999999 : 0.9999));
        CHECK(std::fabs(std::sqrt(aa) - std::sqrt(bb)) < 1e-2 * std::sqrt(aa));
      }
    }
  }
  std::filesystem::remove(path);
}

TEST(a_recording_over_ten_minutes_is_refused) {
  if (!mm_wespeaker::cpu_kernels()) return;
  const auto path = std::filesystem::temp_directory_path() / "mm_wespeaker_limit_test.gguf";
  write_pack(path);
  struct Sink final : vc::EventSink {
    void publish(uint64_t, vc::EventRecord&&) override {}
  } sink;
  const auto utf8 = path.u8string();
  mm_model_desc desc{};
  desc.pack = reinterpret_cast<const char*>(utf8.c_str());
  vc::LoadContext context;
  context.desc = &desc;
  context.options_json = "{\"threads\": 1}";
  context.sink = &sink;
  std::unique_ptr<vc::ModelInstance> model;
  CHECK(vc::ModelRegistry::instance().find("wespeaker-resnet34-lm")->load(context, &model).ok());
  const std::vector<int16_t> pcm(size_t{mm_wespeaker::kMaxSeconds} * 8000 + 1);
  mm_asr_params params{};
  params.audio = pcm.data();
  params.audio_len = pcm.size() * sizeof(int16_t);
  params.input = MM_AUDIO_IN_PCM_S16;
  params.sample_rate = 8000;
  CHECK(model->asr_submit({1, 0}, params).code == MM_ERR_INVALID_AUDIO);
  // With vad the server sends the speech times: none at all is refused, and one far past the end is clamped.
  params.audio_len = 16000 * sizeof(int16_t);
  params.sample_rate = 16000;
  params.control_json = "{\"speech\":[]}";
  CHECK(model->asr_submit({2, 0}, params).code == MM_ERR_INVALID_REQUEST);
  params.control_json = "{\"speech\":[[0.5,1e300]]}";
  CHECK(model->asr_submit({3, 0}, params).ok());
  // Diarization takes no speech at all, clamps the same, and alone takes other settings than the publisher's defaults.
  params.control_json = "{\"diarization\":true,\"speech\":[]}";
  CHECK(model->asr_submit({4, 0}, params).ok());
  params.control_json = "{\"diarization\":true,\"speech\":[[0.5,1e300]],\"diar_window_secs\":2}";
  CHECK(model->asr_submit({5, 0}, params).ok());
  params.control_json = "{\"diar_window_secs\":1.5}";
  CHECK(model->asr_submit({6, 0}, params).ok());
  params.control_json = "{\"diar_window_secs\":2}";
  CHECK(model->asr_submit({7, 0}, params).code == MM_ERR_INVALID_REQUEST);
  model.reset();
  std::filesystem::remove(path);
}

// The expected windows and turns are what wespeaker's subsegment and merge_segments give for the same input.
TEST(diarization_windows_and_turns_are_the_publisher_s) {
  const auto windows = [](int64_t length) {
    std::vector<std::pair<int64_t, int64_t>> out;
    for (const auto& window : mm_wespeaker::subsegments(length)) out.emplace_back(window.first, window.last);
    return out;
  };
  using Frames = std::vector<std::pair<int64_t, int64_t>>;
  CHECK((windows(26) == Frames{{0, 26}}));
  CHECK((windows(150) == Frames{{0, 150}}));
  CHECK((windows(151) == Frames{{0, 150}, {75, 151}}));
  CHECK((windows(226) == Frames{{0, 150}, {75, 225}, {150, 226}}));
  CHECK((windows(400) == Frames{{0, 150}, {75, 225}, {150, 300}, {225, 375}, {300, 400}}));
  std::vector<std::pair<int64_t, int64_t>> longer;  // --diar_window_secs 2 --diar_period_secs 1
  for (const auto& window : mm_wespeaker::subsegments(400, 200, 100)) longer.emplace_back(window.first, window.last);
  CHECK((longer == Frames{{0, 200}, {100, 300}, {200, 400}}));

  const std::vector<mm_wespeaker::Turn> spoken{{0.0, 1.5, 0},  {0.75, 2.25, 0}, {1.5, 3.0, 1}, {2.25, 3.75, 1},
                                               {5.0, 6.5, 1}, {5.75, 6.4, 0},  {8.0, 8.3, 2}};
  const std::vector<mm_wespeaker::Turn> want{{0.0, 1.875, 0}, {1.875, 3.75, 1}, {5.0, 6.125, 1}, {6.125, 6.4, 0},
                                             {8.0, 8.3, 2}};
  const auto turns = mm_wespeaker::merge_turns(spoken);
  CHECK(turns.size() == want.size());
  for (size_t i = 0; i < turns.size() && i < want.size(); ++i) {
    CHECK(turns[i].begin == want[i].begin && turns[i].end == want[i].end && turns[i].speaker == want[i].speaker);
  }
}

TEST(diarization_clustering_tells_voices_apart) {
  // Embeddings around one direction per voice, the voices in turns of four windows.
  Random random;
  constexpr size_t kDim = mm_wespeaker::kEmbedding;
  for (const int voices : {1, 3}) {
    std::vector<std::vector<float>> centres(static_cast<size_t>(voices), std::vector<float>(kDim));
    for (auto& centre : centres) {
      for (auto& value : centre) value = random();
    }
    const size_t n = 96;
    std::vector<float> embeddings;
    std::vector<int> truth;
    for (size_t i = 0; i < n; ++i) {
      truth.push_back(static_cast<int>((i / 4) % static_cast<size_t>(voices)));
      for (size_t k = 0; k < kDim; ++k) embeddings.push_back(centres[static_cast<size_t>(truth.back())][k] + 0.4f * random());
    }
    const auto labels = mm_wespeaker::cluster_speakers(embeddings, n, kDim);
    CHECK(labels == truth);  // labels are numbered in order of first appearance, as truth is
    CHECK(mm_wespeaker::cluster_speakers(embeddings, n, kDim) == labels);
  }
  const std::vector<float> two(2 * kDim, 1.f);
  CHECK((mm_wespeaker::cluster_speakers(two, 2, kDim) == std::vector<int>{0, 0}));
  CHECK(mm_wespeaker::cluster_speakers({}, 0, kDim).empty());
}

int main() { return vctest::run_all(); }
