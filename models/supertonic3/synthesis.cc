#include "synthesis.h"

#include "text.h"
#include "text_graph.h"
#include "vector_field.h"
#include "../cohere_asr/pack_file.h"

#include <ggml.h>
#include <gguf.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace mm_supertonic3 {
namespace {

constexpr int64_t kLatent = 144;
constexpr int64_t kText = 256;
constexpr int64_t kStyle = 50;
constexpr int64_t kStyleDp = 128;
constexpr int64_t kSamplesPerLatent = 3072;
constexpr int64_t kMaxFrames = 1000;  // publisher's rotary increments table
constexpr std::size_t kNodes = 8192;
constexpr std::array kGraphs{"duration_predictor", "text_encoder", "vector_estimator", "vocoder"};

using Context = std::unique_ptr<ggml_context, decltype(&ggml_free)>;
using Buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
using Scheduler = std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)>;

std::string_view string_value(const gguf_context* file, const char* name) {
  const auto key = gguf_find_key(file, name);
  if (key < 0 || gguf_get_kv_type(file, key) != GGUF_TYPE_STRING) throw std::runtime_error("missing Supertonic metadata");
  return gguf_get_val_str(file, key);
}

uint32_t uint_value(const gguf_context* file, const char* name) {
  const auto key = gguf_find_key(file, name);
  if (key < 0 || gguf_get_kv_type(file, key) != GGUF_TYPE_UINT32) throw std::runtime_error("missing Supertonic metadata");
  return gguf_get_val_u32(file, key);
}

class Run {
 public:
  Run(ggml_backend_sched_t scheduler, bool force_source_f32)
      : scheduler_(scheduler), force_source_f32_(force_source_f32), context_(ggml_init({kNodes * ggml_tensor_overhead() +
            ggml_graph_overhead_custom(kNodes, false), nullptr, true}), ggml_free) {
    if (!context_) throw std::runtime_error("cannot allocate Supertonic graph descriptors");
    graph_ = ggml_new_graph_custom(context_.get(), kNodes, false);
  }

  ~Run() { ggml_backend_sched_reset(scheduler_); }

  ggml_context* context() const { return context_.get(); }

  ggml_tensor* input(int64_t width, int64_t length = 1, ggml_type type = GGML_TYPE_F32) const {
    auto* result = ggml_new_tensor_2d(context_.get(), type, width, length);
    ggml_set_input(result);
    return result;
  }

  void prepare(ggml_tensor* output) {
    ggml_set_output(output);
    ggml_build_forward_expand(graph_, output);
    for (int i = 0; i < ggml_graph_n_nodes(graph_); ++i) {
      auto* node = ggml_graph_node(graph_, i);
      if (node->op == GGML_OP_MUL_MAT && node->src[0]->type == GGML_TYPE_F32 && node->src[1]->type == GGML_TYPE_F32) {
        if (force_source_f32_) ggml_prec_set_src(node, GGML_PREC_F32, 1);
        else ggml_prec_set_acc(node, GGML_PREC_F32);
      }
    }
    if (!ggml_backend_sched_alloc_graph(scheduler_, graph_)) throw std::runtime_error("Supertonic graph allocation failed");
  }

  template <class T>
  void set(ggml_tensor* input, std::span<const T> data) const {
    if (data.size_bytes() != ggml_nbytes(input)) throw std::runtime_error("Supertonic graph input size mismatch");
    ggml_backend_tensor_set(input, data.data(), 0, data.size_bytes());
  }

  void execute(ggml_tensor* output, std::span<float> data) const {
    if (data.size_bytes() != ggml_nbytes(output)) throw std::runtime_error("Supertonic graph output size mismatch");
    if (ggml_backend_sched_graph_compute(scheduler_, graph_) != GGML_STATUS_SUCCESS) {
      throw std::runtime_error("Supertonic graph execution failed");
    }
    ggml_backend_tensor_get(output, data.data(), 0, data.size_bytes());
  }

 private:
  ggml_backend_sched_t scheduler_;
  bool force_source_f32_;
  Context context_;
  ggml_cgraph* graph_ = nullptr;
};

std::vector<float> positions(int64_t count) {
  std::vector<float> result(count);
  for (int64_t i = 0; i < count; ++i) result[i] = static_cast<float>(i) / static_cast<float>(count);
  return result;
}

bool valid_values(std::span<const float> data) {
  return std::ranges::all_of(data, [](float sample) { return std::isfinite(sample); });
}

}  // namespace

class Synthesizer::State {
 public:
  State(const std::filesystem::path& path, ggml_backend_t cpu, ggml_backend_t accelerator)
      : pack_(path) {
    if (!cpu) throw std::invalid_argument("Supertonic requires a CPU backend for scheduling");
    ggml_context* descriptors = nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(
        gguf_init_from_file(reinterpret_cast<const char*>(path.u8string().c_str()), {true, &descriptors}), gguf_free);
    Context metadata_descriptors(descriptors, ggml_free);
    if (!file || !descriptors || string_value(file.get(), "general.architecture") != "supertonic3" ||
        string_value(file.get(), "supertonic3.source_revision") != "3cadd1ee6394adea1bd021217a0e650ede09a323" ||
        uint_value(file.get(), "supertonic3.layout_version") != 2 ||
        uint_value(file.get(), "supertonic3.sample_rate") != Synthesizer::kSampleRate ||
        uint_value(file.get(), "supertonic3.base_chunk_size") != 512 ||
        uint_value(file.get(), "supertonic3.chunk_compress_factor") != 6 ||
        uint_value(file.get(), "supertonic3.latent_dim") != 24) {
      throw std::runtime_error("invalid Supertonic 3 GGUF layout");
    }
    const auto offset = [&](int64_t index) {
      if (index < 0) throw std::runtime_error("missing Supertonic weight");
      const auto base = gguf_get_data_offset(file.get());
      const auto relative = gguf_get_tensor_offset(file.get(), index);
      if (base > pack_.size() || relative > pack_.size() - base) throw std::runtime_error("invalid weight offset");
      return base + relative;
    };
    const auto load_table = [&]<class T>(const char* name, std::vector<T>& table) {
      auto* tensor = ggml_get_tensor(descriptors, name);
      const auto at = offset(gguf_find_tensor(file.get(), name));
      if (!tensor || tensor->type != GGML_TYPE_I32 || ggml_nbytes(tensor) % sizeof(T) != 0 ||
          ggml_nbytes(tensor) > pack_.size() - at) {
        throw std::runtime_error("invalid Supertonic Unicode table");
      }
      table.resize(ggml_nbytes(tensor) / sizeof(T));
      if (pack_.read(at, table.data(), ggml_nbytes(tensor)) != ggml_nbytes(tensor)) {
        throw std::runtime_error("truncated Supertonic Unicode table");
      }
    };
    static_assert(sizeof(UnicodeDecomposition) == 3 * sizeof(int32_t));
    static_assert(sizeof(CombiningClass) == 2 * sizeof(int32_t));
    load_table("unicode_indexer", vocabulary_);
    load_table("unicode_decompositions", decompositions_);
    load_table("unicode_decomposed_chars", scalars_);
    load_table("unicode_combining_classes", combining_);
    if (vocabulary_.size() != 65536 ||
        !std::ranges::is_sorted(decompositions_, {}, &UnicodeDecomposition::codepoint) ||
        !std::ranges::is_sorted(combining_, {}, &CombiningClass::codepoint)) {
      throw std::runtime_error("invalid Supertonic Unicode table order");
    }

    const auto tensor_count = gguf_get_n_tensors(file.get());
    weights_.reset(ggml_init({static_cast<std::size_t>(tensor_count) * ggml_tensor_overhead(), nullptr, true}));
    if (!weights_) throw std::runtime_error("cannot allocate Supertonic weight descriptors");
    std::vector<mm_cohere_asr::PackTensor> selected;
    for (int64_t index = 0; index < tensor_count; ++index) {
      const auto* name = gguf_get_tensor_name(file.get(), index);
      if (std::string_view(name).starts_with("unicode_")) continue;
      auto* tensor = ggml_dup_tensor(weights_.get(), ggml_get_tensor(descriptors, name));
      ggml_set_name(tensor, name);
      const auto at = offset(index);
      if (ggml_nbytes(tensor) > pack_.size() - at) throw std::runtime_error("truncated Supertonic weight");
      selected.push_back({tensor, at});
    }
    std::ranges::sort(selected, {}, &mm_cohere_asr::PackTensor::offset);
    weights_buffer_.reset(mm_cohere_asr::place_weights(pack_, selected, weights_.get(), accelerator ? accelerator : cpu));
    if (!weights_buffer_) throw std::runtime_error("cannot place Supertonic weights");
    ggml_backend_buffer_set_usage(weights_buffer_.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    for (std::size_t g = 0; g < kGraphs.size(); ++g) {
      const auto key = std::string("supertonic3.") + kGraphs[g] + ".initializers";
      const auto field = gguf_find_key(file.get(), key.c_str());
      if (field < 0 || gguf_get_kv_type(file.get(), field) != GGUF_TYPE_ARRAY ||
          gguf_get_arr_type(file.get(), field) != GGUF_TYPE_STRING) {
        throw std::runtime_error("invalid Supertonic initializer map");
      }
      for (std::size_t i = 0; i < gguf_get_arr_n(file.get(), field); ++i) {
        const auto* name = gguf_get_arr_str(file.get(), field, i);
        const auto stored = std::string(kGraphs[g]) + "." + std::to_string(i);
        auto* tensor = ggml_get_tensor(weights_.get(), stored.c_str());
        if (!tensor || !graphs_[g].emplace(name, tensor).second) throw std::runtime_error("invalid Supertonic initializer");
      }
    }
    // Metal defaults to reduced precision for some float32 products. CUDA and
    // ROCm reject the explicit F32 source override on current accelerators.
    if (accelerator) {
      const auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(accelerator));
      force_source_f32_ = std::string_view(ggml_backend_reg_name(registry)) == "MTL";
    }
    std::array devices{accelerator ? accelerator : cpu, cpu};
    scheduler_.reset(ggml_backend_sched_new(devices.data(), nullptr, accelerator ? 2 : 1, kNodes, false, true));
    if (!scheduler_) throw std::runtime_error("cannot initialize Supertonic scheduler");
  }

  void synthesize(std::string_view text, const SynthesisOptions& options, const AudioSink& audio, const Stop& stop,
                  const CustomStyle* custom) {
    if (options.steps < 1 || options.steps > 100 || !(options.speed >= 0.7f && options.speed <= 2) ||
        !(options.silence_seconds >= 0 && options.silence_seconds <= 60) || !audio) {
      throw std::invalid_argument("invalid Supertonic synthesis settings");
    }
    ggml_tensor* default_dp = nullptr;
    ggml_tensor* default_enc = nullptr;
    if (custom) {
      if (custom->duration.size() != kStyleDp || custom->text.size() != kText * kStyle ||
          !valid_values(custom->duration) || !valid_values(custom->text)) throw std::invalid_argument("invalid voice style");
    } else {
      const std::string prefix = "voice." + std::string(options.voice);
      default_dp = ggml_get_tensor(weights_.get(), (prefix + ".style_dp").c_str());
      default_enc = ggml_get_tensor(weights_.get(), (prefix + ".style_ttl").c_str());
      if (!default_dp || !default_enc) throw std::invalid_argument("unknown Supertonic voice");
    }
    const auto chunk = options.chunk_characters ? options.chunk_characters : options.language == "ko" ? 120 : 300;
    const auto chunks = encode_chunks({vocabulary_, decompositions_, scalars_, combining_}, text, options.language, chunk);
    std::mt19937_64 random(options.seed);
    std::normal_distribution<float> noise;
    const auto silence_size = static_cast<std::size_t>(options.silence_seconds * Synthesizer::kSampleRate);
    std::vector<float> silence(silence_size, 0.0f);
    for (const auto& ids : chunks) {
      if (stop && stop()) return;
      if (&ids != &chunks.front() && !silence.empty()) audio(silence);
      const float seconds = duration(ids, default_dp, custom) / options.speed;
      if (!std::isfinite(seconds) || seconds <= 0 || seconds > kMaxFrames * kSamplesPerLatent / float(Synthesizer::kSampleRate)) {
        throw std::runtime_error("Supertonic duration exceeds the checkpoint's rotary position range");
      }
      const auto samples = static_cast<int64_t>(seconds * Synthesizer::kSampleRate);
      const auto frames = std::max<int64_t>(1, (samples + kSamplesPerLatent - 1) / kSamplesPerLatent);
      auto encoding = text_features(ids, default_enc, custom);
      std::vector<float> latents(frames * kLatent);
      std::ranges::generate(latents, [&] { return noise(random); });
      if (!refine(latents, encoding, default_enc, custom, frames, ids.size(), options.steps, stop)) return;
      if (stop && stop()) return;
      auto waveform = vocode(latents, frames);
      if (!valid_values(waveform)) throw std::runtime_error("Supertonic produced non-finite audio");
      audio(waveform);
    }
  }

 private:
  float duration(std::span<const int32_t> ids, ggml_tensor* style, const CustomStyle* custom) {
    Run run(scheduler_.get(), force_source_f32_);
    auto index = text_positions(ids.size(), true);
    auto* tokens = run.input(ids.size(), 1, GGML_TYPE_I32);
    auto* keys = run.input(index.key_indices.size(), 1, GGML_TYPE_I32);
    auto* values = run.input(index.value_indices.size(), 1, GGML_TYPE_I32);
    if (custom) style = run.input(kStyleDp);
    auto* y = build_duration(run.context(), graphs_[0], tokens, style, keys, values);
    run.prepare(y);
    run.set(tokens, ids);
    run.set(keys, std::span<const int32_t>(index.key_indices));
    run.set(values, std::span<const int32_t>(index.value_indices));
    if (custom) run.set(style, custom->duration);
    float seconds = 0;
    run.execute(y, {&seconds, 1});
    return seconds;
  }

  std::vector<float> text_features(std::span<const int32_t> ids, ggml_tensor* style, const CustomStyle* custom) {
    Run run(scheduler_.get(), force_source_f32_);
    auto index = text_positions(ids.size(), false);
    auto* tokens = run.input(ids.size(), 1, GGML_TYPE_I32);
    auto* keys = run.input(index.key_indices.size(), 1, GGML_TYPE_I32);
    auto* values = run.input(index.value_indices.size(), 1, GGML_TYPE_I32);
    if (custom) style = run.input(kText, kStyle);
    auto* y = build_text_encoder(run.context(), graphs_[1], tokens, style, keys, values);
    run.prepare(y);
    run.set(tokens, ids);
    run.set(keys, std::span<const int32_t>(index.key_indices));
    run.set(values, std::span<const int32_t>(index.value_indices));
    if (custom) run.set(style, custom->text);
    std::vector<float> text(ids.size() * kText);
    run.execute(y, text);
    return text;
  }

  bool refine(std::vector<float>& latents, std::span<const float> text, ggml_tensor* style, const CustomStyle* custom,
              int64_t frames, int64_t tokens, float steps, const Stop& stop) {
    Run run(scheduler_.get(), force_source_f32_);
    auto* x = run.input(kLatent, frames);
    auto* t = run.input(kText, tokens);
    auto* pos_x = run.input(frames);
    auto* pos_t = run.input(tokens);
    auto* index = run.input(1);
    auto* total = run.input(1);
    if (custom) style = run.input(kText, kStyle);
    auto* y = build_vector_step(run.context(), graphs_[2], x, t, style, pos_x, pos_t, index, total);
    run.prepare(y);
    const auto latent_positions = positions(frames);
    const auto text_positions = positions(tokens);
    for (float i = 0; i < steps; ++i) {
      if (stop && stop()) return false;
      // The allocator may reuse input storage once its last consumer runs.
      // Reload every input before the next execution of the planned graph.
      run.set(x, std::span<const float>(latents));
      run.set(t, text);
      run.set(pos_x, std::span<const float>(latent_positions));
      run.set(pos_t, std::span<const float>(text_positions));
      run.set(total, std::span<const float>(&steps, 1));
      run.set(index, std::span<const float>(&i, 1));
      if (custom) run.set(style, custom->text);
      run.execute(y, latents);
    }
    return true;
  }

  std::vector<float> vocode(std::span<const float> latents, int64_t frames) {
    Run run(scheduler_.get(), force_source_f32_);
    auto* x = run.input(kLatent, frames);
    auto* y = build_vocoder(run.context(), graphs_[3], x);
    run.prepare(y);
    run.set(x, latents);
    std::vector<float> waveform(frames * kSamplesPerLatent);
    run.execute(y, waveform);
    return waveform;
  }

  mm_cohere_asr::PackFile pack_;
  Context weights_{nullptr, ggml_free};
  Buffer weights_buffer_{nullptr, ggml_backend_buffer_free};
  Scheduler scheduler_{nullptr, ggml_backend_sched_free};
  bool force_source_f32_ = true;
  std::array<WeightMap, kGraphs.size()> graphs_;
  std::vector<int32_t> vocabulary_, scalars_;
  std::vector<UnicodeDecomposition> decompositions_;
  std::vector<CombiningClass> combining_;
};

Synthesizer::Synthesizer(const std::filesystem::path& pack, ggml_backend_t cpu, ggml_backend_t accelerator)
    : state_(std::make_unique<State>(pack, cpu, accelerator)) {}

Synthesizer::~Synthesizer() = default;

void Synthesizer::synthesize(std::string_view text, const SynthesisOptions& settings, const AudioSink& audio,
                              const Stop& stop, const CustomStyle* style) {
  state_->synthesize(text, settings, audio, stop, style);
}

}  // namespace mm_supertonic3
