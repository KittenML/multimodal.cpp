#include "model.h"

#include <algorithm>
#include <cstddef>
#include <new>
#include <stdexcept>

namespace mm_gigaam {
namespace {

struct ContextDeleter {
  void operator()(ggml_context* c) const { ggml_free(c); }
};

const Head kSpeechHead{Head::Kind::kSpeech, "head", 1};
constexpr int kLanguageSlots = 32;  // the first for "auto", then the languages in the pack's order

ZapformerShape zapformer_shape(const Pack& pack) {
  ZapformerShape s;
  const auto list = [&](const char* name) { return pack.numbers((std::string("gigaam.stack.") + name).c_str()); };
  const auto channels = list("channels"), factor = list("factor"), width = list("width"), layers = list("layers"),
             heads = list("heads"), head = list("head"), expansion = list("expansion"), kernel = list("kernel");
  if (channels.size() != 3) Pack::fail("not a Zapformer pack");
  std::copy(channels.begin(), channels.end(), s.channels);
  for (const auto* each : {&factor, &layers, &heads, &head, &expansion, &kernel}) {
    if (each->size() != width.size()) Pack::fail("not a Zapformer pack");
  }
  for (size_t i = 0; i < width.size(); ++i) {
    s.stacks.push_back({factor[i], width[i], layers[i], heads[i], head[i], expansion[i], kernel[i]});
  }
  s.silu = pack.text("gigaam.activation") == "silu";
  s.film = pack.number("gigaam.film");
  return s;
}

constexpr size_t kNodes = 4096;  // of a graph
size_t graph_bytes() { return ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false); }

}  // namespace

// An encoder with the graph for one batch shape, kept while the next batch has the same one. All its graphs are built in the
// same memory: ggml's CUDA backend keeps about 1 MB on each graph of the last ten seconds, known by the address of its first node.
struct Model::Graph {
  std::unique_ptr<Net> net;
  std::unique_ptr<std::byte[]> memory = std::make_unique_for_overwrite<std::byte[]>(graph_bytes());
  Layout layout;
  std::unique_ptr<ggml_context, ContextDeleter> context;
  ggml_cgraph* graph = nullptr;
  std::vector<ggml_tensor*> outputs;
};

Model::Model(const std::string& name, const std::filesystem::path& path, int threads, std::future<ggml_backend_t> device, bool blas)
    : path_(path), team_(threads) {
  try {
    auto file = std::make_unique<Pack>(path);
    const Pack& pack = *file;
    pack.check(name);
    const std::string encoder = pack.text("gigaam.encoder");
    const bool rnnt = pack.text("gigaam.head") == "rnnt", stacks = encoder == "zapformer";
    if (!stacks && encoder != "conformer") Pack::fail("an encoder this version does not know");
    live_ = stacks;
    characters_ = pack.text("gigaam.tokenizer") == "characters";
    const auto frontend = [&](const std::string& prefix) {
      return std::make_unique<Frontend>(pack.floats(prefix + "frontend.window", kFft),
                                        pack.floats(prefix + "frontend.filters", kFft / 2 + 1, kMels));
    };
    frontend_ = frontend("");
    detector_frontend_ = frontend("vad.");

    std::vector<Head> heads;
    const auto head = [&](const std::string& name, const std::string& prefix, const std::string& tokens) {
      writers_.push_back({name, pack.strings(tokens.c_str())});
      if (rnnt) heads.push_back({Head::Kind::kJoint, prefix + "joint.encoder", kState});
      else heads.push_back({Head::Kind::kLabels, prefix + "ctc", static_cast<int>(writers_.back().pieces.size()) + 1});
    };
    if (stacks) {
      for (const std::string name : {"e2e", "raw"}) head(name, name + ".", "gigaam.tokens." + name);
    } else {
      head("", "", "gigaam.tokens");
    }
    if (rnnt) {
      searches_.resize(heads.size());
      searches_[0] = transducer(pack, 0);
    }
    if (pack.has("gigaam.languages")) {
      languages_ = pack.strings("gigaam.languages");
      if (languages_.size() >= kLanguageSlots) Pack::fail("too many languages");
      const float* from = pack.floats("language.embedding", kLanguage, kLanguageSlots);
      language_embedding_.assign(from, from + kLanguage * kLanguageSlots);
    }

    if (device.valid()) {
      weights_ = std::make_unique<Weights>(std::move(file), blas);
      recognizer_ = std::make_unique<Graph>();
      detector_ = std::make_unique<Graph>();
      recognizer_->net = stacks ? zapformer(*weights_, zapformer_shape(pack), heads) : conformer(*weights_, "", kRecognizer, heads);
      detector_->net = conformer(*weights_, "vad.", kDetector, {kSpeechHead});
      backend_ = device.get();
      alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
      weights_->load(backend_, threads);
    } else {
      cpu_recognizer_ = stacks ? cpu_zapformer(pack, zapformer_shape(pack), heads, kLongestMel, *cpu_kernels(), team_)
                               : cpu_conformer(pack, "", kRecognizer, heads, kLongestMel, *cpu_kernels(), team_);
    }
  } catch (...) {
    recognizer_.reset();
    detector_.reset();
    if (alloc_) ggml_gallocr_free(alloc_);
    weights_.reset();
    try {
      if (device.valid()) backend_ = device.get();
    } catch (...) {
    }
    if (backend_) ggml_backend_free(backend_);
    throw;
  }
}

Model::~Model() {
  recognizer_.reset();
  detector_.reset();
  if (alloc_) ggml_gallocr_free(alloc_);
  weights_.reset();
  if (backend_) ggml_backend_free(backend_);
}

std::unique_ptr<Transducer> Model::transducer(const Pack& pack, size_t head) {
  const std::string prefix = writers_[head].name.empty() ? "" : writers_[head].name + ".";
  const int classes = static_cast<int>(writers_[head].pieces.size()) + 1;
  const auto floats = [&](const char* tensor, int64_t n0, int64_t n1 = 1) { return pack.floats(prefix + tensor, n0, n1); };
  const Transducer::Weights w{
      floats("predictor.embedding", kState, classes), floats("predictor.input.weight", kState, 4 * kState),
      floats("predictor.hidden.weight", kState, 4 * kState), floats("predictor.bias", 4 * kState),
      floats("joint.predictor.weight", kState, kState), floats("joint.predictor.bias", kState),
      floats("joint.out.weight", kState, classes), floats("joint.out.bias", classes)};
  return std::make_unique<Transducer>(w, classes, live_ ? pack.number("gigaam.max_symbols") : 10, *cpu_kernels(), team_);
}

void Model::search(size_t head, std::span<const Transducer::Clip> clips) {
  const Transducer* search;
  {
    std::lock_guard lock(searches_lock_);
    if (!searches_[head]) searches_[head] = transducer(Pack(path_), head);
    search = searches_[head].get();
  }
  search->search(team_, clips);
}

bool Model::language(const std::string& tags, std::vector<float>* embedding) const {
  std::vector<bool> chosen(kLanguageSlots, false);
  for (size_t from = 0; from <= tags.size();) {
    const size_t end = std::min(tags.find('-', from), tags.size());
    std::string code = tags.substr(from, end - from);
    std::transform(code.begin(), code.end(), code.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c; });
    if (code == "kz") code = "kk";
    const auto known = std::find(languages_.begin(), languages_.end(), code);
    if (known == languages_.end() && code != "auto") return false;
    chosen[code == "auto" ? 0 : static_cast<size_t>(known - languages_.begin()) + 1] = true;
    from = end + 1;
  }
  const auto count = static_cast<float>(std::count(chosen.begin(), chosen.end(), true));
  embedding->assign(kLanguage, 0.f);
  for (int slot = 0; slot < kLanguageSlots; ++slot) {
    if (!chosen[slot]) continue;
    for (int i = 0; i < kLanguage; ++i) (*embedding)[i] += language_embedding_[slot * kLanguage + i] / count;
  }
  return true;
}

Net& Model::recognizer_net() { return *recognizer_->net; }

void Model::build(Graph& graph, const Layout& layout) {
  // The two encoders share one allocator, so a new graph of either ends the other's.
  for (Graph* other : {recognizer_.get(), detector_.get()}) other->context.reset();
  graph.context.reset(ggml_init({graph_bytes(), graph.memory.get(), true}));
  if (!graph.context) throw std::bad_alloc();
  graph.layout = layout;
  graph.graph = ggml_new_graph_custom(graph.context.get(), kNodes, false);
  graph.outputs = graph.net->build(graph.context.get(), graph.graph, layout);
  if (!ggml_gallocr_alloc_graph(alloc_, graph.graph)) {
    // After a failed reserve ggml keeps the allocator as if it were sized for the graph, with no buffer: start a new one.
    graph.context.reset();
    ggml_gallocr_free(alloc_);
    alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend_));
    throw std::bad_alloc();
  }
}

template <typename Value>
int Model::run(CpuEncoder* own, Graph* graph, std::span<const Features> batch, unsigned heads, int values, std::vector<Value>* out) {
  int longest = 0;
  for (const auto& item : batch) longest = std::max(longest, item.frames);
  const int chunk = batch[0].chunk;
  const bool live = batch[0].stream != nullptr;
  if (graph) longest = graph->net->padded(longest, chunk);
  const int stride = encoder_frames(longest);
  const size_t size = static_cast<size_t>(stride) * batch.size() * values;
  if (!graph) {
    for (int h = 0; h < 2; ++h) {
      if (heads >> h & 1) out[h].resize(size);
    }
    for (size_t b = 0; b < batch.size(); ++b) {
      void* to[2]{};
      for (int h = 0; h < 2; ++h) {
        if (heads >> h & 1) to[h] = out[h].data() + b * stride * values;
      }
      own->run(batch[b], to);
    }
    return stride;
  }
  const bool masked = chunk || std::any_of(batch.begin(), batch.end(), [&](const auto& item) { return item.frames != longest; });
  const Layout layout{static_cast<int>(batch.size()), longest, masked, chunk, live ? graph->net->places() : 0};
  if (!graph->context || graph->layout != layout) build(*graph, layout);
  graph->net->set(batch);
  if (ggml_backend_graph_compute(backend_, graph->graph) != GGML_STATUS_SUCCESS) throw std::runtime_error("GigaAM encoder failed");
  for (size_t h = 0; h < graph->outputs.size(); ++h) {
    if (!(heads >> h & 1)) continue;
    out[h].resize(size);
    if (size * sizeof(Value) != ggml_nbytes(graph->outputs[h])) throw std::logic_error("GigaAM output size");
    ggml_backend_tensor_get(graph->outputs[h], out[h].data(), 0, size * sizeof(Value));
  }
  for (const auto& item : batch) {
    if (item.stream) item.stream->position += encoder_frames(item.frames);
  }
  return stride;
}

void Model::rehearse() {
  if (!weights_ || !weights_->blas()) return;
  constexpr int kFrames = 1000;
  const std::vector<float> silence(static_cast<size_t>(kFrames) * kMels);
  std::vector<float> language(kLanguage);
  Features features;
  features.mel = silence.data();
  features.frames = kFrames;
  if (!languages_.empty()) features.language = language.data();
  std::vector<float> states;
  std::vector<int32_t> classes;
  if (transducer()) encode({&features, 1}, 1, &states);
  else labels({&features, 1}, 1, &classes);
}

int Model::encode(std::span<const Features> batch, unsigned heads, std::vector<float>* out) {
  return run(cpu_recognizer_.get(), recognizer_.get(), batch, heads, kState, out);
}
int Model::labels(std::span<const Features> batch, unsigned heads, std::vector<int32_t>* out) {
  return run(cpu_recognizer_.get(), recognizer_.get(), batch, heads, 1, out);
}
int Model::speech(std::span<const Features> batch, std::vector<float>* probabilities) {
  if (!detector_ && !cpu_detector_) {
    cpu_detector_ = cpu_conformer(Pack(path_), "vad.", kDetector, {kSpeechHead}, kDetectorMel, *cpu_kernels(), team_);
  }
  return run(cpu_detector_.get(), detector_.get(), batch, 1, 1, probabilities);
}

}  // namespace mm_gigaam
