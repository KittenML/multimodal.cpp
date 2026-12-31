#include "lm_ggml.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include "kt2n/bf16.h"
#include "kt2n/engine_file.h"
#include "kt2n/render/commit_plan.h"
#include "sampler.h"
#include "ternary.h"

namespace kt2n::gg {
namespace {

constexpr int kLayers = 28, kWidth = 2048, kFeedForward = 6144, kHeads = 16, kKeyHeads = 8, kHeadDim = 128;
constexpr int kKeyWidth = kKeyHeads * kHeadDim;
constexpr float kNormEps = 1e-6f, kRopeBase = 1e6f;
constexpr int kPrefillTokens = 256;  // new positions per prefill graph; a longer prompt runs as consecutive graphs
constexpr ggml_type kCacheType = GGML_TYPE_F16;
constexpr int kContextStep = 256;    // a row's keys and values grow in steps of this many positions
// The codec's 93 near-silent ids, which the budget does not count: the opening-skip set and two more.
bool silent_id(int32_t audio) { return render::opening_silence_id(audio) || audio == 1466 || audio == 3653; }
constexpr int kCeilingFactor = 2, kSlotMargin = 16;  // lm.h Config

class GgmlLm final : public engine::LmBackend {
 public:
  GgmlLm(std::shared_ptr<const Device> device, const LmConfig& config);

  int add_voice(const std::vector<float>& speaker, const std::vector<int32_t>& prefix, std::string* err) override;
  void drop_voice(int voice) override { release_voice(voice); }
  int release_voice(int voice) override {
    const auto it = voices_.find(voice);
    if (it == voices_.end()) return -1;
    voices_.erase(it);  // a row copied the keys and values it needs when it was admitted
    return 0;
  }
  int voice_ready(int voice) override { return voices_.count(voice) ? 1 : -1; }
  int submit(const lm::RowRequest& request, std::string* err) override;
  void cancel(uint64_t tag) override {
    std::lock_guard<std::mutex> lock(mutex_);
    cancelled_.push_back(tag);
  }
  int pump(std::vector<lm::TokenEvent>* events, bool block, std::string* err) override;
  int live_rows() const override { return int(rows_.size()) + int(pending_.size()); }
  uint64_t steps() const override { return steps_; }
  const char* name() const override { return "ggml"; }

 private:
  struct Layer {
    ggml_tensor *input_norm, *q, *k, *v, *o, *q_norm, *k_norm, *ff_norm, *gate, *up, *down;
  };
  // Keys and values of one row (or one voice's prompt), [head dim, positions, heads] per layer: a query's head reads
  // consecutive memory, which the CPU's prefetcher follows.
  struct Cache {
    Context context;
    Buffer buffer;
    std::vector<ggml_tensor*> keys, values;
    int capacity = 0, used = 0;
  };
  struct Row {
    lm::RowRequest request;
    RowSampler sampler;
    Cache cache;
    int prompt = 0, tokens = 0, silent = 0;
    int32_t last = 0;
    Row(const lm::RowRequest& r) : request(r), sampler(r.sampler, r.seed) {}
  };
  struct Part {  // consecutive new positions of one cache in a graph
    Cache* cache;
    int count;
  };

  void load(const LmConfig& config);
  Cache make_cache(int capacity) const;
  Cache copy(const Cache& from, int capacity) const;
  void grow(Cache& cache, int capacity) const {
    if (capacity > cache.capacity) cache = copy(cache, capacity);
  }
  void embed(int32_t token, float* out) const;
  // Runs the new positions of every part; `logits` gets the head of each part's last position.
  void forward(const std::vector<Part>& parts, const std::vector<float>& embeddings, float* logits);
  void extend(Cache& cache, const std::vector<int32_t>& ids, const std::vector<float>* speaker, float* logits);
  lm::Finish accept(Row& row, float* logits, int32_t* token);

  std::shared_ptr<const Device> device_;
  EngineFile file_;
  int max_rows_, max_context_;
  Context weights_, head_context_, projections_;
  std::vector<Buffer> buffers_;
  std::vector<Layer> layers_;
  ggml_tensor *norm_ = nullptr, *head_ = nullptr;
  const uint16_t* embedding_ = nullptr;  // [vocabulary][width] BF16 in the mapped file
  int64_t vocabulary_ = 0;
  GraphRunner graph_;

  std::map<int, Cache> voices_;
  int next_voice_ = 0;
  std::vector<std::unique_ptr<Row>> rows_;
  std::vector<lm::RowRequest> pending_;
  std::mutex mutex_;
  std::vector<uint64_t> cancelled_;
  std::atomic<uint64_t> steps_{0};
};

GgmlLm::GgmlLm(std::shared_ptr<const Device> device, const LmConfig& config)
    : device_(std::move(device)), file_(EngineFile::open(config.path)), max_rows_(config.max_rows), max_context_(config.max_context),
      graph_(*device_, size_t(kLayers) * (40 + 14 * size_t(config.max_rows)) + size_t(config.max_rows) + 64) {
  load(config);
}

void GgmlLm::load(const LmConfig& config) {
  if (!holds_ternary(config.ternary)) throw std::runtime_error("this format cannot hold the ternary weights");
  const auto require = [&](const char* key, int64_t want) {
    if (file_.meta_int(std::string("/config/") + key) != want)
      throw FormatError(std::string("unexpected ") + key + " in " + file_.path());
  };
  require("hidden_size", kWidth);
  require("intermediate_size", kFeedForward);
  require("num_hidden_layers", kLayers);
  require("num_attention_heads", kHeads);
  require("num_key_value_heads", kKeyHeads);
  const auto info = [&](const std::string& name) -> const TensorInfo& {
    const TensorInfo* t = file_.find(name);
    if (!t) throw FormatError("missing tensor " + name);
    return *t;
  };

  weights_.reset(ggml_init({ggml_tensor_overhead() * (size_t(kLayers) * 11 + 2), nullptr, true}));
  Context projections(ggml_init({ggml_tensor_overhead() * size_t(kLayers) * 7, nullptr, true}));
  std::vector<std::pair<const TensorInfo*, ggml_tensor*>> ternary;
  std::vector<std::pair<const uint16_t*, ggml_tensor*>> dense;
  const auto vector = [&](const std::string& name, int64_t size) {
    const TensorInfo& t = info(name);
    if (t.kind != TensorKind::kDense || t.dtype != DType::kBF16 || t.numel() != size) throw FormatError("bad tensor " + name);
    ggml_tensor* out = ggml_new_tensor_1d(weights_.get(), GGML_TYPE_F32, size);
    dense.emplace_back(reinterpret_cast<const uint16_t*>(t.data.ptr), out);
    return out;
  };
  const auto matrix = [&](const std::string& name, int64_t rows, int64_t columns) {
    const TensorInfo& t = info(name);
    if (t.kind != TensorKind::kTernary2 || t.rows() != rows || t.cols() != columns) throw FormatError("bad tensor " + name);
    ggml_tensor* out = ggml_new_tensor_2d(projections.get(), config.ternary, columns, rows);
    ternary.emplace_back(&t, out);
    return out;
  };
  for (int i = 0; i < kLayers; ++i) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    layers_.push_back({vector(p + "input_layernorm.weight", kWidth),
                       matrix(p + "self_attn.q_proj.weight", kWidth, kWidth),
                       matrix(p + "self_attn.k_proj.weight", kKeyWidth, kWidth),
                       matrix(p + "self_attn.v_proj.weight", kKeyWidth, kWidth),
                       matrix(p + "self_attn.o_proj.weight", kWidth, kWidth),
                       vector(p + "self_attn.q_norm.weight", kHeadDim), vector(p + "self_attn.k_norm.weight", kHeadDim),
                       vector(p + "post_attention_layernorm.weight", kWidth),
                       matrix(p + "mlp.gate_proj.weight", kFeedForward, kWidth),
                       matrix(p + "mlp.up_proj.weight", kFeedForward, kWidth),
                       matrix(p + "mlp.down_proj.weight", kWidth, kFeedForward)});
  }
  norm_ = vector("model.norm.weight", kWidth);
  const TensorInfo& table = info("model.embed_tokens.weight");
  if (table.dtype != DType::kBF16 || table.cols() != kWidth || table.rows() < lm::kSpeechStart + kHeadRows)
    throw FormatError("bad embedding table");
  embedding_ = reinterpret_cast<const uint16_t*>(table.data.ptr);
  vocabulary_ = table.rows();
  // The head is the audio part of the embedding table. ggml multiplies BF16 one value at a time on Arm CPUs, so there it
  // is held as F32; on x86-64 BF16 is the faster one.
#if defined(__aarch64__)
  const ggml_type head_type = device_->cpu() ? GGML_TYPE_F32 : GGML_TYPE_BF16;
#else
  const ggml_type head_type = GGML_TYPE_BF16;
#endif
  head_context_.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
  head_ = ggml_new_tensor_2d(head_context_.get(), head_type, kWidth, kHeadRows);

  buffers_.push_back(device_->allocate(weights_.get()));
  buffers_.push_back(device_->allocate(head_context_.get(), device_->weight_buffer_type(head_->type)));
  buffers_.push_back(device_->allocate(projections.get(), device_->weight_buffer_type(config.ternary)));
  for (auto& b : buffers_) ggml_backend_buffer_set_usage(b.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  std::vector<float> values(kWidth);
  for (const auto& [from, to] : dense) {
    for (int64_t i = 0; i < to->ne[0]; ++i) values[size_t(i)] = bf16_to_f32(from[i]);
    ggml_backend_tensor_set(to, values.data(), 0, ggml_nbytes(to));
  }
  const uint16_t* head = embedding_ + int64_t(lm::kSpeechStart) * kWidth;
  if (head_->type == GGML_TYPE_F32) {
    std::vector<float> rows(size_t(ggml_nelements(head_)));
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = bf16_to_f32(head[i]);
    ggml_backend_tensor_set(head_, rows.data(), 0, ggml_nbytes(head_));
  } else {
    ggml_backend_tensor_set(head_, head, 0, ggml_nbytes(head_));
  }
  // A plain CPU buffer is written in place; other buffers copy (or repack) each finished matrix.
  const bool in_place = device_->cpu() && ggml_backend_buffer_is_host(buffers_.back().get());
  std::atomic<size_t> next{0};
  std::string failure;
  std::mutex mutex;
  const auto work = [&] {
    std::vector<uint8_t> staged;
    for (size_t i; (i = next++) < ternary.size();) {
      const auto& [from, to] = ternary[i];
      try {
        if (!in_place) staged.resize(ggml_nbytes(to));
        convert_ternary(*from, config.ternary, 0, from->rows(), in_place ? to->data : staged.data());
        if (in_place) continue;
        std::unique_lock<std::mutex> lock(mutex, std::defer_lock);
        if (!device_->cpu()) lock.lock();
        ggml_backend_tensor_set(to, staged.data(), 0, staged.size());
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> lock(mutex);
        failure = e.what();
      }
    }
  };
  std::vector<std::thread> workers;
  for (int i = 1; i < device_->threads(); ++i) workers.emplace_back(work);
  work();
  for (auto& w : workers) w.join();
  if (!failure.empty()) throw FormatError(failure);
  projections_ = std::move(projections);
}

GgmlLm::Cache GgmlLm::make_cache(int capacity) const {
  Cache c;
  c.capacity = capacity;
  c.context.reset(ggml_init({ggml_tensor_overhead() * kLayers * 2, nullptr, true}));
  for (int i = 0; i < kLayers; ++i) {
    c.keys.push_back(ggml_new_tensor_3d(c.context.get(), kCacheType, kHeadDim, capacity, kKeyHeads));
    c.values.push_back(ggml_new_tensor_3d(c.context.get(), kCacheType, kHeadDim, capacity, kKeyHeads));
  }
  c.buffer = device_->allocate(c.context.get());
  return c;
}

GgmlLm::Cache GgmlLm::copy(const Cache& from, int capacity) const {
  Cache to = make_cache(std::min(max_context_, (capacity + kContextStep - 1) / kContextStep * kContextStep));
  to.used = from.used;
  std::vector<uint8_t> bytes(ggml_row_size(kCacheType, kHeadDim) * size_t(from.used));
  for (size_t i = 0; i < size_t(kLayers) && from.used > 0; ++i)
    for (const auto& [a, b] : {std::pair{from.keys[i], to.keys[i]}, std::pair{from.values[i], to.values[i]}}) {
      for (size_t head = 0; head < size_t(kKeyHeads); ++head) {
        ggml_backend_tensor_get(a, bytes.data(), head * a->nb[2], bytes.size());
        ggml_backend_tensor_set(b, bytes.data(), head * b->nb[2], bytes.size());
      }
    }
  return to;
}

void GgmlLm::embed(int32_t token, float* out) const {
  if (token < 0 || token >= vocabulary_) throw std::runtime_error("token outside the vocabulary");
  const uint16_t* row = embedding_ + int64_t(token) * kWidth;
  for (int i = 0; i < kWidth; ++i) out[i] = bf16_to_f32(row[i]);
}

void GgmlLm::forward(const std::vector<Part>& parts, const std::vector<float>& embeddings, float* logits) {
  int total = 0;
  for (const Part& p : parts) total += p.count;
  ggml_context* c = graph_.begin();
  ggml_tensor* input = ggml_new_tensor_2d(c, GGML_TYPE_F32, kWidth, total);
  ggml_tensor* positions = ggml_new_tensor_1d(c, GGML_TYPE_I32, total);
  ggml_tensor* last = ggml_new_tensor_1d(c, GGML_TYPE_I32, int64_t(parts.size()));
  ggml_set_input(input);
  ggml_set_input(positions);
  ggml_set_input(last);
  std::vector<ggml_tensor*> masks(parts.size(), nullptr);  // one query needs none: it sees every cached position
  for (size_t p = 0; p < parts.size(); ++p)
    if (parts[p].count > 1) {
      masks[p] = ggml_new_tensor_2d(c, GGML_TYPE_F16, parts[p].cache->used + parts[p].count, parts[p].count);
      ggml_set_input(masks[p]);
    }

  const auto norm = [&](ggml_tensor* x, ggml_tensor* w) { return ggml_mul(c, ggml_rms_norm(c, x, kNormEps), w); };
  const auto rotate = [&](ggml_tensor* x) {
    return ggml_rope_ext(c, x, positions, nullptr, kHeadDim, GGML_ROPE_TYPE_NEOX, 0, kRopeBase, 1, 0, 1, 0, 0);
  };
  ggml_tensor* x = input;
  for (int i = 0; i < kLayers; ++i) {
    const Layer& w = layers_[size_t(i)];
    ggml_tensor* h = norm(x, w.input_norm);
    ggml_tensor* q = rotate(norm(ggml_reshape_3d(c, ggml_mul_mat(c, w.q, h), kHeadDim, kHeads, total), w.q_norm));
    ggml_tensor* k = rotate(norm(ggml_reshape_3d(c, ggml_mul_mat(c, w.k, h), kHeadDim, kKeyHeads, total), w.k_norm));
    ggml_tensor* v = ggml_mul_mat(c, w.v, h);
    v = ggml_reshape_3d(c, v, kHeadDim, kKeyHeads, total);
    ggml_tensor* attended = nullptr;
    int at = 0;
    for (size_t p = 0; p < parts.size(); ++p) {
      const Cache& cache = *parts[p].cache;
      const int64_t n = parts[p].count, used = cache.used, seen = used + n;
      const auto by_head = [&](ggml_tensor* x, int64_t heads) {  // this part's [head dim, positions, heads]
        return ggml_permute(c, ggml_view_3d(c, x, kHeadDim, heads, n, x->nb[1], x->nb[2], size_t(at) * x->nb[2]), 0, 2, 1, 3);
      };
      const auto cached = [&](ggml_tensor* store, int64_t from, int64_t count) {
        return ggml_view_3d(c, store, kHeadDim, count, kKeyHeads, store->nb[1], store->nb[2], size_t(from) * store->nb[1]);
      };
      ggml_tensor *keys = cache.keys[size_t(i)], *values = cache.values[size_t(i)];
      ggml_build_forward_expand(graph_.graph(), ggml_cpy(c, by_head(k, kKeyHeads), cached(keys, used, n)));
      ggml_build_forward_expand(graph_.graph(), ggml_cpy(c, by_head(v, kKeyHeads), cached(values, used, n)));
      ggml_tensor* a = ggml_flash_attn_ext(c, by_head(q, kHeads), cached(keys, 0, seen), cached(values, 0, seen), masks[p],
                                           1.0f / std::sqrt(float(kHeadDim)), 0, 0);
      a = ggml_reshape_2d(c, a, kWidth, n);
      attended = attended ? ggml_concat(c, attended, a, 1) : a;
      at += int(n);
    }
    x = ggml_add(c, x, ggml_mul_mat(c, w.o, attended));
    if (i + 1 == kLayers) x = ggml_get_rows(c, x, last);  // only the last position of each part feeds the head
    h = norm(x, w.ff_norm);
    h = ggml_mul(c, ggml_silu(c, ggml_mul_mat(c, w.gate, h)), ggml_mul_mat(c, w.up, h));
    x = ggml_add(c, x, ggml_mul_mat(c, w.down, h));
  }
  ggml_tensor* out = ggml_mul_mat(c, head_, norm(x, norm_));
  ggml_set_output(out);
  ggml_build_forward_expand(graph_.graph(), out);
  graph_.allocate();

  ggml_backend_tensor_set(input, embeddings.data(), 0, ggml_nbytes(input));
  std::vector<int32_t> position, ends;
  for (size_t p = 0; p < parts.size(); ++p) {
    const int used = parts[p].cache->used, n = parts[p].count;
    for (int i = 0; i < n; ++i) position.push_back(used + i);
    ends.push_back(int32_t(position.size()) - 1);
    if (masks[p]) {
      std::vector<ggml_fp16_t> mask(size_t(used + n) * size_t(n), ggml_fp32_to_fp16(0));
      const ggml_fp16_t hidden = ggml_fp32_to_fp16(-INFINITY);
      for (int i = 0; i < n; ++i)
        std::fill(mask.begin() + int64_t(used + n) * i + used + i + 1, mask.begin() + int64_t(used + n) * (i + 1), hidden);
      ggml_backend_tensor_set(masks[p], mask.data(), 0, ggml_nbytes(masks[p]));
    }
  }
  ggml_backend_tensor_set(positions, position.data(), 0, ggml_nbytes(positions));
  ggml_backend_tensor_set(last, ends.data(), 0, ggml_nbytes(last));
  graph_.compute();
  if (logits) ggml_backend_tensor_get(out, logits, 0, ggml_nbytes(out));
  for (const Part& p : parts) p.cache->used += p.count;
}

void GgmlLm::extend(Cache& cache, const std::vector<int32_t>& ids, const std::vector<float>* speaker, float* logits) {
  std::vector<float> embeddings;
  for (size_t at = 0; at < ids.size(); at += kPrefillTokens) {
    const size_t n = std::min<size_t>(kPrefillTokens, ids.size() - at);
    embeddings.resize(n * kWidth);
    for (size_t i = 0; i < n; ++i) {
      float* to = embeddings.data() + i * kWidth;
      if (at + i == 0 && speaker) {
        for (int k = 0; k < kWidth; ++k) to[k] = round_through_bf16((*speaker)[size_t(k)]);
      } else {
        embed(ids[at + i], to);
      }
    }
    forward({{&cache, int(n)}}, embeddings, logits);
  }
}

int GgmlLm::add_voice(const std::vector<float>& speaker, const std::vector<int32_t>& prefix, std::string* err) {
  try {
    if (speaker.size() != size_t(kWidth) || prefix.empty() || int(prefix.size()) >= max_context_)
      throw std::runtime_error("bad voice prompt");
    Cache cache = make_cache(int(prefix.size()));
    std::vector<float> logits(kHeadRows);
    extend(cache, prefix, &speaker, logits.data());
    voices_.emplace(next_voice_, std::move(cache));
    return next_voice_++;
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return -1;
  }
}

int GgmlLm::submit(const lm::RowRequest& r, std::string* err) {
  const auto voice = voices_.find(r.voice);
  const char* problem = nullptr;
  if (r.suffix.empty()) problem = "empty prompt";
  else if (r.voice >= 0 && voice == voices_.end()) problem = "unknown voice";
  else if (r.voice < 0 && !r.speaker_bf16.empty()) problem = "a speaker vector needs a voice";
  else if ((r.voice >= 0 ? voice->second.used : 0) + int(r.suffix.size()) >= max_context_) problem = "prompt longer than the context";
  else if (r.budget < 1) problem = "budget must be >= 1";
  else if (live_rows() >= max_rows_) problem = "engine full";
  if (problem) {
    if (err) *err = problem;
    return -1;
  }
  pending_.push_back(r);
  return 0;
}

// The stop rules of src/lm/lm_device.cu, in the same order.
lm::Finish GgmlLm::accept(Row& row, float* logits, int32_t* token) {
  const lm::RowRequest& r = row.request;
  int32_t t = row.sampler.draw(logits);
  const int n = ++row.tokens;
  if (int(r.forced.size()) >= n) row.sampler.replace_last(t = r.forced[size_t(n) - 1]);
  if (t >= lm::kAudioIdBase && silent_id(t - lm::kAudioIdBase)) ++row.silent;
  *token = row.last = t;
  if (t == lm::kSpeechEnd) return lm::Finish::kEos;
  if (t == lm::kStopToken) return lm::Finish::kStop;
  if (r.demo && n >= r.budget) return lm::Finish::kBudget;
  if (r.sampler.max_new_tokens > 0 && n >= r.sampler.max_new_tokens) return lm::Finish::kMaxNewTokens;
  if (int64_t(n) >= int64_t(r.budget) * kCeilingFactor) return lm::Finish::kCeiling;
  if (n - row.silent >= r.budget) return lm::Finish::kBudget;
  if (r.demo_chunked && row.prompt + n >= max_context_ - kSlotMargin) return lm::Finish::kCeiling;
  if (row.prompt + n >= max_context_) return lm::Finish::kCeiling;
  return lm::Finish::kNone;
}

int GgmlLm::pump(std::vector<lm::TokenEvent>* events, bool, std::string* err) {
  const size_t before = events->size();
  try {
    std::vector<uint64_t> cancelled;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      cancelled.swap(cancelled_);
    }
    for (uint64_t tag : cancelled) {
      for (auto it = rows_.begin(); it != rows_.end(); ++it)
        if ((*it)->request.tag == tag) {
          events->push_back({tag, 0, (*it)->tokens, lm::Finish::kCancelled});
          rows_.erase(it);
          break;
        }
      for (auto it = pending_.begin(); it != pending_.end(); ++it)
        if (it->tag == tag) {
          events->push_back({tag, 0, 0, lm::Finish::kCancelled});
          pending_.erase(it);
          break;
        }
    }
    std::vector<float> logits;
    std::vector<std::unique_ptr<Row>> running;
    const auto deliver = [&](std::unique_ptr<Row> row, float* scores) {
      int32_t token;
      const lm::Finish finish = accept(*row, scores, &token);
      events->push_back({row->request.tag, token, row->tokens, finish});
      if (finish == lm::Finish::kNone) running.push_back(std::move(row));
    };
    if (!rows_.empty()) {  // one decode step of every running row
      std::vector<Part> parts;
      std::vector<float> embeddings(rows_.size() * kWidth);
      for (size_t i = 0; i < rows_.size(); ++i) {
        grow(rows_[i]->cache, rows_[i]->cache.used + 1);
        embed(rows_[i]->last, embeddings.data() + i * kWidth);
        parts.push_back({&rows_[i]->cache, 1});
      }
      logits.resize(rows_.size() * kHeadRows);
      forward(parts, embeddings, logits.data());
      ++steps_;
      for (size_t i = 0; i < rows_.size(); ++i) deliver(std::move(rows_[i]), logits.data() + i * kHeadRows);
    }
    rows_ = std::move(running);
    running.clear();
    std::vector<lm::RowRequest> admitted;
    admitted.swap(pending_);
    for (const lm::RowRequest& request : admitted) {
      auto row = std::make_unique<Row>(request);
      const std::vector<int32_t> suffix(request.suffix.begin(), request.suffix.end());
      const auto voice = voices_.find(request.voice);
      row->prompt = int(suffix.size()) + (voice == voices_.end() ? 0 : voice->second.used);
      if (voice != voices_.end()) {
        row->cache = copy(voice->second, row->prompt + kContextStep);  // room for the text and the first tokens
      } else {
        row->cache = make_cache(std::min(max_context_, row->prompt + kContextStep));
      }
      logits.resize(kHeadRows);
      extend(row->cache, suffix, nullptr, logits.data());
      deliver(std::move(row), logits.data());
    }
    for (auto& row : running) rows_.push_back(std::move(row));
  } catch (const std::exception& e) {
    if (err) *err = e.what();
    return -1;
  }
  return int(events->size() - before);
}

}  // namespace

std::unique_ptr<engine::LmBackend> make_lm(std::shared_ptr<const Device> device, const LmConfig& config) {
  return std::make_unique<GgmlLm>(std::move(device), config);
}

}  // namespace kt2n::gg
