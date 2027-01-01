// The ACE-Step 1.5 planner: a Qwen3 language model that writes the song's metadata between <think> tags, then five
// audio codes a second. The publisher's two phases, constrained decoding and CFG, written here for ggml.
#include "ace_step_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <random>
#include <set>

namespace vc::media::ace {
namespace {

constexpr int kEos = 151645, kThinkOpen = 151667, kThinkClose = 151668, kFirstCode = 151669, kCodes = 64000;
constexpr int kVocab = 217204, kLayers = 28, kKvHeads = 8;
constexpr float kBanned = -std::numeric_limits<float>::infinity();
const char* const kLanguages[] = {"ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he",
                                  "hi", "hr", "ht", "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no",
                                  "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr", "sv", "sw", "ta", "te", "th", "tl", "tr",
                                  "uk", "ur", "vi", "yue", "zh", "unknown"};

std::string chat(const std::string& user) {
  return "<|im_start|>system\n# Instruction\nGenerate audio semantic tokens based on the given conditions:\n\n<|im_end|>\n"
         "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n";
}

size_t characters(std::string_view text) {
  return size_t(std::count_if(text.begin(), text.end(), [](char c) { return (c & 0xC0) != 0x80; }));
}

// One "key: value" line as PyYAML's dump writes it (allow_unicode): plain or single-quoted, folded after column 80. The
// publisher puts the planner's metadata into the next prompt in this form.
std::string yaml_line(const std::string& key, const std::string& value, bool number) {
  static const std::set<std::string> other_types = {"~", "null", "Null", "NULL", "true", "True", "TRUE", "false", "False",
                                                    "FALSE", "yes", "Yes", "YES", "no", "No", "NO", "on", "On", "ON",
                                                    "off", "Off", "OFF"};
  bool quoted = false;
  if (!number) {
    const auto first = value.empty() ? '\0' : value[0];
    const bool digits = !value.empty() && value.find_first_not_of("0123456789.+-_") == std::string::npos &&
                        value.find_first_of("0123456789") != std::string::npos;
    quoted = value.empty() || other_types.count(value) || digits || std::string_view("#,[]{}&*!|>'\"%@`").find(first) != std::string_view::npos ||
             ((first == '?' || first == ':' || first == '-') && (value.size() == 1 || value[1] == ' ')) ||
             value.find(": ") != std::string::npos || value.back() == ':' || value.find(" #") != std::string::npos ||
             value.front() == ' ' || value.back() == ' ' || value.starts_with("---") || value.starts_with("...");
  }
  std::string out = key + ": ";
  size_t column = characters(out);
  if (quoted) out += '\'', ++column;
  const size_t n = value.size();
  size_t start = 0;
  bool spaces = false;
  const auto write = [&](size_t end) {
    for (size_t i = start; i < end; ++i) {
      out += value[i];
      if (quoted && value[i] == '\'') out += '\'', ++column;
    }
    column += characters(std::string_view(value).substr(start, end - start));
    start = end;
  };
  for (size_t end = 0; end <= n; ++end) {
    const int ch = end < n ? static_cast<unsigned char>(value[end]) : -1;
    if (spaces) {
      if (ch != ' ') {
        if (start + 1 == end && column > 80 && (!quoted || (start != 0 && end != n))) {
          out += "\n  ", column = 2, start = end;
        } else {
          write(end);
        }
      }
    } else if (ch == -1 || ch == ' ') {
      write(end);
    }
    if (ch != -1) spaces = ch == ' ';
  }
  if (quoted) out += '\'';
  return out + "\n";
}

// The publisher's sampling order: repetition penalty (on the logits), top-k, top-p, then temperature and a draw.
struct Sampler {
  float temperature, top_p, repetition;
  int top_k;
  std::mt19937_64 random;

  Sampler(const AceStepRequest& request, uint64_t seed)
      : temperature(request.lm_temperature), top_p(request.lm_top_p), repetition(request.lm_repetition_penalty),
        top_k(request.lm_top_k), random(seed) {}

  // The smallest logit that stays in the nucleus: the highest-probability set whose mass exceeds p.
  float nucleus(const std::vector<float>& logits, float highest) {
    masses_.clear();
    double total = 0;
    for (float value : logits) {
      if (value == kBanned) continue;
      const double mass = std::exp(double(value - highest));
      masses_.push_back({value, mass});
      total += mass;
    }
    const double wanted = top_p * total;
    double kept = 0;
    auto first = masses_.begin(), last = masses_.end();
    while (first != last) {
      const auto pivot = *(first + (last - first) / 2);
      auto above = std::partition(first, last, [&](const LogMass& entry) { return entry.logit > pivot.logit; });
      auto equal = std::partition(above, last, [&](const LogMass& entry) { return entry.logit == pivot.logit; });
      double mass = 0;
      for (auto it = first; it != above; ++it) mass += it->mass;
      if (kept + mass > wanted) {
        last = above;
        continue;
      }
      mass += double(equal - above) * pivot.mass;
      if (kept + mass > wanted) return pivot.logit;
      kept += mass, first = equal;
    }
    return kBanned;
  }

  size_t draw(std::vector<float>& logits) {
    size_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i)
      if (logits[i] > logits[best]) best = i;
    const float highest = logits[best];
    if (!std::isfinite(highest)) throw std::runtime_error("ACE-Step planner: no token is allowed, or the logits are not finite");
    if (!(temperature > 0)) return best;
    if (top_k > 0 && size_t(top_k) < logits.size()) {
      scratch_ = logits;
      std::nth_element(scratch_.begin(), scratch_.begin() + (top_k - 1), scratch_.end(), std::greater<float>());
      const float kth = scratch_[size_t(top_k) - 1];
      for (float& value : logits)
        if (value < kth) value = kBanned;
    }
    const float lowest = top_p > 0 && top_p < 1 ? nucleus(logits, highest) : kBanned;
    probability_.resize(logits.size());
    double total = 0;
    for (size_t i = 0; i < logits.size(); ++i) {
      const bool stays = logits[i] != kBanned && logits[i] >= lowest;
      probability_[i] = stays ? std::exp(double(logits[i] - highest) / temperature) : 0.0;
      total += probability_[i];
    }
    double left = std::uniform_real_distribution<double>(0.0, total)(random);
    for (size_t i = 0; i < probability_.size(); ++i)
      if ((left -= probability_[i]) < 0) return i;
    return best;
  }

 private:
  struct LogMass {
    float logit;
    double mass;
  };
  std::vector<LogMass> masses_;
  std::vector<float> scratch_;
  std::vector<double> probability_;
};

enum class Rows { text, codes, all };

}  // namespace

struct Planner::Impl {
  std::filesystem::path file;
  ggml_backend* backend;
  Runner runner;
  QwenImageTokenizer tokenizer;
  std::optional<Weights> weights;
  ggml_tensor* embedding = nullptr;
  std::vector<Layer> layers;
  ggml_tensor* final_norm = nullptr;

  Impl(const std::filesystem::path& file, ggml_backend* backend) : file(file), backend(backend), runner(backend), tokenizer(file) {}

  void load() {
    if (weights) return;
    weights.emplace(file, backend);
    embedding = weights->at("embed_tokens.weight");
    if (embedding->ne[1] != kVocab) throw std::runtime_error("not an ACE-Step planner file: " + file.string());
    layers.clear();
    for (int i = 0; i < kLayers; ++i) layers.push_back(layer_weights(*weights, "layers." + std::to_string(i) + "."));
    final_norm = weights->at("norm.weight");
    weights->load();
  }

  // The KV cache and left-padded token histories of one generation: one sequence, or two for CFG.
  struct Session {
    struct Step {
      int count;
      int window;
      Rows rows;
      Context context;
      ggml_tensor* ids;
      ggml_tensor* at;
      ggml_tensor* cosine;
      ggml_tensor* sine;
      ggml_tensor* mask;
      ggml_cgraph* graph;
      ggml_tensor* output;
    };

    Impl& lm;
    std::vector<std::vector<int32_t>> tokens;
    std::vector<int> padding;
    int capacity, evaluated = 0;
    Context cache;
    dit::Buffer buffer{nullptr, &ggml_backend_buffer_free};
    std::vector<ggml_tensor*> keys, values;
    std::optional<Step> step;

    Session(Impl& lm, std::vector<std::vector<int32_t>> prompts, int more)
        : lm(lm), tokens(std::move(prompts)), cache(context(2 * kLayers)) {
      size_t longest = 0;
      for (const auto& prompt : tokens) longest = std::max(longest, prompt.size());
      for (auto& prompt : tokens) {
        padding.push_back(int(longest - prompt.size()));
        prompt.insert(prompt.begin(), longest - prompt.size(), kEos);
      }
      capacity = int((longest + size_t(more) + 255) / 256 * 256);
      for (auto* list : {&keys, &values})
        for (int i = 0; i < kLayers; ++i)
          list->push_back(ggml_new_tensor_2d(cache.get(), GGML_TYPE_F16, kHead * kKvHeads, int64_t(capacity) * tokens.size()));
      buffer.reset(ggml_backend_alloc_ctx_tensors(cache.get(), lm.backend));
      if (!buffer) throw std::runtime_error("ACE-Step planner cache does not fit on the device");
      ggml_backend_buffer_clear(buffer.get(), 0);
    }

    void append(int32_t token) {
      for (auto& sequence : tokens) sequence.push_back(token);
    }

    Step build_step(int count, int window, Rows rows) {
      const int sequences = int(tokens.size());
      auto owned = context(4096);
      auto* c = owned.get();
      auto* ids = input(c, GGML_TYPE_I32, int64_t(count) * sequences);
      auto* at = input(c, GGML_TYPE_I32, int64_t(count) * sequences);
      auto* cosine = input(c, GGML_TYPE_F32, kHead / 2, 1, count);
      auto* sine = input(c, GGML_TYPE_F32, kHead / 2, 1, count);
      // The window is a whole number of 256 rows, so that the graph keeps its shape; the mask hides the unwritten ones.
      auto* mask = input(c, GGML_TYPE_F16, window, count, 1, sequences);
      auto* rows_in = ggml_get_rows(c, lm.embedding, ids);
      if (rows_in->type != GGML_TYPE_F32) rows_in = ggml_cast(c, rows_in, GGML_TYPE_F32);
      auto* x = ggml_reshape_3d(c, rows_in, lm.embedding->ne[0], count, sequences);
      const auto cached = [&](ggml_tensor* stored) {
        return ggml_view_4d(c, stored, kHead, window, kKvHeads, sequences, stored->nb[1], kHead * ggml_element_size(stored),
                            capacity * stored->nb[1], 0);
      };
      for (int i = 0; i < kLayers; ++i) {
        const auto& layer = lm.layers[size_t(i)];
        auto* h = norm(c, x, layer.norm1);
        auto* q = by_head(c, query_heads(c, layer.self.q, layer.self.norm_q, h, cosine, sine));
        const auto store = [&](ggml_tensor* kv, ggml_tensor* rows_of) {
          auto* flat = ggml_reshape_2d(c, ggml_cont(c, kv), kHead * kKvHeads, int64_t(count) * sequences);
          return ggml_set_rows(c, rows_of, flat, at);
        };
        auto* k = store(query_heads(c, layer.self.k, layer.self.norm_k, h, cosine, sine), lm_keys(i));
        auto* v = store(split_heads(c, matmul(c, layer.self.v, h)), lm_values(i));
        auto* attended = attend(c, q, cached(k), cached(v), mask);
        x = ggml_add(c, x, matmul(c, layer.self.out, attended));
        x = ggml_add(c, x, mlp(c, layer.mlp, norm(c, x, layer.norm2)));
      }
      auto* last = ggml_cont(c, ggml_view_2d(c, x, x->ne[0], sequences, x->nb[2], (count - 1) * x->nb[1]));
      auto* h = norm(c, last, lm.final_norm);
      // The output matrix is the embedding table. Only the rows that may be chosen are multiplied.
      const auto product = [&](int first, int number) {
        return ggml_mul_mat(c, ggml_view_2d(c, lm.embedding, lm.embedding->ne[0], number, lm.embedding->nb[1],
                                            first * lm.embedding->nb[1]), h);
      };
      auto* out = rows == Rows::text ? product(0, kFirstCode)
                  : rows == Rows::all ? product(0, kVocab)
                                      : ggml_concat(c, product(kFirstCode, kCodes), product(kEos, 1), 0);
      auto* built = graph(c);
      output(built, out);
      lm.runner.allocate(built);
      return {count, window, rows, std::move(owned), ids, at, cosine, sine, mask, built, out};
    }

    // Runs the tokens not yet in the cache and returns the logits after each sequence's last one.
    std::vector<std::vector<float>> logits(Rows rows) {
      const int sequences = int(tokens.size()), end = int(tokens[0].size()), count = end - evaluated;
      if (count <= 0 || end > capacity) throw std::logic_error("ACE-Step planner step out of range");
      const int window = std::min(capacity, (end + 255) / 256 * 256);
      // A decode token can reuse the allocated graph until the attention window or output rows change.
      // The positions, token IDs and attention mask are still uploaded for every step.
      if (!step || step->count != count || step->window != window || step->rows != rows)
        step = build_step(count, window, rows);
      const auto& work = *step;
      std::vector<int32_t> values_ids, positions;
      for (int s = 0; s < sequences; ++s)
        for (int t = 0; t < count; ++t) {
          values_ids.push_back(tokens[size_t(s)][size_t(evaluated + t)]);
          positions.push_back(s * capacity + evaluated + t);
        }
      set(work.ids, values_ids);
      set(work.at, positions);
      // Positions count from the padded start: rotary attention only sees their differences.
      std::vector<float> cos_values, sin_values;
      rotary_table(count, evaluated, cos_values, sin_values);
      set(work.cosine, cos_values);
      set(work.sine, sin_values);
      std::vector<float> seen(size_t(window) * count * sequences, kBanned);
      for (int s = 0; s < sequences; ++s)
        for (int t = 0; t < count; ++t) {
          float* row = seen.data() + (size_t(s) * count + t) * window;
          const int position = evaluated + t;
          for (int key = padding[size_t(s)]; key <= position; ++key) row[key] = 0;
          row[position] = 0;  // a padding token sees itself, so that no row is empty
        }
      set_mask(work.mask, seen);
      lm.runner.compute(work.graph);
      evaluated = end;
      const auto all = get(work.output);
      std::vector<std::vector<float>> result;
      const size_t width = all.size() / size_t(sequences);
      for (int s = 0; s < sequences; ++s) result.emplace_back(all.begin() + s * width, all.begin() + (s + 1) * width);
      return result;
    }

    ggml_tensor* lm_keys(int i) { return keys[size_t(i)]; }
    ggml_tensor* lm_values(int i) { return values[size_t(i)]; }
  };

  std::string text(int id) const { return tokenizer.decode(std::span<const int32_t>(&id, 1)); }
};

Planner::Planner(const std::filesystem::path& file, ggml_backend* backend) : impl_(std::make_unique<Impl>(file, backend)) {}
Planner::~Planner() = default;

size_t Planner::bytes() const {
  size_t total = 0;
  for (const auto& [name, record] : read_gguf_records(impl_->file)) total += record.bytes;
  return total;
}

void Planner::load() { impl_->load(); }

void Planner::release() {
  impl_->weights.reset();
  impl_->runner.release();
}

Plan Planner::plan(const AceStepRequest& request, const std::function<void()>& cancel,
                   const std::function<void(int, int)>& progress) {
  auto& lm = *impl_;
  lm.load();
  const auto encode = [&](const std::string& text) { return lm.tokenizer.tokenize(text); };
  const int newline = encode("\n").at(0);
  const auto check = [&] {
    if (cancel) cancel();
  };

  Plan plan;
  plan.caption = request.caption;
  plan.language = request.vocal_language;
  plan.keyscale = request.keyscale;
  plan.timesignature = request.timesignature;
  plan.bpm = request.bpm;
  plan.duration = request.duration;

  const std::string question = "# Caption\n" + request.caption + "\n\n# Lyric\n" + request.lyrics + "\n";

  // Phase 1: the metadata, in the order the publisher's training wrote it. The fields the user gave are written as given.
  std::map<std::string, std::string> fields;
  std::map<std::string, std::string> given;
  if (request.bpm > 0) given["bpm"] = std::to_string(request.bpm);
  if (request.duration > 0) given["duration"] = std::to_string(int(request.duration));
  if (!request.keyscale.empty()) given["keyscale"] = request.keyscale;
  if (!request.timesignature.empty()) given["timesignature"] = request.timesignature;
  {
    Impl::Session session(lm, {encode(chat(question))}, 1100);
    Sampler sampler(request, request.seed);
    int written = 0;
    const auto penalise = [&](std::vector<float>& logits) {
      if (sampler.repetition == 1) return;
      std::set<int> seen(session.tokens[0].begin(), session.tokens[0].end());
      for (int id : seen)
        if (size_t(id) < logits.size()) logits[size_t(id)] *= logits[size_t(id)] < 0 ? sampler.repetition : 1 / sampler.repetition;
    };
    // allowed: the only tokens that may be drawn (one is taken without running the model); empty: any.
    const auto draw = [&](const std::set<int>& allowed, const std::function<void(std::vector<float>&)>& edit = {}) {
      check();
      if (allowed.size() == 1) {
        session.append(*allowed.begin());
        return *allowed.begin();
      }
      auto logits = std::move(session.logits(Rows::text)[0]);
      if (edit) edit(logits);
      if (!allowed.empty()) {
        std::vector<float> only(logits.size(), kBanned);
        for (int id : allowed) only[size_t(id)] = logits[size_t(id)];
        logits.swap(only);
      }
      penalise(logits);
      const int token = int(sampler.draw(logits));
      session.append(token);
      if (progress) progress(++written, 0);
      return token;
    };
    const auto force = [&](const std::string& value) {
      for (int token : encode(value)) session.append(token);
    };
    // The publisher's own field names: each step takes the longest prefix of what is left that is a single token, which
    // is not always the tokenizer's split ("bp" "m" ":" where it writes "b" "pm" ":").
    const auto name_tokens = [&](std::string_view left) {
      while (!left.empty()) {
        size_t length = left.size();
        std::vector<int32_t> tokens;
        for (; length > 0; --length)
          if ((tokens = encode(std::string(left.substr(0, length)))).size() == 1) break;
        if (length == 0) throw std::logic_error("ACE-Step planner: no token starts a field name");
        session.append(tokens[0]);
        left.remove_prefix(length);
      }
    };
    // One of `choices`, each written as " value", then a new line.
    const auto choose = [&](const std::vector<std::string>& choices) {
      std::vector<std::vector<int32_t>> options;
      for (const auto& choice : choices) options.push_back(encode(" " + choice));
      std::vector<int> prefix;
      for (;;) {
        std::set<int> allowed;
        for (const auto& option : options)
          if (option.size() >= prefix.size() && std::equal(prefix.begin(), prefix.end(), option.begin()))
            allowed.insert(option.size() == prefix.size() ? newline : option[prefix.size()]);
        const int token = draw(allowed);
        if (token == newline) break;
        prefix.push_back(token);
      }
      for (size_t i = 0; i < options.size(); ++i)
        if (std::equal(prefix.begin(), prefix.end(), options[i].begin(), options[i].end())) return choices[i];
      throw std::logic_error("ACE-Step planner left the allowed values");
    };
    const auto range = [](int first, int last) {
      std::vector<std::string> values;
      for (int v = first; v <= last; ++v) values.push_back(std::to_string(v));
      return values;
    };

    if (!request.constrained) {
      std::string written_text;
      for (int step = 0; step < 1024; ++step) {
        const int token = draw({});
        if (token == kThinkClose || token == kEos) break;
        written_text += lm.text(token);
      }
      // The publisher's parse_lm_output: "key: value" lines, a value continuing on indented lines.
      std::string key;
      for (size_t at = 0; at < written_text.size();) {
        const size_t next = std::min(written_text.find('\n', at), written_text.size());
        const std::string line = written_text.substr(at, next - at);
        at = next + 1;
        const auto colon = line.find(':');
        if (!line.empty() && line[0] != ' ' && colon != std::string::npos) {
          key = line.substr(0, colon);
          const auto value = line.find_first_not_of(' ', colon + 1);
          if (value != std::string::npos) fields[key] = line.substr(value);
        } else if (!key.empty() && line.find_first_not_of(' ') != std::string::npos) {
          fields[key] += (fields[key].empty() ? "" : " ") + line.substr(line.find_first_not_of(' '));
        }
      }
    } else {
      session.append(kThinkOpen);
      name_tokens("\n");
      const auto field = [&](const std::string& name, const std::vector<std::string>& choices) {
        name_tokens(name + ":");
        if (given.count(name)) {
          force(" " + given[name] + "\n");
          fields[name] = given[name];
        } else {
          fields[name] = choose(choices);
        }
      };
      field("bpm", range(30, 300));
      if (request.use_cot_caption) {
        name_tokens("caption:");
        std::string caption;
        const int backtick = encode("`").at(0);
        bool after_newline = false;
        for (int step = 0; step < 512; ++step) {
          bool ended = false;
          const int token = draw({}, [&](std::vector<float>& logits) {
            logits[size_t(backtick)] = kBanned;
            if (!after_newline) return;
            // A line that does not start indented is the next field: the caption is over.
            const auto best = std::max_element(logits.begin(), logits.end()) - logits.begin();
            const auto piece = lm.text(int(best));
            if (!piece.empty() && piece[0] != ' ' && piece[0] != '\t') ended = true;
          });
          if (ended || token == kEos) {
            session.tokens[0].pop_back();  // not in the cache yet
            break;
          }
          const auto piece = lm.text(token);
          caption += piece;
          after_newline = piece.find('\n') != std::string::npos;
        }
        if (caption.empty() || caption.back() != '\n') force("\n"), caption += "\n";
        // Its lines stripped and joined by spaces.
        std::string joined;
        for (size_t at = 0; at < caption.size();) {
          const size_t next = std::min(caption.find('\n', at), caption.size());
          const auto first = caption.find_first_not_of(" \t\r", at);
          if (first < next) {
            const auto last = caption.find_last_not_of(" \t\r", next - 1);
            joined += (joined.empty() ? "" : " ") + caption.substr(first, last - first + 1);
          }
          at = next + 1;
        }
        fields["caption"] = joined;
      }
      field("duration", range(10, 600));
      std::vector<std::string> keys;
      for (const char* note : {"A", "B", "C", "D", "E", "F", "G"})
        for (const char* accidental : {"", "#", "b", "\xE2\x99\xAF", "\xE2\x99\xAD"})
          for (const char* mode : {" major", " minor"}) keys.push_back(std::string(note) + accidental + mode);
      field("keyscale", keys);
      if (request.use_cot_language) field("language", {std::begin(kLanguages), std::end(kLanguages)});
      field("timesignature", {"2", "3", "4", "6"});
    }
  }

  const auto integer = [](const std::string& value) { return std::atoi(value.c_str()); };
  if (plan.bpm <= 0 && fields.count("bpm")) plan.bpm = integer(fields["bpm"]);
  if (plan.keyscale.empty() && fields.count("keyscale")) plan.keyscale = fields["keyscale"];
  if (plan.timesignature.empty() && fields.count("timesignature")) plan.timesignature = fields["timesignature"];
  if (plan.duration <= 0 && fields.count("duration")) plan.duration = integer(fields["duration"]);
  if (request.use_cot_caption && fields.count("caption") && !fields["caption"].empty()) plan.caption = fields["caption"];
  // The publisher reads the language it detected under another name, so the lyrics keep the one asked for.
  if (const char* trace = std::getenv("ACE_STEP_TRACE"); trace && *trace)
    for (const auto& [name, value] : fields) std::fprintf(stderr, "ace-step plan %s: %s\n", name.c_str(), value.c_str());
  if (!request.thinking) return plan;

  // Phase 2: the audio codes, with CFG against the same prompt without the caption, lyrics and metadata.
  std::string metadata;
  for (const char* name : {"bpm", "caption", "duration", "keyscale", "language", "timesignature"}) {
    if (!fields.count(name)) continue;
    auto value = fields[name];
    if (std::string_view(name) == "timesignature" && value.ends_with("/4")) value.resize(value.size() - 2);
    const bool number = !value.empty() && value.find_first_not_of("0123456789") == std::string::npos;
    metadata += yaml_line(name, value, number);
  }
  if (!metadata.empty()) metadata.pop_back();
  std::vector<std::vector<int32_t>> prompts{encode(chat(question) + "<think>\n" + metadata + "\n</think>\n\n")};
  if (request.lm_cfg_scale > 1) {
    const auto& negative = request.lm_negative_prompt.empty() ? std::string("NO USER INPUT") : request.lm_negative_prompt;
    prompts.push_back(encode(chat(negative) + "<think>\n\n</think>\n\n"));
  }
  const int wanted = plan.duration > 0 ? int(plan.duration * 5) : 0;
  const int most = wanted > 0 ? wanted : 3000;
  Impl::Session session(lm, std::move(prompts), most);
  Sampler sampler(request, request.seed + 1);
  const Rows rows = request.constrained ? Rows::codes : Rows::all;
  for (int step = 0; step < most + 10 && int(plan.codes.size()) < most; ++step) {
    check();
    auto outputs = session.logits(rows);
    auto& logits = outputs[0];
    if (outputs.size() > 1)
      for (size_t i = 0; i < logits.size(); ++i) logits[i] = outputs[1][i] + request.lm_cfg_scale * (logits[i] - outputs[1][i]);
    for (float& value : logits)
      if (std::isnan(value)) value = kBanned;
    // Rows::codes: the codes, then the end of sequence, which waits until a given length is complete.
    const size_t end_row = rows == Rows::codes ? size_t(kCodes) : size_t(kEos);
    if (request.constrained && wanted > 0) logits[end_row] = kBanned;
    if (sampler.repetition != 1) {
      std::set<int> seen(session.tokens[0].begin(), session.tokens[0].end());
      for (int id : seen) {
        const int row = rows == Rows::all ? id : id >= kFirstCode && id < kFirstCode + kCodes ? id - kFirstCode
                                                  : id == kEos ? kCodes : -1;
        if (row >= 0) logits[size_t(row)] *= logits[size_t(row)] < 0 ? sampler.repetition : 1 / sampler.repetition;
      }
    }
    const int row = int(sampler.draw(logits));
    const int token = rows == Rows::all ? row : row == kCodes ? kEos : kFirstCode + row;
    if (token == kEos) break;
    if (token >= kFirstCode && token < kFirstCode + kCodes) plan.codes.push_back(token - kFirstCode);
    if (int(plan.codes.size()) < most) session.append(token);
    if (progress) progress(int(plan.codes.size()), wanted);
  }
  if (plan.codes.empty()) throw std::runtime_error("ACE-Step planner wrote no audio codes");
  return plan;
}

}  // namespace vc::media::ace
