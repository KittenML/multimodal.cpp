#include "render_ggml.h"

#include <algorithm>
#include <chrono>
#include <map>
#include <stdexcept>

#include "decoder.h"
#include "kt2n/render/rng.h"
#include "kt2n/render/state.h"

namespace kt2n::gg {
namespace {

using render::kMel;

class GgmlRender final : public engine::RenderBackend {
 public:
  GgmlRender(std::shared_ptr<const Device> device, const std::string& path, ggml_type estimator)
      : device_(std::move(device)), decoder_(*device_, path, estimator) {}

  int add_voice(const std::vector<int32_t>& tokens, const std::vector<float>& mel, const std::vector<float>& embedding,
                std::string* err) override {
    return guarded(err, [&] {
      if (mel.size() != 2 * tokens.size() * size_t(kMel)) throw std::runtime_error("bad voice prompt");
      Voice v;
      v.tokens = tokens;
      v.mel = mel;
      v.speaker = decoder_.speaker(embedding);
      v.noise.resize(mel.size());
      render::draw_voice_prompt_noise(int32_t(2 * tokens.size()), v.noise.data(), int32_t(2 * tokens.size()));
      voices_.emplace(next_voice_, std::move(v));
      return next_voice_++;
    });
  }

  int remove_voice(int voice, std::string* err) override {
    for (const auto& [key, row] : rows_)
      if (row.voice == voice) return -2;
    if (voices_.erase(voice)) return 0;
    if (err) *err = "unknown voice";
    return -1;
  }

  int prepare_prefix(int voice, std::string* err) override {
    return guarded(err, [&] { return build_prefix(voices_.at(voice)), 0; });
  }

  int open_row(uint64_t key, int voice, uint64_t seed, int budget, bool demo, std::string* err) override {
    return guarded(err, [&] {
      Voice& v = voices_.at(voice);
      Row row(&plan_);
      row.voice = voice;
      row.seed = seed;
      row.budget = budget;
      const int prompt = int(2 * v.tokens.size());
      row.noise_frames = render::target_noise_width(budget);
      row.noise.resize(size_t(row.noise_frames) * kMel);
      render::draw_row_target_noise(seed, prompt, budget, row.noise.data(), row.noise_frames);
      if (!demo) {
        build_prefix(v);
        // Room for twice the budget, where a row's speech must end; memory is taken as the row reaches it.
        try {
          row.state = decoder_.make_state(int(v.tokens.size()) + 2 * budget + 2 * render::kLookahead);
        } catch (const OutOfMemory&) {
          if (rows_.empty()) throw;
          return engine::kRenderBackpressure;  // the request waits for an open row to end
        }
        if (v.prefix.past > 0) decoder_.copy_prefix(v.prefix, row.state);
      }
      rows_.insert_or_assign(key, std::move(row));
      return 0;
    });
  }
  void close_row(uint64_t key) override { rows_.erase(key); }

  int extend_noise(uint64_t key, std::string* err) override {
    return guarded(err, [&] {
      Row& row = rows_.at(key);
      const int wide = std::max(row.noise_frames, render::noise_extension_frames(row.budget));
      std::vector<float> longer(size_t(wide) * kMel);
      for (int m = 0; m < kMel; ++m)
        std::copy_n(row.noise.begin() + int64_t(m) * row.noise_frames, row.noise_frames, longer.begin() + int64_t(m) * wide);
      render::draw_row_noise_extension(row.seed, row.budget, longer.data(), wide);
      row.noise = std::move(longer);
      row.noise_frames = wide;
      return 0;
    });
  }

  int launch(engine::RenderCall&& call, std::string* err) override {
    const auto start = std::chrono::steady_clock::now();
    engine::RenderOut out;
    out.call_id = call.call_id;
    const int rc = guarded(err, [&] {
      for (const engine::RenderRowReq& request : call.rows) out.pcm.push_back(render_row(request));
      return 0;
    });
    if (rc < 0) return -1;
    out.gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    done_.push_back(std::move(out));
    return 0;
  }
  void collect(std::vector<engine::RenderOut>* out, bool) override {
    for (auto& o : done_) out->push_back(std::move(o));
    done_.clear();
  }
  int inflight() const override { return int(done_.size()); }
  const char* name() const override { return "ggml"; }

 private:
  struct Voice {
    std::vector<int32_t> tokens;
    std::vector<float> mel, noise, speaker;  // mel [frames][80], noise [80][frames]
    FlowState prefix;                        // the prompt's complete blocks, solved once
  };
  struct Row {
    int voice = 0, budget = 0, noise_frames = 0;
    uint64_t seed = 0;
    std::vector<float> noise;  // [80][noise_frames], the frames after the prompt
    render::RowCommitState commit;
    FlowState state;
    VocoderState vocoder;
    explicit Row(const render::CommitPlanConfig* plan) : commit(plan) {}
  };

  template <class F>
  static int guarded(std::string* err, F&& f) {
    try {
      return f();
    } catch (const std::exception& e) {
      if (err) *err = e.what();
      return -1;
    }
  }

  // The flow's inputs for the tokens from `past` on: prompt, then ids. row: null for a voice's prefix.
  FlowInput input(const Voice& v, const Row* row, const std::vector<int32_t>& ids, int past, int lookahead) const {
    FlowInput in;
    in.tokens.assign(v.tokens.begin() + std::min<int64_t>(past, int64_t(v.tokens.size())), v.tokens.end());
    in.tokens.insert(in.tokens.end(), ids.begin() + std::max<int64_t>(0, past - int64_t(v.tokens.size())), ids.end());
    in.lookahead = lookahead;
    in.speaker = v.speaker.data();
    const int prompt = int(2 * v.tokens.size()), frames = 2 * (int(in.tokens.size()) - lookahead);
    in.noise.resize(size_t(frames) * kMel);
    in.prompt.resize(in.noise.size());
    for (int f = 0; f < frames; ++f) {
      const int at = 2 * past + f;
      if (at < prompt) std::copy_n(v.mel.begin() + int64_t(at) * kMel, kMel, in.prompt.begin() + int64_t(f) * kMel);
      const std::vector<float>* noise = at < prompt ? &v.noise : row ? &row->noise : nullptr;
      const int width = at < prompt ? prompt : row ? row->noise_frames : 0, column = at < prompt ? at : at - prompt;
      if (column < width)
        for (int m = 0; m < kMel; ++m) in.noise[size_t(f * kMel + m)] = (*noise)[size_t(m) * size_t(width) + size_t(column)];
    }
    return in;
  }

  void build_prefix(Voice& v) {
    const int stable = render::stable_prefix_tokens(int32_t(v.tokens.size()));
    if (stable == 0 || v.prefix.past > 0) return;
    Voice cut;
    cut.tokens.assign(v.tokens.begin(), v.tokens.begin() + stable + render::kLookahead);
    cut.mel = v.mel;
    cut.speaker = v.speaker;
    const int whole = int(2 * v.tokens.size()), frames = int(2 * cut.tokens.size());
    for (int m = 0; m < kMel; ++m)
      cut.noise.insert(cut.noise.end(), v.noise.begin() + int64_t(m) * whole, v.noise.begin() + int64_t(m) * whole + frames);
    FlowState state = decoder_.make_state(stable + render::kLookahead);
    FlowInput in = input(cut, nullptr, {}, 0, render::kLookahead);
    in.keep = stable;
    decoder_.flow(&state, in);
    v.prefix = std::move(state);
  }

  std::vector<float> render_row(const engine::RenderRowReq& q) {
    Row& row = rows_.at(q.row);
    const Voice& v = voices_.at(row.voice);
    const int prompt = int(v.tokens.size()), count = int(q.tokens.size());
    const bool whole = q.phase == render::Phase::kWholeRender;
    const render::RenderGeometry g = whole ? render::plan_whole_render(count - 3)
                                     : q.finalize ? row.commit.plan_final(count - 3)
                                                  : row.commit.plan_commit_at(q.commit_tokens);
    if (count < g.render_tokens) throw std::runtime_error("fewer tokens than the render needs");
    const std::vector<int32_t> ids(q.tokens.begin(), q.tokens.begin() + g.render_tokens);
    const int past = whole ? 0 : row.state.past;
    FlowInput in = input(v, &row, ids, past, g.lookahead);
    in.keep = g.finalize ? past : std::max(past, (prompt + g.committed_after) / render::kTokenChunk * render::kTokenChunk);
    const std::vector<float> mel = decoder_.flow(whole ? nullptr : &row.state, in);
    if (!whole) row.commit.commit_launched(g);
    return decoder_.vocode(row.vocoder, g, mel.data() + size_t(2 * (prompt + g.committed_before - past)) * kMel, row.seed);
  }

  std::shared_ptr<const Device> device_;
  Decoder decoder_;
  render::CommitPlanConfig plan_;
  std::map<int, Voice> voices_;
  int next_voice_ = 0;
  std::map<uint64_t, Row> rows_;
  std::vector<engine::RenderOut> done_;
};

}  // namespace

std::unique_ptr<engine::RenderBackend> make_render(std::shared_ptr<const Device> device, const std::string& s3gen_path,
                                                   ggml_type estimator) {
  return std::make_unique<GgmlRender>(std::move(device), s3gen_path, estimator);
}

}  // namespace kt2n::gg
