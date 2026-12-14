#include "engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace mm_kyutai {

using json = nlohmann::json;

namespace {
std::string read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + p);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

// adapters/worker.py pcm16: clip(round(float64(x) * 32768), -32768, 32767), round half to even (numpy).
inline int16_t pcm16(float x) {
  double v = std::nearbyint(static_cast<double>(x) * 32768.0);
  if (v > 32767.0) v = 32767.0;
  if (v < -32768.0) v = -32768.0;
  return static_cast<int16_t>(v);
}
}  // namespace

Engine::Engine(const EngineConfig& cfg) : cfg_(cfg) {
  if (cfg_.max_batch < 1 || cfg_.max_batch > 256) throw std::runtime_error("max_batch must be 1..256");
  load_pack();
  lm_pool_ = std::make_unique<Pool>(cfg_.lm_threads, parse_cpus(cfg_.lm_cpus));
  mimi_pool_ = std::make_unique<Pool>(cfg_.mimi_threads, parse_cpus(cfg_.mimi_cpus));
  json pack = json::parse(read_file(cfg_.pack_dir + "/kyutai_pack.json"));
  const auto& L = pack["lm"];
  LmGeometry g;
  g.D = L["dim"];
  g.H = L["num_heads"];
  g.HD = g.D / g.H;
  g.NL = L["num_layers"];
  g.CTX = L["context"];
  g.FF = L["ffn"];
  g.DD = L["dep_dim"];
  g.DH = L["dep_heads"];
  g.DHD = g.DD / g.DH;
  g.NDL = L["dep_layers"];
  g.DFF = L["dep_ffn"];
  g.NQ = L["dep_q"];
  g.sched = L["dep_schedule"].get<std::vector<int64_t>>();
  g.NSETS = *std::max_element(g.sched.begin(), g.sched.end()) + 1;
  g.max_period = L["max_period"].get<float>();
  lm_ = std::make_unique<Lm>(*lm_st_, g, lm_pool_.get());
  if (cfg_.quant != "none" && !cfg_.quant.empty()) {
    int bb = 0, dep = 0;
    if (cfg_.quant == "q8") bb = dep = 8;
    else if (cfg_.quant == "q4") bb = dep = 4;
    else if (cfg_.quant == "bb8-dep4") { bb = 8; dep = 4; }
    else throw std::runtime_error("unknown quant " + cfg_.quant);
    const int64_t qb = lm_->quantize(bb, dep);
    json idj = json::parse(identity_);
    idj["precision_tier"] = "P";
    idj["quant"] = cfg_.quant;
    idj["quantized_bytes"] = qb;
    idj["weight_storage"] = "P tier: block-quantised (32-wide, symmetric per-block fp32 scale) large linears, dequantised to fp32 in registers; embeddings bf16; fp32 arithmetic";
    identity_ = idj.dump();
  }
  lm_->alloc_slots(cfg_.max_batch);
  mimi_ = std::make_unique<Mimi>(*mimi_st_, *aux_st_, mimi_pool_.get(), cfg_.max_batch, pack["mimi"]["n_q"].get<int64_t>());
  for (int64_t s = 0; s < cfg_.max_batch; ++s) free_.push_back(s);
  if (const char* tp = std::getenv("MM_KYUTAI_TRACE")) trace_ = std::fopen(tp, "w");
  sched_th_ = std::thread([this] { sched_loop(); });
  mimi_th_ = std::thread([this] { mimi_loop(); });
}

Engine::~Engine() { shutdown(); }

void Engine::load_pack() {
  const std::string pd = cfg_.pack_dir;
  json pack = json::parse(read_file(pd + "/kyutai_pack.json"));
  if (pack.value("schema", "") != "voicecpp.kyutai.pack.v1") throw std::runtime_error("unknown pack schema");
  const auto& files = pack["files"];
  auto asset = [&](const std::string& rel) { return cfg_.assets_dir + "/" + rel; };
  lm_st_ = std::make_unique<SafeTensors>(asset(files["lm"]));
  mimi_st_ = std::make_unique<SafeTensors>(asset(files["mimi"]));
  const auto aux = files["aux"].get<std::string>();
  const auto aux_format = aux.size() >= 5 && aux.compare(aux.size() - 5, 5, ".gguf") == 0
      ? SafeTensors::Format::KyutaiAuxGguf : SafeTensors::Format::Safetensors;
  aux_st_ = std::make_unique<SafeTensors>(pd + "/" + aux, aux_format);
  tok_ = std::make_unique<Tokenizer>(asset(files["tokenizer"]));
  const auto& L = pack["lm"];
  const auto& T = pack["tts"];
  delays_ = L["delays"].get<std::vector<int64_t>>();
  n_streams_ = static_cast<int64_t>(delays_.size());
  dep_q_ = L["dep_q"];
  zero_ = L["zero_token_id"];
  max_delay_ = *std::max_element(delays_.begin(), delays_.end());
  ct_ = max_delay_ + 2;
  {
    const auto& it = aux_st_->get("lm.initial_tokens");
    initial_.assign(it.i64(), it.i64() + it.numel());
    if (static_cast<int64_t>(initial_.size()) != n_streams_) throw std::runtime_error("initial tokens size");
  }
  temp_ = T["temp"].get<float>();
  top_k_text_ = T["top_k_text"];
  top_k_audio_ = T["top_k_audio"];
  delay_steps_ = T["delay_steps"];
  final_padding_ = T["final_padding"];
  max_gen_length_ = T["max_gen_length"];
  padding_between_ = T["padding_between"];
  multi_speaker_ = T["multi_speaker"];
  frame_rate_ = T["frame_rate"];
  const auto& ti = T["token_ids"];
  ids_.card = ti["card"]; ids_.new_word = ti["new_word"]; ids_.pad = ti["pad"]; ids_.main = ti["main"];
  ids_.other = ti["other"]; ids_.zero = ti["zero"]; ids_.ungenerated = ti["ungenerated"];
  machine_.ids = ids_;
  machine_.initial_padding = T["initial_padding"];
  machine_.max_padding = T["max_padding"];
  machine_.second_stream_ahead = T["second_stream_ahead"];
  if (T.value("padding_bonus", 0.0) != 0.0) throw std::runtime_error("padding_bonus != 0 is not implemented");
  for (const auto& v : pack["voices"]) {
    SafeTensors vs(pd + "/" + v["file"].get<std::string>());
    auto voice = std::make_unique<Voice>();
    voice->id = v["id"];
    voice->alias = v["alias"];
    const auto& cs = vs.get("cond_sum");
    voice->cond_sum.assign(cs.f32(), cs.f32() + cs.numel());
    const auto& ck = vs.get("cross_k");
    const auto& cv = vs.get("cross_v");
    voice->tc = ck.shape[1];
    voice->ck.assign(ck.f32(), ck.f32() + ck.numel());
    voice->cv.assign(cv.f32(), cv.f32() + cv.numel());
    alias_[voice->alias] = voice->id;
    voices_[voice->id] = std::move(voice);
  }
  default_voice_ = pack["voices"][0]["id"];
  json id = {{"engine", "multimodal_kyutai_cpu_native"},
             {"model", pack["model"]},
             {"model_revision", pack["model_revision"]},
             {"engine_version", pack["code_revision"]},
             {"dtype", "float32"},
             {"weight_storage", "checkpoint bf16 used in place (mmap) and widened to fp32 in registers (exact); fp32 arithmetic"},
             {"precision_tier", "X"},
             {"mimi_dtype", "float32"},
             {"quant", "none"},
             {"device", "cpu"},
             {"seed_policy", "per_request_torch_cpu_generator_same_draws_as_b1_reference"},
             {"batching", "continuous, max_batch=" + std::to_string(cfg_.max_batch)},
             {"lm_threads", cfg_.lm_threads}, {"lm_cpus", cfg_.lm_cpus},
             {"mimi_threads", cfg_.mimi_threads}, {"mimi_cpus", cfg_.mimi_cpus},
             {"python_in_serving_path", false}};
  identity_ = id.dump();
}

std::string Engine::identity_json() const { return identity_; }

std::vector<std::string> Engine::voices() const {
  std::vector<std::string> v;
  for (const auto& kv : voices_) v.push_back(kv.first);
  return v;
}

bool Engine::has_voice(const std::string& v) const { return voices_.count(v) || alias_.count(v); }

std::string Engine::resolve_voice(const std::string& v) const {
  if (voices_.count(v)) return v;
  auto it = alias_.find(v);
  return it == alias_.end() ? std::string() : it->second;
}

int64_t Engine::in_flight() const { return in_flight_.load(); }

bool Engine::submit(std::shared_ptr<Request> r, std::string* err) {
  if (stop_.load()) { *err = "engine is shutting down"; return false; }
  if (r->text.find_first_not_of(" \t\r\n") == std::string::npos) { *err = "input must not be blank"; return false; }
  if (!r->voice.empty() && !has_voice(r->voice)) { *err = "unknown voice " + r->voice; return false; }
  std::lock_guard<std::mutex> lk(mu_);
  if (static_cast<int64_t>(pending_.size()) >= cfg_.max_pending) { *err = "queue full"; return false; }
  r->t_submit_ns = now_ns();
  pending_.push_back(std::move(r));
  in_flight_.fetch_add(1);
  cv_.notify_all();
  return true;
}

void Engine::cancel(uint64_t id) {
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = pending_.begin(); it != pending_.end(); ++it)
    if ((*it)->id == id) {
      auto r = *it;
      pending_.erase(it);
      r->cancelled.store(true);
      MimiJob j;
      j.kind = 2;
      j.req = r;
      j.code = 1;
      j.msg = "request cancelled";
      push_mimi(std::move(j));
      return;
    }
  for (auto& row : rows_)
    if (row->req->id == id) row->req->cancelled.store(true);
}

void Engine::shutdown() {
  if (stop_.exchange(true)) return;
  cv_.notify_all();
  if (sched_th_.joinable()) sched_th_.join();
  {
    std::lock_guard<std::mutex> lk(mmu_);
    mcv_.notify_all();
    mcv_space_.notify_all();
  }
  if (mimi_th_.joinable()) mimi_th_.join();
}

void Engine::push_mimi(MimiJob&& j) {
  std::unique_lock<std::mutex> lk(mmu_);
  if (j.kind == 0) ++mq_decodes_;
  mq_.push_back(std::move(j));
  mcv_.notify_one();
}

void Engine::mimi_loop() {
  std::vector<float> pcmf;
  std::vector<int16_t> pcm;
  while (true) {
    MimiJob j;
    {
      std::unique_lock<std::mutex> lk(mmu_);
      mcv_.wait(lk, [&] { return !mq_.empty() || stop_.load(); });
      if (mq_.empty()) return;
      j = std::move(mq_.front());
      mq_.pop_front();
    }
    if (j.kind == 1) {
      mimi_->reset_slot(j.slot);
    } else if (j.kind == 2) {
      if (j.req->on_done) j.req->on_done(j.code, j.msg);
      in_flight_.fetch_sub(1);
    } else {
      const int64_t n = static_cast<int64_t>(j.slots.size());
      pcmf.resize(n * Mimi::kFrame);
      const int64_t t0 = now_ns();
      bool ok = true;
      std::string msg;
      try {
        mimi_->decode(j.codes.data(), j.slots.data(), n, pcmf.data());
      } catch (const std::exception& e) {
        ok = false;
        msg = e.what();
      }
      stats_.mimi_ns += now_ns() - t0;
      stats_.mimi_calls += 1;
      if (ok) {
        pcm.resize(Mimi::kFrame);
        for (int64_t r = 0; r < n; ++r) {
          auto& req = j.targets[r];
          if (req->cancelled.load()) continue;
          for (int64_t i = 0; i < Mimi::kFrame; ++i) pcm[i] = pcm16(pcmf[r * Mimi::kFrame + i]);
          if (req->on_audio) req->on_audio(pcm.data(), pcm.size());
        }
      } else {
        for (auto& req : j.targets) req->cancelled.store(true);  // the scheduler fails these rows next step
      }
      std::lock_guard<std::mutex> lk(mmu_);
      --mq_decodes_;
      mcv_space_.notify_all();
    }
  }
}

void Engine::admit(bool block) {
  std::unique_lock<std::mutex> lk(mu_);
  if (block && rows_.empty())
    cv_.wait_for(lk, std::chrono::milliseconds(50), [&] { return !pending_.empty() || stop_.load(); });
  while (!free_.empty() && !pending_.empty()) {
    auto req = pending_.front();
    pending_.pop_front();
    std::sort(free_.begin(), free_.end());
    const int64_t slot = free_.front();
    free_.erase(free_.begin());
    auto row = std::make_unique<Row>();
    row->slot = slot;
    row->req = req;
    const std::string vid = req->voice.empty() ? default_voice_ : (voices_.count(req->voice) ? req->voice : alias_[req->voice]);
    row->voice = voices_.at(vid).get();
    std::vector<Entry> entries;
    std::string err;
    if (!script_to_entries(*tok_, ids_, frame_rate_, {req->text}, multi_speaker_, padding_between_, &entries, &err)) {
      free_.push_back(slot);
      MimiJob j;
      j.kind = 2; j.req = req; j.code = 2; j.msg = err;
      push_mimi(std::move(j));
      continue;
    }
    row->state = machine_.new_state(std::move(entries));
    row->gen.reseed(req->seed);
    row->cache.assign(static_cast<size_t>(n_streams_ * ct_), ids_.ungenerated);
    lm_->reset_slot(slot);
    MimiJob j;
    j.kind = 1;
    j.slot = slot;
    push_mimi(std::move(j));
    rows_.push_back(std::move(row));
  }
}

void Engine::finish(size_t idx, int code, const std::string& msg) {
  auto& row = rows_[idx];
  MimiJob j;
  j.kind = 2;
  j.req = row->req;
  j.code = code;
  j.msg = msg;
  push_mimi(std::move(j));
  if (code == 0) stats_.done += 1;
  else if (code == 1) stats_.cancelled += 1;
  else stats_.errors += 1;
  {
    std::lock_guard<std::mutex> lk(mu_);
    free_.push_back(row->slot);
  }
  rows_.erase(rows_.begin() + static_cast<std::ptrdiff_t>(idx));
}

void Engine::sched_loop() {
  while (!stop_.load()) {
    try {
      admit(true);
      if (rows_.empty()) continue;
      {  // keep the pipeline balanced: do not run ahead of Mimi by more than mimi_queue_max decode jobs
        std::unique_lock<std::mutex> lk(mmu_);
        mcv_space_.wait(lk, [&] { return mq_decodes_ <= cfg_.mimi_queue_max || stop_.load(); });
      }
      step();
    } catch (const std::exception& e) {
      while (!rows_.empty()) finish(rows_.size() - 1, 2, e.what());
    }
  }
  while (!rows_.empty()) finish(rows_.size() - 1, 1, "engine shutdown");
  std::lock_guard<std::mutex> lk(mu_);
  while (!pending_.empty()) {
    MimiJob j;
    j.kind = 2; j.req = pending_.front(); j.code = 1; j.msg = "engine shutdown";
    pending_.pop_front();
    push_mimi(std::move(j));
  }
}

// One frame of the depformer for the rows past the lead: 32 dependent sub-steps, each sampling top-k from the
// row's own generator (same draw order as the reference: codebook 0..31 after the text token).
void Engine::depformer_frame(const float* hid, const std::vector<int64_t>& text, std::vector<Row*>& rows,
                             std::vector<int64_t>& codes) {
  const int64_t n = static_cast<int64_t>(rows.size());
  const auto& g = lm_->geo();
  DepFrame fr;
  std::vector<int64_t> prev(text);
  std::vector<float> tok(n * g.DD), logits(n * g.CARD);
  codes.assign(n * g.NQ, 0);
  for (int64_t cb = 0; cb < g.NQ; ++cb) {
    lm_->dep_embed_rows(cb, prev.data(), n, tok.data());
    lm_->depformer_substep(cb, hid, tok.data(), n, fr, logits.data());
    // rows sample in parallel: each row owns its generator, so the draws do not depend on the split
    par_blocks(*lm_pool_, n, [&](int64_t r0, int64_t r1) {
      std::vector<float> work;
      std::vector<int32_t> idx;
      for (int64_t r = r0; r < r1; ++r) {
        const int64_t t = sample_top_k(logits.data() + r * g.CARD, g.CARD, temp_, top_k_audio_, rows[r]->gen, work, idx);
        codes[r * g.NQ + cb] = t;
        prev[r] = t;
      }
    });
  }
}

void Engine::step() {
  // stop rule (checked before stepping, as TTSModel.generate) and cancellation
  for (size_t i = rows_.size(); i-- > 0;) {
    Row& row = *rows_[i];
    if (row.req->cancelled.load()) finish(i, 1, "request cancelled");
    else if (row.state.end_step && row.offset >= *row.state.end_step + delay_steps_ + final_padding_) finish(i, 0, "");
    else if (row.offset >= max_gen_length_) finish(i, 2, "upstream generation limit truncated speech");
  }
  if (rows_.empty()) return;
  const int64_t t0 = now_ns();
  const auto& g = lm_->geo();
  const int64_t n = static_cast<int64_t>(rows_.size());
  std::vector<int64_t> seqs(n * n_streams_), slots(n);
  std::vector<const Voice*> voices(n);
  for (int64_t r = 0; r < n; ++r) {
    const Row& row = *rows_[r];
    for (int64_t k = 0; k < n_streams_; ++k)
      seqs[r * n_streams_ + k] = row.offset <= delays_[k] ? initial_[k] : row.cache[k * ct_ + row.offset % ct_];
    slots[r] = row.slot;
    voices[r] = row.voice;
  }
  std::vector<float> x(n * g.D), hid(n * g.D), logits(n * g.NTEXT);
  lm_->embed_rows(seqs.data(), n_streams_, n, voices.data(), x.data());
  const int64_t t1 = now_ns();
  lm_->backbone(x.data(), slots.data(), voices.data(), n, hid.data(), logits.data());
  const int64_t t2 = now_ns();
  stats_.embed_ns += t1 - t0;
  stats_.backbone_ns += t2 - t1;
  // text token + state machine
  std::vector<int64_t> text(n), sampled(n);
  par_blocks(*lm_pool_, n, [&](int64_t r0, int64_t r1) {
    std::vector<float> work;
    std::vector<int32_t> idx;
    for (int64_t r = r0; r < r1; ++r)
      sampled[r] = sample_top_k(logits.data() + r * g.NTEXT, g.NTEXT, temp_, top_k_text_, rows_[r]->gen, work, idx);
  });
  for (int64_t r = 0; r < n; ++r) text[r] = machine_.process(rows_[r]->offset, rows_[r]->state, sampled[r]);
  const int64_t t3 = now_ns();
  stats_.text_ns += t3 - t2;
  // depformer for rows past the lead
  std::vector<Row*> full;
  std::vector<int64_t> full_idx, ftext;
  for (int64_t r = 0; r < n; ++r)
    if (rows_[r]->offset >= delay_steps_) {
      full.push_back(rows_[r].get());
      full_idx.push_back(r);
      ftext.push_back(text[r]);
    }
  std::vector<int64_t> codes;
  if (!full.empty()) {
    std::vector<float> fh(full.size() * g.D);
    for (size_t j = 0; j < full.size(); ++j) std::memcpy(fh.data() + j * g.D, hid.data() + full_idx[j] * g.D, g.D * 4);
    depformer_frame(fh.data(), ftext, full, codes);
    stats_.dep_ns += now_ns() - t3;
    stats_.dep_steps += 1;
  }
  if (trace_) {  // MM_KYUTAI_TRACE=path: per-step tokens for parity debugging (off in serving)
    size_t fk = 0;
    for (int64_t r = 0; r < n; ++r) {
      const bool has = fk < full_idx.size() && full_idx[fk] == r;
      std::fprintf(trace_, "{\"req\":%llu,\"offset\":%lld,\"text\":%lld,\"codes\":[", (unsigned long long)rows_[r]->req->id,
                   (long long)rows_[r]->offset, (long long)text[r]);
      for (int64_t q = 0; has && q < dep_q_; ++q) std::fprintf(trace_, q ? ",%lld" : "%lld", (long long)codes[fk * dep_q_ + q]);
      std::fprintf(trace_, "]}\n");
      if (has) ++fk;
    }
    std::fflush(trace_);
  }
  // delay mask, token cache, frames ready for Mimi
  MimiJob job;
  std::vector<size_t> bad;
  size_t fj = 0;
  for (int64_t r = 0; r < n; ++r) {
    Row& row = *rows_[r];
    const int64_t o = row.offset;
    const bool has = fj < full_idx.size() && full_idx[fj] == r;
    std::vector<int64_t> a(dep_q_);
    for (int64_t q = 0; q < dep_q_; ++q) {
      const int64_t v = has ? codes[fj * dep_q_ + q] : zero_;
      a[q] = o < delays_[q + 1] + delay_steps_ ? zero_ : v;
    }
    if (has) ++fj;
    row.offset = o + 1;
    const int64_t pos = row.offset % ct_;
    row.cache[0 * ct_ + pos] = text[r];
    for (int64_t q = 0; q < dep_q_; ++q) row.cache[(1 + q) * ct_ + pos] = a[q];
    if (row.offset > max_delay_) {
      std::vector<int64_t> frame(dep_q_ + 1);
      bool valid = true;
      for (int64_t k = 0; k <= dep_q_; ++k) {
        frame[k] = row.cache[k * ct_ + (row.offset - max_delay_ + delays_[k]) % ct_];
        if (frame[k] == -1) valid = false;
      }
      row.frames += 1;
      if (row.frames > delay_steps_) {
        if (!valid) {
          bad.push_back(static_cast<size_t>(r));
          continue;
        }
        job.codes.insert(job.codes.end(), frame.begin() + 1, frame.end());
        job.slots.push_back(row.slot);
        job.targets.push_back(row.req);
        stats_.frames += 1;
      }
    }
  }
  if (!job.slots.empty()) {
    job.kind = 0;
    push_mimi(std::move(job));
  }
  for (size_t i = bad.size(); i-- > 0;) finish(bad[i], 2, "invalid upstream frame");
  stats_.steps += 1;
  stats_.rows_steps += n;
  stats_.lm_ns += now_ns() - t0;
}

}  // namespace mm_kyutai
