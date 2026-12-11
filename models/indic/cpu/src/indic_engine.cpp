// Multimodal.cpp IndicConformer 600M CPU engine.
//
// Pipeline per request (all FP32, X tier):
//   PCM -> native NeMo filterbank (fbank.cpp) -> encoder.onnx (ORT CPU EP / MLAS, with the exact graph
//   rewrites from tools/) -> CTC head or cached greedy RNNT loop.
//
// What differs from the vendor wrapper (research/sources/indic-authorized-source/model_onnx.py):
//   * no Python/TorchScript on the request path;
//   * one shared session set for the encoder and both heads; per-language tables load on first use
//     (the vendor loads all 28 graphs, including 21 unused language heads, in every worker);
//   * RNNT: the prediction network (rnnt_decoder + joint_pred) is re-run only after an emission. On a blank,
//     the vendor re-runs it with identical inputs (hyp[-1] and prev_dec_state unchanged,
//     model_onnx.py:163-185), so caching is exact.
#include "indic_engine.h"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>

namespace {

thread_local std::string g_err;

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::vector<std::string> read_lines(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(f, line)) out.push_back(line);
  return out;
}

bool file_exists(const std::string &path) { return std::ifstream(path).good(); }

// Vocabulary pieces are stored one per line with "\n" and "\\" escaped by tools/prepare_pack.py, so any byte
// sequence survives.
std::string unescape(const std::string &s) {
  std::string o;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) {
      char c = s[++i];
      o.push_back(c == 'n' ? '\n' : c);
    } else {
      o.push_back(s[i]);
    }
  }
  return o;
}

// Same text post-processing as the vendor: join pieces, U+2581 -> ' ', strip.
std::string finish_text(const std::vector<std::string> &vocab, const std::vector<int> &ids) {
  std::string s;
  for (int id : ids) s += vocab[id];
  static const std::string kSpace = "\xE2\x96\x81";  // U+2581
  std::string r;
  for (size_t i = 0; i < s.size();) {
    if (s.compare(i, kSpace.size(), kSpace) == 0) {
      r.push_back(' ');
      i += kSpace.size();
    } else {
      r.push_back(s[i++]);
    }
  }
  // Python str.strip() strips Unicode whitespace; the pieces here only add ASCII spaces, and FLEURS text holds no
  // other whitespace at the ends (checked by transcript identity).
  size_t b = r.find_first_not_of(" \t\n\r\f\v");
  if (b == std::string::npos) return std::string();
  size_t e = r.find_last_not_of(" \t\n\r\f\v");
  return r.substr(b, e - b + 1);
}

// torch.log_softmax(dim=-1) followed by argmax (first index wins on ties), in FP32. Only the argmax is used, so the
// log-softmax values need not match torch bit for bit; they are computed so that ties collapse the same way except
// in pathological cases.
int log_softmax_argmax(const float *x, int n) {
  float m = x[0];
  for (int i = 1; i < n; ++i) m = std::max(m, x[i]);
  float s = 0.f;
  for (int i = 0; i < n; ++i) s += std::exp(x[i] - m);
  const float l = std::log(s);
  int best = 0;
  float bv = (x[0] - m) - l;
  for (int i = 1; i < n; ++i) {
    float v = (x[i] - m) - l;
    if (v > bv) {
      bv = v;
      best = i;
    }
  }
  return best;
}

std::vector<std::string> split_list(const char *s) {
  std::vector<std::string> out;
  if (!s) return out;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    item.erase(0, item.find_first_not_of(" \t"));
    item.erase(item.find_last_not_of(" \t") + 1);
    if (!item.empty()) out.push_back(item);
  }
  return out;
}

// ONNX Runtime allows one OrtEnv per process, so every engine in the process shares this one. The first engine
// decides whether it carries a global intra-op pool (and its size, spinning and affinity); later engines that ask for
// a global pool reuse it, and per-session-pool engines are unaffected by it.
std::mutex g_env_mu;
std::weak_ptr<Ort::Env> g_env;
int g_env_pool = 0;

std::shared_ptr<Ort::Env> shared_env(int pool, bool spin, const char *affinity) {
  std::lock_guard<std::mutex> lk(g_env_mu);
  if (auto e = g_env.lock()) {
    if (pool > 0 && g_env_pool == 0)
      throw std::runtime_error("the process ORT env was created without a global pool; create global-pool engines first");
    return e;
  }
  std::shared_ptr<Ort::Env> e;
  if (pool > 0) {
    Ort::ThreadingOptions tp;
    // Degree of parallelism `pool`: ORT starts pool - 1 threads; the calling thread is the pool's last worker.
    tp.SetGlobalIntraOpNumThreads(pool);
    tp.SetGlobalInterOpNumThreads(1);
    tp.SetGlobalSpinControl(spin ? 1 : 0);
    if (affinity && *affinity) Ort::ThrowOnError(Ort::GetApi().SetGlobalIntraOpThreadAffinity(tp, affinity));
    e = std::make_shared<Ort::Env>(tp, ORT_LOGGING_LEVEL_WARNING, "mm_indic");
  } else {
    e = std::make_shared<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "mm_indic");
  }
  g_env = e;
  g_env_pool = pool;
  return e;
}

}  // namespace

namespace vc::indic::cpu {

Engine::Engine(const mm_indic_config &c) {
  cfg_ = c;
  if (!c.assets_dir || !*c.assets_dir) throw std::runtime_error("assets_dir is required");
  envp_ = shared_env(cfg_.global_pool, (cfg_.global_pool > 0 ? cfg_.global_spin : cfg_.allow_spinning) != 0,
                     cfg_.global_pool > 0 ? cfg_.global_pool_affinity : nullptr);
  assets_ = c.assets_dir;
  preload_ = split_list(c.language);
  if (preload_.empty()) preload_.push_back("hi");
  default_lang_ = preload_[0];
  encoder_path_ = c.encoder_path && *c.encoder_path ? c.encoder_path : assets_ + "/assets/encoder.onnx";
  if (cfg_.encoder_threads < 1) cfg_.encoder_threads = 1;
  if (cfg_.small_threads < 1) cfg_.small_threads = 1;
  if (cfg_.decoder_threads < 1) cfg_.decoder_threads = cfg_.small_threads;
  if (cfg_.joint_block < 1) cfg_.joint_block = 1;
  if (!(cfg_.guard_margin > 0.f)) cfg_.guard_margin = 1e-3f;
  if (cfg_.decoding < 0 || cfg_.decoding > 2) throw std::runtime_error("decoding must be 0 (CTC), 1 (RNNT) or 2 (both)");
  for (auto &item : split_list(c.thread_cores)) cores_.push_back(std::stoi(item));
  // Rewritten encoders carry the precomputed linear_pos table (tools/make_ptable.py --radius 1023): they cover
  // T_enc <= 1024 (about 82 s of audio); longer inputs use the stock graph.
  if (c.encoder_path && *c.encoder_path) ptable_max_frames_ = 1024;
  encoder_ = load(encoder_path_, cfg_.encoder_threads, true);
  if (cfg_.decoding == 0 || cfg_.decoding == 2) ctc_ = load(assets_ + "/assets/ctc_decoder.onnx", cfg_.encoder_threads, true);
  if (cfg_.decoding == 1 || cfg_.decoding == 2) {
    dec_ = load(assets_ + "/assets/rnnt_decoder.onnx", cfg_.decoder_threads);
    jenc_ = load(assets_ + "/assets/joint_enc.onnx", cfg_.encoder_threads, true);
    jpred_ = load(assets_ + "/assets/joint_pred.onnx", cfg_.small_threads);
    jpre_ = load(assets_ + "/assets/joint_pre_net.onnx", cfg_.small_threads);
    jpre_blk_ = jpre_.get();
    if (cfg_.joint_block > 1) {
      // Vendor joint graphs with a static row axis get a symbolic-row twin (tools/make_heads.py); the single-row
      // exact path always uses the vendor graphs themselves.
      const std::string pre_dyn = assets_ + "/vc_pack/joint_pre_net_dyn.onnx";
      if (file_exists(pre_dyn)) {
        jpre_dyn_ = load(pre_dyn, cfg_.small_threads);
        jpre_blk_ = jpre_dyn_.get();
      }
    }
  }
  if (cfg_.frontend == 0) fbank_ = std::make_unique<vc::NemoFbank>(assets_ + "/vc_pack/fbank.bin");
  for (auto &l : preload_) language(l);
}

Engine::~Engine() = default;

Ort::SessionOptions Engine::opts(int threads, bool pinned) const {
  Ort::SessionOptions o;
  if (cfg_.global_pool > 0) {
    // All sessions and concurrent requests share the env's pool: one request alone gets every thread; under load
    // the parallel sections of several requests interleave on the same pool.
    o.DisablePerSessionThreads();
    o.SetExecutionMode(ORT_SEQUENTIAL);
    o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    return o;
  }
  o.SetIntraOpNumThreads(threads);
  if (pinned && (int)cores_.size() >= threads && threads > 1) {
    // ORT pins its threads 1..threads-1 (the caller is thread 0); ids are 1-based logical CPUs.
    std::string aff;
    for (int i = 1; i < threads; ++i) aff += (i > 1 ? ";" : "") + std::to_string(cores_[i] + 1);
    o.AddConfigEntry("session.intra_op_thread_affinities", aff.c_str());
  }
  o.SetInterOpNumThreads(1);
  o.SetExecutionMode(ORT_SEQUENTIAL);
  o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  o.AddConfigEntry("session.intra_op.allow_spinning", cfg_.allow_spinning ? "1" : "0");
  return o;
}

std::unique_ptr<Ort::Session> Engine::load(const std::string &path, int threads, bool pinned) {
  return std::make_unique<Ort::Session>(*envp_, path.c_str(), opts(threads, pinned));
}

void Engine::pin_caller() const {
  if (cores_.empty()) return;
  thread_local bool done = false;
  if (done) return;
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cores_[0], &set);
#if defined(__ANDROID__)
  sched_setaffinity(0, sizeof(set), &set);  // bionic: no pthread_setaffinity_np
#else
  pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#endif
  done = true;
}

bool Engine::pack_has_language(const std::string &code) const {
  if (code.empty() || code.size() > 8 || code.find_first_not_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos)
    return false;
  return file_exists(assets_ + "/vc_pack/vocab_" + code + ".txt");
}

std::unique_ptr<Lang> Engine::load_language(const std::string &code) {
  if (!pack_has_language(code)) throw EngineError(ErrKind::Language, "language '" + code + "' is not in this pack");
  auto L = std::make_unique<Lang>();
  L->code = code;
  for (auto &l : read_lines(assets_ + "/vc_pack/vocab_" + code + ".txt")) L->vocab.push_back(unescape(l));
  for (auto &l : read_lines(assets_ + "/vc_pack/mask_" + code + ".txt")) L->mask.push_back(std::stoll(l));
  if (L->vocab.size() != 257 || L->mask.size() != 257) throw std::runtime_error("unexpected vocab/mask size for " + code);
  if (ctc_ && cfg_.ctc_fast) L->ctc_fast = load(assets_ + "/vc_pack/ctc_" + code + ".onnx", cfg_.encoder_threads, true);
  if (dec_) {
    L->jpost = load(assets_ + "/assets/joint_post_net_" + code + ".onnx", cfg_.small_threads);
    L->jpost_blk = L->jpost.get();
    const std::string post_dyn = assets_ + "/vc_pack/joint_post_net_" + code + "_dyn.onnx";
    if (cfg_.joint_block > 1 && file_exists(post_dyn)) {
      L->jpost_dyn = load(post_dyn, cfg_.small_threads);
      L->jpost_blk = L->jpost_dyn.get();
    }
  }
  return L;
}

const Lang &Engine::language(const std::string &code) {
  std::lock_guard<std::mutex> lk(lang_mu_);
  auto it = langs_.find(code);
  if (it != langs_.end()) return *it->second;
  auto L = load_language(code);
  const Lang &ref = *L;
  langs_.emplace(code, std::move(L));
  return ref;
}

std::vector<float> Engine::features(const float *pcm, size_t n, int64_t *valid, int frontend_helpers) const {
  if (!fbank_) throw std::runtime_error("engine was created without the native frontend");
  if (n < (size_t)kMinSamples)
    throw EngineError(ErrKind::TooShort, "audio is shorter than 257 samples (the vendor's 256-sample reflect pad)");
  const int nh = std::min<int>(frontend_helpers, (int)frontend_cpus_.size());
  return fbank_->compute(pcm, n, valid, nh > 0 ? frontend_cpus_.data() : nullptr, nh);
}

// encoder: audio_signal [1,80,F] + length [1] -> outputs [1,1024,T] + encoded_lengths [1]
std::vector<float> Engine::encode(const float *feats, int64_t F, int64_t valid, int64_t &T, const Ort::RunOptions *run) {
  std::vector<float> in(feats, feats + kMel * F);
  int64_t shp[3] = {1, kMel, F};
  int64_t len = valid, lshp[1] = {1};
  Ort::Value inputs[2] = {Ort::Value::CreateTensor<float>(mem_, in.data(), in.size(), shp, 3),
                          Ort::Value::CreateTensor<int64_t>(mem_, &len, 1, lshp, 1)};
  const char *in_names[2] = {"audio_signal", "length"};
  const char *out_names[2] = {"outputs", "encoded_lengths"};
  Ort::Session *sess = encoder_.get();
  if (ptable_max_frames_ > 0 && valid / 8 + 2 > ptable_max_frames_) {
    // Beyond the P table's +-1023 positions: the stock graph (loaded once, on first need).
    std::lock_guard<std::mutex> lk(stock_mu_);
    // No memory arena on this session: a 300 s input needs several GB of attention scratch (process peak 11.8 GB at
    // 313 s), which an arena would keep for the life of the process; without it the memory goes back after the request.
    if (!encoder_stock_) {
      Ort::SessionOptions o = opts(cfg_.encoder_threads, true);
      o.DisableCpuMemArena();
      encoder_stock_ = std::make_unique<Ort::Session>(*envp_, (assets_ + "/assets/encoder.onnx").c_str(), o);
    }
    sess = encoder_stock_.get();
  }
  const Ort::RunOptions none{nullptr};
  auto out = sess->Run(run ? *run : none, in_names, inputs, 2, out_names, 2);
  auto dims = out[0].GetTensorTypeAndShapeInfo().GetShape();
  if (dims.size() != 3 || dims[0] != 1 || dims[1] != kDModel) throw std::runtime_error("encoder output shape");
  const int64_t Tall = dims[2];
  const int64_t Tvalid = out[1].GetTensorData<int64_t>()[0];
  // The vendor uses the full output length (batch 1: Tvalid == Tall); keep that, but check. The Where-removal
  // rewrite (tools/make_nowhere.py) is only valid under this condition, so it is also its guard.
  if (Tvalid != Tall) throw std::runtime_error("encoded length differs from output length");
  T = Tall;
  const float *p = out[0].GetTensorData<float>();
  return std::vector<float>(p, p + kDModel * T);
}

// Vendor CTC: ctc_decoder (1x1 conv over all 22 heads, 5633 columns) -> mask to the language's 257 columns ->
// log_softmax -> argmax -> collapse repeats -> drop blank.
std::vector<int> Engine::ctc_ids_vendor(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run) {
  int64_t shp[3] = {1, kDModel, T};
  Ort::Value in = Ort::Value::CreateTensor<float>(mem_, enc.data(), enc.size(), shp, 3);
  const char *in_names[1] = {"encoder_output"};
  const char *out_names[1] = {"logprobs"};
  auto out = ctc_->Run(run, in_names, &in, 1, out_names, 1);
  auto dims = out[0].GetTensorTypeAndShapeInfo().GetShape();
  const int64_t V = dims[2];
  const float *lp = out[0].GetTensorData<float>();
  std::vector<float> row(lang.mask.size());
  std::vector<int> path((size_t)dims[1]);
  for (int64_t t = 0; t < dims[1]; ++t) {
    const float *r = lp + t * V;
    for (size_t k = 0; k < lang.mask.size(); ++k) row[k] = r[lang.mask[k]];
    path[t] = log_softmax_argmax(row.data(), (int)row.size());
  }
  return path;
}

// Fast CTC: only the language's 257 columns (vc_pack/ctc_<lang>.onnx: transpose + MatMul + bias, no log_softmax).
// log_softmax is monotone, so the vendor argmax equals the raw-logit argmax whenever the top-2 margin exceeds the
// float error of either computation; any frame below guard_margin sends the whole utterance through the vendor head
// (exact by construction).
bool Engine::ctc_ids_fast(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run,
                          std::vector<int> &path) {
  int64_t shp[3] = {1, kDModel, T};
  Ort::Value in = Ort::Value::CreateTensor<float>(mem_, enc.data(), enc.size(), shp, 3);
  const char *in_names[1] = {"encoder_output"};
  const char *out_names[1] = {"logits"};
  auto out = lang.ctc_fast->Run(run, in_names, &in, 1, out_names, 1);
  auto dims = out[0].GetTensorTypeAndShapeInfo().GetShape();
  const int64_t V = dims[2];
  const float *z = out[0].GetTensorData<float>();
  path.resize((size_t)dims[1]);
  for (int64_t t = 0; t < dims[1]; ++t) {
    const float *r = z + t * V;
    int b1 = 0;
    float v1 = r[0], v2 = -INFINITY;
    for (int k = 1; k < V; ++k) {
      if (r[k] > v1) {
        v2 = v1;
        v1 = r[k];
        b1 = k;
      } else if (r[k] > v2) {
        v2 = r[k];
      }
    }
    if (!(v1 - v2 > cfg_.guard_margin)) return false;
    path[t] = b1;
  }
  return true;
}

std::string Engine::ctc_decode(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run,
                               double *stats) {
  const double t0 = now_ms();
  std::vector<int> path;
  double fallbacks = 0;
  if (!(lang.ctc_fast && ctc_ids_fast(enc, T, lang, run, path))) {
    if (lang.ctc_fast) fallbacks = 1;
    path = ctc_ids_vendor(enc, T, lang, run);
  }
  std::vector<int> ids;
  int prev = -1;
  for (int a : path) {
    if (a != prev && a != kBlank) ids.push_back(a);  // unique_consecutive, then drop blank
    prev = a;
  }
  if (stats) {
    stats[7] = (double)ids.size();
    stats[10] = now_ms() - t0;
    stats[11] = fallbacks;
  }
  return finish_text(lang.vocab, ids);
}

// Greedy RNNT with vendor semantics (model_onnx.py:146-190): SOS = BLANK = 256, at most 10 symbols per frame,
// decoder state advances only on emission. Exact rewrites:
//  * the prediction network (rnnt_decoder + joint_pred) runs only when its input changed;
//  * with joint_block > 1, the joint for frames t..t+B-1 under one fixed g is evaluated in one run (label
//    looping). Any argmax whose top-2 margin is below guard_margin is recomputed with the vendor's single-row call,
//    so decisions match the per-step vendor loop.
std::string Engine::rnnt_decode(std::vector<float> &enc, int64_t T, const Lang &lang, const Ort::RunOptions &run,
                                double *stats) {
  const double tj0 = now_ms();
  std::vector<float> encT((size_t)T * kDModel);
  for (int64_t c = 0; c < kDModel; ++c)
    for (int64_t t = 0; t < T; ++t) encT[t * kDModel + c] = enc[c * T + t];
  int64_t eshp[3] = {1, T, kDModel};
  Ort::Value ein = Ort::Value::CreateTensor<float>(mem_, encT.data(), encT.size(), eshp, 3);
  const char *io_in[1] = {"input"};
  const char *io_out[1] = {"output"};
  auto fo = jenc_->Run(run, io_in, &ein, 1, io_out, 1);
  const float *F = fo[0].GetTensorData<float>();  // [1, T, 640]
  double t_jenc = now_ms() - tj0, t_pred = 0, t_joint = 0, dec_runs = 0, steps = 0, joint_runs = 0, fallbacks = 0;

  std::vector<float> h0((size_t)kLayers * kHidden, 0.f), c0((size_t)kLayers * kHidden, 0.f);
  std::vector<float> nh(h0.size()), nc(c0.size()), g(kHidden), gin(kHidden);
  std::vector<int> hyp;
  int last = kSos;
  bool have_g = false;
  const char *dec_in[4] = {"targets", "target_length", "states.1", "onnx::Slice_3"};
  const char *dec_out[4] = {"outputs", "prednet_lengths", "states", "162"};
  int64_t tshp[2] = {1, 1}, lshp[1] = {1}, sshp[3] = {kLayers, 1, kHidden};

  auto run_prediction = [&]() {
    const double q0 = now_ms();
    int32_t tgt = last, tlen = 1;
    Ort::Value in[4] = {Ort::Value::CreateTensor<int32_t>(mem_, &tgt, 1, tshp, 2),
                        Ort::Value::CreateTensor<int32_t>(mem_, &tlen, 1, lshp, 1),
                        Ort::Value::CreateTensor<float>(mem_, h0.data(), h0.size(), sshp, 3),
                        Ort::Value::CreateTensor<float>(mem_, c0.data(), c0.size(), sshp, 3)};
    auto o = dec_->Run(run, dec_in, in, 4, dec_out, 4);
    std::memcpy(gin.data(), o[0].GetTensorData<float>(), kHidden * sizeof(float));  // [1,640,1] -> [1,1,640]
    std::memcpy(nh.data(), o[2].GetTensorData<float>(), nh.size() * sizeof(float));
    std::memcpy(nc.data(), o[3].GetTensorData<float>(), nc.size() * sizeof(float));
    int64_t vshp[3] = {1, 1, kHidden};
    Ort::Value pin = Ort::Value::CreateTensor<float>(mem_, gin.data(), gin.size(), vshp, 3);
    auto po = jpred_->Run(run, io_in, &pin, 1, io_out, 1);
    std::memcpy(g.data(), po[0].GetTensorData<float>(), kHidden * sizeof(float));
    dec_runs += 1;
    have_g = true;
    t_pred += now_ms() - q0;
  };
  // joint for rows f[t0..t0+n-1] + g: [1, n, 640] -> logits [1, n, V]
  std::vector<float> jin, logits;
  int V = 0;
  auto run_joint = [&](int64_t t0, int64_t n) {
    const double q0 = now_ms();
    jin.resize((size_t)n * kHidden);
    for (int64_t r = 0; r < n; ++r) {
      const float *f = F + (t0 + r) * kHidden;
      float *o = &jin[(size_t)r * kHidden];
      for (int k = 0; k < kHidden; ++k) o[k] = f[k] + g[k];
    }
    int64_t jshp[3] = {1, n, kHidden};
    Ort::Value x = Ort::Value::CreateTensor<float>(mem_, jin.data(), jin.size(), jshp, 3);
    Ort::Session *pre = n > 1 ? jpre_blk_ : jpre_.get(), *post = n > 1 ? lang.jpost_blk : lang.jpost.get();
    auto jo = pre->Run(run, io_in, &x, 1, io_out, 1);
    auto lo = post->Run(run, io_in, &jo[0], 1, io_out, 1);
    V = (int)lo[0].GetTensorTypeAndShapeInfo().GetShape().back();
    const float *L = lo[0].GetTensorData<float>();
    logits.assign(L, L + (size_t)n * V);
    joint_runs += 1;
    t_joint += now_ms() - q0;
  };
  auto exact_token = [&](int64_t t) {  // the vendor's own single-row call
    run_joint(t, 1);
    return log_softmax_argmax(logits.data(), V);
  };
  auto fast_token = [&](const float *r) -> int {  // -1 = margin too small, recheck exactly
    int b1 = 0;
    float v1 = r[0], v2 = -INFINITY;
    for (int k = 1; k < V; ++k) {
      if (r[k] > v1) {
        v2 = v1;
        v1 = r[k];
        b1 = k;
      } else if (r[k] > v2) {
        v2 = r[k];
      }
    }
    return (v1 - v2 > cfg_.guard_margin) ? b1 : -1;
  };
  auto emit = [&](int tok) {
    hyp.push_back(tok);
    last = tok;
    h0 = nh;  // state advances only on emission
    c0 = nc;
    have_g = false;
  };

  int64_t t = 0;
  int symbols = 0;
  while (t < T) {
    if (!have_g || !cfg_.rnnt_cache) run_prediction();
    if (symbols >= kMaxSymbols) {
      ++t;
      symbols = 0;
      continue;
    }
    if (symbols == 0 && cfg_.joint_block > 1) {
      const int64_t n = std::min<int64_t>(cfg_.joint_block, T - t);
      run_joint(t, n);
      std::vector<float> block = logits;
      int64_t j = 0;
      int tok = kBlank;
      for (; j < n; ++j) {
        tok = fast_token(&block[(size_t)j * V]);
        if (tok < 0) {
          fallbacks += 1;
          tok = exact_token(t + j);
        }
        steps += 1;
        if (tok != kBlank) break;
      }
      if (j == n) {  // all blanks under this g
        t += n;
        continue;
      }
      t += j;
      emit(tok);
      symbols = 1;
      continue;
    }
    // A single frame (vendor path, or the frame right after an emission): the vendor computes this row with M = 1
    // as well, so the single-row call is the vendor call.
    const int tok = exact_token(t);
    steps += 1;
    if (tok == kBlank) {
      ++t;
      symbols = 0;
    } else {
      emit(tok);
      ++symbols;
    }
  }
  if (stats) {
    stats[5] = dec_runs;
    stats[6] = steps;
    stats[7] = (double)hyp.size();
    stats[8] = t_pred;
    stats[9] = t_joint;
    stats[10] = t_jenc;
    stats[11] = fallbacks;
    stats[12] = joint_runs;
  }
  return finish_text(lang.vocab, hyp);
}

std::string Engine::transcribe_features(const float *feats, int64_t F, int64_t valid, const Lang &lang, int head,
                                        const Ort::RunOptions *run, double *stats, double t0, double t_fe) {
  if (!has_head(head)) throw EngineError(ErrKind::Head, head == kCtc ? "the CTC head is not loaded" : "the RNNT head is not loaded");
  pin_caller();
  const Ort::RunOptions none{nullptr};
  const Ort::RunOptions &r = run ? *run : none;
  int64_t T = 0;
  auto enc = encode(feats, F, valid, T, run);
  const double t_enc = now_ms();
  std::string text = head == kCtc ? ctc_decode(enc, T, lang, r, stats) : rnnt_decode(enc, T, lang, r, stats);
  const double t_end = now_ms();
  if (stats) {
    stats[0] = t_fe - t0;
    stats[1] = t_enc - t_fe;
    stats[2] = t_end - t_enc;
    stats[3] = t_end - t0;
    stats[4] = (double)T;
  }
  return text;
}

std::string Engine::transcribe(const float *pcm, size_t n, const Lang &lang, int head, const Ort::RunOptions *run,
                               double *stats, int frontend_helpers) {
  pin_caller();
  const double t0 = now_ms();
  int64_t valid = 0;
  std::vector<float> feats = features(pcm, n, &valid, frontend_helpers);
  const int64_t F = (int64_t)feats.size() / kMel;
  const double t_fe = now_ms();
  return transcribe_features(feats.data(), F, valid, lang, head, run, stats, t0, t_fe);
}

}  // namespace vc::indic::cpu

// ------------------------------------------------------------------------------------------------ C ABI (mm_indic.h)
using vc::indic::cpu::Engine;
using vc::indic::cpu::EngineError;
using vc::indic::cpu::ErrKind;

struct mm_indic_engine {
  std::unique_ptr<Engine> e;
};

namespace {
int write_out(const std::string &s, char *out, size_t cap) {
  if (s.size() + 1 > cap) return -(int)(s.size() + 2);
  std::memcpy(out, s.data(), s.size());
  out[s.size()] = 0;
  return (int)s.size();
}

std::vector<float> to_float(const int16_t *pcm, size_t n) {
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = (float)pcm[i] / 32768.f;  // the vendor worker's int16 / 32768
  return x;
}
}  // namespace

extern "C" {

mm_indic_engine *mm_indic_create(const mm_indic_config *cfg) {
  try {
    auto h = std::make_unique<mm_indic_engine>();
    h->e = std::make_unique<Engine>(*cfg);
    return h.release();
  } catch (const std::exception &ex) {
    g_err = ex.what();
    return nullptr;
  }
}

void mm_indic_destroy(mm_indic_engine *e) { delete e; }

const char *mm_indic_last_error(mm_indic_engine *) { return g_err.c_str(); }

int mm_indic_transcribe_pcm16_ex(mm_indic_engine *h, const char *language, int decoding, const int16_t *pcm, size_t n,
                                 char *out, size_t cap, double *stats) {
  try {
    Engine &e = *h->e;
    const std::string lang = language && *language ? language : e.default_language();
    const int head = decoding < 0 ? e.default_head() : decoding;
    if (!e.has_head(head)) {
      g_err = "head not loaded";
      return -4;
    }
    const auto x = to_float(pcm, n);
    return write_out(e.transcribe(x.data(), x.size(), e.language(lang), head, nullptr, stats), out, cap);
  } catch (const EngineError &ex) {
    g_err = ex.what();
    return ex.kind == ErrKind::Language ? -3 : ex.kind == ErrKind::Head ? -4 : -1;
  } catch (const std::exception &ex) {
    g_err = ex.what();
    return -1;
  }
}

int mm_indic_transcribe_pcm16(mm_indic_engine *h, const int16_t *pcm, size_t n, char *out, size_t cap, double *stats) {
  const int r = mm_indic_transcribe_pcm16_ex(h, nullptr, -1, pcm, n, out, cap, stats);
  return r == -3 || r == -4 ? -1 : r;
}

int mm_indic_transcribe_features(mm_indic_engine *h, const float *feats, int64_t F, int64_t valid, char *out,
                                 size_t cap, double *stats) {
  try {
    Engine &e = *h->e;
    const double t0 = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now().time_since_epoch()).count();
    return write_out(e.transcribe_features(feats, F, valid, e.language(e.default_language()), e.default_head(),
                                           nullptr, stats, t0, t0),
                     out, cap);
  } catch (const std::exception &ex) {
    g_err = ex.what();
    return -1;
  }
}

int64_t mm_indic_features(mm_indic_engine *h, const int16_t *pcm, size_t n, float *feats, int64_t cap_frames,
                          int64_t *n_valid) {
  try {
    int64_t valid = 0;
    const auto x = to_float(pcm, n);
    std::vector<float> f = h->e->features(x.data(), x.size(), &valid);
    const int64_t F = (int64_t)f.size() / Engine::kMel;
    if (n_valid) *n_valid = valid;
    if (feats) {
      if (cap_frames < F) throw std::runtime_error("feature buffer too small");
      std::memcpy(feats, f.data(), f.size() * sizeof(float));
    }
    return F;
  } catch (const std::exception &ex) {
    g_err = ex.what();
    return -1;
  }
}

int64_t mm_indic_encode_features(mm_indic_engine *h, const float *feats, int64_t F, int64_t valid, float *out,
                                 size_t cap) {
  try {
    int64_t T = 0;
    auto enc = h->e->encode(feats, F, valid, T, nullptr);
    if (enc.size() > cap) throw std::runtime_error("encoder buffer too small");
    std::memcpy(out, enc.data(), enc.size() * sizeof(float));
    return T;
  } catch (const std::exception &ex) {
    g_err = ex.what();
    return -1;
  }
}

}  // extern "C"
