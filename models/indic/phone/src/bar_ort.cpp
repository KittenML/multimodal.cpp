#include "bar_ort.h"

#include <onnxruntime_cxx_api.h>
#if defined(__ANDROID__)
#include <nnapi_provider_factory.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include "fbank_phone.h"

namespace indic_phone {
namespace {
double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(f, line)) out.push_back(line);
  return out;
}
std::string unescape(const std::string& s) {
  std::string o;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) { char c = s[++i]; o.push_back(c == 'n' ? '\n' : c); }
    else o.push_back(s[i]);
  }
  return o;
}
}  // namespace

struct BarOrt::Impl {
  BarConfig cfg;
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "indic_bar"};
  std::unique_ptr<Ort::Session> enc, ctc, dec, jenc, jpred, jpre, jpost;
  std::unique_ptr<indic_phone::NemoFbank> fbank;
  std::vector<std::string> vocab;
  std::vector<int64_t> mask;
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

  // model_onnx.py _rnnt_decode (vendor), greedy, SOS = BLANK = 256, RNNT_MAX_SYMBOLS = 10.
  std::string rnnt_decode(Ort::Value& enc_out) {
    auto sh = enc_out.GetTensorTypeAndShapeInfo().GetShape();  // [1, 1024, T]
    const int64_t C = sh[1], T = sh[2];
    const float* e = enc_out.GetTensorData<float>();
    std::vector<float> et((size_t)T * C);  // encoder_outputs.transpose(0, 2, 1)
    for (int64_t c = 0; c < C; ++c) for (int64_t t = 0; t < T; ++t) et[(size_t)t * C + c] = e[(size_t)c * T + t];
    int64_t es[3] = {1, T, C};
    Ort::Value ein = Ort::Value::CreateTensor<float>(mem, et.data(), et.size(), es, 3);
    const char* io_in[1] = {"input"}; const char* io_out[1] = {"output"};
    auto fo = jenc->Run(Ort::RunOptions{nullptr}, io_in, &ein, 1, io_out, 1);
    const float* f = fo[0].GetTensorData<float>();  // [1, T, 640]
    std::vector<float> h(2 * 640, 0.f), c(2 * 640, 0.f), nh(2 * 640), nc(2 * 640), g(640), j(640);
    std::vector<int> hyp{256};
    bool cached = false;
    std::string s;
    int64_t ss[3] = {2, 1, 640}, ts[2] = {1, 1}, ls[1] = {1}, gs[3] = {1, 1, 640};
    for (int64_t t = 0; t < T; ++t) {
      for (int sym = 0; sym < 10; ++sym) {
        if (!cached || !cfg.rnnt_cache) {
          int32_t tok = hyp.back(), tl = 1;
          Ort::Value din[4] = {Ort::Value::CreateTensor<int32_t>(mem, &tok, 1, ts, 2), Ort::Value::CreateTensor<int32_t>(mem, &tl, 1, ls, 1),
                               Ort::Value::CreateTensor<float>(mem, h.data(), h.size(), ss, 3),
                               Ort::Value::CreateTensor<float>(mem, c.data(), c.size(), ss, 3)};
          const char* dn[4] = {"targets", "target_length", "states.1", "onnx::Slice_3"};
          const char* dout[4] = {"outputs", "prednet_lengths", "states", "162"};
          auto d = dec->Run(Ort::RunOptions{nullptr}, dn, din, 4, dout, 4);
          std::memcpy(nh.data(), d[2].GetTensorData<float>(), nh.size() * 4);
          std::memcpy(nc.data(), d[3].GetTensorData<float>(), nc.size() * 4);
          // g.transpose(0, 2, 1): [1, 640, 1] -> [1, 1, 640] (same memory for U = 1)
          Ort::Value gin = Ort::Value::CreateTensor<float>(mem, const_cast<float*>(d[0].GetTensorData<float>()), 640, gs, 3);
          auto gp = jpred->Run(Ort::RunOptions{nullptr}, io_in, &gin, 1, io_out, 1);
          std::memcpy(g.data(), gp[0].GetTensorData<float>(), 640 * 4);
          cached = true;
        }
        for (int u = 0; u < 640; ++u) j[u] = f[(size_t)t * 640 + u] + g[u];
        Ort::Value jin = Ort::Value::CreateTensor<float>(mem, j.data(), 640, gs, 3);
        auto pre = jpre->Run(Ort::RunOptions{nullptr}, io_in, &jin, 1, io_out, 1);
        auto lo = jpost->Run(Ort::RunOptions{nullptr}, io_in, &pre[0], 1, io_out, 1);
        const float* r = lo[0].GetTensorData<float>();
        float m = r[0];
        for (int k = 1; k < 257; ++k) m = std::max(m, r[k]);
        float sum = 0.f;
        for (int k = 0; k < 257; ++k) sum += std::exp(r[k] - m);
        const float l = std::log(sum);
        int best = 0; float bv = (r[0] - m) - l;
        for (int k = 1; k < 257; ++k) { const float v = (r[k] - m) - l; if (v > bv) { bv = v; best = k; } }
        if (best == 256) break;
        hyp.push_back(best);
        h = nh; c = nc;
        cached = false;
        s += vocab[best];
      }
    }
    std::string o;
    static const std::string kSp = "\xE2\x96\x81";
    for (size_t i = 0; i < s.size();) {
      if (s.compare(i, 3, kSp) == 0) { o.push_back(' '); i += 3; } else o.push_back(s[i++]);
    }
    const size_t b = o.find_first_not_of(" \t\n\r\f\v");
    return b == std::string::npos ? std::string() : o.substr(b, o.find_last_not_of(" \t\n\r\f\v") - b + 1);
  }

  Ort::SessionOptions opts(const char* tag) {
    Ort::SessionOptions o;  // vendor: ort.InferenceSession(path, providers=[CPU]) -> defaults
    if (cfg.threads > 0) o.SetIntraOpNumThreads(cfg.threads);
    o.AddConfigEntry("session.intra_op.allow_spinning", cfg.spinning ? "1" : "0");
    if (!cfg.affinity.empty()) o.AddConfigEntry("session.intra_op_thread_affinities", cfg.affinity.c_str());
    if (!cfg.profile.empty()) o.EnableProfiling((cfg.profile + "_" + tag).c_str());
    if (cfg.ep == "xnnpack") {
      std::unordered_map<std::string, std::string> po{{"intra_op_num_threads", std::to_string(std::max(1, cfg.ep_threads))}};
      o.AppendExecutionProvider("XNNPACK", po);
    } else if (cfg.ep == "nnapi") {
#if defined(__ANDROID__)
      Ort::ThrowOnError(OrtSessionOptionsAppendExecutionProvider_Nnapi(o, 0));
#else
      throw std::runtime_error("nnapi EP is Android only");
#endif
    } else if (cfg.ep != "cpu") {
      throw std::runtime_error("unknown ep " + cfg.ep);
    }
    return o;
  }
};

BarOrt::BarOrt(const BarConfig& c) : p_(new Impl) {
  p_->cfg = c;
  const std::string a = c.assets;
  p_->enc = std::make_unique<Ort::Session>(p_->env, (a + "/assets/encoder.onnx").c_str(), p_->opts("enc"));
  if (c.rnnt) {
    auto mk = [&](const std::string& n) { return std::make_unique<Ort::Session>(p_->env, (a + "/assets/" + n + ".onnx").c_str(), p_->opts(n.c_str())); };
    p_->dec = mk("rnnt_decoder"); p_->jenc = mk("joint_enc"); p_->jpred = mk("joint_pred"); p_->jpre = mk("joint_pre_net");
    p_->jpost = mk("joint_post_net_" + c.lang);
  } else {
    p_->ctc = std::make_unique<Ort::Session>(p_->env, (a + "/assets/ctc_decoder.onnx").c_str(), p_->opts("ctc"));
  }
  p_->fbank = std::make_unique<indic_phone::NemoFbank>(a + "/vc_pack/fbank.bin");
  for (auto& l : read_lines(a + "/vc_pack/vocab_" + c.lang + ".txt")) p_->vocab.push_back(unescape(l));
  if (!c.rnnt)
    for (auto& l : read_lines(a + "/vc_pack/mask_" + c.lang + ".txt")) p_->mask.push_back(std::stoll(l));
}

BarOrt::~BarOrt() = default;

void BarOrt::end_profiling() {
  Ort::AllocatorWithDefaultOptions al;
  if (p_->cfg.profile.empty()) return;
  p_->enc->EndProfilingAllocated(al);
  if (p_->ctc) p_->ctc->EndProfilingAllocated(al);
}

std::string BarOrt::transcribe(const int16_t* pcm, size_t n, double* st) {
  auto& P = *p_;
  const double t0 = now_ms();
  int64_t valid = 0;
  std::vector<float> feats = P.fbank->compute(pcm, n, &valid);
  const int64_t F = (int64_t)feats.size() / 80;
  const double t1 = now_ms();
  // encoder.run(['outputs','encoded_lengths'], {'audio_signal': feats, 'length': [len]})
  int64_t shp[3] = {1, 80, F}, len = valid, lshp[1] = {1};
  Ort::Value in[2] = {Ort::Value::CreateTensor<float>(P.mem, feats.data(), feats.size(), shp, 3),
                      Ort::Value::CreateTensor<int64_t>(P.mem, &len, 1, lshp, 1)};
  const char* in_names[2] = {"audio_signal", "length"};
  const char* out_names[2] = {"outputs", "encoded_lengths"};
  auto eo = P.enc->Run(Ort::RunOptions{nullptr}, in_names, in, 2, out_names, 2);
  const double t2 = now_ms();
  if (P.cfg.rnnt) {
    std::string txt = P.rnnt_decode(eo[0]);
    const double t3 = now_ms();
    if (st) { st[0] = t1 - t0; st[1] = t2 - t1; st[2] = t3 - t2; st[3] = t3 - t0; st[4] = (double)eo[0].GetTensorTypeAndShapeInfo().GetShape()[2]; }
    return txt;
  }
  // ctc_decoder.run(['logprobs'], {'encoder_output': outputs})
  const char* cin[1] = {"encoder_output"};
  const char* cout[1] = {"logprobs"};
  auto co = P.ctc->Run(Ort::RunOptions{nullptr}, cin, &eo[0], 1, cout, 1);
  auto dims = co[0].GetTensorTypeAndShapeInfo().GetShape();
  const int64_t T = dims[1], V = dims[2];
  const float* lp = co[0].GetTensorData<float>();
  // logprobs[:, :, mask].log_softmax(-1); argmax (first max wins); unique_consecutive; drop blank
  std::vector<float> row(P.mask.size());
  std::vector<int> ids;
  int prev = -1;
  for (int64_t t = 0; t < T; ++t) {
    const float* r = lp + t * V;
    for (size_t k = 0; k < P.mask.size(); ++k) row[k] = r[P.mask[k]];
    float m = row[0];
    for (float v : row) m = std::max(m, v);
    float s = 0.f;
    for (float v : row) s += std::exp(v - m);
    const float l = std::log(s);
    int best = 0;
    float bv = (row[0] - m) - l;
    for (size_t k = 1; k < row.size(); ++k) {
      const float v = (row[k] - m) - l;
      if (v > bv) { bv = v; best = (int)k; }
    }
    if (best != prev && best != 256) ids.push_back(best);
    prev = best;
  }
  std::string s;
  for (int id : ids) s += P.vocab[id];
  std::string r;
  static const std::string kSp = "\xE2\x96\x81";
  for (size_t i = 0; i < s.size();) {
    if (s.compare(i, 3, kSp) == 0) { r.push_back(' '); i += 3; } else r.push_back(s[i++]);
  }
  const size_t b = r.find_first_not_of(" \t\n\r\f\v");
  r = b == std::string::npos ? std::string() : r.substr(b, r.find_last_not_of(" \t\n\r\f\v") - b + 1);
  const double t3 = now_ms();
  if (st) { st[0] = t1 - t0; st[1] = t2 - t1; st[2] = t3 - t2; st[3] = t3 - t0; st[4] = (double)T; }
  return r;
}

}  // namespace indic_phone
