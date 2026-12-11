// models/vieneu/arm/vn_codec_ort.cc: see vn_codec_ort.h. Ported from the initial phone CLI
// (tools/vieneu_phone_cli.cpp, struct Codec), which stays as the parity reference.
#include "vn_codec_ort.h"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <fstream>
#include <sstream>

namespace vc::vieneu {
namespace {

constexpr int kNvq = 16;

Ort::Env& ort_env() {
  static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "multimodal-vieneu");
  return env;
}
Ort::MemoryInfo& cpu_mem() {
  static Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  return mi;
}
template <class T>
Ort::Value tensor(T* p, size_t n, const std::vector<int64_t>& shape) {
  return Ort::Value::CreateTensor<T>(cpu_mem(), p, n, shape.data(), shape.size());
}

struct SpecEntry {
  std::string in, out;
  bool f32 = false;
  int init = 0;
  std::vector<int64_t> shape;
};

}  // namespace

struct OrtCodec::Stream {
  std::vector<Ort::Value> v;
  std::vector<std::vector<int32_t>> i32;
  std::vector<std::vector<float>> f32;
};
void OrtCodec::StreamDel::operator()(Stream* s) const { delete s; }

struct OrtCodec::Impl {
  std::unique_ptr<Ort::Session> sess;
  std::vector<std::string> in, out;
  std::vector<const char*> inp, outp;
  std::vector<SpecEntry> spec;
  std::vector<int> st_in, st_out;
  int in_codes = -1, in_lens = -1, out_audio = -1, out_lens = -1;
  int idx(const std::vector<std::string>& v, const std::string& n) const {
    for (size_t i = 0; i < v.size(); ++i)
      if (v[i] == n) return (int)i;
    return -1;
  }
};

OrtCodec::~OrtCodec() = default;

std::unique_ptr<OrtCodec> OrtCodec::open(const std::string& dir, int threads, std::string* err) {
  std::unique_ptr<OrtCodec> c(new OrtCodec());
  c->p_ = std::make_unique<Impl>();
  Impl& p = *c->p_;
  try {
    Ort::SessionOptions so;  // the vendor's session options (OnnxV3LiteEngine), threads chosen by the placement
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.SetInterOpNumThreads(1);
    so.AddConfigEntry("session.intra_op.allow_spinning", "0");
    so.SetIntraOpNumThreads(std::max(1, threads));
    const std::string model = dir + "/codec/moss_audio_tokenizer_decode_step_dyn.onnx";
    p.sess = std::make_unique<Ort::Session>(ort_env(), model.c_str(), so);
    Ort::AllocatorWithDefaultOptions al;
    for (size_t i = 0; i < p.sess->GetInputCount(); ++i) p.in.push_back(p.sess->GetInputNameAllocated(i, al).get());
    for (size_t i = 0; i < p.sess->GetOutputCount(); ++i) p.out.push_back(p.sess->GetOutputNameAllocated(i, al).get());
    for (auto& x : p.in) p.inp.push_back(x.c_str());
    for (auto& x : p.out) p.outp.push_back(x.c_str());
  } catch (const std::exception& e) {
    *err = std::string("codec: ") + e.what();
    return nullptr;
  }
  std::ifstream f(dir + "/codec_spec.txt");
  if (!f) { *err = "codec: missing codec_spec.txt"; return nullptr; }
  std::string line;
  while (std::getline(f, line)) {
    std::stringstream ss(line);
    SpecEntry e;
    std::string dt;
    if (!(ss >> e.in >> e.out >> dt >> e.init)) continue;
    e.f32 = dt == "f32";
    int64_t d;
    while (ss >> d) e.shape.push_back(d);
    p.spec.push_back(e);
  }
  for (auto& e : p.spec) {
    p.st_in.push_back(p.idx(p.in, e.in));
    p.st_out.push_back(p.idx(p.out, e.out));
    if (p.st_in.back() < 0 || p.st_out.back() < 0) { *err = "codec: spec names do not match the graph (" + e.in + ")"; return nullptr; }
  }
  p.in_codes = p.idx(p.in, "audio_codes");
  p.in_lens = p.idx(p.in, "audio_code_lengths");
  p.out_audio = p.idx(p.out, "audio");
  p.out_lens = p.idx(p.out, "audio_lengths");
  if (p.in_codes < 0 || p.in_lens < 0 || p.out_audio < 0 || p.out_lens < 0 || p.spec.empty()) {
    *err = "codec: unexpected graph inputs/outputs";
    return nullptr;
  }
  return c;
}

OrtCodec::StreamPtr OrtCodec::new_stream() const {
  const Impl& p = *p_;
  StreamPtr s(new Stream());
  s->i32.assign(p.spec.size(), {});
  s->f32.assign(p.spec.size(), {});
  for (size_t i = 0; i < p.spec.size(); ++i) {
    SpecEntry e = p.spec[i];
    // growing caches: keys/values [1,H,ctx,D] and positions [1,ctx] start with 0 slots
    if (e.f32 && e.shape.size() == 4) e.shape[2] = 0;
    else if (!e.f32 && e.init == -1 && e.shape.size() == 2) e.shape[1] = 0;
    size_t n = 1;
    for (auto d : e.shape) n *= (size_t)d;
    if (e.f32) {
      s->f32[i].assign(std::max<size_t>(n, 1), (float)e.init);
      s->v.push_back(tensor<float>(s->f32[i].data(), n, e.shape));
    } else {
      s->i32[i].assign(std::max<size_t>(n, 1), e.init);
      s->v.push_back(tensor<int32_t>(s->i32[i].data(), n, e.shape));
    }
  }
  return s;
}

bool OrtCodec::decode(Stream& s, const int32_t* codes, int n, std::vector<float>* mono, std::string* err) const {
  const Impl& p = *p_;
  try {
    std::vector<int32_t> c(codes, codes + (size_t)n * kNvq);
    int32_t len = n;
    std::vector<Ort::Value> in(p.in.size());
    in[p.in_codes] = tensor<int32_t>(c.data(), c.size(), {1, n, kNvq});
    in[p.in_lens] = tensor<int32_t>(&len, 1, {1});
    for (size_t i = 0; i < p.spec.size(); ++i) in[p.st_in[i]] = std::move(s.v[i]);
    auto out = p.sess->Run(Ort::RunOptions{nullptr}, p.inp.data(), in.data(), in.size(), p.outp.data(), p.outp.size());
    for (size_t i = 0; i < p.spec.size(); ++i) s.v[i] = std::move(out[p.st_out[i]]);
    auto shp = out[p.out_audio].GetTensorTypeAndShapeInfo().GetShape();  // [1, 2, N]
    const float* a = out[p.out_audio].GetTensorData<float>();
    const int64_t N = shp[2];
    const auto lt = out[p.out_lens].GetTensorTypeAndShapeInfo().GetElementType();
    const int64_t L = lt == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? out[p.out_lens].GetTensorData<int64_t>()[0]
                                                                : (int64_t)out[p.out_lens].GetTensorData<int32_t>()[0];
    const int64_t m = std::min<int64_t>(N, L);
    const size_t base = mono->size();
    mono->resize(base + (size_t)m);
    for (int64_t i = 0; i < m; ++i) (*mono)[base + i] = (a[i] + a[N + i]) / 2.0f;
  } catch (const std::exception& e) {
    *err = std::string("codec: ") + e.what();
    return false;
  }
  return true;
}

}  // namespace vc::vieneu
