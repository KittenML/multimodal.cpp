// IndicConformer 600M on GGML. See indic_ggml.h.
//
// The encoder graph is adapted from speech.cpp's FastConformer encoder (src/families/fastconformer/encoder.cpp at
// d4b53e6091d28e0f127e718aec06eaa433f407dd, MIT License, Copyright (c) 2026 Sakasegawa): dw_striding subsampling,
// rel_pos attention over the whole utterance, the conformer convolution with its batch norm folded into the depthwise
// kernel by the converter. Activations are [channels, frames] (ne0 = channels).
#include "indic_ggml.h"

#if defined(_WIN32)
#include <filesystem>
#include <fstream>
#else
#include <fcntl.h>
#include <unistd.h>
#endif
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <set>
#include <thread>

#include "fbank_phone.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "vc/cpu/kernels.h"
#if defined(__AVX2__) && defined(__FMA__)
#include "vmath_avx2.h"  // kernels/cpu/turbo: exp256
#endif

namespace indic_ggml {
namespace {

constexpr int kVocab = 257, kBlank = 256, kBlock = 256, kSos = 256, kMaxGraph = 8192;

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

ggml_tensor* mm(ggml_context* ctx, ggml_tensor* a, ggml_tensor* b) {
  ggml_tensor* t = ggml_mul_mat(ctx, a, b);
  ggml_prec_set_acc(t, GGML_PREC_F32);
  return t;
}

// Depthwise convolution of x [channels, width, height] by kernel [kw, kh, 1, channels] (speech.cpp depthwise()):
// ggml_conv_2d_dw_direct on the channel-fastest layout, taps channel-fastest as the CPU and Vulkan kernels read them.
ggml_tensor* depthwise(ggml_context* ctx, ggml_tensor* x, ggml_tensor* kernel, int stride, int pad_w, int pad_h) {
  kernel = ggml_permute(ctx, ggml_cont(ctx, ggml_permute(ctx, kernel, 2, 3, 1, 0)), 3, 2, 0, 1);
  ggml_tensor* y = ggml_conv_2d_dw_direct(ctx, kernel, ggml_permute(ctx, x, 2, 0, 1, 3), stride, stride, pad_w, pad_h, 1, 1);
  return ggml_permute(ctx, y, 1, 2, 0, 3);
}

// 8 independent accumulators per dot product (vectorizable without reassociation flags).
inline float dot(const float* a, const float* b, int n) {
  float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= n; i += 8)
    for (int l = 0; l < 8; ++l) s[l] += a[i + l] * b[i + l];
  for (; i < n; ++i) s[0] += a[i] * b[i];
  return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}
// y[r] = b[r] + W[r, :] . x  (W row-major [rows, n], torch Linear layout)
void gemv(const float* W, const float* b, const float* x, int rows, int n, float* y) {
  for (int r = 0; r < rows; ++r) y[r] = dot(W + (size_t)r * n, x, n) + (b ? b[r] : 0.f);
}
inline float sigm(float v) { return 1.f / (1.f + std::exp(-v)); }

std::string finish_text(const std::string& s) {
  std::string o;
  static const std::string kSp = "\xE2\x96\x81";
  for (size_t i = 0; i < s.size();) {
    if (s.compare(i, 3, kSp) == 0) { o.push_back(' '); i += 3; } else o.push_back(s[i++]);
  }
  const size_t b = o.find_first_not_of(" \t\n\r\f\v");
  return b == std::string::npos ? std::string() : o.substr(b, o.find_last_not_of(" \t\n\r\f\v") - b + 1);
}

}  // namespace

// MM_INDIC_GGML_PROFILE=1: time every graph node (the scheduler computes node by node) and print one JSON line per
// request to stderr, summed by op and weight name. Diagnostic only: per-node dispatch adds overhead.
struct Profile {
  std::chrono::steady_clock::time_point last;
  std::map<std::string, std::pair<double, int>> acc;
  static bool cb(ggml_tensor* t, bool ask, void* ud) {
    if (ask) return true;
    auto* p = static_cast<Profile*>(ud);
    const auto now = std::chrono::steady_clock::now();
    std::string key = ggml_op_desc(t);
    if (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_GET_ROWS) {
      std::string w = t->src[0]->name;
      if (w.rfind("blk.", 0) == 0) w = w.substr(w.find('.', 4) + 1);
      key += ":" + w;
    }
    auto& a = p->acc[key];
    a.first += std::chrono::duration<double, std::milli>(now - p->last).count();
    a.second += 1;
    p->last = now;
    return true;
  }
  void dump(int64_t frames) {
    std::vector<std::pair<std::string, std::pair<double, int>>> v(acc.begin(), acc.end());
    std::sort(v.begin(), v.end(), [](auto& x, auto& y) { return x.second.first > y.second.first; });
    std::string j = "{\"indic_ggml_profile\":{\"frames\":" + std::to_string(frames) + ",\"ops\":[";
    for (size_t i = 0; i < v.size(); ++i)
      j += (i ? "," : "") + std::string("[\"") + v[i].first + "\"," + std::to_string(v[i].second.first) + "," +
           std::to_string(v[i].second.second) + "]";
    fprintf(stderr, "%s]}}\n", j.c_str());
    acc.clear();
  }
};

struct GgmlAsr::Impl {
  std::unique_ptr<Profile> node_prof;
  NativeConfig cfg;
  std::string path, kernel_name;
  gguf_context* gg = nullptr;
  ggml_context* meta = nullptr;
  ggml_context* wctx = nullptr;
  ggml_backend_buffer_t wbuf = nullptr;
  ggml_context* pctx = nullptr;
  ggml_backend_buffer_t pbuf = nullptr;
  ggml_context* posctx = nullptr;          // linear_pos weights, loaded only for inputs beyond the position cache
  ggml_backend_buffer_t posbuf = nullptr;
  std::vector<ggml_backend_t> backends;  // primary first, CPU last (the scheduler's fallback)
  ggml_backend_t primary = nullptr;
  bool gpu = false;
  ggml_backend_sched_t sched = nullptr;
  std::map<std::string, ggml_tensor*> W;     // weights on the primary backend
  // CPU route on AVX2: the per-layer linears run on the house 6x16 GEMM (kernels/cpu, packed panels) as a GGML custom
  // op on the CPU backend's threads; these weights live only here (not in W), so memory does not grow.
  struct Packed { vc::cpu::PackedB b; vc::cpu::Epilogue ep; };
  std::map<std::string, Packed> packed;
  std::map<std::string, ggml_tensor*> P;     // per-layer projected positions [d, 2S+1]
  int64_t span = 0;                          // S: cached relative positions S..-S
  int d = 1024, layers = 24, heads = 8, kernel = 9, sub_layers = 3;
  float eps = 1e-5f, xscale = 32.f, ff_factor = 0.5f, pos_base = 10000.f;
  std::vector<std::string> langs;
  std::map<std::string, std::vector<std::string>> vocab;
  std::unique_ptr<indic_phone::NemoFbank> fbank;
  // RNNT on the host
  int ph = 640, plays = 2, max_symbols = 10;
  std::vector<float> embed, joint_pred_w, joint_pred_b;
  std::vector<std::vector<float>> lstm_ih, lstm_hh, lstm_b;
  std::map<std::string, std::pair<std::vector<float>, std::vector<float>>> joint_out;
  uint64_t host_bytes = 0;
  mutable std::map<std::string, double> prof;
  std::vector<int> no_cpus;

  ~Impl() {
    if (sched) ggml_backend_sched_free(sched);
    if (pbuf) ggml_backend_buffer_free(pbuf);
    if (pctx) ggml_free(pctx);
    if (posbuf) ggml_backend_buffer_free(posbuf);
    if (posctx) ggml_free(posctx);
    if (wbuf) ggml_backend_buffer_free(wbuf);
    if (wctx) ggml_free(wctx);
    for (auto b : backends) ggml_backend_free(b);
    if (meta) ggml_free(meta);
    if (gg) gguf_free(gg);
  }

  [[noreturn]] void fail(const std::string& m) const { throw NativeError(NativeError::kPack, path + ": " + m); }
  int64_t key(const char* k) const {
    const int64_t id = gguf_find_key(gg, k);
    if (id < 0) fail(std::string("missing key ") + k);
    return id;
  }
  std::vector<std::string> strings(const std::string& k) const {
    const int64_t id = key(k.c_str());
    std::vector<std::string> out(gguf_get_arr_n(gg, id));
    for (size_t i = 0; i < out.size(); ++i) out[i] = gguf_get_arr_str(gg, id, i);
    return out;
  }
  void read(const std::string& name, void* dst, size_t bytes) const {
    const int64_t id = gguf_find_tensor(gg, name.c_str());
    if (id < 0) fail("missing tensor " + name);
    if (ggml_nbytes(ggml_get_tensor(meta, name.c_str())) != bytes) fail("size mismatch " + name);
#if defined(_WIN32)
    const auto off = gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, id);
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    if (!file) fail("cannot open");
    if (!file.seekg(std::streamoff(off)) || !file.read(static_cast<char*>(dst), std::streamsize(bytes)))
      fail("read failed " + name);
#else
    const off_t off = (off_t)(gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, id));
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) fail("cannot open");
    size_t got = 0;
    while (got < bytes) {
      const ssize_t r = ::pread(fd, static_cast<char*>(dst) + got, bytes - got, off + (off_t)got);
      if (r <= 0) { ::close(fd); fail("read failed " + name); }
      got += (size_t)r;
    }
    ::close(fd);
#endif
  }
  // Any GGUF weight type widened to F32. This route computes in F32 (F16 with f16_weights), so a bf16, f16, q8_0 or
  // q4_k pack loads, with the values of that precision, instead of being refused.
  void read_f32(const std::string& name, float* dst, int64_t count) const {
    const ggml_tensor* t = ggml_get_tensor(meta, name.c_str());
    if (!t || ggml_nelements(t) != count) fail("size mismatch " + name);
    if (t->type == GGML_TYPE_F32) return read(name, dst, (size_t)count * sizeof(float));
    const auto* traits = ggml_get_type_traits(t->type);
    if (!traits || !traits->to_float) fail("unsupported tensor type for " + name);
    std::vector<char> raw(ggml_nbytes(t));
    read(name, raw.data(), raw.size());
    traits->to_float(raw.data(), dst, count);
  }
  std::vector<float> host(const std::string& name) {
    ggml_tensor* t = ggml_get_tensor(meta, name.c_str());
    if (!t) fail("missing tensor " + name);
    std::vector<float> v((size_t)ggml_nelements(t));
    read_f32(name, v.data(), (int64_t)v.size());
    host_bytes += v.size() * sizeof(float);
    return v;
  }
  ggml_tensor* w(const std::string& n) const {
    auto it = W.find(n);
    if (it == W.end()) fail("missing tensor " + n);
    return it->second;
  }

  void init_backends() {
#ifdef MM_INDIC_LOAD_GGML_BACKENDS
    static std::once_flag backend_registration;
    std::call_once(backend_registration, [] { ggml_backend_load_all(); });
#endif
    const bool want_gpu = cfg.device_kind == 1 || cfg.device_kind == 2 || cfg.device_kind == 4;  // CUDA, HIP, Metal
    if (want_gpu) {
      int seen = 0;
      for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const auto type = ggml_backend_dev_type(dev);  // Apple Metal and other unified-memory GPUs may report IGPU
        if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) continue;
        if (seen++ != cfg.device) continue;
        primary = ggml_backend_dev_init(dev, nullptr);
        break;
      }
      if (!primary) fail("no GGML GPU device " + std::to_string(cfg.device) + " in this build");
      backends.push_back(primary);
      gpu = true;
    } else {
      for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {  // BLAS (Accelerate) takes the products it supports
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL && cfg.blas) backends.push_back(ggml_backend_dev_init(dev, nullptr));
      }
    }
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu) fail("no GGML CPU backend");
    backends.push_back(cpu);
    if (!primary) primary = cpu;
    for (ggml_backend_t b : backends) {
      ggml_backend_dev_t dev = ggml_backend_get_device(b);
      ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
      auto set_threads = reg ? (ggml_backend_set_n_threads_t)ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads") : nullptr;
      if (set_threads) set_threads(b, cfg.threads);
    }
    kernel_name = ggml_backend_name(primary);
    sched = ggml_backend_sched_new(backends.data(), nullptr, (int)backends.size(), kMaxGraph, false, true);
    if (!sched) fail("cannot create the GGML scheduler");
    if (const char* e = std::getenv("MM_INDIC_GGML_PROFILE"); e && *e == '1') node_prof = std::make_unique<Profile>();
  }

  void load() {
    path = cfg.assets + "/" + (cfg.gguf.empty() ? std::string("indic-conformer-600m-f32.gguf") : cfg.gguf);
    gguf_init_params ip{true, &meta};
    gg = gguf_init_from_file(path.c_str(), ip);
    if (!gg) throw NativeError(NativeError::kPack, "cannot read GGUF " + path);
    d = (int)gguf_get_val_u32(gg, key("indic.encoder.d_model"));
    layers = (int)gguf_get_val_u32(gg, key("indic.encoder.layers"));
    heads = (int)gguf_get_val_u32(gg, key("indic.encoder.heads"));
    kernel = (int)gguf_get_val_u32(gg, key("indic.encoder.conv_kernel"));
    sub_layers = 0;
    for (uint32_t f = gguf_get_val_u32(gg, key("indic.encoder.subsampling_factor")); f > 1; f /= 2) ++sub_layers;
    xscale = gguf_get_val_f32(gg, key("indic.encoder.xscale"));
    eps = gguf_get_val_f32(gg, key("indic.encoder.norm_eps"));
    pos_base = gguf_get_val_f32(gg, key("indic.encoder.pos_base"));
    ff_factor = gguf_get_val_f32(gg, key("indic.encoder.ff_factor"));
    ph = (int)gguf_get_val_u32(gg, key("indic.rnnt.pred_hidden"));
    plays = (int)gguf_get_val_u32(gg, key("indic.rnnt.layers"));
    max_symbols = (int)gguf_get_val_u32(gg, key("indic.rnnt.max_symbols"));
    langs = strings("indic.languages");
    for (const auto& l : langs) {
      vocab[l] = strings("indic.vocab." + l);
      if (vocab[l].size() != (size_t)kVocab) fail("vocab of " + l + " is not 257 pieces");
    }
    {
      ggml_tensor* fb = ggml_get_tensor(meta, "frontend.fbank_bin");
      if (!fb) fail("missing frontend.fbank_bin");
      std::vector<char> blob(ggml_nbytes(fb));
      read("frontend.fbank_bin", blob.data(), blob.size());
      fbank = std::make_unique<indic_phone::NemoFbank>(blob.data(), blob.size());
    }
    for (ggml_tensor* t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t))
      if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I8) {
        std::fprintf(stderr, "{\"event\":\"route_fallback\",\"model\":\"indic-conformer\",\"detail\":\"GGUF holds %s weights; "
                             "the GGML route widens them to F32 on load\"}\n", ggml_type_name(t->type));
        break;
      }
    init_backends();
    // Weights the graph reads go to the primary backend; the RNNT prediction network and joint stay on the host.
    // Option fuse_linears (GPU): q|k|v and conv pw1 a|gate become one weight [K, sum N] and one bias each, so a layer runs
    // 6 GEMMs instead of 9; the parts' rows are appended, so each part is one contiguous byte range of the fused tensor.
    // Measured slower on Apple Metal (C1 p95 x1.024 on M4, x1.052 on M6, same transcripts): the GEMMs are compute-bound, not
    // launch-bound, and q/k/v become strided views. Off by default; kept for other GPUs.
    std::map<std::string, std::vector<std::string>> parts;
    if (gpu && cfg.fuse_linears)
      for (int l = 0; l < layers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        for (const std::string s : {".weight", ".bias"}) {
          parts[b + "attn_qkv" + s] = {b + "attn_q" + s, b + "attn_k" + s, b + "attn_v" + s};
          parts[b + "conv_pw1" + s] = {b + "conv_pw1_a" + s, b + "conv_pw1_gate" + s};
        }
      }
    std::set<std::string> in_parts;
    for (const auto& kv : parts) in_parts.insert(kv.second.begin(), kv.second.end());
    std::vector<ggml_tensor*> dev;
    for (ggml_tensor* t = ggml_get_first_tensor(meta); t; t = ggml_get_next_tensor(meta, t)) {
      const std::string n = ggml_get_name(t);
      if (in_parts.count(n)) continue;
      if (house_linear(n)) packed[n];
      else if (cfg.position_frames > 0 && pos_weight(n)) continue;  // projected into the cache; see ensure_pos_weights
      else if (n.rfind("sub.", 0) == 0 || n.rfind("blk.", 0) == 0 || n.rfind("ctc.", 0) == 0 || n.rfind("joint.enc.", 0) == 0)
        dev.push_back(t);
    }
    wctx = ggml_init({(dev.size() + parts.size()) * ggml_tensor_overhead(), nullptr, true});
    for (ggml_tensor* t : dev) {
      // Any backend: GPUs and BLAS widen F16 to F32 before the product; the plain CPU backend (Android) runs llamafile's
      // NEON F16-weight x F32-input sgemm (F32 sums) on armv8-a builds
      ggml_tensor* c = cfg.f16_weights && half_weight(t) ? ggml_new_tensor(wctx, GGML_TYPE_F16, ggml_n_dims(t), t->ne)
                                                                                : ggml_new_tensor(wctx, GGML_TYPE_F32, ggml_n_dims(t), t->ne);
      ggml_set_name(c, ggml_get_name(t));
      W[ggml_get_name(t)] = c;
    }
    for (const auto& kv : parts) {
      const ggml_tensor* t0 = ggml_get_tensor(meta, kv.second.front().c_str());
      if (!t0) fail("missing tensor " + kv.second.front());
      int64_t ne[GGML_MAX_DIMS] = {t0->ne[0], t0->ne[1], t0->ne[2], t0->ne[3]};
      const int last = ggml_n_dims(t0) - 1;
      ne[last] = 0;
      for (const auto& n : kv.second) ne[last] += ggml_get_tensor(meta, n.c_str())->ne[last];
      ggml_tensor* c = ggml_new_tensor(wctx, cfg.f16_weights && half_weight(t0) ? GGML_TYPE_F16 : GGML_TYPE_F32, last + 1, ne);
      ggml_set_name(c, kv.first.c_str());
      W[kv.first] = c;
    }
    wbuf = ggml_backend_alloc_ctx_tensors(wctx, primary);
    if (!wbuf) fail("cannot allocate the weights on " + kernel_name);
    ggml_backend_buffer_set_usage(wbuf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    {
      std::vector<char> tmp;
      std::vector<ggml_fp16_t> half;
      for (auto& kv : W) {
        const auto it = parts.find(kv.first);
        const std::vector<std::string> src = it == parts.end() ? std::vector<std::string>{kv.first} : it->second;
        size_t off = 0;
        for (const auto& name : src) {  // GGUF tensors of any weight type widen to F32 here; F16 on the device is converted too
          const int64_t count = ggml_nelements(ggml_get_tensor(meta, name.c_str()));
          const size_t bytes = (size_t)count * sizeof(float);
          if (kv.second->type == GGML_TYPE_F16) {
            tmp.resize(bytes);
            read_f32(name, reinterpret_cast<float*>(tmp.data()), count);
            half.resize(bytes / sizeof(float));
            ggml_fp32_to_fp16_row(reinterpret_cast<const float*>(tmp.data()), half.data(), (int64_t)half.size());
            ggml_backend_tensor_set(kv.second, half.data(), off, half.size() * sizeof(ggml_fp16_t));
            off += half.size() * sizeof(ggml_fp16_t);
          } else if (ggml_backend_buffer_is_host(wbuf)) {
            read_f32(name, reinterpret_cast<float*>(static_cast<char*>(kv.second->data) + off), count);
            off += bytes;
          } else {
            tmp.resize(bytes);
            read_f32(name, reinterpret_cast<float*>(tmp.data()), count);
            ggml_backend_tensor_set(kv.second, tmp.data(), off, bytes);
            off += bytes;
          }
        }
        if (off != ggml_nbytes(kv.second)) fail("size mismatch " + kv.first);
      }
    }
    if (!packed.empty()) {  // [N][K] (PyTorch Linear) -> [N/16][K][16] panels; the bias rides in the epilogue
      std::vector<float> wt;  // one scratch for every tensor, so the heap does not keep freed copies (peak RSS)
      for (auto& kv : packed) {
        const ggml_tensor* t = ggml_get_tensor(meta, kv.first.c_str());
        wt.resize((size_t)ggml_nelements(t));
        read_f32(kv.first, wt.data(), (int64_t)wt.size());
        host_bytes += wt.size() * sizeof(float);
        kv.second.b = vc::cpu::pack_b_nr(wt.data(), (int)t->ne[0], (int)t->ne[1], t->ne[0], true, 16);
        kv.second.ep.bias = static_cast<const float*>(w(kv.first.substr(0, kv.first.size() - 7) + ".bias")->data);
      }
    }
    // host decoders
    embed = host("pred.embed.weight");
    lstm_ih.resize(plays); lstm_hh.resize(plays); lstm_b.resize(plays);
    for (int l = 0; l < plays; ++l) {
      lstm_ih[l] = host("pred.lstm." + std::to_string(l) + ".ih.weight");
      lstm_hh[l] = host("pred.lstm." + std::to_string(l) + ".hh.weight");
      lstm_b[l] = host("pred.lstm." + std::to_string(l) + ".bias");
    }
    joint_pred_w = host("joint.pred.weight");
    joint_pred_b = host("joint.pred.bias");
    for (const auto& l : langs)
      if (ggml_get_tensor(meta, ("joint.out." + l + ".weight").c_str()))
        joint_out[l] = {host("joint.out." + l + ".weight"), host("joint.out." + l + ".bias")};
    span = std::max(0, cfg.position_frames);
    if (span > 0) cache_positions();
#if defined(__GLIBC__)
    malloc_trim(0);  // return the loader's freed scratch (heap holes between the packed panels) to the OS
#endif
  }

  // `rows` relative positions top, top-1, ... (RelPositionalEncoding rows; top = S, rows = 2S+1 is the vendor table)
  std::vector<float> positions(int64_t top, int64_t rows) const {
    std::vector<float> pe((size_t)(rows * d));
    const float step = (float)(-std::log((double)pos_base) / d);
    for (int64_t c = 0; c < rows; ++c) {
      const float position = (float)(top - c);
      for (int i = 0; i < d; i += 2) {
        const float angle = position * std::exp((float)i * step);
        pe[(size_t)(c * d + i)] = std::sin(angle);
        pe[(size_t)(c * d + i + 1)] = std::cos(angle);
      }
    }
    return pe;
  }

  // Encoder linears (the mul_mat weights): Metal's mul_mm already stages F32 weights in half, so F16 storage computes
  // the same products from half the bytes. On the CPU, BLAS widens them back to F32 per product (F32 sums; inputs under
  // its 32-frame minimum fall back to the GGML CPU F16 kernel). Convolution kernels, norms, biases and linear_pos stay F32.
  static bool half_weight(const ggml_tensor* t) {
    const std::string n = ggml_get_name(t);
    return ggml_n_dims(t) == 2 && t->ne[0] % 32 == 0 && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0 &&
           !pos_weight(n) && n.find("_dw.") == std::string::npos && n.find(".dw.") == std::string::npos && n != "sub.conv.0.weight";
  }
  static bool pos_weight(const std::string& n) {
    return n.rfind("blk.", 0) == 0 && n.size() > 16 && n.compare(n.size() - 16, 16, ".attn_pos.weight") == 0;
  }
  // Uploads `names` (shape and data from the GGUF) into a new buffer on the primary backend.
  ggml_backend_buffer_t upload(const std::vector<std::string>& names, ggml_context** ctx_out) {
    ggml_context* c = ggml_init({names.size() * ggml_tensor_overhead(), nullptr, true});
    std::vector<ggml_tensor*> ts;
    for (const auto& n : names) {
      const ggml_tensor* source = ggml_get_tensor(meta, n.c_str());
      ggml_tensor* t = ggml_new_tensor(c, GGML_TYPE_F32, ggml_n_dims(source), source->ne);
      ggml_set_name(t, n.c_str());
      ts.push_back(t);
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(c, primary);
    if (!buf) fail("cannot allocate " + names.front() + " on " + kernel_name);
    ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<char> tmp;
    for (ggml_tensor* t : ts) {
      tmp.resize(ggml_nbytes(t));
      read_f32(ggml_get_name(t), reinterpret_cast<float*>(tmp.data()), ggml_nelements(t));
      ggml_backend_tensor_set(t, tmp.data(), 0, tmp.size());
    }
    *ctx_out = c;
    return buf;
  }
  // With a position cache the 24 linear_pos weights (96 MiB FP32) are not resident: the cache is built one layer at a
  // time, and the weights are loaded (once, then kept) only when an input needs positions beyond the cache.
  void ensure_pos_weights() {
    if (posbuf) return;
    std::vector<std::string> names;
    for (int l = 0; l < layers; ++l) names.push_back("blk." + std::to_string(l) + ".attn_pos.weight");
    posbuf = upload(names, &posctx);
    for (ggml_tensor* t = ggml_get_first_tensor(posctx); t; t = ggml_get_next_tensor(posctx, t)) W[ggml_get_name(t)] = t;
  }
  // Projects the positions S..-S through every layer's linear_pos once, into tensors on the primary backend.
  void cache_positions() {
    pctx = ggml_init({(size_t)layers * ggml_tensor_overhead(), nullptr, true});
    for (int l = 0; l < layers; ++l)
      P["blk." + std::to_string(l) + ".attn"] = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, d / heads, 2 * span + 1, heads);
    pbuf = ggml_backend_alloc_ctx_tensors(pctx, primary);
    if (!pbuf) fail("cannot allocate the position cache");
    const auto v = positions(span, 2 * span + 1);
    for (auto& kv : P) {  // one layer at a time: its linear_pos weight is resident only for this graph
      ggml_context* wc = nullptr;
      ggml_backend_buffer_t wb = upload({kv.first + "_pos.weight"}, &wc);
      ggml_context* ctx = ggml_init({16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true});
      ggml_cgraph* gf = ggml_new_graph(ctx);
      ggml_tensor* pe = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d, 2 * span + 1);
      ggml_set_input(pe);
      // per-head layout [d_k, 2S+1, heads]: each head's position rows are one contiguous block for the score product
      ggml_tensor* pr = ggml_reshape_3d(ctx, mm(ctx, ggml_get_first_tensor(wc), pe), d / heads, heads, 2 * span + 1);
      ggml_build_forward_expand(gf, ggml_cpy(ctx, ggml_permute(ctx, pr, 0, 2, 1, 3), kv.second));
      ggml_backend_sched_reset(sched);
      if (!ggml_backend_sched_alloc_graph(sched, gf)) fail("cannot allocate the position graph");
      ggml_backend_tensor_set(pe, v.data(), 0, v.size() * sizeof(float));
      if (ggml_backend_sched_graph_compute(sched, gf) != GGML_STATUS_SUCCESS) fail("position graph failed");
      ggml_backend_sched_reset(sched);
      ggml_free(ctx);
      ggml_backend_buffer_free(wb);
      ggml_free(wc);
    }
  }

  // ---- graph ----
  struct Build {
    ggml_context* ctx;
    std::vector<std::pair<ggml_tensor*, std::vector<float>>> f32_in;
    std::vector<std::pair<ggml_tensor*, std::vector<int32_t>>> i32_in;
    ggml_tensor* input(std::vector<float> v, int64_t n0, int64_t n1) {
      ggml_tensor* t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
      ggml_set_input(t);
      f32_in.emplace_back(t, std::move(v));
      return t;
    }
  };
  // A per-layer linear weight that the CPU route runs on the house GEMM (x86 AVX2/FMA only; GPU backends use GGML).
  bool house_linear(const std::string& n) const {
#if defined(__x86_64__)
    static const char* kLinears[] = {"ff1_up", "ff1_down", "ff2_up", "ff2_down", "attn_q", "attn_k", "attn_v", "attn_out",
                                     "conv_pw1_a", "conv_pw1_gate", "conv_pw2"};
    if (gpu || !cfg.house_gemm || vc::platform::best_isa() != vc::platform::Isa::kAvx2Fma) return false;
    if (n.rfind("blk.", 0) != 0 || n.size() < 8 || n.compare(n.size() - 7, 7, ".weight") != 0) return false;
    const std::string s = n.substr(n.find('.', 4) + 1, n.size() - 7 - n.find('.', 4) - 1);
    for (const char* l : kLinears) if (s == l) return true;
#else
    (void)n;
#endif
    return false;
  }
  // y[T][N] = x[T][K] W^T + b on the house GEMM; GGML thread `ith` of `nth` computes its share of the task grid.
  static void house_op(ggml_tensor* dst, int ith, int nth, void* ud) {
    const auto* p = static_cast<const Packed*>(ud);
    const ggml_tensor* x = dst->src[0];
    vc::cpu::gemm_rank(static_cast<const float*>(x->data), x->nb[1] / sizeof(float), p->b, static_cast<float*>(dst->data),
                       dst->nb[1] / sizeof(float), (int)x->ne[1], p->ep, ith, nth);
  }
  // y = a * sigmoid(g), elementwise; GGML thread `ith` of `nth` takes one contiguous share.
  static void glu_op(ggml_tensor* dst, int ith, int nth, void*) {
    const float* a = static_cast<const float*>(dst->src[0]->data);
    const float* g = static_cast<const float*>(dst->src[1]->data);
    float* y = static_cast<float*>(dst->data);
    const int64_t n = ggml_nelements(dst), per = (n / nth + 8) & ~int64_t(7);
    const int64_t i0 = std::min(n, ith * per), i1 = std::min(n, i0 + per);
    int64_t i = i0;
#if defined(__AVX2__) && defined(__FMA__)
    const __m256 one = _mm256_set1_ps(1.f), zero = _mm256_setzero_ps();
    for (; i + 8 <= i1; i += 8) {
      const __m256 e = vck::cpu::turbo::exp256(_mm256_sub_ps(zero, _mm256_loadu_ps(g + i)));
      _mm256_storeu_ps(y + i, _mm256_div_ps(_mm256_loadu_ps(a + i), _mm256_add_ps(one, e)));
    }
#endif
    for (; i < i1; ++i) y[i] = a[i] / (1.f + std::exp(-g[i]));
  }
  ggml_tensor* linear(ggml_context* ctx, ggml_tensor* x, const std::string& n) const {
    auto it = packed.find(n + ".weight");
    if (it != packed.end()) {
      ggml_tensor* args[] = {ggml_is_contiguous(x) ? x : ggml_cont(ctx, x)};
      return ggml_custom_4d(ctx, GGML_TYPE_F32, it->second.b.N, x->ne[1], 1, 1, args, 1, house_op, GGML_N_TASKS_MAX,
                            const_cast<Packed*>(&it->second));
    }
    return ggml_add(ctx, mm(ctx, w(n + ".weight"), x), w(n + ".bias"));
  }
  ggml_tensor* norm(ggml_context* ctx, ggml_tensor* x, const std::string& n) const {
    return ggml_add(ctx, ggml_mul(ctx, ggml_norm(ctx, x, eps), w(n + ".weight")), w(n + ".bias"));
  }
  int64_t subsampled(int64_t frames) const {
    for (int i = 0; i < sub_layers; ++i) frames = (frames - 1) / 2 + 1;
    return frames;
  }
  ggml_tensor* subsample(Build& b, ggml_tensor* feats) const {
    ggml_context* ctx = b.ctx;
    // ConvSubsampling dw_striding: conv 3x3/2 (one input channel) as im2col x kernel, then (depthwise 3x3/2,
    // pointwise) per further halving, each with a ReLU.
    ggml_tensor* w0 = w("sub.conv.0.weight");
    ggml_tensor* cols = ggml_im2col(ctx, w0, feats, 2, 2, 1, 1, 1, 1, true, GGML_TYPE_F32);
    const int64_t c = w0->ne[3];
    ggml_tensor* x = mm(ctx, ggml_reshape_2d(ctx, w0, w0->ne[0] * w0->ne[1], c),
                        ggml_reshape_2d(ctx, cols, cols->ne[0], cols->ne[1] * cols->ne[2]));
    x = ggml_reshape_3d(ctx, ggml_relu(ctx, ggml_add(ctx, x, w("sub.conv.0.bias"))), c, cols->ne[1], cols->ne[2]);
    for (int i = 1; i < sub_layers; ++i) {
      const std::string p = "sub.conv." + std::to_string(i);
      x = ggml_add(ctx, depthwise(ctx, x, w(p + ".dw.weight"), 2, 1, 1), w(p + ".dw.bias"));
      const int64_t wd = x->ne[1], h = x->ne[2];
      x = ggml_reshape_3d(ctx, ggml_relu(ctx, linear(ctx, ggml_reshape_2d(ctx, x, c, wd * h), p + ".pw")), c, wd, h);
    }
    const int64_t wd = x->ne[1], h = x->ne[2];  // flatten (channels, mels), mel fastest, as ConvSubsampling.forward()
    x = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3)), wd * c, h);
    return linear(ctx, x, "sub.out");
  }
  // RelPositionMultiHeadAttention: scores = ((q + u) k^T + rel_shift((q + v) p^T)) / sqrt(d_k) (speech.cpp attention()).
  // Keys are padded to tp (a multiple of 16) and masked, and mpos >= t + tp - 1 position rows are scored, so every
  // score product has the shapes the CPU backend's tiled sgemm (llamafile) takes (rows % 16, depth % 8); otherwise
  // GGML falls back to its ~4x slower dot-product loop. Padded keys get -inf before the softmax: same result.
  ggml_tensor* attention(Build& b, ggml_tensor* x, ggml_tensor* pe, ggml_tensor* mask, int64_t tp, int64_t mpos,
                         const std::string& n) const {
    ggml_context* ctx = b.ctx;
    const int64_t t = x->ne[1], dk = d / heads;
    ggml_tensor* h = norm(ctx, x, n + "_norm");
    ggml_tensor *q, *k, *v;
    if (W.count(n + "_qkv.weight")) {  // one GEMM; q, k, v are row views [dk, heads, t] of its [3d, t] output
      ggml_tensor* qkv = linear(ctx, h, n + "_qkv");
      auto part = [&](int i) { return ggml_view_3d(ctx, qkv, dk, heads, t, dk * sizeof(float), qkv->nb[1], (size_t)i * d * sizeof(float)); };
      q = part(0);
      k = part(1);
      v = part(2);
      if (!(gpu && cfg.flash_attn)) { k = ggml_cont(ctx, k); v = ggml_cont(ctx, v); }  // the padded path below wants them whole
    } else {
      q = ggml_reshape_3d(ctx, linear(ctx, h, n + "_q"), dk, heads, t);
      k = ggml_reshape_3d(ctx, linear(ctx, h, n + "_k"), dk, heads, t);
      v = ggml_reshape_3d(ctx, linear(ctx, h, n + "_v"), dk, heads, t);
    }
    auto split = [&](ggml_tensor* y, int64_t m) { return ggml_permute(ctx, ggml_reshape_3d(ctx, y, dk, heads, m), 0, 2, 1, 3); };
    ggml_tensor* p;
    if (pe) {
      p = split(mm(ctx, w(n + "_pos.weight"), pe), mpos);
    } else {  // rows for relative positions t-1, t-2, ... (mpos of them) of every head's block
      ggml_tensor* c = P.at(n);
      p = ggml_view_3d(ctx, c, dk, mpos, heads, c->nb[1], c->nb[2], (size_t)(span - (t - 1)) * c->nb[1]);
    }
    if (gpu && cfg.flash_attn) {  // softmax((q+u) k^T / sqrt(dk) + rel_shift((q+v) p^T) / sqrt(dk)) v in one kernel
      const float s = 1.0f / std::sqrt((float)dk);
      ggml_tensor* qv = ggml_scale(ctx, ggml_cont(ctx, split(ggml_add(ctx, q, w(n + "_pos_bias_v")), t)), s);
      ggml_tensor* bd = mm(ctx, p, qv);  // [mpos, t, heads], already scaled
      bd = ggml_view_3d(ctx, bd, t, t, heads, (size_t)(mpos - 1) * sizeof(float), bd->nb[2], (size_t)(t - 1) * sizeof(float));
      ggml_tensor* o = ggml_flash_attn_ext(ctx, split(ggml_add(ctx, q, w(n + "_pos_bias_u")), t), ggml_permute(ctx, k, 0, 2, 1, 3),
                                           ggml_permute(ctx, v, 0, 2, 1, 3), ggml_cast(ctx, bd, GGML_TYPE_F16), s, 0.0f, 0.0f);
      ggml_prec_set_acc(o, GGML_PREC_F32);
      return ggml_add(ctx, x, linear(ctx, ggml_reshape_2d(ctx, o, d, t), n + "_out"));  // o: [dk, heads, t]
    }
    // contiguous right-hand operands: the CPU backend's tiled sgemm (llamafile) only takes a contiguous src1
    ggml_tensor* qu = ggml_cont(ctx, split(ggml_add(ctx, q, w(n + "_pos_bias_u")), t));
    ggml_tensor* qv = ggml_cont(ctx, split(ggml_add(ctx, q, w(n + "_pos_bias_v")), t));
    if (tp > t) {  // zero keys / values past t (masked below)
      k = ggml_pad(ctx, k, 0, 0, (int)(tp - t), 0);
      v = ggml_pad(ctx, v, 0, 0, (int)(tp - t), 0);
    }
    ggml_tensor* ac = mm(ctx, ggml_permute(ctx, k, 0, 2, 1, 3), qu);  // [tp, t, heads]
    ggml_tensor* bd = mm(ctx, p, qv);                                  // [mpos, t, heads]
    // rel_shift: key j of query i reads position row (t-1) - i + j
    bd = ggml_view_3d(ctx, bd, tp, t, heads, (size_t)(mpos - 1) * sizeof(float), bd->nb[2], (size_t)(t - 1) * sizeof(float));
    ggml_tensor* weights = ggml_soft_max_ext(ctx, ggml_add(ctx, ac, bd), mask, 1.0f / std::sqrt((float)dk), 0.0f);
    ggml_tensor* vt = ggml_cont(ctx, ggml_permute(ctx, v, 1, 2, 0, 3));  // [tp, dk, heads]
    ggml_tensor* out = mm(ctx, vt, weights);
    out = ggml_reshape_2d(ctx, ggml_cont(ctx, ggml_permute(ctx, out, 0, 2, 1, 3)), d, t);
    return ggml_add(ctx, x, linear(ctx, out, n + "_out"));
  }
  ggml_tensor* convolution(Build& b, ggml_tensor* x, const std::string& n) const {
    ggml_context* ctx = b.ctx;
    const int64_t t = x->ne[1], pad = (kernel - 1) / 2;
    ggml_tensor* h = norm(ctx, x, n + "_norm");
    if (W.count(n + "_pw1.weight")) {  // fused a|gate GEMM, then a * sigmoid(gate) on its two row halves
      ggml_tensor* g = linear(ctx, h, n + "_pw1");
      h = ggml_mul(ctx, ggml_view_2d(ctx, g, d, t, g->nb[1], 0),
                   ggml_sigmoid(ctx, ggml_view_2d(ctx, g, d, t, g->nb[1], (size_t)d * sizeof(float))));
    } else if (packed.count(n + "_pw1_a.weight")) {  // house route: a * sigmoid(gate) in one vectorised pass
      ggml_tensor* args[] = {linear(ctx, h, n + "_pw1_a"), linear(ctx, h, n + "_pw1_gate")};
      h = ggml_custom_4d(ctx, GGML_TYPE_F32, args[0]->ne[0], args[0]->ne[1], 1, 1, args, 2, glu_op, GGML_N_TASKS_MAX, nullptr);
    } else {
      h = ggml_mul(ctx, linear(ctx, h, n + "_pw1_a"), ggml_sigmoid(ctx, linear(ctx, h, n + "_pw1_gate")));
    }
    ggml_tensor* kw = ggml_reshape_4d(ctx, w(n + "_dw.weight"), kernel, 1, 1, d);
    h = ggml_reshape_2d(ctx, depthwise(ctx, ggml_reshape_3d(ctx, h, d, t, 1), kw, 1, (int)pad, 0), d, t);
    h = ggml_silu(ctx, ggml_add(ctx, h, w(n + "_dw.bias")));
    return ggml_add(ctx, x, linear(ctx, h, n + "_pw2"));
  }
  ggml_tensor* feed_forward(ggml_context* ctx, ggml_tensor* x, const std::string& n) const {
    ggml_tensor* h = ggml_silu(ctx, linear(ctx, norm(ctx, x, n + "_norm"), n + "_up"));
    return ggml_add(ctx, x, ggml_scale(ctx, linear(ctx, h, n + "_down"), ff_factor));
  }
  ggml_tensor* encoder(Build& b, ggml_tensor* feats) const {
    ggml_context* ctx = b.ctx;
    ggml_tensor* x = subsample(b, feats);
    const int64_t t = x->ne[1];
    x = ggml_scale(ctx, x, xscale);
    const int64_t tp = (t + 15) / 16 * 16, mpos = (t + tp - 1 + 15) / 16 * 16;
    ggml_tensor* pe = nullptr;  // beyond the cached rows S..-S: project this request's positions in the graph
    if (span - (t - 1) + mpos > 2 * span + 1) pe = b.input(positions(t - 1, mpos), d, mpos);
    ggml_tensor* mask = nullptr;
    if (tp > t && !(gpu && cfg.flash_attn)) {  // flash attention reads the t real keys only
      std::vector<float> m((size_t)(tp * t), 0.f);
      for (int64_t i = 0; i < t; ++i)
        for (int64_t j = t; j < tp; ++j) m[(size_t)(i * tp + j)] = -INFINITY;
      mask = b.input(std::move(m), tp, t);
    }
    for (int l = 0; l < layers; ++l) {
      const std::string p = "blk." + std::to_string(l) + ".";
      x = feed_forward(ctx, x, p + "ff1");
      x = attention(b, x, pe, mask, tp, mpos, p + "attn");
      x = convolution(b, x, p + "conv");
      x = feed_forward(ctx, x, p + "ff2");
      x = norm(ctx, x, p + "out_norm");
    }
    return x;
  }

  int lang_index(const std::string& l) const {
    for (size_t i = 0; i < langs.size(); ++i)
      if (langs[i] == l) return (int)i;
    return -1;
  }

  // Runs the encoder and the head the decoder needs. ctc: logits [T][257] of `lang` (lang "" = all 5633 classes, for
  // language detection); rnnt: joint-encoder projection [T][640].
  std::vector<float> run(const std::vector<float>& feats_mel_major, int64_t F, int64_t valid, const std::string& dec,
                         const std::string& lang, int64_t* T, int64_t* width) {
    const int nmel = fbank->n_mels();
    std::vector<float> fx((size_t)valid * nmel);  // [valid][80], mel fastest
    for (int m = 0; m < nmel; ++m)
      for (int64_t f = 0; f < valid; ++f) fx[(size_t)f * nmel + m] = feats_mel_major[(size_t)m * F + f];
    const size_t mem = (size_t)kMaxGraph * ggml_tensor_overhead() + ggml_graph_overhead_custom(kMaxGraph, false);
    Build b{ggml_init({mem, nullptr, true}), {}, {}};
    ggml_cgraph* gf = ggml_new_graph_custom(b.ctx, kMaxGraph, false);
    if (span > 0) {  // encoder frames after the stride-2 convolutions (k 3, pad 1); past the cache -> linear_pos weights
      int64_t t = valid;
      for (int i = 0; i < sub_layers; ++i) t = (t - 1) / 2 + 1;
      const int64_t tp = (t + 15) / 16 * 16, mpos = (t + tp - 1 + 15) / 16 * 16;
      if (span - (t - 1) + mpos > 2 * span + 1) ensure_pos_weights();
    }
    ggml_tensor* x = encoder(b, b.input(std::move(fx), nmel, valid));
    *T = x->ne[1];
    ggml_tensor* out;
    if (dec == "rnnt") {
      out = linear(b.ctx, x, "joint.enc");
    } else if (lang.empty()) {
      out = linear(b.ctx, x, "ctc");
    } else {
      const int li = lang_index(lang);
      std::vector<int32_t> rows(kVocab);
      for (int i = 0; i < kBlock; ++i) rows[i] = li * kBlock + i;
      rows[kBlock] = (int32_t)w("ctc.weight")->ne[1] - 1;  // the shared blank
      ggml_tensor* idx = ggml_new_tensor_1d(b.ctx, GGML_TYPE_I32, kVocab);
      ggml_set_input(idx);
      b.i32_in.emplace_back(idx, rows);
      ggml_tensor* bias = ggml_reshape_2d(b.ctx, w("ctc.bias"), 1, w("ctc.bias")->ne[0]);
      out = ggml_add(b.ctx, mm(b.ctx, ggml_get_rows(b.ctx, w("ctc.weight"), idx), x),
                     ggml_reshape_1d(b.ctx, ggml_get_rows(b.ctx, bias, idx), kVocab));
    }
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
      ggml_free(b.ctx);
      throw NativeError(NativeError::kPack, "cannot allocate the encoder graph on " + kernel_name);
    }
    for (auto& in : b.f32_in) ggml_backend_tensor_set(in.first, in.second.data(), 0, in.second.size() * sizeof(float));
    for (auto& in : b.i32_in) ggml_backend_tensor_set(in.first, in.second.data(), 0, in.second.size() * sizeof(int32_t));
    if (node_prof) {
      ggml_backend_sched_set_eval_callback(sched, Profile::cb, node_prof.get());
      node_prof->last = std::chrono::steady_clock::now();
    }
    const ggml_status st = ggml_backend_sched_graph_compute(sched, gf);
    if (node_prof) node_prof->dump(*T);
    std::vector<float> o((size_t)ggml_nelements(out));
    if (st == GGML_STATUS_SUCCESS) ggml_backend_tensor_get(out, o.data(), 0, o.size() * sizeof(float));
    *width = out->ne[0];
    ggml_free(b.ctx);
    if (st != GGML_STATUS_SUCCESS) throw std::runtime_error("GGML graph compute failed on " + kernel_name);
    return o;
  }

  // Greedy CTC as the vendor loop (argmax over the language's 257 classes, first index wins ties, collapse, drop
  // blank), token spans as compute_timestamps('c'); identical to NativeAsr::ctc().
  std::string ctc(const float* lg, int64_t T, const std::vector<std::string>& voc, std::vector<indic_phone::TokenSpan>* spans) {
    std::string s;
    int prev = -1, cur = -1;
    int64_t start = 0;
    for (int64_t t = 0; t < T; ++t) {
      const float* r = lg + (size_t)t * kVocab;
      int best = 0;
      for (int k = 1; k < kVocab; ++k) if (r[k] > r[best]) best = k;
      if (best != prev && best != kBlank) s += voc[best];
      prev = best;
      if (spans) {
        if (best == kBlank) {
          if (cur >= 0) spans->push_back({voc[cur], start, t});
          cur = -1;
        } else if (best != cur) {
          if (cur >= 0) spans->push_back({voc[cur], start, t});
          cur = best;
          start = t;
        }
      }
    }
    if (spans && cur >= 0) spans->push_back({voc[cur], start, T});
    return finish_text(s);
  }

  // One prediction-network step (torch LSTM gate order i, f, g, o), then joint.pred: gp.
  void pred_step(int token, float* h, float* c, float* gp) const {
    std::vector<float> gates(4 * ph), tmp(4 * ph);
    const float* in = embed.data() + (size_t)token * ph;
    for (int l = 0; l < plays; ++l) {
      gemv(lstm_ih[l].data(), lstm_b[l].data(), in, 4 * ph, ph, gates.data());
      gemv(lstm_hh[l].data(), nullptr, h + l * ph, 4 * ph, ph, tmp.data());
      float* hl = h + l * ph;
      float* cl = c + l * ph;
      for (int u = 0; u < ph; ++u) {
        const float ig = sigm(gates[u] + tmp[u]), fg = sigm(gates[ph + u] + tmp[ph + u]),
                    cg = std::tanh(gates[2 * ph + u] + tmp[2 * ph + u]), og = sigm(gates[3 * ph + u] + tmp[3 * ph + u]);
        cl[u] = fg * cl[u] + ig * cg;
        hl[u] = og * std::tanh(cl[u]);
      }
      in = hl;
    }
    gemv(joint_pred_w.data(), joint_pred_b.data(), h + (plays - 1) * ph, ph, ph, gp);
  }

  // Greedy RNNT as the publisher's decoder (language-local token ids, SOS = blank = 256, at most max_symbols per
  // frame; the prediction state advances only on emission, so its output is cached between frames).
  std::string rnnt(const float* f, int64_t T, const std::string& lang, const std::atomic<bool>* cancel,
                   std::vector<indic_phone::TokenSpan>* spans) {
    const auto& jo = joint_out.at(lang);
    const auto& voc = vocab.at(lang);
    std::vector<float> h(plays * ph, 0.f), c(plays * ph, 0.f), gp(ph), z(ph), lg(kVocab);
    pred_step(kSos, h.data(), c.data(), gp.data());
    std::string s;
    for (int64_t t = 0; t < T; ++t) {
      if (cancel && cancel->load(std::memory_order_relaxed)) throw NativeError(NativeError::kCancelled, "cancelled");
      const float* ft = f + (size_t)t * ph;
      for (int sym = 0; sym < max_symbols; ++sym) {
        for (int u = 0; u < ph; ++u) { const float v = ft[u] + gp[u]; z[u] = v > 0.f ? v : 0.f; }
        gemv(jo.first.data(), jo.second.data(), z.data(), kVocab, ph, lg.data());
        int best = 0;
        for (int k = 1; k < kVocab; ++k) if (lg[k] > lg[best]) best = k;
        if (best == kBlank) break;
        s += voc[best];
        if (spans) spans->push_back({voc[best], t, t + 1});
        pred_step(best, h.data(), c.data(), gp.data());
      }
    }
    return finish_text(s);
  }

  // Language detection on the full CTC softmax (the probability mass of each language's block summed over frames).
  std::string detect(const std::vector<float>& lg, int64_t T, int64_t classes) const {
    std::vector<double> mass(langs.size(), 0.0);
    for (int64_t t = 0; t < T; ++t) {
      const float* r = &lg[(size_t)t * classes];
      const float m = *std::max_element(r, r + classes);
      double z = 0;
      for (int64_t k = 0; k < classes; ++k) z += std::exp((double)(r[k] - m));
      for (size_t li = 0; li < langs.size(); ++li) {
        double s = 0;
        for (int k = 0; k < kBlock; ++k) s += std::exp((double)(r[li * kBlock + k] - m));
        mass[li] += s / z;
      }
    }
    return langs[std::max_element(mass.begin(), mass.end()) - mass.begin()];
  }
};

GgmlAsr::GgmlAsr(const NativeConfig& c) : p_(std::make_unique<Impl>()) {
  p_->cfg = c;
  p_->load();
}
GgmlAsr::~GgmlAsr() = default;

TranscribeResult GgmlAsr::transcribe_f32(const float* x, size_t n, const TranscribeOptions& o) {
  TranscribeResult r;
  std::string lang = o.lang.empty() ? p_->cfg.lang : o.lang;
  const bool detect = lang == "auto";
  if (!detect && p_->lang_index(lang) < 0) throw NativeError(NativeError::kLanguage, "language '" + lang + "' is not in this pack");
  if (o.decoder != "ctc" && o.decoder != "rnnt") throw NativeError(NativeError::kDecoder, "decoder '" + o.decoder + "' is not available");
  if (n < 257) throw NativeError(NativeError::kAudioTooShort, "audio shorter than 257 samples (16 ms)");
  if (n > (size_t)160 * 8 * kMaxFrames) throw NativeError(NativeError::kAudioTooLong, "audio longer than the limit of this backend");
  if (o.cancel && o.cancel->load(std::memory_order_relaxed)) throw NativeError(NativeError::kCancelled, "cancelled");
  const double t0 = now_ms();
  int64_t valid = 0;
  std::vector<float> feats = p_->fbank->compute_f32(x, n, &valid);
  const int64_t F = (int64_t)feats.size() / p_->fbank->n_mels();
  const double t1 = now_ms();
  int64_t T = 0, width = 0;
  std::vector<float> out = p_->run(feats, F, valid, detect ? "ctc" : o.decoder, detect ? std::string() : lang, &T, &width);
  const double t2 = now_ms();
  if (o.cancel && o.cancel->load(std::memory_order_relaxed)) throw NativeError(NativeError::kCancelled, "cancelled");
  if (detect) {
    lang = p_->detect(out, T, width);
    if (o.decoder == "rnnt") {
      out = p_->run(feats, F, valid, "rnnt", lang, &T, &width);
    } else {  // slice the detected language's 257 classes out of the full logits
      const int li = p_->lang_index(lang);
      std::vector<float> sl((size_t)T * kVocab);
      for (int64_t t = 0; t < T; ++t) {
        std::memcpy(&sl[(size_t)t * kVocab], &out[(size_t)t * width + (size_t)li * kBlock], kBlock * sizeof(float));
        sl[(size_t)t * kVocab + kBlank] = out[(size_t)t * width + width - 1];
      }
      out.swap(sl);
    }
  }
  if (o.decoder == "rnnt") {
    if (!p_->joint_out.count(lang)) throw NativeError(NativeError::kDecoder, "no RNNT joint for '" + lang + "' in this pack");
    r.text = p_->rnnt(out.data(), T, lang, o.cancel, o.tokens ? &r.tokens : nullptr);
  } else {
    r.text = p_->ctc(out.data(), T, p_->vocab.at(lang), o.tokens ? &r.tokens : nullptr);
  }
  const double t3 = now_ms();
  r.language = lang;
  r.frontend_ms = t1 - t0;
  r.encoder_ms = t2 - t1;
  r.decode_ms = t3 - t2;
  r.total_ms = t3 - t0;
  r.frames = T;
  if (p_->cfg.profile) {
    p_->prof["frontend"] += r.frontend_ms;
    p_->prof["encoder"] += r.encoder_ms;
    p_->prof["decode"] += r.decode_ms;
  }
  return r;
}

std::vector<std::string> GgmlAsr::languages() const { return p_->langs; }
bool GgmlAsr::has_rnnt(const std::string& lang) const { return lang == "auto" || p_->joint_out.count(lang) != 0; }
int GgmlAsr::threads() const { return p_->cfg.threads; }
const std::vector<int>& GgmlAsr::cpus() const { return p_->no_cpus; }
uint64_t GgmlAsr::weight_bytes() const {
  return p_->host_bytes + (p_->wbuf ? ggml_backend_buffer_get_size(p_->wbuf) : 0) + (p_->pbuf ? ggml_backend_buffer_get_size(p_->pbuf) : 0) +
         (p_->posbuf ? ggml_backend_buffer_get_size(p_->posbuf) : 0);
}
uint64_t GgmlAsr::device_bytes() const {
  if (!p_->gpu) return 0;
  return ggml_backend_buffer_get_size(p_->wbuf) + (p_->pbuf ? ggml_backend_buffer_get_size(p_->pbuf) : 0) +
         (p_->posbuf ? ggml_backend_buffer_get_size(p_->posbuf) : 0) + ggml_backend_sched_get_buffer_size(p_->sched, p_->primary);
}
const char* GgmlAsr::kernel() const { return p_->kernel_name.c_str(); }
std::string GgmlAsr::profile_json() const {
  std::string s = "{";
  for (auto& kv : p_->prof) s += (s.size() > 1 ? "," : "") + std::string("\"") + kv.first + "\":" + std::to_string(kv.second);
  return s + "}";
}

}  // namespace indic_ggml
