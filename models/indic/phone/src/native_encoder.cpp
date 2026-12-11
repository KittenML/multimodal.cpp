#include "native_encoder.h"

#if defined(_WIN32)
#include <filesystem>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>

#include "fbank_phone.h"
#include "vc/cpu/kernels.h"
#include "vc/numerics/portable_math.h"
#include "vmath.h"
#include "gemm12.h"

#if defined(MM_INDIC_ACCELERATE)
#include <Accelerate/Accelerate.h>
#endif

namespace indic_phone {
namespace {

using vc::cpu::Epilogue;
using vc::platform::ThreadPool;

// A packed weight in the format of the selected GEMM: core 6x16 (vc::cpu) or the lane's 8x12 (k12).
// Both compute the same fp32 FMA chain, so the encoder output bits do not depend on the choice.
struct PackedB {
  vc::cpu::PackedB p16;
  indic_phone::k12::PackedB p12;
#if defined(MM_INDIC_ACCELERATE)
  std::vector<float> dense;
  int dense_k = 0, dense_n = 0;
  bool dense_transpose = false;
#endif
};
PackedB packw(bool use12, const float* B, int K, int N, int64_t ldb, bool nk, float scale = 1.0f) {
  PackedB w;
  if (use12) {
    w.p12 = indic_phone::k12::pack_b(B, K, N, ldb, nk, scale);
  } else if (scale != 1.0f) {
    std::vector<float> t((size_t)K * N);
    for (int k = 0; k < K; ++k)
      for (int n = 0; n < N; ++n) t[(size_t)k * N + n] = (nk ? B[(int64_t)n * ldb + k] : B[(int64_t)k * ldb + n]) * scale;
    w.p16 = vc::cpu::pack_b(t.data(), K, N, N, false);
  } else {
    w.p16 = vc::cpu::pack_b(B, K, N, ldb, nk);
  }
  return w;
}

constexpr int D = 1024, H = 8, DK = 128, DFF = 4096, CK = 9, SUB = 256, NMEL = 80, NL = 24, V = 257, BLANK = 256;
constexpr int PT_ROWS = 2047, PT_CENTER = 1024;  // P table rows cover positions +1023..-1023; slice [1024-T, 1023+T)

double now_ms() {
  using namespace std::chrono;
  return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

struct Entry { std::string file; int64_t off = 0, len = 0; std::string layout; std::vector<int64_t> dims; };

std::string unescape(const std::string& s) {
  std::string o;
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '\\' && i + 1 < s.size()) { char c = s[++i]; o.push_back(c == 'n' ? '\n' : c); }
    else o.push_back(s[i]);
  }
  return o;
}

// Fixed-order sum of n floats: 8 interleaved partial sums, then a fixed pairwise combine.
inline float sum8(const float* x, int n) {
  float s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int i = 0;
  for (; i + 8 <= n; i += 8)
    for (int l = 0; l < 8; ++l) s[l] = s[l] + x[i + l];
  for (; i < n; ++i) s[i & 7] = s[i & 7] + x[i];
  return ((s[0] + s[1]) + (s[2] + s[3])) + ((s[4] + s[5]) + (s[6] + s[7]));
}

struct Layer {
  std::vector<float> ln_ff1_w, ln_ff1_b, ln_att_w, ln_att_b, ln_conv_w, ln_conv_b, ln_ff2_w, ln_ff2_b, ln_out_w, ln_out_b;
  PackedB ff1_w1, ff1_w2, ff2_w1, ff2_w2, qkv, wo, pw1, pw2;
  std::vector<float> ff1_b1, ff1_b2, ff2_b1, ff2_b2, qkv_b, wo_b, pw1_b, pw2_b, dw_w, dw_wt, dw_b, pos_u, pos_v;
  std::vector<float> ptable;  // [2047 x 1024] (core path)
  std::vector<indic_phone::k12::PackedB> pt12;  // per head: P_h^T packed [128 x 2047] (8x12 path)
};

// RNNT head (vendor model_onnx.py _rnnt_decode semantics; SOS = BLANK = 256, at most 10 symbols per frame).
constexpr int RH = 640, RG = 4 * RH, RV = 257, RMAX_SYM = 10, RSOS = 256;
struct PostNet { std::vector<float> w, b; };  // [640 x 257] k-major (ONNX MatMul layout), [257]
struct Rnnt {
  bool ok = false;
  std::vector<float> embed;                 // [5633 x 640]
  std::vector<float> wr[2];                 // per layer [1280 x 2560] k-major: rows 0..639 = W^T, 640..1279 = R^T
  std::vector<float> bias[2];               // [2560] = Wb + Rb (gate order i, o, f, c as ONNX)
  PackedB enc_w;                            // joint.enc [1024 x 640] (one GEMM over all frames)
  std::vector<float> enc_b, pred_w, pred_b; // joint.pred [640 x 640] k-major, [640]
  std::map<std::string, PostNet> post;
};

struct Head {  // one language: CTC columns of the multilingual head + vocab
  PackedB w;
  std::vector<float> b;
  std::vector<std::string> vocab;
};

}  // namespace

struct NativeAsr::Impl {
  NativeConfig cfg;
  bool use12 = false;
#if defined(MM_INDIC_ACCELERATE)
  enum class Acceleration { None, FeedForward, Dense };
  Acceleration acceleration = Acceleration::None;
#endif
  std::map<std::string, Head> heads;
  Rnnt rn;
  const std::atomic<bool>* cancel = nullptr;
  std::unique_ptr<ThreadPool> pool;
  std::map<std::string, Entry> idx;
  std::unique_ptr<indic_phone::NemoFbank> fbank;
  // pre-encode
  PackedB c0, c3, c6, out_w;
  std::vector<float> c0_b, c2_w, c2_b, c3_b, c5_w, c5_b, c6_b, out_b;
  std::vector<Layer> L;
  int pt_cache_first = 0;
  int pt_cache_end = PT_ROWS;
  // profile (ms) by stage
  mutable std::map<std::string, double> prof;
  bool attn_split = std::getenv("VCN_ATTN_SPLIT") ? std::atoi(std::getenv("VCN_ATTN_SPLIT")) != 0 : true;
  bool profiling = false;

  std::vector<float> read(const std::string& name, size_t expect = 0, size_t first = 0, size_t count = 0) {
    auto it = idx.find(name);
    if (it == idx.end()) throw NativeError(NativeError::kPack, "tensor missing: " + name);
    const Entry& e = it->second;
    const std::string path = cfg.assets + "/" + (e.file == "small" ? std::string("vc_pack/vcn_small.bin") : e.file);
    const size_t available = (size_t)e.len / sizeof(float);
    if (!count) count = available;
    if ((expect && available != expect) || first > available || count > available - first)
      throw NativeError(NativeError::kPack, "size mismatch: " + name);
    const auto offset = e.off + first * sizeof(float);
    const size_t bytes = count * sizeof(float);
    std::vector<float> v(count);
    char* dst = reinterpret_cast<char*>(v.data());
#if defined(_WIN32)
    std::ifstream file(std::filesystem::u8path(path), std::ios::binary);
    if (!file) throw NativeError(NativeError::kPack, "cannot open " + path);
    if (!file.seekg(std::streamoff(offset)) || !file.read(dst, std::streamsize(bytes)))
      throw NativeError(NativeError::kPack, "read failed: " + path);
#else
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) throw NativeError(NativeError::kPack, "cannot open " + path);
    size_t got = 0;
    while (got < bytes) {
      ssize_t r = ::pread(fd, dst + got, bytes - got, (off_t)offset + (off_t)got);
      if (r <= 0) { ::close(fd); throw NativeError(NativeError::kPack, "read failed: " + path); }
      got += (size_t)r;
    }
#if defined(POSIX_FADV_DONTNEED)
    posix_fadvise(fd, offset, bytes, POSIX_FADV_DONTNEED);  // weights live in the packed copy; drop the page cache
#endif
    ::close(fd);
#endif
    return v;
  }
  std::vector<indic_phone::k12::PackedB> pack_positions(const std::string& name, int first, int end) {
    const auto table = read(name, (size_t)PT_ROWS * D, (size_t)first * D, (size_t)(end - first) * D);
    std::vector<indic_phone::k12::PackedB> packed;
    packed.reserve(H);
    for (int hd = 0; hd < H; ++hd)
      packed.push_back(indic_phone::k12::pack_b(table.data() + hd * DK, DK, end - first, D, true));
    return packed;
  }

  PackedB pack_matrix(std::vector<float> w, int K, int N, bool nk, float scale = 1.f) {
#if defined(MM_INDIC_ACCELERATE)
    const bool feed_forward = (K == D && N == DFF) || (K == DFF && N == D);
    if ((acceleration == Acceleration::FeedForward && feed_forward) ||
        (acceleration == Acceleration::Dense && K >= 512 && N >= 512)) {
      if (scale != 1.f) for (float& value : w) value *= scale;
      PackedB packed;
      packed.dense = std::move(w);
      packed.dense_k = K;
      packed.dense_n = N;
      packed.dense_transpose = nk;
      return packed;
    }
#endif
    return packw(use12, w.data(), K, N, nk ? K : N, nk, scale);
  }

  // kn: ONNX MatMul [K,N]; nk: [N,K(,1)] (Conv1d / Linear weight)
  PackedB pack_kn(const std::string& n, int K, int N, float scale = 1.f) {
    auto w = read(n, (size_t)K * N);
    return pack_matrix(std::move(w), K, N, false, scale);
  }
  PackedB pack_nk(const std::string& n, int K, int N) {
    auto w = read(n, (size_t)K * N);
    return pack_matrix(std::move(w), K, N, true);
  }

  void load() {
    std::ifstream f(cfg.assets + "/vc_pack/vcn_index.txt");
    if (!f) throw NativeError(NativeError::kPack, "vc_pack/vcn_index.txt missing in " + cfg.assets);
    std::string line;
    while (std::getline(f, line)) {
      std::stringstream ss(line);
      std::string name, file, off, len, layout, dims;
      std::getline(ss, name, '\t'); std::getline(ss, file, '\t'); std::getline(ss, off, '\t');
      std::getline(ss, len, '\t'); std::getline(ss, layout, '\t'); std::getline(ss, dims, '\t');
      Entry e; e.file = file; e.off = std::stoll(off); e.len = std::stoll(len); e.layout = layout;
      std::stringstream ds(dims); std::string d;
      while (std::getline(ds, d, ',')) e.dims.push_back(std::stoll(d));
      idx[name] = e;
    }
    fbank = std::make_unique<indic_phone::NemoFbank>(cfg.assets + "/vc_pack/fbank.bin");
    // subsampling: conv0 as GEMM [rows x 9] x [9 x 256]; dw convs direct; pw convs GEMM
    c0 = pack_nk("pre_encode.conv.0.weight", 9, SUB);
    c0_b = read("pre_encode.conv.0.bias", SUB);
    auto tr9 = [](const std::vector<float>& w) {  // [c][9] -> [9][c]
      std::vector<float> o(w.size());
      for (int c = 0; c < SUB; ++c) for (int k = 0; k < 9; ++k) o[(size_t)k * SUB + c] = w[(size_t)c * 9 + k];
      return o;
    };
    c2_w = tr9(read("pre_encode.conv.2.weight", SUB * 9)); c2_b = read("pre_encode.conv.2.bias", SUB);
    c3 = pack_nk("pre_encode.conv.3.weight", SUB, SUB); c3_b = read("pre_encode.conv.3.bias", SUB);
    c5_w = tr9(read("pre_encode.conv.5.weight", SUB * 9)); c5_b = read("pre_encode.conv.5.bias", SUB);
    c6 = pack_nk("pre_encode.conv.6.weight", SUB, SUB); c6_b = read("pre_encode.conv.6.bias", SUB);
    {
      // torch flattens (C=256, F=10) as c*10+f; our activation layout is [t][f][c] -> row f*256+c.
      auto w = read("pre_encode.out.weight", (size_t)2560 * D);
      std::vector<float> wp(w.size());
      for (int c = 0; c < SUB; ++c)
        for (int fq = 0; fq < 10; ++fq) std::memcpy(&wp[((size_t)fq * SUB + c) * D], &w[((size_t)c * 10 + fq) * D], D * 4);
      out_w = pack_matrix(std::move(wp), 2560, D, false);
      out_b = read("pre_encode.out.bias", D);
    }
    L.resize(NL);
    for (int l = 0; l < NL; ++l) {
      const std::string p = "layers." + std::to_string(l) + ".";
      Layer& y = L[l];
      y.ln_ff1_w = read(p + "norm_feed_forward1.weight", D); y.ln_ff1_b = read(p + "norm_feed_forward1.bias", D);
      y.ln_att_w = read(p + "norm_self_att.weight", D); y.ln_att_b = read(p + "norm_self_att.bias", D);
      y.ln_conv_w = read(p + "norm_conv.weight", D); y.ln_conv_b = read(p + "norm_conv.bias", D);
      y.ln_ff2_w = read(p + "norm_feed_forward2.weight", D); y.ln_ff2_b = read(p + "norm_feed_forward2.bias", D);
      y.ln_out_w = read(p + "norm_out.weight", D); y.ln_out_b = read(p + "norm_out.bias", D);
      // FF: 0.5 * linear2(...) folded into W2/b2 (exact: power-of-two scaling)
      y.ff1_w1 = pack_kn(p + "feed_forward1.linear1.weight", D, DFF); y.ff1_b1 = read(p + "feed_forward1.linear1.bias", DFF);
      y.ff1_w2 = pack_kn(p + "feed_forward1.linear2.weight", DFF, D, 0.5f); y.ff1_b2 = read(p + "feed_forward1.linear2.bias", D);
      y.ff2_w1 = pack_kn(p + "feed_forward2.linear1.weight", D, DFF); y.ff2_b1 = read(p + "feed_forward2.linear1.bias", DFF);
      y.ff2_w2 = pack_kn(p + "feed_forward2.linear2.weight", DFF, D, 0.5f); y.ff2_b2 = read(p + "feed_forward2.linear2.bias", D);
      for (auto& x : y.ff1_b2) x *= 0.5f;
      for (auto& x : y.ff2_b2) x *= 0.5f;
      {
        auto q = read(p + "self_attn.linear_q.weight", (size_t)D * D), k = read(p + "self_attn.linear_k.weight", (size_t)D * D),
             v = read(p + "self_attn.linear_v.weight", (size_t)D * D);
        std::vector<float> w((size_t)D * 3 * D);
        for (int r = 0; r < D; ++r) {
          std::memcpy(&w[(size_t)r * 3 * D], &q[(size_t)r * D], D * 4);
          std::memcpy(&w[(size_t)r * 3 * D + D], &k[(size_t)r * D], D * 4);
          std::memcpy(&w[(size_t)r * 3 * D + 2 * D], &v[(size_t)r * D], D * 4);
        }
        y.qkv = pack_matrix(std::move(w), D, 3 * D, false);
        auto bq = read(p + "self_attn.linear_q.bias", D), bk = read(p + "self_attn.linear_k.bias", D), bv = read(p + "self_attn.linear_v.bias", D);
        y.qkv_b = bq; y.qkv_b.insert(y.qkv_b.end(), bk.begin(), bk.end()); y.qkv_b.insert(y.qkv_b.end(), bv.begin(), bv.end());
      }
      y.wo = pack_kn(p + "self_attn.linear_out.weight", D, D); y.wo_b = read(p + "self_attn.linear_out.bias", D);
      y.pos_u = read(p + "self_attn.pos_bias_u", H * DK); y.pos_v = read(p + "self_attn.pos_bias_v", H * DK);
      if (use12) {
        y.pt12 = pack_positions(p + "self_attn.ptable", pt_cache_first, pt_cache_end);
      } else {
        y.ptable = read(p + "self_attn.ptable", (size_t)PT_ROWS * D);
      }
      y.pw1 = pack_nk(p + "conv.pointwise_conv1.weight", D, 2 * D); y.pw1_b = read(p + "conv.pointwise_conv1.bias", 2 * D);
      y.dw_w = read(p + "conv.depthwise_conv.weight", D * CK); y.dw_b = read(p + "conv.depthwise_conv.bias", D);
      y.dw_wt.resize((size_t)CK * D);  // [tap][channel] so the channel loop is contiguous
      for (int c = 0; c < D; ++c) for (int j = 0; j < CK; ++j) y.dw_wt[(size_t)j * D + c] = y.dw_w[(size_t)c * CK + j];
      y.pw2 = pack_nk(p + "conv.pointwise_conv2.weight", D, D); y.pw2_b = read(p + "conv.pointwise_conv2.bias", D);
    }
    head(cfg.lang);  // the default language is loaded up front; others on first use
    // RNNT weights (~45 MB) load on the first RNNT request, so a CTC-only app does not pay for them (VmHWM).
  }

  void load_rnnt() {
    rn.embed = read("rnnt.embed", (size_t)5633 * RH);
    for (int l = 0; l < 2; ++l) {
      const std::string p = "rnnt.l" + std::to_string(l) + ".";
      auto W = read(p + "W", (size_t)RG * RH), R = read(p + "R", (size_t)RG * RH), B = read(p + "B", (size_t)2 * RG);
      rn.wr[l].assign((size_t)2 * RH * RG, 0.f);
      for (int g = 0; g < RG; ++g)
        for (int k = 0; k < RH; ++k) {
          rn.wr[l][(size_t)k * RG + g] = W[(size_t)g * RH + k];
          rn.wr[l][(size_t)(RH + k) * RG + g] = R[(size_t)g * RH + k];
        }
      rn.bias[l].resize(RG);
      for (int g = 0; g < RG; ++g) rn.bias[l][g] = B[g] + B[RG + g];
    }
    rn.enc_w = pack_kn("joint.enc.W", D, RH);
    rn.enc_b = read("joint.enc.b", RH);
    rn.pred_w = read("joint.pred.W", (size_t)RH * RH);
    rn.pred_b = read("joint.pred.b", RH);
    rn.ok = true;
  }
  bool rnnt_available(const std::string& lang) const {
    return idx.count("rnnt.embed") && idx.count("joint.post." + lang + ".W") && head_available(lang);
  }
  PostNet& post(const std::string& lang) {
    auto it = rn.post.find(lang);
    if (it != rn.post.end()) return it->second;
    if (!rnnt_available(lang)) throw NativeError(NativeError::kDecoder, "no RNNT head for '" + lang + "' in this pack");
    PostNet pn;
    pn.w = read("joint.post." + lang + ".W", (size_t)RH * RV);
    pn.b = read("joint.post." + lang + ".b", RV);
    return rn.post.emplace(lang, std::move(pn)).first->second;
  }

  // y[n] = bias[n] + chain_k x[k] * Wkn[k][n]: ONE fp32 FMA chain per output over k (fixed order, from +0.0f), so
  // the result does not depend on the thread count, the split or the ISA. Parallel over blocks of 128 outputs.
  void gemv_kn(const float* x, int K, const float* Wkn, int N, const float* bias, float* y, bool par) {
    auto block = [&](int n0, int n1) {
      float acc[128];
      for (int n = n0; n < n1; ++n) acc[n - n0] = 0.f;
      for (int k = 0; k < K; ++k) {
        const float xk = x[k];
        const float* w = Wkn + (size_t)k * N;
        for (int n = n0; n < n1; ++n) acc[n - n0] = std::fma(w[n], xk, acc[n - n0]);
      }
      for (int n = n0; n < n1; ++n) y[n] = bias ? acc[n - n0] + bias[n] : acc[n - n0];
    };
    const int nb = (N + 127) / 128;
    if (par && nb > 1) pool->parallel_for(nb, [&](int64_t b, int) { block(int(b) * 128, std::min(N, int(b + 1) * 128)); });
    else for (int b = 0; b < nb; ++b) block(b * 128, std::min(N, (b + 1) * 128));
  }
  // One prediction-network step: token -> 2-layer LSTM (state h, c updated in place) -> joint.pred projection gp.
  void pred_step(int token, float* h, float* c, float* gp) {
    float xh[2 * RH], gates[RG];
    const float* in = rn.embed.data() + (size_t)token * RH;
    for (int l = 0; l < 2; ++l) {
      std::memcpy(xh, in, RH * 4);
      std::memcpy(xh + RH, h + l * RH, RH * 4);
      gemv_kn(xh, 2 * RH, rn.wr[l].data(), RG, rn.bias[l].data(), gates, true);
      float* hl = h + l * RH;
      float* cl = c + l * RH;
      for (int u = 0; u < RH; ++u) {
        const float ig = vc::numerics::sigmoid_f32(gates[u]), og = vc::numerics::sigmoid_f32(gates[RH + u]),
                    fg = vc::numerics::sigmoid_f32(gates[2 * RH + u]), cg = vc::numerics::tanh_f32(gates[3 * RH + u]);
        cl[u] = fg * cl[u] + ig * cg;
        hl[u] = og * vc::numerics::tanh_f32(cl[u]);
      }
      in = hl;
    }
    gemv_kn(h + RH, RH, rn.pred_w.data(), RH, rn.pred_b.data(), gp, true);
  }

  // Greedy RNNT exactly as the vendor loop, with the prediction output cached between frames (the vendor re-runs
  // the same decoder step with the same token and state until a token is emitted, so the values are the same).
  std::string rnnt(const std::vector<float>& x, int64_t T, const std::string& lang, std::vector<TokenSpan>* spans) {
    if (!rn.ok) load_rnnt();
    Head& hd = head(lang);
    PostNet& pn = post(lang);
    std::vector<float> f((size_t)T * RH);
    gemm(x.data(), D, rn.enc_w, f.data(), RH, (int)T, rn.enc_b.data());
    std::vector<float> h(2 * RH, 0.f), c(2 * RH, 0.f), hn(2 * RH), cn(2 * RH), gp(RH), z(RH), lg(RV);
    // decoder(SOS, zero state): gp = pred output, (hn, cn) = state after consuming SOS
    hn = h; cn = c;
    pred_step(RSOS, hn.data(), cn.data(), gp.data());
    std::string s;
    for (int64_t t = 0; t < T; ++t) {
      if (cancel && cancel->load(std::memory_order_relaxed)) throw NativeError(NativeError::kCancelled, "cancelled");
      const float* ft = &f[(size_t)t * RH];
      for (int sym = 0; sym < RMAX_SYM; ++sym) {
        for (int u = 0; u < RH; ++u) { const float v = ft[u] + gp[u]; z[u] = v > 0.f ? v : 0.f; }
        gemv_kn(z.data(), RH, pn.w.data(), RV, pn.b.data(), lg.data(), false);
        int best = 0;
        for (int k = 1; k < RV; ++k) if (lg[k] > lg[best]) best = k;
        if (best == BLANK) break;
        s += hd.vocab[best];
        if (spans) spans->push_back({hd.vocab[best], t, t + 1});
        pred_step(best, hn.data(), cn.data(), gp.data());  // state advances only on emission
      }
    }
    return finish_text(s);
  }

  // CTC head + vocab of one language: index names ctc.<lang>.{weight,bias} (multilingual pack) or the legacy
  // single-language ctc.{weight,bias} for cfg.lang. Vocab: vc_pack/vocab_<lang>.txt (257 pieces, blank last).
  bool head_available(const std::string& lang) const {
    if (lang.empty() || lang.find_first_of("/\\.") != std::string::npos) return false;
    const bool w = idx.count("ctc." + lang + ".weight") || (lang == cfg.lang && idx.count("ctc.weight"));
    if (!w) return false;
    std::ifstream vf(cfg.assets + "/vc_pack/vocab_" + lang + ".txt", std::ios::binary);
    return bool(vf);
  }
  Head& head(const std::string& lang) {
    auto it = heads.find(lang);
    if (it != heads.end()) return it->second;
    if (!head_available(lang)) throw NativeError(NativeError::kLanguage, "language '" + lang + "' is not in this pack");
    Head h;
    const std::string pre = idx.count("ctc." + lang + ".weight") ? "ctc." + lang + "." : std::string("ctc.");
    auto w = read(pre + "weight", (size_t)V * D);
    h.w = packw(use12, w.data(), D, V, D, true);
    h.b = read(pre + "bias", V);
    std::ifstream vf(cfg.assets + "/vc_pack/vocab_" + lang + ".txt", std::ios::binary);
    std::string line;
    while (std::getline(vf, line)) h.vocab.push_back(unescape(line));
    if (h.vocab.size() != (size_t)V) throw NativeError(NativeError::kPack, "vocab_" + lang + ".txt: expected 257 pieces");
    return heads.emplace(lang, std::move(h)).first->second;
  }

  void tic(double& t) const { if (profiling) t = now_ms(); }
  void toc(const char* k, double t) const { if (profiling) prof[k] += now_ms() - t; }

  void gemm(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const float* bias,
            const float* res = nullptr, int64_t ldr = 0, vc::cpu::Act act = vc::cpu::Act::kNone, ThreadPool* pl = (ThreadPool*)-1) {
    Epilogue ep;
    ep.bias = bias; ep.residual = res; ep.ld_residual = ldr; ep.act = act;
#if defined(MM_INDIC_ACCELERATE)
    if (!B.dense.empty()) {
      const CBLAS_TRANSPOSE transpose = B.dense_transpose ? CblasTrans : CblasNoTrans;
      const int ldb = B.dense_transpose ? B.dense_k : B.dense_n;
      cblas_sgemm(CblasRowMajor, CblasNoTrans, transpose, M, B.dense_n, B.dense_k,
                  1.f, A, static_cast<int>(lda), B.dense.data(), ldb, 0.f, C, static_cast<int>(ldc));
      if (bias || res || act != vc::cpu::Act::kNone) {
        for (int r = 0; r < M; ++r) {
          float* dest = C + r * ldc;
          const float* residual = res ? res + r * ldr : nullptr;
          for (int n = 0; n < B.dense_n; ++n) {
            float value = dest[n];
            if (bias) value += bias[n];
            if (residual) value += residual[n];
            if (act == vc::cpu::Act::kRelu) value = value > 0.f ? value : 0.f;
            else if (act == vc::cpu::Act::kLeakyRelu && value <= 0.f) value *= ep.slope;
            dest[n] = value;
          }
        }
      }
      return;
    }
#endif
    ThreadPool* tp = pl == (ThreadPool*)-1 ? pool.get() : pl;
    if (use12) indic_phone::k12::gemm(A, lda, B.p12, C, ldc, M, ep, tp);
    else vc::cpu::gemm(A, lda, B.p16, C, ldc, M, ep, tp);
  }

  template <class F>
  void rows(int64_t n, int64_t block, F&& f) {
    const int64_t nt = (n + block - 1) / block;
    pool->parallel_for(nt, [&](int64_t t, int) { f(t * block, std::min(n, (t + 1) * block)); });
  }

  void layernorm(const float* x, float* y, int T, const std::vector<float>& w, const std::vector<float>& b) {
    rows(T, 4, [&](int64_t r0, int64_t r1) {
      float d[D];
      for (int64_t r = r0; r < r1; ++r) {
        const float* xr = x + r * D;
        float* yr = y + r * D;
        const float mean = sum8(xr, D) / float(D);
        for (int i = 0; i < D; ++i) d[i] = xr[i] - mean;
        float sq[D];
        for (int i = 0; i < D; ++i) sq[i] = d[i] * d[i];
        const float var = sum8(sq, D) / float(D);
        const float den = std::sqrt(var + 1e-5f);
        for (int i = 0; i < D; ++i) yr[i] = (d[i] / den) * w[i] + b[i];
      }
    });
  }

  void swish_inplace(float* x, int64_t n) {
    rows(n, 16384, [&](int64_t a, int64_t b) { vm::swish(x + a, b - a); });
  }

  std::vector<float> encode_impl(const float* feats, int64_t F, int64_t valid, int64_t* Tout) {
    double t0 = 0;
    // ---- subsampling (time-major, channels last) ----
    tic(t0);
    const int T1 = int((F - 1) / 2 + 1), F1 = 40, T2 = (T1 - 1) / 2 + 1, F2 = 20, T3 = (T2 - 1) / 2 + 1, F3 = 10;
    int64_t lv = valid;
    for (int i = 0; i < 3; ++i) lv = (int64_t)std::floor((double(lv) + 2.0 - 3.0) / 2.0 + 1.0);
    if (lv != T3) throw NativeError(NativeError::kPack, "encoded length differs from output length (padding masks needed)");
    if (T3 > PT_CENTER)
      throw NativeError(NativeError::kAudioTooLong, "input longer than " + std::to_string(PT_CENTER) + " encoder frames (81.9 s)");
    const int T = T3;
    std::vector<float> col((size_t)T1 * F1 * 9), x1((size_t)T1 * F1 * SUB);
    rows(T1, 8, [&](int64_t a, int64_t b) {
      for (int64_t t = a; t < b; ++t)
        for (int fq = 0; fq < F1; ++fq) {
          float* c = &col[((size_t)t * F1 + fq) * 9];
          for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
              const int64_t ti = 2 * t - 1 + i;
              const int fi = 2 * fq - 1 + j;
              c[i * 3 + j] = (ti >= 0 && ti < F && fi >= 0 && fi < NMEL) ? feats[(size_t)fi * F + ti] : 0.f;
            }
        }
    });
    gemm(col.data(), 9, c0, x1.data(), SUB, T1 * F1, c0_b.data(), nullptr, 0, vc::cpu::Act::kRelu);
    auto dw3 = [&](const std::vector<float>& in, int Ti, int Fi, std::vector<float>& out, int To, int Fo,
                   const std::vector<float>& w, const std::vector<float>& b) {
      out.assign((size_t)To * Fo * SUB, 0.f);
      rows(To, 2, [&](int64_t a, int64_t bb) {
        for (int64_t t = a; t < bb; ++t)
          for (int fq = 0; fq < Fo; ++fq) {
            float acc[SUB];
            for (int c = 0; c < SUB; ++c) acc[c] = 0.f;
            for (int i = 0; i < 3; ++i) {
              const int64_t ti = 2 * t - 1 + i;
              if (ti < 0 || ti >= Ti) continue;
              for (int j = 0; j < 3; ++j) {
                const int fi = 2 * fq - 1 + j;
                if (fi < 0 || fi >= Fi) continue;
                const float* src = &in[((size_t)ti * Fi + fi) * SUB];
                const float* wij = &w[(size_t)(i * 3 + j) * SUB];
                for (int c = 0; c < SUB; ++c) acc[c] = std::fma(wij[c], src[c], acc[c]);
              }
            }
            float* dst = &out[((size_t)t * Fo + fq) * SUB];
            for (int c = 0; c < SUB; ++c) dst[c] = acc[c] + b[c];
          }
      });
    };
    std::vector<float> x2, x3((size_t)T2 * F2 * SUB), x4, x5((size_t)T3 * F3 * SUB);
    dw3(x1, T1, F1, x2, T2, F2, c2_w, c2_b);
    gemm(x2.data(), SUB, c3, x3.data(), SUB, T2 * F2, c3_b.data(), nullptr, 0, vc::cpu::Act::kRelu);
    dw3(x3, T2, F2, x4, T3, F3, c5_w, c5_b);
    gemm(x4.data(), SUB, c6, x5.data(), SUB, T3 * F3, c6_b.data(), nullptr, 0, vc::cpu::Act::kRelu);
    std::vector<float> x((size_t)T * D), xn((size_t)T * D);
    gemm(x5.data(), 2560, out_w, x.data(), D, T, out_b.data());
    for (auto& v : x) v *= 32.0f;  // RelPositionalEncoding xscale = sqrt(d_model)
    toc("subsampling", t0);

    std::vector<float> h((size_t)T * D), f((size_t)T * DFF), qkv((size_t)T * 3 * D), att((size_t)T * D),
        pw((size_t)T * 2 * D), z((size_t)T * D), dw((size_t)T * D);
    const float inv_sqrt_dk = 1.0f / std::sqrt(float(DK));
    (void)inv_sqrt_dk;
    for (int l = 0; l < NL; ++l) {
      if (cancel && cancel->load(std::memory_order_relaxed)) throw NativeError(NativeError::kCancelled, "cancelled");
      Layer& y = L[l];
      // ---- FF1 (macaron half step) ----
      tic(t0);
      layernorm(x.data(), h.data(), T, y.ln_ff1_w, y.ln_ff1_b);
      toc("ln", t0); tic(t0);
      gemm(h.data(), D, y.ff1_w1, f.data(), DFF, T, y.ff1_b1.data());
      toc("ff_gemm1", t0); tic(t0);
      swish_inplace(f.data(), (int64_t)T * DFF);
      toc("act", t0); tic(t0);
      gemm(f.data(), DFF, y.ff1_w2, xn.data(), D, T, y.ff1_b2.data(), x.data(), D);
      toc("ff_gemm2", t0);
      std::swap(x, xn);
      // ---- relative-position MHSA ----
      tic(t0);
      layernorm(x.data(), h.data(), T, y.ln_att_w, y.ln_att_b);
      toc("ln", t0); tic(t0);
      gemm(h.data(), D, y.qkv, qkv.data(), 3 * D, T, y.qkv_b.data());
      toc("qkv_gemm", t0); tic(t0);
      const int s0 = PT_CENTER - T, a0 = s0 / 12 * 12, off = s0 - a0, Nw = off + 2 * T - 1;
      const float* P = use12 ? nullptr : y.ptable.data() + (size_t)s0 * D;
      std::vector<indic_phone::k12::PackedB> long_positions;
      const auto* positions = &y.pt12;
      int position_offset = a0 - pt_cache_first;
      if (use12 && (a0 < pt_cache_first || a0 + Nw > pt_cache_end)) {
        // Pack only the needed rows for longer clips, preserving the full supported duration.
        long_positions = pack_positions("layers." + std::to_string(l) + ".self_attn.ptable", a0, a0 + Nw);
        positions = &long_positions;
        position_offset = 0;
      }
      if (use12 && attn_split) {
        // 8x12 path: (head x query block) tasks so fast and slow cores finish together. K^T and V packed once per head.
        const int QB = 32, nqb = (T + QB - 1) / QB;
        std::vector<PackedB> kb(H), vb(H);
        pool->parallel_for(2 * H, [&](int64_t t, int) {
          const int hd = int(t % H);
          if (t < H) kb[hd] = packw(use12, qkv.data() + D + hd * DK, DK, T, 3 * D, true);
          else vb[hd] = packw(use12, qkv.data() + 2 * D + hd * DK, T, DK, 3 * D, false);
        });
        pool->parallel_for((int64_t)H * nqb, [&](int64_t t, int) {
          const int hd = int(t / nqb), i0 = int(t % nqb) * QB, nq = std::min(QB, T - i0);
          std::vector<float> qu((size_t)nq * DK), qv((size_t)nq * DK), ac((size_t)nq * T), bd((size_t)nq * Nw);
          for (int i = 0; i < nq; ++i)
            for (int k = 0; k < DK; ++k) {
              const float q = qkv[(size_t)(i0 + i) * 3 * D + hd * DK + k];
              qu[(size_t)i * DK + k] = q + y.pos_u[hd * DK + k];
              qv[(size_t)i * DK + k] = q + y.pos_v[hd * DK + k];
            }
          gemm(qu.data(), DK, kb[hd], ac.data(), T, nq, nullptr, nullptr, 0, vc::cpu::Act::kNone, nullptr);
          PackedB w;
          w.p12 = indic_phone::k12::window((*positions)[hd], position_offset, Nw);
          gemm(qv.data(), DK, w, bd.data(), Nw, nq, nullptr, nullptr, 0, vc::cpu::Act::kNone, nullptr);
          for (int i = 0; i < nq; ++i) {
            const int gi = i0 + i;
            float* sr = &ac[(size_t)i * T];
            const float* br = &bd[(size_t)i * Nw + off + (T - 1 - gi)];
            float m = -INFINITY;
            for (int j = 0; j < T; ++j) {
              sr[j] = (sr[j] + br[j]) / 11.313708498984761f;
              m = std::max(m, sr[j]);
            }
            vm::exp_sub(sr, T, m);
            const float den = sum8(sr, T);
            for (int j = 0; j < T; ++j) sr[j] = sr[j] / den;
          }
          gemm(ac.data(), T, vb[hd], att.data() + (size_t)i0 * D + hd * DK, D, nq, nullptr, nullptr, 0, vc::cpu::Act::kNone, nullptr);
        });
      } else
      pool->parallel_for(H, [&](int64_t hh, int) {
        const int hd = int(hh);
        std::vector<float> qu((size_t)T * DK), qv((size_t)T * DK), ac((size_t)T * T), bdt((size_t)(2 * T - 1) * T);
        for (int i = 0; i < T; ++i)
          for (int k = 0; k < DK; ++k) {
            const float q = qkv[(size_t)i * 3 * D + hd * DK + k];
            qu[(size_t)i * DK + k] = q + y.pos_u[hd * DK + k];
            qv[(size_t)i * DK + k] = q + y.pos_v[hd * DK + k];
          }
        // ac = qu . k^T  [T x T]
        PackedB kb = packw(use12, qkv.data() + D + hd * DK, DK, T, 3 * D, true);
        gemm(qu.data(), DK, kb, ac.data(), T, T, nullptr, nullptr, 0, vc::cpu::Act::kNone, nullptr);
        // relative-position term. Core path: bd^T = P_h . qv^T [(2T-1) x T]. 8x12 path: bd = qv . P_h^T over a
        // panel-aligned window of the prepacked table [T x Nw] (same dot products, same FMA chains -> same bits).
        if (use12) {
          PackedB w;
          w.p12 = indic_phone::k12::window((*positions)[hd], position_offset, Nw);
          bdt.resize((size_t)T * Nw);
          gemm(qv.data(), DK, w, bdt.data(), Nw, T, nullptr, nullptr, 0, vc::cpu::Act::kNone, nullptr);
        } else {
          PackedB qb = packw(use12, qv.data(), DK, T, DK, true);
          gemm(P + hd * DK, D, qb, bdt.data(), T, 2 * T - 1, nullptr, nullptr, 0, vc::cpu::Act::kNone, nullptr);
        }
        // scores = (ac + rel_shift(bd)) / sqrt(dk); softmax over keys
        for (int i = 0; i < T; ++i) {
          float* s = &ac[(size_t)i * T];
          float m = -INFINITY;
          if (use12) {
            const float* br = &bdt[(size_t)i * Nw + off + (T - 1 - i)];
            for (int j = 0; j < T; ++j) {
              s[j] = (s[j] + br[j]) / 11.313708498984761f;
              m = std::max(m, s[j]);
            }
          } else {
          for (int j = 0; j < T; ++j) {
            s[j] = (s[j] + bdt[(size_t)(T - 1 - i + j) * T + i]) / 11.313708498984761f;
            m = std::max(m, s[j]);
          }
          }
          vm::exp_sub(s, T, m);
          const float den = sum8(s, T);
          for (int j = 0; j < T; ++j) s[j] = s[j] / den;
        }
        // out_h = attn . v_h -> att[:, h*128 : h*128+128]
        PackedB vb = packw(use12, qkv.data() + 2 * D + hd * DK, T, DK, 3 * D, false);
        gemm(ac.data(), T, vb, att.data() + hd * DK, D, T, nullptr, nullptr, 0, vc::cpu::Act::kNone, nullptr);
      });
      toc("attention", t0); tic(t0);
      gemm(att.data(), D, y.wo, xn.data(), D, T, y.wo_b.data(), x.data(), D);
      toc("out_gemm", t0);
      std::swap(x, xn);
      // ---- convolution module ----
      tic(t0);
      layernorm(x.data(), h.data(), T, y.ln_conv_w, y.ln_conv_b);
      toc("ln", t0); tic(t0);
      gemm(h.data(), D, y.pw1, pw.data(), 2 * D, T, y.pw1_b.data());
      toc("pw1_gemm", t0); tic(t0);
      rows(T, 4, [&](int64_t a, int64_t b) {  // GLU over channels
        for (int64_t t = a; t < b; ++t) vm::glu(&pw[(size_t)t * 2 * D], &pw[(size_t)t * 2 * D + D], &z[(size_t)t * D], D);
      });
      rows(T, 4, [&](int64_t a, int64_t b) {  // depthwise conv k=9 (BN folded) + swish
        float acc[D];
        for (int64_t t = a; t < b; ++t) {
          for (int c = 0; c < D; ++c) acc[c] = 0.f;
          for (int j = 0; j < CK; ++j) {
            const int64_t ti = t + j - CK / 2;
            if (ti < 0 || ti >= T) continue;
            const float* src = &z[(size_t)ti * D];
            const float* wj = &y.dw_wt[(size_t)j * D];
            for (int c = 0; c < D; ++c) acc[c] = std::fma(wj[c], src[c], acc[c]);
          }
          float* dst = &dw[(size_t)t * D];
          for (int c = 0; c < D; ++c) dst[c] = acc[c] + y.dw_b[c];
          vm::swish(dst, D);
        }
      });
      toc("conv_elem", t0); tic(t0);
      gemm(dw.data(), D, y.pw2, xn.data(), D, T, y.pw2_b.data(), x.data(), D);
      toc("pw2_gemm", t0);
      std::swap(x, xn);
      // ---- FF2 ----
      tic(t0);
      layernorm(x.data(), h.data(), T, y.ln_ff2_w, y.ln_ff2_b);
      toc("ln", t0); tic(t0);
      gemm(h.data(), D, y.ff2_w1, f.data(), DFF, T, y.ff2_b1.data());
      toc("ff_gemm1", t0); tic(t0);
      swish_inplace(f.data(), (int64_t)T * DFF);
      toc("act", t0); tic(t0);
      gemm(f.data(), DFF, y.ff2_w2, xn.data(), D, T, y.ff2_b2.data(), x.data(), D);
      toc("ff_gemm2", t0);
      tic(t0);
      layernorm(xn.data(), x.data(), T, y.ln_out_w, y.ln_out_b);
      toc("ln", t0);
    }
    *Tout = T;
    return x;
  }

  // Greedy CTC exactly as the vendor loop: argmax over the language's 257 columns (log_softmax is monotonic;
  // first index wins ties), unique_consecutive, drop blank. Token spans as the vendor compute_timestamps('c').
  std::string ctc(const std::vector<float>& x, int64_t T, const std::string& lang, std::vector<TokenSpan>* spans) {
    Head& hd = head(lang);
    std::vector<float> lg((size_t)T * V);
    gemm(x.data(), D, hd.w, lg.data(), V, (int)T, hd.b.data());
    std::string s;
    int prev = -1;
    int cur = -1;
    int64_t start = 0;
    for (int64_t t = 0; t < T; ++t) {
      const float* r = &lg[(size_t)t * V];
      int best = 0;
      for (int k = 1; k < V; ++k) if (r[k] > r[best]) best = k;
      if (best != prev && best != BLANK) s += hd.vocab[best];
      prev = best;
      if (spans) {
        if (best == BLANK) {
          if (cur >= 0) spans->push_back({hd.vocab[cur], start, t});
          cur = -1;
        } else if (best != cur) {
          if (cur >= 0) spans->push_back({hd.vocab[cur], start, t});
          cur = best;
          start = t;
        }
      }
    }
    if (spans && cur >= 0) spans->push_back({hd.vocab[cur], start, T});
    return finish_text(s);
  }

  static std::string finish_text(const std::string& s) {
    std::string o;
    static const std::string kSp = "\xE2\x96\x81";
    for (size_t i = 0; i < s.size();) {
      if (s.compare(i, 3, kSp) == 0) { o.push_back(' '); i += 3; } else o.push_back(s[i++]);
    }
    const size_t b = o.find_first_not_of(" \t\n\r\f\v");
    return b == std::string::npos ? std::string() : o.substr(b, o.find_last_not_of(" \t\n\r\f\v") - b + 1);
  }
};

NativeAsr::NativeAsr(const NativeConfig& c) : p_(new Impl) {
  p_->cfg = c;
#if defined(__ANDROID__)
  if (c.position_cache_frames > 0 && c.position_cache_frames < kMaxFrames) {
    p_->pt_cache_first = (PT_CENTER - c.position_cache_frames) / 12 * 12;
    p_->pt_cache_end = PT_CENTER + c.position_cache_frames - 1;
  }
#endif
  p_->profiling = c.profile || std::getenv("VCN_PROFILE") != nullptr;
#if defined(MM_INDIC_ACCELERATE)
  if (const char* acceleration = std::getenv("VCN_ACCELERATE")) {
    if (std::strcmp(acceleration, "ffn") == 0) p_->acceleration = Impl::Acceleration::FeedForward;
    if (std::strcmp(acceleration, "dense") == 0) p_->acceleration = Impl::Acceleration::Dense;
  }
#endif
  // GEMM path: the lane 8x12 NEON driver is the default on arm64 (m3: 1.267x over the core path on the S25); the
  // core 6x16 path elsewhere (off ARM the 8x12 tile is a scalar reference). VCN_GEMM=12|16 (harness) or
  // NativeConfig::gemm overrides. Same bits either way (both are the core FMA-chain contract).
  int g = c.gemm;
  if (!g && std::getenv("VCN_GEMM")) g = std::atoi(std::getenv("VCN_GEMM"));
#if defined(__aarch64__)
  p_->use12 = g != 16;
#else
  p_->use12 = g == 12;
#endif
  vc::platform::PoolOptions po;
  po.n_threads = std::max(1, c.threads);
  po.cpus = vc::platform::parse_cpu_list(c.cores);
  if ((int)po.cpus.size() > po.n_threads) po.cpus.resize(po.n_threads);
  if (po.cpus.empty()) po.placement = vc::platform::Placement::kNone;
  po.spin_us = c.spin_us;
  p_->pool = std::make_unique<ThreadPool>(po);
  p_->load();
}

NativeAsr::~NativeAsr() = default;

std::vector<float> NativeAsr::encode(const float* feats, int64_t F, int64_t valid, int64_t* T) {
  return p_->encode_impl(feats, F, valid, T);
}

TranscribeResult NativeAsr::transcribe_f32(const float* x, size_t n, const TranscribeOptions& o) {
  TranscribeResult r;
  const std::string lang = o.lang.empty() ? p_->cfg.lang : o.lang;
  if (!p_->heads.count(lang) && !p_->head_available(lang))
    throw NativeError(NativeError::kLanguage, "language '" + lang + "' is not in this pack");
  if (o.decoder != "ctc" && o.decoder != "rnnt")
    throw NativeError(NativeError::kDecoder, "decoder '" + o.decoder + "' is not available on this backend");
  if (o.decoder == "rnnt" && !p_->rnnt_available(lang))
    throw NativeError(NativeError::kDecoder, "decoder 'rnnt' for '" + lang + "' is not in this pack");
  if (n < 257) throw NativeError(NativeError::kAudioTooShort, "audio shorter than 257 samples (16 ms)");
  if (n > (size_t)160 * 8 * NativeAsr::kMaxFrames)
    throw NativeError(NativeError::kAudioTooLong, "audio longer than 81.9 s (offline limit of this backend)");
  const double t0 = now_ms();
  int64_t valid = 0;
  std::vector<float> feats = p_->fbank->compute_f32(x, n, &valid);
  const int64_t F = (int64_t)feats.size() / NMEL;
  const double t1 = now_ms();
  int64_t T = 0;
  p_->cancel = o.cancel;
  std::vector<float> enc;
  try {
    enc = p_->encode_impl(feats.data(), F, valid, &T);
  } catch (...) {
    p_->cancel = nullptr;
    throw;
  }
  p_->cancel = nullptr;
  const double t2 = now_ms();
  if (o.cancel && o.cancel->load(std::memory_order_relaxed)) throw NativeError(NativeError::kCancelled, "cancelled");
  if (o.decoder == "rnnt") {
    p_->cancel = o.cancel;
    try {
      r.text = p_->rnnt(enc, T, lang, o.tokens ? &r.tokens : nullptr);
    } catch (...) {
      p_->cancel = nullptr;
      throw;
    }
    p_->cancel = nullptr;
  } else {
    r.text = p_->ctc(enc, T, lang, o.tokens ? &r.tokens : nullptr);
  }
  const double t3 = now_ms();
  uint64_t h = 1469598103934665603ull;  // FNV-1a over the encoder output bits (cross-device identity check)
  const unsigned char* b = reinterpret_cast<const unsigned char*>(enc.data());
  for (size_t i = 0; i < enc.size() * 4; ++i) { h ^= b[i]; h *= 1099511628211ull; }
  last_hash = r.enc_hash = h;
  r.frontend_ms = t1 - t0; r.encoder_ms = t2 - t1; r.decode_ms = t3 - t2; r.total_ms = t3 - t0; r.frames = T;
  return r;
}

std::string NativeAsr::transcribe(const int16_t* pcm, size_t n, double* st) {
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = (float)pcm[i] / 32768.f;  // exact
  TranscribeOptions o;
  TranscribeResult r = transcribe_f32(x.data(), n, o);
  if (st) { st[0] = r.frontend_ms; st[1] = r.encoder_ms; st[2] = r.decode_ms; st[3] = r.total_ms; st[4] = (double)r.frames; }
  return r.text;
}

std::vector<std::string> NativeAsr::languages() const {
  std::vector<std::string> out;
  for (auto& kv : p_->idx) {
    const std::string& k = kv.first;
    if (k.size() > 11 && k.compare(0, 4, "ctc.") == 0 && k.compare(k.size() - 7, 7, ".weight") == 0) {
      const std::string lang = k.substr(4, k.size() - 11);
      if (p_->head_available(lang)) out.push_back(lang);
    }
  }
  if (out.empty() && p_->head_available(p_->cfg.lang)) out.push_back(p_->cfg.lang);
  return out;
}

bool NativeAsr::has_rnnt(const std::string& lang) const { return p_->rnnt_available(lang); }

int NativeAsr::threads() const { return p_->pool->size(); }
const std::vector<int>& NativeAsr::cpus() const { return p_->pool->cpus(); }
uint64_t NativeAsr::weight_bytes() const {
  uint64_t b = 0;
  for (auto& kv : p_->idx) b += (uint64_t)kv.second.len;
  return b;
}
bool NativeAsr::gemm12() const { return p_->use12; }

std::string NativeAsr::profile_json() const {
  std::string s = "{";
  for (auto& kv : p_->prof) s += (s.size() > 1 ? "," : "") + std::string("\"") + kv.first + "\":" + std::to_string(kv.second);
  return s + "}";
}

}  // namespace indic_phone
