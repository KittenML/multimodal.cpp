// SPDX-License-Identifier: Apache-2.0
// Ported from tinyasr (src/model.rs and src/zapformer.rs). Activations are ggml tensors [channels, time]: each row of
// the publisher's (time x channels) arrays is one column here, so matrix weights multiply them as stored.
#include "model.h"

#include "../apple_sgemm.h"  // cblas_sgemm on Apple, which runs it on the matrix units (SME, AMX)

#include "host.h"

#include <gguf.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <set>
#include <stdexcept>

namespace tinyasr {
namespace {

constexpr int kBands = 19, kChannels = 128;  // the front end's output: 19 frequencies of 128 channels per frame
constexpr int kRow = kBands * kChannels;
constexpr int kBasis = 128;  // Zapformer: 64 frequencies, real and imaginary
constexpr size_t kNodes = 32768;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("tinyasr: " + what); }

std::vector<float> to_f32(const ggml_tensor* t, const std::vector<uint8_t>& raw, const std::vector<float>* row_scale) {
  const int64_t n = ggml_nelements(t);
  std::vector<float> out(static_cast<size_t>(n));
  switch (t->type) {
    case GGML_TYPE_F32: std::memcpy(out.data(), raw.data(), raw.size()); break;
    case GGML_TYPE_F16: ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()), out.data(), n); break;
    case GGML_TYPE_BF16: ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(raw.data()), out.data(), n); break;
    case GGML_TYPE_I8: {
      const int64_t cols = t->ne[0];
      if (!row_scale || static_cast<int64_t>(row_scale->size()) != n / cols) fail("int8 weight without row scales");
      for (int64_t i = 0; i < n; ++i) out[i] = static_cast<float>(reinterpret_cast<const int8_t*>(raw.data())[i]) * (*row_scale)[i / cols];
      break;
    }
    default: {
      const auto* traits = ggml_get_type_traits(t->type);
      if (!traits || !traits->to_float) fail("unsupported weight type");
      traits->to_float(raw.data(), out.data(), n);
    }
  }
  return out;
}

#ifdef TA_NEON
// The int8 codes and per-row scales (max / 127) of an n x k float matrix, if every value is exactly code * scale.
bool int8_rows(const std::vector<float>& w, size_t n, size_t k, std::vector<int8_t>& q, std::vector<float>& scale) {
  q.resize(n * k);
  scale.resize(n);
  for (size_t i = 0; i < n; ++i) {
    float max = 0;
    for (size_t c = 0; c < k; ++c) max = std::max(max, std::fabs(w[i * k + c]));
    scale[i] = max / 127.f;
    for (size_t c = 0; c < k; ++c) {
      const float v = max > 0 ? w[i * k + c] / scale[i] : 0.f, r = std::nearbyint(v);
      if (std::fabs(v - r) > 1e-3f) return false;
      q[i * k + c] = static_cast<int8_t>(r);
    }
  }
  return true;
}
#endif

#ifdef TA_NEON
// ggml's Q4_0 matrix (blocks of 32 values: f16 step, then the low and high halves as nibbles) as a QMat with groups of
// 64, when each pair of blocks has one step (the publisher's int4 packs); else empty (ggml's kernel is used).
QMat q4_0_mat(const uint8_t* data, size_t rows, size_t cols) {
  constexpr size_t kBlock = 2 + 16;
  const size_t stride = cols / 32 * kBlock;
  const auto step = [&](size_t i, size_t b) {
    uint16_t d;
    std::memcpy(&d, data + i * stride + b * kBlock, sizeof d);
    return d;
  };
  for (size_t i = 0; i < rows; ++i) {
    for (size_t g = 0; g < cols / 64; ++g) {
      if (step(i, 2 * g) != step(i, 2 * g + 1)) return {};
    }
  }
  QMat m = QMat::shape(rows, cols, 64, true);
  for (size_t i = 0; i < rows; ++i) {
    uint8_t* p = m.w.data() + m.row_offset(i);
    for (size_t b = 0; b < cols / 32; ++b) {
      const uint8_t* qs = data + i * stride + b * kBlock + 2;
      // a Q4_0 block's low nibbles are its first 16 values, its high nibbles the rest, both + 8; a QMat byte holds
      // value j (low nibble) and value j + 8 (high) of a run of 16, in two's complement: ^ 0x88 takes the 8 off both
      const uint8x8_t lo = vld1_u8(qs), hi = vld1_u8(qs + 8), flip = vdup_n_u8(0x88);
      vst1_u8(p + 2 * b * 64, veor_u8(vorr_u8(vand_u8(lo, vdup_n_u8(0x0F)), vshl_n_u8(hi, 4)), flip));
      vst1_u8(p + (2 * b + 1) * 64, veor_u8(vorr_u8(vshr_n_u8(lo, 4), vand_u8(hi, vdup_n_u8(0xF0))), flip));
    }
    for (size_t g = 0; g < cols / 64; ++g) m.scale_of(i, g) = ggml_fp16_to_fp32(static_cast<ggml_fp16_t>(step(i, 2 * g))) / 16.f;
  }
  return m;
}
#endif

#ifdef TA_NEON
// The publisher's int4 matrices whose width is no multiple of 32 are float in the GGUF (ggml's Q4_0 cannot hold them).
// Their codes come back exactly: per row and group of 64 (the last padded with zeros) every value is a code of
// -8..7 times max / m for one m. Empty if the matrix is not of that kind (a float model).
QMat int4_mat(const std::vector<float>& w, size_t rows, size_t cols) {
  const size_t padded = (cols + 63) / 64 * 64, groups = padded / 64;
  std::vector<int8_t> codes(rows * padded, 0);
  std::vector<float> steps(rows * groups, 0.f);
  for (size_t i = 0; i < rows; ++i) {
    for (size_t g = 0; g < groups; ++g) {
      const float* v = w.data() + i * cols + g * 64;
      const size_t n = std::min<size_t>(64, cols - g * 64);
      float max = 0;
      for (size_t c = 0; c < n; ++c) max = std::max(max, std::fabs(v[c]));
      if (max == 0) continue;
      bool found = false;
      for (const int m : {7, 8, 6, 5, 4, 3, 2, 1}) {
        const float step = max / static_cast<float>(m);
        size_t c = 0;
        for (; c < n; ++c) {
          const float x = v[c] / step, r = std::nearbyint(x);
          if (std::fabs(x - r) > 1e-4f || r > 7 || r < -8) break;
          codes[i * padded + g * 64 + c] = static_cast<int8_t>(r);
        }
        if (c < n) continue;
        steps[i * groups + g] = step;
        found = true;
        break;
      }
      if (!found) return {};
    }
  }
  QMat q = QMat::pack(
      rows, padded, 64, true, [&](size_t i, size_t c) { return codes[i * padded + c]; },
      [&](size_t i, size_t g) { return steps[i * groups + g]; });
  q.width = cols;
  return q;
}
#endif

// ggml records a graph as a HIP graph on its second run, and makes a backend's BLAS handle in its first matrix product.
// hipBLASLt clears that handle's buffer on HIP's legacy stream, which fails, and spoils the recording, while any thread
// records: ggml then stops the process. So on ROCm the process launches one graph at a time; they still run together.
ggml_status launch(ggml_backend_t backend, ggml_cgraph* graph) {
  static std::mutex launches;
  const char* api = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
  std::unique_lock<std::mutex> one(launches, std::defer_lock);
  if (std::strcmp(api, "ROCm") == 0) one.lock();
  return ggml_backend_graph_compute(backend, graph);
}

// ggml's CPU_REPACK buffer type, or null (no CPU backend, or one built without it).
ggml_backend_buffer_type_t cpu_repack_type(ggml_backend_t backend) {
  ggml_backend_dev_t dev = ggml_backend_get_device(backend);
  if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) return nullptr;
  auto get = reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
      ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_dev_get_extra_bufts"));
  for (ggml_backend_buffer_type_t* t = get ? get(dev) : nullptr; t && *t; ++t) {
    if (std::string_view(ggml_backend_buft_name(*t)) == "CPU_REPACK") return *t;
  }
  return nullptr;
}

bool host_only(const std::string& name) {
  for (const char* p : {"dec.", "join.dec", "join.out", "join.dur", "head.", "vad.", "lang."}) {
    if (name.rfind(p, 0) == 0) return true;
  }
  return false;
}

struct Gguf {
  gguf_context* g = nullptr;
  ggml_context* meta = nullptr;
  int64_t key(const std::string& k) const {
    const int64_t id = gguf_find_key(g, k.c_str());
    if (id < 0) fail("model file lacks " + k);
    return id;
  }
  uint32_t u32(const std::string& k) const { return gguf_get_val_u32(g, key(k)); }
  float f32(const std::string& k) const { return gguf_get_val_f32(g, key(k)); }
  std::string str(const std::string& k) const { return gguf_get_val_str(g, key(k)); }
  std::vector<std::string> strings(const std::string& k) const {
    const int64_t id = key(k);
    std::vector<std::string> out;
    for (size_t i = 0; i < gguf_get_arr_n(g, id); ++i) out.emplace_back(gguf_get_arr_str(g, id, i));
    return out;
  }
  std::vector<int> ints(const std::string& k) const {
    const int64_t id = key(k);
    if (gguf_get_arr_type(g, id) != GGUF_TYPE_INT32) fail("bad " + k);
    const auto* p = static_cast<const int32_t*>(gguf_get_arr_data(g, id));
    return {p, p + gguf_get_arr_n(g, id)};
  }
  ~Gguf() {
    if (g) gguf_free(g);
    if (meta) ggml_free(meta);
  }
};

std::FILE* open_file(const std::string& path) {
#ifdef _WIN32
  return _wfopen(std::filesystem::u8path(path).c_str(), L"rb");
#else
  return std::fopen(path.c_str(), "rb");
#endif
}

void seek(std::FILE* f, uint64_t at) {
#ifdef _WIN32
  if (_fseeki64(f, static_cast<long long>(at), SEEK_SET) != 0) fail("model file is truncated");
#else
  if (fseeko(f, static_cast<off_t>(at), SEEK_SET) != 0) fail("model file is truncated");
#endif
}

// ------------------------------------------------------------------------------------------------ CPU kernels

// Rows of a tensor whose dim 0 is contiguous, split between threads by element.
template <typename F>
void over_rows(const ggml_tensor* t, int ith, int nth, F&& f) {
  const int64_t n = t->ne[0], total = ggml_nelements(t);
  int64_t s = total * ith / nth;
  const int64_t e = total * (ith + 1) / nth;
  while (s < e) {
    const int64_t r = s / n, o = s % n, len = std::min(n - o, e - s);
    f(r, o, len);
    s += len;
  }
}

float* row(const ggml_tensor* t, int64_t r) {
  const int64_t i1 = r % t->ne[1], i2 = (r / t->ne[1]) % t->ne[2], i3 = r / (t->ne[1] * t->ne[2]);
  return reinterpret_cast<float*>(static_cast<char*>(t->data) + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3]);
}

void swoosh_op(ggml_tensor* dst, const ggml_tensor* a, int ith, int nth, void* kind) {
  const Swoosh& f = *static_cast<const Swoosh*>(kind);
  over_rows(dst, ith, nth, [&](int64_t r, int64_t o, int64_t n) { swoosh(row(a, r) + o, row(dst, r) + o, n, f); });
}

void tanh_op(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, int ith, int nth, void*) {
  over_rows(dst, ith, nth, [&](int64_t r, int64_t o, int64_t n) { mul_gate(row(a, r) + o, row(b, r) + o, row(dst, r) + o, n, true); });
}

void sigmoid_op(ggml_tensor* dst, const ggml_tensor* a, const ggml_tensor* b, int ith, int nth, void*) {
  over_rows(dst, ith, nth, [&](int64_t r, int64_t o, int64_t n) { mul_gate(row(a, r) + o, row(b, r) + o, row(dst, r) + o, n, false); });
}

#ifdef TA_NEON
// The publisher computes these attention products with int8 operands from this many query and key frames up
// (gemm_attn_qk, gemm_attn_wv in src/kernels.rs).
constexpr int64_t kIntegerAttention = 128;
#endif
#ifdef __APPLE__
constexpr bool kAccelerate = true;
// c = a b (transposed b: c = a b^T) for row-major float matrices, [m, k] x [k, n] -> [m, n].
void sgemm(bool transposed, int64_t m, int64_t n, int64_t k, const float* a, int64_t lda, const float* b, int64_t ldb,
           float* c, int64_t ldc) {
  cblas_sgemm(CblasRowMajor, CblasNoTrans, transposed ? CblasTrans : CblasNoTrans, static_cast<int>(m), static_cast<int>(n),
              static_cast<int>(k), 1.f, a, static_cast<int>(lda), b, static_cast<int>(ldb), 0.f, c, static_cast<int>(ldc));
}
#else
constexpr bool kAccelerate = false;
void sgemm(bool, int64_t, int64_t, int64_t, const float*, int64_t, const float*, int64_t, float*, int64_t) {}
#endif
// Plain loops reach about 60 GMAC/s on an Apple core, Accelerate several hundred, but not for tiny shapes.
constexpr bool accelerated(size_t out, size_t in) { return kAccelerate && out >= 32 && in >= 48; }

// Attention scores with relative positions, [tk, t, heads]: q_i . k_j + p_i . proj(t - 1 - i + j) + mask, from
// q [qd, t, heads], k [qd, tk, heads], p [pd, t, heads], proj [pd, np = tk + t - 1, heads] and an optional mask
// [tk, 1 or t]; on ARM also their softmax. One op for what is otherwise two matmuls with a tiny depth (ggml's CPU
// backend runs those at 2-5 GFLOP/s), a shifted copy and the mask.
// `int8_model`: the Weights of an int4 model (see Weights::int4_model), else null.
void attention_op(ggml_tensor* dst, int ith, int nth, void* int8_model) {
  const ggml_tensor *q = dst->src[0], *k = dst->src[1], *p = dst->src[2], *proj = dst->src[3];
  const int64_t qd = q->ne[0], t = q->ne[1], heads = q->ne[2], tk = k->ne[1], pd = p->ne[0], np = proj->ne[1];
  const auto at = [](const ggml_tensor* x, int64_t i1, int64_t i2) {
    return reinterpret_cast<float*>(static_cast<char*>(x->data) + i1 * x->nb[1] + i2 * x->nb[2]);
  };
  thread_local std::vector<float> keys, pos;  // this head's k and proj, component by component
  int64_t head = -1;
#ifdef TA_NEON
  const size_t group = qd % 64 == 0 ? 64 : qd % 32 == 0 ? 32 : 16;
  const bool int8 = int8_model && t >= kIntegerAttention && tk >= kIntegerAttention && QMat::usable(static_cast<size_t>(qd), group, false);
  thread_local QMat scores;  // this head's k as int8
#else
  (void)int8_model;
  const bool int8 = false;
#endif
  for (int64_t r = heads * t * ith / nth, end = heads * t * (ith + 1) / nth; r < end;) {
    const int64_t h = r / t, i = r % t;
    if (kAccelerate && t >= 16) {  // q k^T and p proj^T for this thread's rows of the head
      // 32 rows at a time keeps the two buffers small
      const int64_t rows = std::min<int64_t>({32, t - i, end - r}), stride = static_cast<int64_t>(proj->nb[1] / sizeof(float));
      keys.resize(static_cast<size_t>(rows * tk));
      pos.resize(static_cast<size_t>(rows * np));
      sgemm(true, rows, tk, qd, at(q, i, h), static_cast<int64_t>(q->nb[1] / sizeof(float)), at(k, 0, h),
            static_cast<int64_t>(k->nb[1] / sizeof(float)), keys.data(), tk);
      sgemm(true, rows, np, pd, at(p, i, h), static_cast<int64_t>(p->nb[1] / sizeof(float)), at(proj, 0, h), stride, pos.data(), np);
      for (int64_t n = 0; n < rows; ++n) {
        float* out = at(dst, i + n, h);
        const float *content = keys.data() + n * tk, *position = pos.data() + n * np + (t - 1 - i - n);
        for (int64_t j = 0; j < tk; ++j) out[j] = content[j] + position[j];
        if (const ggml_tensor* mask = dst->src[4]) {
          const float* m = at(mask, mask->ne[1] == 1 ? 0 : i + n, 0);
          for (int64_t j = 0; j < tk; ++j) out[j] += m[j];
        }
#ifdef TA_NEON
        softmax(out, static_cast<size_t>(tk));
#endif
      }
      r += rows;
      continue;
    }
    const int m = static_cast<int>(std::min<int64_t>({int8 ? 8 : 1, t - i, end - r}));
    r += m;
    if (h != head) {
      head = h;
      keys.resize(static_cast<size_t>(qd * tk));
      pos.resize(static_cast<size_t>(pd * np));
#ifdef TA_NEON
      if (int8) qmat_from_floats(at(k, 0, h), k->nb[1] / sizeof(float), static_cast<size_t>(tk), static_cast<size_t>(qd), group, scores);
#endif
      for (int64_t j = 0; !int8 && j < tk; ++j) {
        for (int64_t d = 0; d < qd; ++d) keys[d * tk + j] = at(k, j, h)[d];
      }
      for (int64_t j = 0; j < np; ++j) {
        for (int64_t d = 0; d < pd; ++d) pos[d * np + j] = at(proj, j, h)[d];
      }
    }
#ifdef TA_NEON
    if (int8) {
      const float* rows[8];
      float* outs[8];
      for (int j = 0; j < m; ++j) rows[j] = at(q, i + j, h), outs[j] = at(dst, i + j, h);
      scores.mm(rows, m, outs);
    }
#endif
    for (int j = 0; j < m; ++j) {
      float* out = at(dst, i + j, h);
      if (!int8) mix(at(q, i + j, h), keys.data(), static_cast<size_t>(tk), static_cast<size_t>(qd), out, static_cast<size_t>(tk), false);
      mix(at(p, i + j, h), pos.data() + (t - 1 - i - j), static_cast<size_t>(np), static_cast<size_t>(pd), out, static_cast<size_t>(tk), true);
      if (const ggml_tensor* mask = dst->src[4]) {
        const float* bias = at(mask, mask->ne[1] == 1 ? 0 : i + j, 0);
        for (int64_t c = 0; c < tk; ++c) out[c] += bias[c];
      }
#ifdef TA_NEON
      softmax(out, static_cast<size_t>(tk));
#endif
    }
  }
}

// The convolution module's two parts added, y = causal + chunk * (1 + edge weights), where the model scales the first
// and last `k` frames per channel. As ggml ops the factor is a [d, t] input per module, held by the model code and
// again by the graph.
struct Edges {
  const float* scale;  // left then right edge, each k x d
  int64_t k;
};
// The two ggml ops this replaces round the product before the add. A fused multiply-add rounds once and changes words
// on Arm (q4_k), so keep the compiler from contracting here.
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((optimize("fp-contract=off")))
#endif
void edge_op(ggml_tensor* dst, const ggml_tensor* causal, const ggml_tensor* chunk, int ith, int nth, void* params) {
#ifdef __clang__
#pragma clang fp contract(off)
#endif
  const Edges& e = *static_cast<const Edges*>(params);
  const int64_t d = dst->ne[0], t = dst->ne[1], k = e.k;
  for (int64_t i = t * ith / nth; i < t * (ith + 1) / nth; ++i) {
    const float *a = row(causal, i), *b = row(chunk, i);
    float* out = row(dst, i);
    const int64_t l = (t < k || i < k) ? i : -1, r = t < k ? k - t + i : (i >= t - k ? i - (t - k) : -1);
    if (l < 0 && r < 0) {
      for (int64_t j = 0; j < d; ++j) out[j] = a[j] + b[j];
      continue;
    }
    for (int64_t j = 0; j < d; ++j) {
      float factor = 1.f;
      if (l >= 0) factor += e.scale[l * d + j];
      if (r >= 0) factor += e.scale[(k + r) * d + j];
      out[j] = a[j] + b[j] * factor;
    }
  }
}

// y += b (our linear layers' bias, src1 when there is one) on n values: one pass fewer than a separate ggml add.
inline void add_bias(float* y, const float* b, size_t n) {
  size_t c = 0;
#ifdef TA_NEON
  for (; c + 4 <= n; c += 4) vst1q_f32(y + c, vaddq_f32(vld1q_f32(y + c), vld1q_f32(b + c)));
#endif
  for (; c < n; ++c) y[c] += b[c];
}

#ifdef TA_NEON
// y = x W^T (+ b) for int4 W with int8 activations (QMat), split over the rows of x.
void qmat_op(ggml_tensor* dst, int ith, int nth, void* weights) {
  const QMat& w = *static_cast<const QMat*>(weights);
  const ggml_tensor* x = dst->src[0];
  const int64_t n = ggml_nrows(dst), end = n * (ith + 1) / nth;
  thread_local std::vector<float> padded;  // rows of x with the zero columns of a padded matrix
  const size_t width = static_cast<size_t>(x->ne[0]);
  if (width < w.cols) padded.assign(8 * w.cols, 0.f);
  int64_t r = n * ith / nth;
#ifdef TA_SME
  if (nth == 1 && width == w.cols && r < end) {  // one-thread requests: many rows at once on SME, the rest below
    const size_t done = w.sme_mm(row(x, r), x->nb[1] / sizeof(float), static_cast<size_t>(end - r), row(dst, r), dst->nb[1] / sizeof(float));
    for (size_t j = 0; dst->src[1] && j < done; ++j) add_bias(row(dst, r + static_cast<int64_t>(j)), static_cast<const float*>(dst->src[1]->data), w.rows);
    r += static_cast<int64_t>(done);
  }
#endif
  for (; r < end; r += 8) {
    const int m = static_cast<int>(std::min<int64_t>(8, end - r));
    const float* in[8];
    float* out[8];
    for (int j = 0; j < m; ++j) in[j] = row(x, r + j), out[j] = row(dst, r + j);
    for (int j = 0; width < w.cols && j < m; ++j) {
      std::memcpy(padded.data() + static_cast<size_t>(j) * w.cols, in[j], width * sizeof(float));
      in[j] = padded.data() + static_cast<size_t>(j) * w.cols;
    }
    w.mm(in, m, out);
    if (dst->src[1]) {
      for (int j = 0; j < m; ++j) add_bias(out[j], static_cast<const float*>(dst->src[1]->data), w.rows);
    }
  }
}
#endif

// y = x W^T for int8 W with 16-bit activations (Wide8), split over the rows of x.
void wide_op(ggml_tensor* dst, int ith, int nth, void* weights) {
  const Wide8& w = *static_cast<const Wide8*>(weights);
  const ggml_tensor* x = dst->src[0];
  const int64_t n = ggml_nrows(dst), end = n * (ith + 1) / nth;
  int64_t r = n * ith / nth;
#ifdef TA_SME
  if (nth == 1 && r < end) {  // one-thread requests: many rows at once on SME, the rest below
    const size_t done = w.sme_mm(row(x, r), x->nb[1] / sizeof(float), static_cast<size_t>(end - r), row(dst, r), dst->nb[1] / sizeof(float));
    for (size_t j = 0; dst->src[1] && j < done; ++j) add_bias(row(dst, r + static_cast<int64_t>(j)), static_cast<const float*>(dst->src[1]->data), w.rows);
    r += static_cast<int64_t>(done);
  }
#endif
  for (; r < end; r += 4) {
    const int m = static_cast<int>(std::min<int64_t>(4, end - r));
    const float* in[4];
    float* out[4];
    for (int j = 0; j < m; ++j) in[j] = row(x, r + j), out[j] = row(dst, r + j);
    w.mm(in, m, out);
    if (dst->src[1]) {
      for (int j = 0; j < m; ++j) add_bias(out[j], static_cast<const float*>(dst->src[1]->data), w.rows);
    }
  }
}

// 3x3 convolution of x [in, F, T] into [out, (F + 2 pad_f - 3) / stride_f + 1, (T - 3) / stride_t + 1] plus bias
// and activation, on the CPU. ggml's im2col + mul_mat materialises 9 x in values per output point first: 33 MiB and
// half the speed for the 32-channel layer of a 30 s segment.
struct ConvOp {
  const Weights::Panels* k;
  const Swoosh* act;
  int stride_t, stride_f, pad_f;
};
#ifdef TA_NEON
// conv_op for the narrow layers: P output points at a time straight from the input (conv_points).
template <int P, int Q>
void direct_conv(ggml_tensor* dst, int ith, int nth, const ConvOp& op) {
  const ggml_tensor *x = dst->src[0], *bias = dst->src[1];
  const int64_t in = op.k->in, f = x->ne[1], of = dst->ne[1], n = ggml_nrows(dst), end = n * (ith + 1) / nth;
  const float *data = static_cast<const float*>(x->data), *b = static_cast<const float*>(bias->data);
  float* out = static_cast<float*>(dst->data);
  thread_local std::vector<float> zero, spill;
  zero.assign(static_cast<size_t>(in), 0.f);
  spill.resize(P * 4 * Q);
  const float* src[P][9];
  for (int64_t r = n * ith / nth; r < end; r += P) {
    const int m = static_cast<int>(std::min<int64_t>(P, end - r));
    for (int j = 0; j < P; ++j) {
      const int64_t p = r + std::min(j, m - 1), fo = p % of, to = p / of;  // the last block repeats its last point
      for (int64_t tt = 0; tt < 3; ++tt) {
        for (int64_t a = 0; a < 3; ++a) {
          const int64_t i = fo * op.stride_f + a - op.pad_f;
          src[j][a + 3 * tt] = i < 0 || i >= f ? zero.data() : data + in * (i + f * (to * op.stride_t + tt));
        }
      }
    }
    float* y = m == P ? out + 4 * Q * r : spill.data();
    conv_points<P, Q>(op.k->w.data(), static_cast<int>(in), src, y);
    for (int j = 0; j < P; ++j) {
      for (int c = 0; c < 4 * Q; c += 4) vst1q_f32(y + 4 * Q * j + c, vaddq_f32(vld1q_f32(y + 4 * Q * j + c), vld1q_f32(b + c)));
    }
    swoosh(y, y, static_cast<size_t>(P) * 4 * Q, *op.act);
    if (y == spill.data()) std::memcpy(out + 4 * Q * r, y, static_cast<size_t>(m) * 4 * Q * sizeof(float));
  }
}
#endif
void conv_op(ggml_tensor* dst, int ith, int nth, void* params) {
  const ConvOp& op = *static_cast<const ConvOp*>(params);
#ifdef TA_NEON
  if (op.k->direct) return op.k->out == 8 ? direct_conv<8, 2>(dst, ith, nth, op) : direct_conv<2, 8>(dst, ith, nth, op);
#endif
  const ggml_tensor *x = dst->src[0], *bias = dst->src[1];
  const size_t in = static_cast<size_t>(op.k->in), out = static_cast<size_t>(op.k->out), pad = panel_rows(out);
  const int64_t f = x->ne[1], of = dst->ne[1], n = ggml_nrows(dst), end = n * (ith + 1) / nth;
  const float *data = static_cast<const float*>(x->data), *b = static_cast<const float*>(bias->data);
  const bool blas = op.k->plain;
  const int64_t block = blas ? 64 : 4;
  thread_local std::vector<float> taps, sums;  // a block of output points' inputs and sums
  taps.resize(static_cast<size_t>(block) * 9 * in);
  sums.resize(static_cast<size_t>(block) * pad);
  for (int64_t r = n * ith / nth; r < end; r += block) {
    const int m = static_cast<int>(std::min<int64_t>(block, end - r));
    const float* src[4];
    float* acc[4];
    for (int j = 0; j < m; ++j) {
      float* v = taps.data() + static_cast<size_t>(j) * 9 * in;
      const int64_t fo = (r + j) % of, to = (r + j) / of;
      for (int64_t tt = 0; tt < 3; ++tt) {
        for (int64_t a = 0; a < 3; ++a) {
          const int64_t i = fo * op.stride_f + a - op.pad_f;
          float* at = v + static_cast<size_t>(a + 3 * tt) * in;
          if (i < 0 || i >= f) std::memset(at, 0, in * sizeof(float));
          else std::memcpy(at, data + static_cast<int64_t>(in) * (i + f * (to * op.stride_t + tt)), in * sizeof(float));
        }
      }
      if (!blas) {
        src[j] = v;
        acc[j] = sums.data() + static_cast<size_t>(j) * pad;
      }
    }
    if (blas) {
      sgemm(true, m, static_cast<int64_t>(out), static_cast<int64_t>(9 * in), taps.data(), static_cast<int64_t>(9 * in),
            op.k->w.data(), static_cast<int64_t>(9 * in), sums.data(), static_cast<int64_t>(pad));
    } else if (op.k->wide.rows) {
      op.k->wide.mm(src, m, acc);
    } else {
      panel_mm(op.k->w.data(), pad / kPanel, 9 * in, src, m, acc);
    }
    for (int j = 0; j < m; ++j) {
      float* sum = sums.data() + static_cast<size_t>(j) * pad;
      for (size_t c = 0; c < out; ++c) sum[c] += b[c];
      swoosh(sum, static_cast<float*>(dst->data) + static_cast<int64_t>(out) * (r + j), out, *op.act);
    }
  }
}

// y = x W^T for float W in panel_mm's layout, split over the rows of x. ggml's CPU backend runs these small layers
// (48 to 288 inputs) at about 50 GF/s on Arm.
void panel_op(ggml_tensor* dst, int ith, int nth, void* weights) {
  const Weights::Panels& w = *static_cast<const Weights::Panels*>(weights);
  const size_t in = static_cast<size_t>(w.in), out = static_cast<size_t>(w.out), pad = panel_rows(out);
  const ggml_tensor* x = dst->src[0];
  const int64_t n = ggml_nrows(dst), end = n * (ith + 1) / nth;
  if (w.plain) {
    const int64_t r = n * ith / nth;
    if (r < end) {
      sgemm(true, end - r, static_cast<int64_t>(out), static_cast<int64_t>(in), row(x, r), static_cast<int64_t>(x->nb[1] / sizeof(float)),
            w.w.data(), static_cast<int64_t>(in), row(dst, r), static_cast<int64_t>(out));
      for (int64_t j = r; dst->src[1] && j < end; ++j) add_bias(row(dst, j), static_cast<const float*>(dst->src[1]->data), out);
    }
    return;
  }
  thread_local std::vector<float> spill;  // whole panels of output, when out is not a multiple of 16
  spill.resize(4 * pad);
  for (int64_t r = n * ith / nth; r < end; r += 4) {
    const int m = static_cast<int>(std::min<int64_t>(4, end - r));
    const float* src[4];
    float* acc[4];
    for (int j = 0; j < m; ++j) src[j] = row(x, r + j), acc[j] = pad == out ? row(dst, r + j) : spill.data() + static_cast<size_t>(j) * pad;
    panel_mm(w.w.data(), pad / kPanel, in, src, m, acc);
    for (int j = 0; pad != out && j < m; ++j) std::memcpy(row(dst, r + j), acc[j], out * sizeof(float));
    for (int j = 0; dst->src[1] && j < m; ++j) add_bias(row(dst, r + j), static_cast<const float*>(dst->src[1]->data), out);
  }
}

// y = scale x / sqrt(mean (x - b)^2 + eps2) per row: BiasNorm (src1 = b) or RMS norm (no src1). As ggml ops this is a
// six-node chain that ends in a scalar division by a broadcast column.
struct Norm {
  float scale, eps2;
};
void norm_rows(ggml_tensor* dst, const ggml_tensor* x, const float* b, int ith, int nth, const Norm& p) {
  const int64_t d = x->ne[0], n = ggml_nrows(dst), end = n * (ith + 1) / nth;
  for (int64_t r = n * ith / nth; r < end; ++r) {
    const float* in = row(x, r);
    float* out = row(dst, r);
    const float g = p.scale / std::sqrt(sq_sum(in, b, static_cast<size_t>(d)) / static_cast<float>(d) + p.eps2);
    for (int64_t i = 0; i < d; ++i) out[i] = in[i] * g;
  }
}
void rms_norm_op(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void* p) {
  norm_rows(dst, x, nullptr, ith, nth, *static_cast<const Norm*>(p));
}
void bias_norm_op(ggml_tensor* dst, const ggml_tensor* x, const ggml_tensor* b, int ith, int nth, void* p) {
  norm_rows(dst, x, static_cast<const float*>(b->data), ith, nth, *static_cast<const Norm*>(p));
}

// The attention's weighted values, [width, t] from v [width, tk] and weights w [tk, t, heads]: per head, output frame i
// is the sum over j of w[j, i] v[:, j]. As a ggml matmul the inner dimension is tk, and unless that is a multiple of the
// vector width the CPU backend computes one dot product per output.
void values_op(ggml_tensor* dst, int ith, int nth, void* int8_model) {
  const ggml_tensor *v = dst->src[0], *w = dst->src[1];
  const int64_t t = w->ne[1], heads = w->ne[2];
  const size_t tk = static_cast<size_t>(w->ne[0]), d = static_cast<size_t>(v->ne[0] / heads), pad = panel_rows(d);
  thread_local std::vector<float> columns, spill;  // this head's values for panel_mm; whole panels of output
  spill.resize(4 * pad);
  int64_t head = -1;
#ifdef TA_NEON
  // the publisher's int8 product: weights in groups of 64 frames, the last group padded with zeros
  const size_t frames = (tk + 63) / 64 * 64;
  if (!kAccelerate && int8_model && t >= kIntegerAttention && tk >= static_cast<size_t>(kIntegerAttention) && QMat::usable(frames, 64, false)) {
    thread_local QMat values;  // this head's v transposed, [d, frames], as int8
    thread_local std::vector<float> dense, padded;
    padded.resize(8 * frames);
    for (int64_t r = heads * t * ith / nth, end = heads * t * (ith + 1) / nth; r < end;) {
      const int64_t h = r / t, i = r % t;
      const size_t at = static_cast<size_t>(h) * d;
      if (h != head) {
        head = h;
        dense.assign(d * frames, 0.f);
        for (size_t j = 0; j < tk; ++j) {
          const float* column = row(v, static_cast<int64_t>(j)) + at;
          for (size_t c = 0; c < d; ++c) dense[c * frames + j] = column[c];
        }
        qmat_from_floats(dense.data(), frames, d, frames, 64, values);
      }
      const int m = static_cast<int>(std::min<int64_t>({8, t - i, end - r}));
      const float* src[8];
      float* out[8];
      for (int j = 0; j < m; ++j) {
        float* weights = padded.data() + static_cast<size_t>(j) * frames;
        std::memcpy(weights, row(w, h * t + i + j), tk * sizeof(float));
        std::fill(weights + tk, weights + frames, 0.f);
        src[j] = weights;
        out[j] = row(dst, i + j) + at;
      }
      values.mm(src, m, out);
      r += m;
    }
    return;
  }
#endif
  for (int64_t r = heads * t * ith / nth, end = heads * t * (ith + 1) / nth; r < end;) {
    const int64_t h = r / t, i = r % t;
    const size_t at = static_cast<size_t>(h) * d;
    if (kAccelerate && t >= 16) {  // w v for this thread's rows of the head
      const int64_t rows = std::min(t - i, end - r);
      sgemm(false, rows, static_cast<int64_t>(d), static_cast<int64_t>(tk), row(w, h * t + i), static_cast<int64_t>(w->nb[1] / sizeof(float)),
            row(v, 0) + at, static_cast<int64_t>(v->nb[1] / sizeof(float)), row(dst, i) + at, static_cast<int64_t>(dst->nb[1] / sizeof(float)));
      r += rows;
      continue;
    }
    if (h != head) {
      head = h;
      panel_pack_columns(row(v, 0) + at, v->nb[1] / sizeof(float), d, tk, columns);
    }
    const int m = static_cast<int>(std::min<int64_t>({4, t - i, end - r}));
    const float* src[4];
    float* acc[4];
    for (int j = 0; j < m; ++j) {
      src[j] = row(w, h * t + i + j);
      acc[j] = pad == d ? row(dst, i + j) + at : spill.data() + static_cast<size_t>(j) * pad;
    }
    panel_mm(columns.data(), pad / kPanel, tk, src, m, acc);
    for (int j = 0; pad != d && j < m; ++j) std::memcpy(row(dst, i + j) + at, acc[j], d * sizeof(float));
    r += m;
  }
}

// Running sum (mean: running mean) over the rows of x [d, t], split over the channels. The graph's t x t triangle
// matmul costs O(d t^2) for this; a 35 s clip spent a tenth of its time in it.
template <bool kMean>
void running_op(ggml_tensor* dst, const ggml_tensor* x, int ith, int nth, void*) {
  const int64_t d = x->ne[0], from = d * ith / nth, n = d * (ith + 1) / nth - from, t = x->ne[1];
  thread_local std::vector<float> sum;
  sum.assign(static_cast<size_t>(n), 0.f);
  for (int64_t i = 0; i < t; ++i) {
    const float* in = row(x, i) + from;
    float* out = row(dst, i) + from;
    const float s = kMean ? 1.f / static_cast<float>(i + 1) : 1.f;
    for (int64_t c = 0; c < n; ++c) {
      sum[static_cast<size_t>(c)] += in[c];
      out[c] = sum[static_cast<size_t>(c)] * s;
    }
  }
}

// Depthwise convolution: x [C, H, T] with channels contiguous, w [C, KH, KT], zero padding (implied by the output
// shape) symmetric on H and T. ggml's CPU conv_2d_dw runs at about 1 GF/s on these shapes.
void depthwise_op(ggml_tensor* dst, int ith, int nth, void*) {
  const ggml_tensor *x = dst->src[0], *w = dst->src[1];
  const int64_t ch = x->ne[0], h = x->ne[1], t = x->ne[2], kh = w->ne[1], kt = w->ne[2];
  const int64_t oh = dst->ne[1], ot = dst->ne[2], ph = (oh - h + kh - 1) / 2, pt = (ot - t + kt - 1) / 2;
  const float *in = static_cast<const float*>(x->data), *kernel = static_cast<const float*>(w->data);
  std::vector<const float*> wp(static_cast<size_t>(kh * kt)), xp(wp.size());
  for (int64_t r = oh * ot * ith / nth; r < oh * ot * (ith + 1) / nth; ++r) {
    const int64_t i = r % oh, j = r / oh;
    int taps = 0;
    for (int64_t b = 0; b < kt; ++b) {
      for (int64_t a = 0; a < kh; ++a) {
        const int64_t y = i + a - ph, z = j + b - pt;
        if (y < 0 || y >= h || z < 0 || z >= t) continue;
        wp[static_cast<size_t>(taps)] = kernel + ch * (a + kh * b);
        xp[static_cast<size_t>(taps++)] = in + ch * (y + h * z);
      }
    }
    taps_sum(wp.data(), xp.data(), taps, static_cast<size_t>(ch), static_cast<float*>(dst->data) + ch * r);
  }
}

// ------------------------------------------------------------------------------------------------ graph

struct Graph {
  ggml_context* c;
  ggml_cgraph* g;
  const Weights& w;
  bool cpu;
  bool edges_on_card;  // CUDA and ROCm: a copy to the card costs more than the kernels that replace it
  std::vector<std::pair<ggml_tensor*, std::vector<float>>> in;
  std::vector<std::pair<ggml_tensor*, std::vector<float>*>> out;
  std::array<ConvOp, 3> conv_ops{};  // read while the graph runs, like norms
  std::deque<Norm> norms{};
  std::deque<Edges> edges{};
  std::vector<float>* half_workspace = nullptr;
  bool channel_pad = false;
  bool causal_pad = false;

  ggml_tensor* input(std::vector<float> v, int64_t a, int64_t b = 1, int64_t d = 1) {
    ggml_tensor* t = ggml_new_tensor_3d(c, GGML_TYPE_F32, a, b, d);
    ggml_set_input(t);
    if (static_cast<int64_t>(v.size()) != a * b * d) fail("graph input size");
    in.emplace_back(t, std::move(v));
    return t;
  }
  ggml_tensor* zeros(int64_t a, int64_t b) { return input(std::vector<float>(static_cast<size_t>(a * b), 0.f), a, b); }
  void output(ggml_tensor* t, std::vector<float>* dst) {
    ggml_set_output(t);
    ggml_build_forward_expand(g, t);
    out.emplace_back(t, dst);
  }

  ggml_tensor* weight(const std::string& name) const { return w.tensor(name); }
  // x [in, ...] through our own kernel: [out, ...].
  void* int8_model() const { return w.int4_model() ? const_cast<Weights*>(&w) : nullptr; }
  ggml_tensor* host_linear(ggml_tensor* x, const std::string& name, int64_t in, int64_t out, ggml_custom_op_t op, const void* m) {
    if (in != x->ne[0]) fail("bad shape of " + name + ".w");
    if (!ggml_is_contiguous(x)) x = ggml_cont(c, x);
    ggml_tensor* args[] = {x, w.has(name + ".b") ? weight(name + ".b") : nullptr};
    if (args[1] && ggml_nelements(args[1]) != out) fail("bad shape of " + name + ".b");  // the kernel adds `out` of them
    return ggml_custom_4d(c, GGML_TYPE_F32, out, x->ne[1], x->ne[2], x->ne[3], args, args[1] ? 2 : 1, op, GGML_N_TASKS_MAX,
                          const_cast<void*>(m));
  }
  ggml_tensor* linear(ggml_tensor* x, const std::string& name) {
#ifdef TA_NEON
    if (const QMat* q = w.qmat(name + ".w")) {  // CPU: int4 weights, int8 activations
      return host_linear(x, name, static_cast<int64_t>(q->width ? q->width : q->cols), static_cast<int64_t>(q->rows), qmat_op, q);
    }
#endif
    if (const Wide8* m8 = w.wide(name + ".w")) {  // CPU: int8 weights, 16-bit activations
      return host_linear(x, name, static_cast<int64_t>(m8->cols), static_cast<int64_t>(m8->rows), wide_op, m8);
    }
    if (const Weights::Panels* p = w.panels(name + ".w")) return host_linear(x, name, p->in, p->out, panel_op, p);
    ggml_tensor* m = weight(name + ".w");
    if (m->ne[0] != x->ne[0]) fail("bad shape of " + name + ".w: " + std::to_string(m->ne[0]) + " inputs for " + std::to_string(x->ne[0]));
    ggml_tensor* y = mm::mul_mat(c, m, x, cpu, false, true, half_workspace);
    return w.has(name + ".b") ? ggml_add(c, y, weight(name + ".b")) : y;
  }

  // Rows off..off+n of x's channels.
  ggml_tensor* channels(ggml_tensor* x, int64_t off, int64_t n) {
    return ggml_cont(c, ggml_view_2d(c, x, n, x->ne[1], x->nb[1], static_cast<size_t>(off) * sizeof(float)));
  }
  // Frames off..off+n of x.
  ggml_tensor* frames(ggml_tensor* x, int64_t off, int64_t n) {
    return ggml_cont(c, ggml_view_2d(c, x, x->ne[0], n, x->nb[1], static_cast<size_t>(off) * x->nb[1]));
  }

  ggml_tensor* swoosh(ggml_tensor* x, const Swoosh& f) {
    if (cpu) return ggml_map_custom1(c, x, swoosh_op, GGML_N_TASKS_MAX, const_cast<Swoosh*>(&f));
    ggml_tensor* y = ggml_softplus(c, ggml_scale_bias(c, x, f.b, -f.s));
    return ggml_add(c, ggml_scale(c, y, f.a), ggml_scale_bias(c, x, -0.08f, -f.c));
  }
  ggml_tensor* mul_tanh(ggml_tensor* a, ggml_tensor* b) {
    return cpu ? ggml_map_custom2(c, a, b, tanh_op, GGML_N_TASKS_MAX, nullptr) : ggml_mul(c, a, ggml_tanh(c, b));
  }
  ggml_tensor* mul_sigmoid(ggml_tensor* a, ggml_tensor* b) {
    return cpu ? ggml_map_custom2(c, a, b, sigmoid_op, GGML_N_TASKS_MAX, nullptr) : ggml_mul(c, a, ggml_sigmoid(c, b));
  }

  // x * scale / sqrt(mean x^2 + eps2), per frame.
  ggml_tensor* rms_norm(ggml_tensor* x, float scale, float eps2) {
    if (cpu) return ggml_map_custom1(c, x, rms_norm_op, GGML_N_TASKS_MAX, &norms.emplace_back(Norm{scale, eps2}));
    ggml_tensor* r = ggml_sqrt(c, ggml_scale_bias(c, ggml_mean(c, ggml_sqr(c, x)), 1.f, eps2));
    return ggml_scale(c, ggml_div(c, x, r), scale);
  }
  // exp(log_scale) x / rms(x - bias), per frame.
  ggml_tensor* bias_norm(ggml_tensor* x, const std::string& name) {
    if (cpu) {
      Norm& p = norms.emplace_back(Norm{std::exp(w.host(name + ".s")[0]), 0.f});
      return ggml_map_custom2(c, x, weight(name + ".b"), bias_norm_op, GGML_N_TASKS_MAX, &p);
    }
    ggml_tensor* r = ggml_sqrt(c, ggml_mean(c, ggml_sqr(c, ggml_sub(c, x, weight(name + ".b")))));
    return ggml_scale(c, ggml_div(c, x, r), std::exp(w.host(name + ".s")[0]));
  }

  // [d, heads, n] per-head channels from x's channels off.. : [d, n, heads].
  ggml_tensor* per_head(ggml_tensor* x, int64_t off, int64_t d, int64_t heads) {
    ggml_tensor* v = channels(x, off, d * heads);
    v = ggml_reshape_3d(c, v, d, heads, x->ne[1]);
    return ggml_cont(c, ggml_permute(c, v, 0, 2, 1, 3));
  }

  // Attention weights [tk, t, heads] from q [qd, t, heads], k [qd, tk, heads], the positions p [pd, t, heads] and their
  // projections proj [pd, np = tk + t - 1, heads], and an optional mask [tk, 1 or t].
  ggml_tensor* attention(ggml_tensor* q, ggml_tensor* k, ggml_tensor* p, ggml_tensor* proj, ggml_tensor* mask) {
    const int64_t t = q->ne[1], tk = k->ne[1], np = proj->ne[1], heads = q->ne[2];
    if (cpu) {
      ggml_tensor* args[] = {q, k, p, proj, mask};
      ggml_tensor* a = ggml_custom_4d(c, GGML_TYPE_F32, tk, t, heads, 1, args, mask ? 5 : 4, attention_op, GGML_N_TASKS_MAX, int8_model());
#ifdef TA_NEON
      return a;
#else
      return ggml_soft_max(c, a);
#endif
    }
    ggml_tensor* m = ggml_mul_mat(c, proj, p);  // [np, t, heads]
    // query i, key j takes the relative position t - 1 - i + j: row i of m, shifted
    ggml_tensor* shifted = ggml_view_3d(c, m, tk, t, heads, static_cast<size_t>(np - 1) * sizeof(float),
                                        static_cast<size_t>(t * np) * sizeof(float), static_cast<size_t>(t - 1) * sizeof(float));
    ggml_tensor* s = ggml_add(c, ggml_mul_mat(c, k, q), ggml_cont(c, shifted));
    if (mask) s = ggml_add(c, s, mask);
    return ggml_soft_max(c, s);
  }

  // Values v [d, heads, tk] weighted by w [tk, t, heads]: [d * heads, t].
  ggml_tensor* weighted(ggml_tensor* w_, ggml_tensor* v, int64_t d, int64_t heads) {
    const int64_t t = w_->ne[1], tk = w_->ne[0];
    if (cpu) {
      ggml_tensor* args[] = {v, w_};
      return ggml_custom_4d(c, GGML_TYPE_F32, d * heads, t, 1, 1, args, 2, values_op, GGML_N_TASKS_MAX, int8_model());
    }
    ggml_tensor* vt = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, v, d, heads, tk), 1, 2, 0, 3));  // [tk, d, heads]
    ggml_tensor* o = ggml_mul_mat(c, vt, w_);                                                          // [d, t, heads]
    o = ggml_cont(c, ggml_permute(c, o, 0, 2, 1, 3));
    return ggml_reshape_2d(c, o, d * heads, t);
  }

  // Depthwise convolution over time of x [d, n] with k [d, taps] (tap-major, as stored), `pad` zeros each side.
  ggml_tensor* depthwise(ggml_tensor* x, ggml_tensor* k, int pad) {
    const int64_t d = x->ne[0], n = x->ne[1], taps = k->ne[1];
    if (cpu) {
      ggml_tensor* in_ = ggml_reshape_3d(c, ggml_is_contiguous(x) ? x : ggml_cont(c, x), d, 1, n);
      return ggml_reshape_2d(c, dw_cpu(in_, ggml_reshape_3d(c, k, d, 1, taps), n + 2 * pad - taps + 1), d,
                             n + 2 * pad - taps + 1);
    }
    ggml_tensor* in_ = ggml_permute(c, ggml_reshape_4d(c, x, d, n, 1, 1), 2, 0, 1, 3);  // [n, 1, d], channels fastest
    ggml_tensor* kk = ggml_permute(c, ggml_reshape_4d(c, k, d, 1, taps, 1), 3, 2, 0, 1);  // [taps, 1, 1, d]
    ggml_tensor* r = ggml_conv_2d_dw_direct(c, kk, in_, 1, 1, pad, 0, 1, 1);
    const int64_t out_n = r->ne[0];
    return ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, r, 1, 2, 0, 3)), d, out_n);
  }

  ggml_tensor* dw_cpu(ggml_tensor* x, ggml_tensor* w, int64_t out_t) {
    if (w->type != GGML_TYPE_F32) w = ggml_cast(c, w, GGML_TYPE_F32);
    ggml_tensor* args[] = {x, w};
    return ggml_custom_4d(c, GGML_TYPE_F32, x->ne[0], x->ne[1], out_t, 1, args, 2, depthwise_op, GGML_N_TASKS_MAX, nullptr);
  }

  // Causal running sum or mean over time of x [d, t]; `triangle` is the t x t matrix of it, which a GPU multiplies by.
  ggml_tensor* running(ggml_tensor* x, ggml_tensor* triangle, bool mean) {
    if (cpu) return ggml_map_custom1(c, x, mean ? running_op<true> : running_op<false>, GGML_N_TASKS_MAX, nullptr);
    return ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, x)), triangle);
  }

  // ---------------------------------------------------------------------------------------------- front end

  // 3x3 convolution of x [freq, time, channels] giving [channels_out, freq', time'], then `act`.
  ggml_tensor* conv3(ggml_tensor* x, int i, int stride_t, int stride_f, int pad_f, const Swoosh& act) {
    const std::string name = "embed.conv" + std::to_string(i);
    ggml_tensor* k = weight(name + ".w");  // [3, 3, in, out]
    ggml_tensor* col = ggml_im2col(c, k, x, stride_f, stride_t, pad_f, 0, 1, 1, true, GGML_TYPE_F32);
    const int64_t taps = col->ne[0], fo = col->ne[1], to = col->ne[2];
    ggml_tensor* y = ggml_mul_mat(c, ggml_reshape_2d(c, k, taps, k->ne[3]), ggml_reshape_2d(c, col, taps, fo * to));
    y = swoosh(ggml_add(c, y, weight(name + ".b")), act);
    return ggml_reshape_3d(c, y, k->ne[3], fo, to);
  }
  ggml_tensor* as_image(ggml_tensor* y) {  // [channels, freq, time] -> [freq, time, channels]
    return ggml_cont(c, ggml_permute(c, y, 2, 0, 1, 3));
  }

  // conv3 as one CPU op over [channels, freq, time].
  ggml_tensor* conv3_cpu(ggml_tensor* x, int i, int stride_t, int stride_f, int pad_f, const Swoosh& act) {
    const std::string name = "embed.conv" + std::to_string(i);
    const Weights::Panels* k = w.panels(name + ".w");
    if (!k || x->ne[0] != k->in) fail("bad shape of " + name + ".w");
    conv_ops[static_cast<size_t>(i)] = {k, &act, stride_t, stride_f, pad_f};
    ggml_tensor* args[] = {x, weight(name + ".b")};
    return ggml_custom_4d(c, GGML_TYPE_F32, k->out, (x->ne[1] + 2 * pad_f - 3) / stride_f + 1, (x->ne[2] - 3) / stride_t + 1, 1,
                          args, 2, conv_op, GGML_N_TASKS_MAX, &conv_ops[static_cast<size_t>(i)]);
  }

  // feats [80, t] -> [128, 19, (t - 7) / 2]
  ggml_tensor* convs(ggml_tensor* feats, const Swoosh& act) {
    const int64_t t = feats->ne[1];
    if (cpu) {
      ggml_tensor* x = conv3_cpu(ggml_reshape_3d(c, feats, 1, kBins, t), 0, 1, 1, 1, act);
      return conv3_cpu(conv3_cpu(x, 1, 2, 2, 0, act), 2, 1, 2, 0, act);
    }
    ggml_tensor* x = conv3(ggml_reshape_3d(c, feats, kBins, t, 1), 0, 1, 1, 1, act);
    x = conv3(as_image(x), 1, 2, 2, 0, act);
    return conv3(as_image(x), 2, 1, 2, 0, act);
  }

  // ConvNeXt over rows [128, 19, t + 6] (3 frames of context each side) -> [d_out, t]. On the CPU in pieces of
  // kPiece frames, so that its 384-wide intermediates hold a piece, not the whole segment.
  ggml_tensor* convnext(ggml_tensor* rows, const Swoosh& act) {
    constexpr int64_t kPiece = 128;
    const int64_t t = rows->ne[2] - 6;
    if (!cpu || t <= kPiece) return convnext_piece(rows, act);
    ggml_tensor* out_ = nullptr;
    for (int64_t at = 0; at < t; at += kPiece) {
      ggml_tensor* piece = ggml_view_3d(c, rows, rows->ne[0], rows->ne[1], std::min(kPiece, t - at) + 6, rows->nb[1], rows->nb[2],
                                        static_cast<size_t>(at) * rows->nb[2]);
      ggml_tensor* y = convnext_piece(piece, act);
      out_ = out_ ? ggml_concat(c, out_, y, 1) : y;
    }
    return out_;
  }
  ggml_tensor* convnext_piece(ggml_tensor* rows, const Swoosh& act) {
    const int64_t n = rows->ne[2], t = n - 6;
    ggml_tensor* y;
    if (cpu) {  // 7x7 over (band, time), padded on bands only
      y = dw_cpu(ggml_reshape_3d(c, rows, kChannels, kBands, n), ggml_reshape_3d(c, weight("embed.dw.w"), kChannels, 7, 7), t);
      y = ggml_reshape_2d(c, y, kChannels, kBands * t);
    } else {
      ggml_tensor* x = ggml_permute(c, ggml_reshape_4d(c, rows, kChannels, kBands, n, 1), 2, 0, 1, 3);  // [19, n, 128]
      ggml_tensor* k = ggml_permute(c, ggml_reshape_4d(c, weight("embed.dw.w"), kChannels, 1, 7, 7), 3, 2, 0, 1);
      y = ggml_conv_2d_dw_direct(c, k, x, 1, 1, 3, 0, 1, 1);  // [19, t, 128]
      y = ggml_reshape_2d(c, ggml_cont(c, ggml_permute(c, y, 1, 2, 0, 3)), kChannels, kBands * t);
    }
    y = ggml_add(c, y, weight("embed.dw.b"));
    y = linear(y, "embed.pw1");
#if (defined(__APPLE__) && TARGET_OS_OSX) || \
    (defined(__linux__) && defined(__aarch64__) && !defined(__ANDROID__))
#if defined(__APPLE__) && TARGET_OS_OSX
    const bool reuse_pw1 = cpu;
#else
    const bool reuse_pw1 = cpu && !w.cfg.zap && w.precision == "int4";
#endif
    if (reuse_pw1) {
      // The first pointwise result has no other reader, so the activation can reuse its storage.
      y = ggml_map_custom1_inplace(c, y, swoosh_op, GGML_N_TASKS_MAX, const_cast<Swoosh*>(&act));
    } else
#endif
    {
      y = swoosh(y, act);
    }
    y = linear(y, "embed.pw2");
    ggml_tensor* res = frames(ggml_reshape_2d(c, rows, kRow, n), 3, t);
    y = ggml_add(c, ggml_reshape_2d(c, y, kRow, t), res);
    return linear(y, "embed.out");
  }

  // ---------------------------------------------------------------------------------------------- Zipformer2

  struct Cache {  // inputs and the outputs that replace them
    LayerCache* state = nullptr;
  };

  // x[left.. ] with the cached columns in front; the last `keep` columns go back to `state`.
  ggml_tensor* with_cache(ggml_tensor* x, std::vector<float>* state, int64_t keep) {
    if (!state || keep == 0) return x;
    ggml_tensor* all = ggml_concat(c, input(*state, x->ne[0], keep), x, 1);
    output(frames(all, all->ne[1] - keep, keep), state);
    return all;
  }

  ggml_tensor* feed_forward(ggml_tensor* x, const std::string& name) {
    return linear(swoosh(linear(x, name + ".in"), kSwooshL), name + ".out");
  }

  ggml_tensor* conv_module(ggml_tensor* x, const std::string& name, int s, std::vector<float>* state) {
    const int64_t d = x->ne[0], t = x->ne[1], k = w.cfg.kernel[s], lp = k / 2;
    ggml_tensor* z = linear(x, name + ".in");
    ggml_tensor* gated = mul_sigmoid(channels(z, 0, d), channels(z, d, d));
    // causal part over the cache (zeros without one) and this input
    ggml_tensor* pad;
    if (causal_pad && !state && gated->type == GGML_TYPE_F32) {
      pad = ggml_pad_ext(c, gated, 0, 0, static_cast<int>(lp), 0, 0, 0, 0, 0);
    } else {
      std::vector<float> none(state ? 0 : static_cast<size_t>(d * lp), 0.f);
      pad = ggml_concat(c, input(state ? *state : none, d, lp), gated, 1);
    }
    if (state) output(frames(pad, t, lp), state);
    ggml_tensor* causal = ggml_add(c, depthwise(pad, weight(name + ".causal.w"), 0), weight(name + ".causal.b"));
    // chunkwise part: centred kernel inside this chunk, zero outside, edge scaled
    ggml_tensor* chunk = ggml_add(c, depthwise(gated, weight(name + ".chunk.w"), static_cast<int>(lp)), weight(name + ".chunk.b"));
    if (cpu) {
      const std::vector<float>& scale = w.host(name + ".scale");  // left then right edge, each k x d
      ggml_tensor* sum = ggml_map_custom2(c, causal, chunk, edge_op, GGML_N_TASKS_MAX, &edges.emplace_back(Edges{scale.data(), k}));
      return linear(swoosh(sum, kSwooshR), name + ".out");
    }
    if (edges_on_card && t >= 2 * k) {
      // x (1 + scale) on the first and last k frames, from the weight on the card: a d x t matrix per layer would be
      // built on the host and copied over on every run. Both edges come from one tensor, [d, k, left or right].
      ggml_tensor* edge = weight(name + ".scale");
      const auto columns = [&](ggml_tensor* a, int64_t from, int64_t n) {
        return ggml_view_2d(c, a, d, n, a->nb[1], static_cast<size_t>(from) * a->nb[1]);
      };
      ggml_tensor* left = ggml_mul(c, columns(chunk, 0, k), ggml_scale_bias(c, columns(edge, 0, k), 1.f, 1.f));
      ggml_tensor* right = ggml_mul(c, columns(chunk, t - k, k), ggml_scale_bias(c, columns(edge, k, k), 1.f, 1.f));
      if (t > 2 * k) left = ggml_concat(c, left, columns(chunk, k, t - 2 * k), 1);
      chunk = ggml_concat(c, left, right, 1);
    } else {
      const std::vector<float>& scale = w.host(name + ".scale");  // left then right edge, each k x d
      std::vector<float> factor(static_cast<size_t>(d * t), 1.f);
      for (int64_t i = 0; i < t; ++i) {
        const int64_t l = (t < k || i < k) ? i : -1, r = t < k ? k - t + i : (i >= t - k ? i - (t - k) : -1);
        for (int64_t j = 0; j < d; ++j) {
          if (l >= 0) factor[i * d + j] += scale[l * d + j];
          if (r >= 0) factor[i * d + j] += scale[(k + r) * d + j];
        }
      }
      chunk = ggml_mul(c, chunk, input(std::move(factor), d, t));
    }
    ggml_tensor* y = ggml_add(c, causal, chunk);
    return linear(swoosh(y, kSwooshR), name + ".out");
  }

  // One stack's layers over x [dim, t]. left: cached frames at this stack's rate (0 without state).
  ggml_tensor* layers(ggml_tensor* x, int s, int64_t left, const std::vector<bool>& masked, std::vector<LayerCache>* state) {
    const Config& cfg = w.cfg;
    const int64_t t = x->ne[1], tk = left + t, np = left + 2 * t - 1, pos_dim = cfg.pos_dim;
    const int64_t heads = cfg.heads[s], qd = cfg.qd[s], pd = cfg.pd[s], dim = cfg.dim[s];
    // encodings of the relative positions -(left + t - 1) ..= t - 1
    std::vector<float> pe(static_cast<size_t>(np * pos_dim));
    const float root = std::sqrt(static_cast<float>(pos_dim));
    for (int64_t i = 0; i < np; ++i) {
      const float v = static_cast<float>(i - (left + t - 1));
      const float xc = root * (v < 0 ? -1.f : 1.f) * (std::log(std::fabs(v) + root) - std::log(root));
      const float a = std::atan(xc / (static_cast<float>(pos_dim) / (2.f * 3.14159265f)));
      float* out_ = pe.data() + i * pos_dim;
      for (int64_t f = 0; f < pos_dim / 2; ++f) {
        out_[2 * f] = std::cos(a * static_cast<float>(f + 1));
        out_[2 * f + 1] = std::sin(a * static_cast<float>(f + 1));
      }
      out_[pos_dim - 1] = 1.f;
    }
    ggml_tensor* positions = input(std::move(pe), pos_dim, np);
    ggml_tensor* mask = nullptr;
    if (std::any_of(masked.begin(), masked.end(), [](bool m) { return m; })) {
      std::vector<float> v(static_cast<size_t>(tk), 0.f);
      for (size_t j = 0; j < masked.size(); ++j) v[j] = masked[j] ? -1e9f : 0.f;
      mask = input(std::move(v), tk);
    }
    for (int l = 0; l < cfg.layers[s]; ++l) {
      const std::string name = "enc." + std::to_string(s) + "." + std::to_string(l);
      LayerCache* st = state ? &(*state)[l] : nullptr;
      ggml_tensor* orig = x;
      // attention weights, shared by the layer's three attention uses
      ggml_tensor* y = linear(x, name + ".attnw.in");  // [2 heads qd + heads pd, t]
      ggml_tensor* q = per_head(y, 0, qd, heads);
      ggml_tensor* keys = with_cache(channels(y, heads * qd, heads * qd), st ? &st->key : nullptr, left);
      ggml_tensor* k = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, keys, qd, heads, tk), 0, 2, 1, 3));
      ggml_tensor* p = per_head(y, 2 * heads * qd, pd, heads);
      ggml_tensor* proj = linear(positions, name + ".attnw.pos");  // [heads pd, np]
      proj = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, proj, pd, heads, np), 0, 2, 1, 3));
      ggml_tensor* aw = attention(q, k, p, proj, mask);

      x = ggml_add(c, x, feed_forward(x, name + ".ff1"));
      {  // non-linear attention: the first head's weights over x2 * tanh(x1), gated by x3
        const int64_t hid = 3 * dim / 4;
        ggml_tensor* z = linear(x, name + ".nonlin.in");
        ggml_tensor* xs = mul_tanh(channels(z, hid, hid), channels(z, 0, hid));
        xs = with_cache(xs, st ? &st->nonlin : nullptr, left);
        ggml_tensor* head0 = ggml_view_2d(c, aw, tk, t, aw->nb[1], 0);
        if (!cpu) head0 = ggml_cont(c, head0);  // the CPU kernel reads rows through the view
        ggml_tensor* o = weighted(head0, xs, hid, 1);
        o = ggml_mul(c, o, channels(z, 2 * hid, hid));
        x = ggml_add(c, x, linear(o, name + ".nonlin.out"));
      }
      for (int i = 1; i <= 2; ++i) {
        const std::string n = std::to_string(i);
        ggml_tensor* v = linear(x, name + ".sa" + n + ".in");
        const int64_t width = v->ne[0];
        v = with_cache(v, st ? (i == 1 ? &st->val1 : &st->val2) : nullptr, left);
        x = ggml_add(c, x, linear(weighted(aw, v, width / heads, heads), name + ".sa" + n + ".out"));
        x = ggml_add(c, x, conv_module(x, name + ".conv" + n, s, st ? (i == 1 ? &st->conv1 : &st->conv2) : nullptr));
        x = ggml_add(c, x, feed_forward(x, name + ".ff" + std::to_string(i + 1)));
        if (i == 1) x = ggml_add(c, orig, ggml_mul(c, ggml_sub(c, x, orig), weight(name + ".mid")));
      }
      x = bias_norm(x, name + ".norm");
      x = ggml_add(c, orig, ggml_mul(c, ggml_sub(c, x, orig), weight(name + ".bypass")));
    }
    return x;
  }

  // Weighted sum of every `weights.size()` frames (softmax of `bias`), the last frame repeated.
  ggml_tensor* downsample(ggml_tensor* x, const std::vector<float>& bias) {
    const int64_t d = x->ne[0], t = x->ne[1], ds = static_cast<int64_t>(bias.size());
    const int64_t dt = (t + ds - 1) / ds, pad = dt * ds - t;
    if (pad > 0) {
      ggml_tensor* shape = ggml_new_tensor_2d(c, GGML_TYPE_F32, d, pad);
      x = ggml_concat(c, x, ggml_repeat(c, frames(x, t - 1, 1), shape), 1);
    }
    const float top = *std::max_element(bias.begin(), bias.end());
    float sum = 0;
    for (const float b : bias) sum += std::exp(b - top);
    ggml_tensor* y = nullptr;
    for (int64_t k = 0; k < ds; ++k) {
      ggml_tensor* part = ggml_cont(c, ggml_view_2d(c, x, d, dt, static_cast<size_t>(ds * d) * sizeof(float),
                                                    static_cast<size_t>(k * d) * sizeof(float)));
      part = ggml_scale(c, part, std::exp(bias[k] - top) / sum);
      y = y ? ggml_add(c, y, part) : part;
    }
    return y;
  }

  ggml_tensor* zipformer(ggml_tensor* x, EncoderState* state, const std::vector<bool>& masked_full) {
    const Config& cfg = w.cfg;
    std::vector<ggml_tensor*> outs;
    const int64_t t = x->ne[1];
    for (int s = 0; s < cfg.n_stacks; ++s) {
      const int64_t dim = cfg.dim[s], cd = x->ne[0], ds = cfg.ds[s];
      if (dim > cd) {
        if (channel_pad && x->type == GGML_TYPE_F32) {
          x = ggml_pad(c, x, static_cast<int>(dim - cd), 0, 0, 0);
        } else {
          x = ggml_concat(c, x, zeros(dim - cd, t), 0);
        }
      }
      if (dim < cd) x = channels(x, 0, dim);
      const int64_t left = state ? cfg.left / ds : 0;
      std::vector<bool> masked(static_cast<size_t>(left), false);
      for (int64_t j = 0; j < left && j * ds < static_cast<int64_t>(masked_full.size()); ++j) masked[j] = masked_full[j * ds];
      std::vector<LayerCache>* caches = state ? &state->stacks[s] : nullptr;
      if (ds == 1) {
        x = layers(x, s, left, masked, caches);
      } else {
        const std::string name = "enc." + std::to_string(s);
        ggml_tensor* y = layers(downsample(x, w.host(name + ".down")), s, left, masked, caches);
        const int64_t dt = y->ne[1];
        ggml_tensor* shape = ggml_new_tensor_3d(c, GGML_TYPE_F32, dim, ds, dt);
        ggml_tensor* up = ggml_repeat(c, ggml_reshape_3d(c, y, dim, 1, dt), shape);
        up = frames(ggml_reshape_2d(c, up, dim, ds * dt), 0, t);
        x = ggml_add(c, x, ggml_mul(c, ggml_sub(c, up, x), weight(name + ".combine")));
      }
      outs.push_back(x);
    }
    // the last stack's channels, then the extra channels of earlier, wider stacks
    ggml_tensor* full = outs.back();
    int64_t od = full->ne[0];
    for (int i = cfg.n_stacks - 2; i >= 0; --i) {
      if (cfg.dim[i] <= od) continue;
      full = ggml_concat(c, full, channels(outs[i], od, cfg.dim[i] - od), 0);
      od = cfg.dim[i];
    }
    return downsample(full, w.host("enc.down"));
  }

  // ---------------------------------------------------------------------------------------------- Zapformer

  // Triangular angular-frequency basis of the relative lags -(t-1) ..= t-1: [128, 2t - 1].
  static std::vector<float> basis(int64_t t) {
    constexpr int kFreqs = kBasis / 2;
    const double low = 0.001, lo = std::log(low), hi = std::log(1.0 + low), pi = 3.14159265358979323846;
    double freq[kFreqs] = {0}, wl[kFreqs], wr[kFreqs];
    for (int k = 1; k < kFreqs; ++k) freq[k] = pi * (std::exp(lo + (hi - lo) * k / (kFreqs - 1)) - low);
    for (int k = 0; k < kFreqs; ++k) {
      wl[k] = k == 0 ? freq[1] - freq[0] : freq[k] - freq[k - 1];
      wr[k] = k + 1 == kFreqs ? freq[kFreqs - 1] - freq[kFreqs - 2] : freq[k + 1] - freq[k];
    }
    std::vector<float> out_(static_cast<size_t>((2 * t - 1) * kBasis), 0.f);
    const int64_t zero = t - 1;
    for (int k = 0; k < kFreqs; ++k) out_[zero * kBasis + k] = 1.f;
    for (int64_t d = 1; d < t; ++d) {
      const double dt = static_cast<double>(d), t2 = dt * dt;
      for (int k = 0; k < kFreqs; ++k) {
        const double f = freq[k], sf = 0.5 * (wl[k] + wr[k]);
        const double ang = f * dt, ar = (f - wr[k]) * dt, al = (f + wl[k]) * dt;
        const float re = static_cast<float>(((std::cos(ang) - std::cos(ar)) / (wr[k] * t2) + (std::cos(ang) - std::cos(al)) / (wl[k] * t2)) / sf);
        const float im = static_cast<float>(((std::sin(ang) - std::sin(ar)) / (wr[k] * t2) + (std::sin(ang) - std::sin(al)) / (wl[k] * t2)) / sf);
        out_[(zero + d) * kBasis + k] = re;
        out_[(zero + d) * kBasis + kFreqs + k] = im;
        out_[(zero - d) * kBasis + k] = re;
        out_[(zero - d) * kBasis + kFreqs + k] = -im;
      }
    }
    return out_;
  }

  ggml_tensor* zapformer(ggml_tensor* x, int chunk, int left_frames) {
    const Config& cfg = w.cfg;
    const int64_t d0 = cfg.dim[0], tc = x->ne[1];
    const int ds_max = *std::max_element(cfg.ds.begin(), cfg.ds.end());
    const int64_t t_pad = (tc + ds_max - 1) / ds_max * ds_max;
    if (t_pad > tc) {
      ggml_tensor* shape = ggml_new_tensor_2d(c, GGML_TYPE_F32, d0, t_pad - tc);
      x = ggml_concat(c, x, ggml_repeat(c, frames(x, tc - 1, 1), shape), 1);
    }
    const int left_chunks = chunk > 0 ? left_frames / chunk : 0;
    for (int s = 0; s < cfg.n_stacks; ++s) {
      const std::string stack = "enc." + std::to_string(s);
      const int64_t ds = cfg.ds[s], dim = cfg.dim[s], t = t_pad / ds, full_dim = d0 * ds;
      const int64_t heads = cfg.heads[s], qd = cfg.qd[s], vd = cfg.vd[s], pd = cfg.pd[s], kernel = cfg.kernel[s];
      const int chunk_s = chunk >= ds ? chunk / static_cast<int>(ds) : 0;
      const std::vector<float>& residual = w.host(stack + ".residual");
      ggml_tensor* full = ggml_reshape_2d(c, x, full_dim, t);
      ggml_tensor* src = mm::mul_mat(c, weight(stack + ".proj.w"), full, cpu, false, true, half_workspace);
      ggml_tensor* bypass = ggml_scale(c, src, residual[0]);
      src = ggml_scale(c, src, w.host(stack + ".input_scale")[0]);

      ggml_tensor* lags = input(basis(t), kBasis, 2 * t - 1);
      // a GPU's lower triangles: ones (running sum) and 1 / (i + 1) (running mean)
      ggml_tensor *lower = nullptr, *lower_mean = nullptr;
      if (!cpu) {
        std::vector<float> ones(static_cast<size_t>(t * t), 0.f), means(static_cast<size_t>(t * t), 0.f);
        for (int64_t i = 0; i < t; ++i) {
          for (int64_t j = 0; j <= i; ++j) {
            ones[i * t + j] = 1.f;
            means[i * t + j] = 1.f / static_cast<float>(i + 1);
          }
        }
        lower = input(std::move(ones), t, t);
        lower_mean = input(std::move(means), t, t);
      }
      ggml_tensor* mask = nullptr;
      if (chunk_s > 0) {
        std::vector<float> m(static_cast<size_t>(t * t), 0.f);
        for (int64_t i = 0; i < t; ++i) {
          const int64_t tcx = i / chunk_s, lo = std::max<int64_t>(tcx - left_chunks, 0) * chunk_s;
          const int64_t hi = std::min((tcx + 1) * chunk_s, t);
          for (int64_t j = 0; j < t; ++j) m[i * t + j] = (j < lo || j >= hi) ? -1e9f : 0.f;
        }
        mask = input(std::move(m), t, t);
      }

      for (int l = 0; l < cfg.layers[s]; ++l) {
        const std::string name = stack + "." + std::to_string(l);
        ggml_tensor* orig = src;
        src = ggml_add(c, src, linear(ggml_silu(c, linear(src, name + ".ff1.in")), name + ".ff1.out"));
        {  // attention: keys, queries and positions from the layer's input, values from after the feed-forward
          const float eps = w.host(name + ".attn.norm.eps")[0];
          ggml_tensor* xq = rms_norm(orig, w.host(name + ".attn.norm.scale")[0], std::max(eps * eps, 1e-12f));
          ggml_tensor* qkp = linear(xq, name + ".attn.qkp");
          ggml_tensor* q = ggml_scale(c, per_head(qkp, 0, qd, heads), 1.f / std::sqrt(static_cast<float>(qd)));
          ggml_tensor* k = per_head(qkp, heads * qd, qd, heads);
          ggml_tensor* p = per_head(qkp, 2 * heads * qd, pd, heads);
          ggml_tensor* rel = ggml_mul_mat(c, weight(name + ".attn.rel.w"), lags);  // [heads pd, 2t - 1]
          rel = ggml_cont(c, ggml_permute(c, ggml_reshape_3d(c, rel, pd, heads, 2 * t - 1), 0, 2, 1, 3));
          ggml_tensor* aw = attention(q, k, p, rel, mask);
          ggml_tensor* vg = linear(src, name + ".attn.vg");
          const int64_t width = heads * vd;
          ggml_tensor* v = mul_sigmoid(channels(vg, 0, width), channels(vg, width, width));
          ggml_tensor* wm = ggml_mul(c, running(v, lower_mean, true), weight(name + ".attn.wm"));
          ggml_tensor* o = ggml_add(c, weighted(aw, v, vd, heads), wm);
          o = mul_sigmoid(o, channels(vg, 2 * width, width));
          src = ggml_add(c, src, linear(o, name + ".attn.out"));
        }
        if (kernel > 0) {
          ggml_tensor* xy = linear(ggml_scale(c, src, 3.f), name + ".conv.in");
          ggml_tensor* xp = channels(xy, 0, dim);
          ggml_tensor* padded = ggml_concat(c, zeros(dim, kernel - 1), xp, 1);
          ggml_tensor* h = ggml_add(c, depthwise(padded, weight(name + ".conv.dw.w"), 0),
                                    ggml_mul(c, running(xp, lower_mean, true), weight(name + ".conv.wm")));
          h = ggml_silu(c, mul_sigmoid(h, channels(xy, dim, dim)));
          src = ggml_add(c, src, linear(h, name + ".conv.out"));
          src = ggml_add(c, src, linear(ggml_silu(c, linear(src, name + ".ff2.in")), name + ".ff2.out"));
        }
        src = ggml_add(c, orig, ggml_scale(c, ggml_sub(c, src, orig), 0.25f));
        {  // causal sequence norm: x * (scale * sqrt(frames / running energy) + offset)
          const float scale = w.host(name + ".norm.scale")[0], offset = w.host(name + ".norm.offset")[0];
          const float rms = w.host(name + ".norm.ballast_rms")[0];
          const float ballast = 100.f * std::fabs(w.host(name + ".norm.ballast_frames")[0]);
          ggml_tensor* energy = ggml_mean(c, ggml_sqr(c, src));  // [1, t]
          ggml_tensor* run = running(energy, lower, false);                              // [1, t]
          run = ggml_scale_bias(c, run, 1.f, ballast * rms * rms + 1e-12f);
          std::vector<float> len(static_cast<size_t>(t));
          for (int64_t i = 0; i < t; ++i) len[i] = ballast + static_cast<float>(i + 1);
          ggml_tensor* mult = ggml_scale_bias(c, ggml_sqrt(c, ggml_div(c, input(std::move(len), 1, t), run)), scale, offset);
          src = ggml_mul(c, src, mult);
        }
        src = ggml_clamp(c, src, -5.f, 5.f);
        bypass = ggml_add(c, bypass, ggml_scale(c, src, residual[l + 1]));
      }
      ggml_tensor* delta = mm::mul_mat(c, weight(stack + ".proj_t.w"), bypass, cpu, false, true, half_workspace);  // [d0 ds, t]
      x = ggml_reshape_2d(c, ggml_add(c, full, delta), d0, t_pad);
    }
    const int64_t width = d0 * cfg.out_ds, t_out = (tc + cfg.out_ds - 1) / cfg.out_ds;
    ggml_tensor* y = frames(ggml_reshape_2d(c, x, width, t_pad / cfg.out_ds), 0, t_out);
    const float eps = w.host("enc.outnorm.eps")[0];
    return rms_norm(y, w.host("enc.outnorm.scale")[0], std::max(eps * eps, 1e-12f));
  }
};

}  // namespace

// ------------------------------------------------------------------------------------------------ weights

Weights::Weights(const std::string& path, ggml_backend_t backend) {
  // A constructor that throws (a truncated or bad file) runs no destructor: free what it had allocated by then.
  struct Release {
    Weights* weights;
    ~Release() {
      if (weights) weights->release();
    }
  } on_failure{this};
  Gguf f;
  const gguf_init_params params{true, &f.meta};
  f.g = gguf_init_from_file(path.c_str(), params);
  if (!f.g) fail("cannot read the model file " + path);
  if (f.str("general.architecture") != "tinyasr") fail("not a TinyASR model file: " + path);
  cfg.zap = f.str("tinyasr.encoder") == "zapformer";
  precision = f.str("tinyasr.precision");
  const auto num = [&](const char* k, uint32_t lo, uint32_t hi) {
    const uint32_t v = f.u32(std::string("tinyasr.") + k);
    if (v < lo || v > hi) fail(std::string("bad setting ") + k);
    return static_cast<int>(v);
  };
  cfg.n_stacks = num("n_stacks", 1, 16);
  cfg.left = num("left_context", 0, 1024);
  cfg.chunk = num("chunk", 1, 512);
  cfg.context = num("context", 1, 16);
  cfg.n_langs = num("n_langs", 1, 256);
  cfg.shared = num("shared", 0, 1 << 16);
  cfg.lang_size = num("lang_size", 0, 1 << 16);
  cfg.first_block_all = num("first_block_all", 0, 1);
  cfg.conv2_k = num("dec_conv2_k", 0, 16);
  cfg.pos_dim = num("pos_dim", 0, 1024);
  cfg.out_ds = num("output_downsampling_factor", 1, 16);
  const auto per_stack = [&](const char* k, int lo, int hi) {
    auto v = f.ints(std::string("tinyasr.") + k);
    if (static_cast<int>(v.size()) != cfg.n_stacks) fail(std::string("bad setting ") + k);
    for (const int x : v) {
      if (x < lo || x > hi) fail(std::string("bad setting ") + k);
    }
    return v;
  };
  cfg.dim = per_stack("encoder_dim", 4, 4096);
  cfg.layers = per_stack("num_encoder_layers", 1, 64);
  cfg.ds = per_stack("downsampling_factor", 1, 64);
  cfg.heads = per_stack("num_heads", 1, 64);
  cfg.qd = per_stack("query_head_dim", 1, 1024);
  cfg.vd = per_stack("value_head_dim", 0, 1024);
  cfg.pd = per_stack("pos_head_dim", 1, 1024);
  cfg.kernel = per_stack("cnn_module_kernel", 0, 255);
  pieces = f.strings("tinyasr.pieces");
  const auto codes = f.strings("tinyasr.lang"), stops = f.strings("tinyasr.lang_full_stop"),
             quotes = f.strings("tinyasr.lang_quotes"), own = f.strings("tinyasr.lang_own"),
             units = f.strings("tinyasr.lang_units"), ends = f.strings("tinyasr.lang_ends"), trim = f.strings("tinyasr.lang_trim");
  for (const auto* v : {&codes, &stops, &quotes, &own, &units, &ends, &trim}) {
    if (static_cast<int>(v->size()) != cfg.n_langs) fail("bad language table");
  }
  for (int i = 0; i < cfg.n_langs; ++i) {
    const auto opt = [](const std::string& s) { return s == "-" ? std::u32string() : from_utf8(s); };
    Lang l;
    l.code = codes[i];
    l.full_stop = from_utf8(stops[i]).substr(0, 1);
    l.quotes = opt(quotes[i]);
    l.own = opt(own[i]);
    l.units = units[i];
    l.ends = opt(ends[i]);
    l.trim = opt(trim[i]);
    langs.push_back(std::move(l));
  }
  vad_on = f.f32("tinyasr.vad_on");
  vad_off = f.f32("tinyasr.vad_off");

  // Every tensor's bytes, then the backend weights and the host copies.
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> file(open_file(path), std::fclose);
  if (!file) fail("cannot open " + path);
  const int64_t n = gguf_get_n_tensors(f.g);
  ctx_ = ggml_init({ggml_tensor_overhead() * static_cast<size_t>(n + 8), nullptr, true});
  // CPU: Q4_0 matmul weights go to ggml's CPU_REPACK buffer, whose GEMM reads 8 rows at once (2-3x faster).
  const ggml_backend_buffer_type_t repack = cpu_repack_type(backend);
  const bool on_cpu = ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_CPU;
  if (repack) repack_ctx_ = ggml_init({ggml_tensor_overhead() * static_cast<size_t>(n + 8), nullptr, true});
  std::set<std::string> names;
  for (int64_t i = 0; i < n; ++i) names.insert(gguf_get_tensor_name(f.g, i));
  // One tensor at a time: holding every tensor's bytes until the end made loading the peak of memory use.
  const auto read = [&](const std::string& name) {
    std::vector<uint8_t> bytes(ggml_nbytes(ggml_get_tensor(f.meta, name.c_str())));
    const int64_t i = gguf_find_tensor(f.g, name.c_str());
    seek(file.get(), gguf_get_data_offset(f.g) + gguf_get_tensor_offset(f.g, i));
    if (std::fread(bytes.data(), 1, bytes.size(), file.get()) != bytes.size()) fail("model file is truncated");
    return bytes;
  };
  const auto row_scales = [&](const std::string& name) {
    std::vector<float> scales;
    if (ggml_get_tensor(f.meta, name.c_str())->type != GGML_TYPE_I8) return scales;
    if (!names.count(name + ".scale")) fail("int8 weight without row scales");
    const std::vector<uint8_t> bytes = read(name + ".scale");
    scales.resize(bytes.size() / sizeof(float));
    std::memcpy(scales.data(), bytes.data(), scales.size() * sizeof(float));
    return scales;
  };
  std::vector<std::pair<std::string, ggml_tensor*>> uploads;  // backend tensors, filled once their buffers exist
#ifdef TA_X86
  // For an f32 model ggml's matrix product gives the same words 3-7% sooner than ours (AVX-512, per file). A quantised
  // model keeps ours for its float output layers: ggml's sums in another order, which changes words.
  const bool our_outputs = std::ranges::any_of(
      names, [&](const std::string& n) { return ggml_is_quantized(ggml_get_tensor(f.meta, n.c_str())->type); });
#else
  constexpr bool our_outputs = true;
#endif
#ifdef TA_NEON
  for (const std::string& name : names) int4_model_ = int4_model_ || ggml_get_tensor(f.meta, name.c_str())->type == GGML_TYPE_Q4_0;
#endif
  for (const std::string& name : names) {
    const ggml_tensor* t = ggml_get_tensor(f.meta, name.c_str());
    if (name.size() > 6 && name.ends_with(".scale") && names.count(name.substr(0, name.size() - 6))) {
      const ggml_tensor* owner = ggml_get_tensor(f.meta, name.substr(0, name.size() - 6).c_str());
      if (owner->type == GGML_TYPE_I8) continue;  // read with its weight
    }
    shapes_[name] = {t->ne[0], t->ne[1], t->ne[2], t->ne[3]};
    const bool host_side = host_only(name);
    // the decoder's and joiner's large matrices stay int8: a quarter of the bytes each step reads
    if (t->type == GGML_TYPE_I8 && ggml_n_dims(t) == 2 && host_side &&
        (name == "dec.emb" || name.starts_with("dec.lstm.") || name.starts_with("join."))) {
      Int8Matrix& m = int8_[name];
      const std::vector<uint8_t> bytes = read(name);
      m.q.assign(reinterpret_cast<const int8_t*>(bytes.data()), reinterpret_cast<const int8_t*>(bytes.data()) + bytes.size());
      m.scale = row_scales(name);
      if (m.scale.size() != static_cast<size_t>(t->ne[1])) fail("bad row scales of " + name);
      continue;
    }
    if (host_side || ggml_n_dims(t) == 1 || (name.ends_with(".scale") && t->type == GGML_TYPE_F32)) {
      const std::vector<float> scales = row_scales(name);
      host_[name] = to_f32(t, read(name), &scales);
    }
    if (host_side) continue;
    if (on_cpu && ggml_n_dims(t) == 4 && name.starts_with("embed.conv")) {  // [3, 3, in, out] for conv_op
      const std::vector<float> scales = row_scales(name);
      const std::vector<float> f = to_f32(t, read(name), &scales);
      Panels& k = panels_[name];
      k.in = static_cast<int>(t->ne[2]);
      k.out = static_cast<int>(t->ne[3]);
      if (t->ne[0] != 3 || t->ne[1] != 3) fail("bad shape of " + name);
      const size_t in = static_cast<size_t>(k.in), out = static_cast<size_t>(k.out);
      std::vector<float> rows(out * in * 9);  // weight (a, b, c) of output o moves to column c + in (a + 3 b)
      for (size_t o = 0; o < out; ++o) {
        for (size_t c = 0; c < in; ++c) {
          for (size_t tap = 0; tap < 9; ++tap) rows[o * in * 9 + tap * in + c] = f[tap + 9 * (c + in * o)];
        }
      }
      if (accelerated(out, in * 9)) {
        k.plain = true;
        k.w = std::move(rows);
        continue;
      }
#ifdef TA_NEON
      // int4 models only: these kernels sum in another order, and the last-bit differences are enough to change words
      // of the q4_k and q8_0 models, whose matrix products round their input to int8.
      if (int4_model_ && (out == 8 || out == 32)) {  // narrow: convolve directly
        k.direct = true;
        k.w.resize(9 * in * out);
        for (size_t o = 0; o < out; ++o) {
          for (size_t c = 0; c < in; ++c) {
            for (size_t tap = 0; tap < 9; ++tap) k.w[(tap * in + c) * out + o] = f[tap + 9 * (c + in * o)];
          }
        }
        continue;
      }
      // The converter wrote the publisher's int8 rows of this layer as float; the codes and scales come back exactly.
      std::vector<int8_t> q;
      std::vector<float> scale;
      if (int4_model_ && Wide8::usable(in * 9) && int8_rows(rows, out, in * 9, q, scale)) {
        k.wide = Wide8::pack(q.data(), scale.data(), out, in * 9);
        continue;
      }
#endif
      k.w = panel_pack(rows.data(), out, in * 9);
      continue;
    }
    // the encoder's float output layers are only ever linear layers: ours to multiply
    if (our_outputs && t->type == GGML_TYPE_F32 && on_cpu && ggml_n_dims(t) == 2 && name.ends_with(".out.w")) {
      const std::vector<float> scales;
      const std::vector<float> f = to_f32(t, read(name), &scales);
      const size_t in = static_cast<size_t>(t->ne[0]), out = static_cast<size_t>(t->ne[1]);
#ifdef TA_NEON
      if (int4_model_ && QMat::usable(64, 64, true)) {
        QMat q = int4_mat(f, out, in);
        if (q.rows) {
          qmat_[name] = std::move(q);
          continue;
        }
      }
#endif
      // After the int4 product: an int4 model keeps the publisher's, on Apple too.
      if (accelerated(out, in)) {
        panels_[name] = {f, static_cast<int>(in), static_cast<int>(out)};
        panels_[name].plain = true;
        continue;
      }
      panels_[name] = {panel_pack(f.data(), out, in), static_cast<int>(in), static_cast<int>(out)};
      continue;
    }
    if (t->type == GGML_TYPE_I8 && on_cpu && ggml_n_dims(t) == 2 && Wide8::usable(static_cast<size_t>(t->ne[0]))) {
      const std::vector<uint8_t> bytes = read(name);
      wide_[name] = Wide8::pack(reinterpret_cast<const int8_t*>(bytes.data()), row_scales(name).data(),
                                static_cast<size_t>(t->ne[1]), static_cast<size_t>(t->ne[0]));
      continue;
    }
#ifdef TA_NEON
    // int4 matrices used by linear layers: our SMMLA kernel with the publisher's int8 activations
    if (on_cpu && t->type == GGML_TYPE_Q4_0 && ggml_n_dims(t) == 2 && name.ends_with(".w") &&
        !name.ends_with(".proj.w") && !name.ends_with(".proj_t.w") && !name.ends_with(".rel.w") &&
        QMat::usable(static_cast<size_t>(t->ne[0]), 64, true)) {
      const std::vector<uint8_t> bytes = read(name);
      QMat q = q4_0_mat(bytes.data(), static_cast<size_t>(t->ne[1]), static_cast<size_t>(t->ne[0]));
      if (q.rows) {
        qmat_[name] = std::move(q);
        continue;
      }
    }
#endif
    ggml_tensor* d = nullptr;
    if (t->type == GGML_TYPE_I8) {  // the front end's matrices (embed.pw1, pw2, out): f32 on the backend
      d = ggml_new_tensor_2d(ctx_, GGML_TYPE_F32, t->ne[0], t->ne[1]);
    } else {
      const bool packed = repack && t->type == GGML_TYPE_Q4_0 && ggml_n_dims(t) == 2 && t->ne[1] % 8 == 0;
      d = ggml_new_tensor(packed ? repack_ctx_ : ctx_, t->type, ggml_n_dims(t), t->ne);
    }
    ggml_set_name(d, name.c_str());
    tensors_[name] = d;
    uploads.push_back({name, d});
  }
  buffer_ = ggml_backend_alloc_ctx_tensors(ctx_, backend);
  if (!buffer_) fail("out of memory for the weights");
  ggml_backend_buffer_set_usage(buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  if (repack_ctx_ && ggml_get_first_tensor(repack_ctx_)) {
    repack_buffer_ = ggml_backend_alloc_ctx_tensors_from_buft(repack_ctx_, repack);
    if (!repack_buffer_) fail("out of memory for the weights");
    ggml_backend_buffer_set_usage(repack_buffer_, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
  }
  for (const auto& [name, d] : uploads) {
    const ggml_tensor* t = ggml_get_tensor(f.meta, name.c_str());
    if (t->type == GGML_TYPE_I8) {
      const std::vector<float> scales = row_scales(name);
      const std::vector<float> wide = to_f32(t, read(name), &scales);
      ggml_backend_tensor_set(d, wide.data(), 0, wide.size() * sizeof(float));
    } else {
      const std::vector<uint8_t> bytes = read(name);
      ggml_backend_tensor_set(d, bytes.data(), 0, bytes.size());
    }
  }

  const auto need = [&](const std::string& name, size_t size) -> const std::vector<float>& {
    const auto& v = host(name);
    if (v.size() != size) fail("bad shape of " + name);
    return v;
  };
  const auto panels = [&](const std::string& name, size_t rows, size_t k) { return panel_pack(need(name, rows * k).data(), rows, k); };
  vad.basis = panels("vad.basis", 258, 256);
  constexpr int in_ch[4] = {129, 128, 64, 64}, out_ch[4] = {128, 64, 64, 128};
  for (int i = 0; i < 4; ++i) {
    vad.conv_w[i] = panels("vad.conv" + std::to_string(i) + ".w", out_ch[i], in_ch[i] * 3);
    vad.conv_b[i] = need("vad.conv" + std::to_string(i) + ".b", out_ch[i]);
  }
  vad.w_ih = panels("vad.ih", 512, 128);
  vad.w_hh = panels("vad.hh", 512, 128);
  vad.bias = need("vad.bias", 512);
  vad.out_w = need("vad.out.w", 128);
  vad.out_b = need("vad.out.b", 1)[0];
  on_failure.weights = nullptr;
}

Weights::~Weights() { release(); }

void Weights::release() {
  if (repack_buffer_) ggml_backend_buffer_free(repack_buffer_);
  if (repack_ctx_) ggml_free(repack_ctx_);
  if (buffer_) ggml_backend_buffer_free(buffer_);
  if (ctx_) ggml_free(ctx_);
}

ggml_tensor* Weights::tensor(const std::string& name) const {
  const auto it = tensors_.find(name);
  if (it == tensors_.end()) fail("model file lacks " + name);
  return it->second;
}

const Wide8* Weights::wide(const std::string& name) const {
  const auto it = wide_.find(name);
  return it == wide_.end() ? nullptr : &it->second;
}

#ifdef TA_NEON
const QMat* Weights::qmat(const std::string& name) const {
  const auto it = qmat_.find(name);
  return it == qmat_.end() ? nullptr : &it->second;
}
#endif

const Weights::Panels* Weights::panels(const std::string& name) const {
  const auto it = panels_.find(name);
  return it == panels_.end() ? nullptr : &it->second;
}

const std::vector<float>& Weights::host(const std::string& name) const {
  const auto it = host_.find(name);
  if (it == host_.end()) fail("model file lacks " + name);
  return it->second;
}

const Int8Matrix* Weights::int8(const std::string& name) const {
  const auto it = int8_.find(name);
  return it == int8_.end() ? nullptr : &it->second;
}

std::vector<int64_t> Weights::shape(const std::string& name) const {
  const auto it = shapes_.find(name);
  if (it == shapes_.end()) fail("model file lacks " + name);
  return it->second;
}

// ------------------------------------------------------------------------------------------------ encoder

Encoder::Encoder(const Weights& w, ggml_backend_t backend) : w_(w), backend_(backend) {
  alloc_ = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
  meta_size_ = ggml_tensor_overhead() * kNodes + ggml_graph_overhead_custom(kNodes, false);
  meta_.reset(new uint8_t[meta_size_]);  // not make_unique: that zeroes about 13 MiB per thread
  const Config& c = w.cfg;
  enc_dim_ = c.zap ? c.dim[0] * c.out_ds : *std::max_element(c.dim.begin(), c.dim.end());
}

Encoder::~Encoder() { ggml_gallocr_free(alloc_); }

EncoderState Encoder::start() const {
  EncoderState st;
  const Config& c = w_.cfg;
  if (c.zap) return st;
  st.embed.assign(3 * kRow, 0.f);
  for (int s = 0; s < c.n_stacks; ++s) {
    const size_t left = static_cast<size_t>(c.left / c.ds[s]);
    const std::string name = "enc." + std::to_string(s) + ".0.";
    LayerCache l;
    l.key.assign(left * c.heads[s] * c.qd[s], 0.f);
    l.nonlin.assign(left * (3 * c.dim[s] / 4), 0.f);
    // the matrix's output width is its ne1
    l.val1.assign(left * static_cast<size_t>(w_.shape(name + "sa1.in.w")[1]), 0.f);
    l.val2.assign(left * static_cast<size_t>(w_.shape(name + "sa2.in.w")[1]), 0.f);
    l.conv1.assign(static_cast<size_t>(c.kernel[s] / 2) * c.dim[s], 0.f);
    l.conv2 = l.conv1;
    st.stacks.emplace_back(static_cast<size_t>(c.layers[s]), l);
  }
  return st;
}

Encoded Encoder::run(const float* feats, int t, int lang, EncoderState* st, bool zap_chunked) {
  const Config& cfg = w_.cfg;
  if (lang < 0 || lang >= cfg.n_langs) fail("language out of range");
  const ggml_init_params params{meta_size_, meta_.get(), true};
  std::unique_ptr<ggml_context, void (*)(ggml_context*)> ctx(ggml_init(params), ggml_free);
  ggml_cgraph* graph = ggml_new_graph_custom(ctx.get(), kNodes, false);
  const bool cpu = on_cpu();
  // Not Metal: it shares memory with the CPU, and there these kernels cost more than building the factor.
  const std::string_view api = ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_)));
  Graph g{ctx.get(), graph, w_, cpu, api == "CUDA" || api == "ROCm", {}, {}};
  g.causal_pad = !cpu && api == "ROCm" && w_.precision == "int4" && !cfg.zap && !st;
#if defined(__APPLE__) && TARGET_OS_OSX
  if (cpu) g.half_workspace = &half_workspace_;
#if defined(__aarch64__)
  g.channel_pad = cpu && !cfg.zap && w_.precision == "int4";
#endif
#endif
  ggml_context* c = ctx.get();

  ggml_tensor* x = g.input(std::vector<float>(feats, feats + static_cast<size_t>(t) * kBins), kBins, t);
  const int64_t d0 = cfg.dim[0];
  const std::vector<float>& langs = w_.host("lang.enc");
  if (static_cast<int64_t>(langs.size()) < cfg.n_langs * d0) fail("bad shape of lang.enc");
  std::vector<float> lang_vec(langs.begin() + lang * d0, langs.begin() + (lang + 1) * d0);
  const bool stream = st && !cfg.zap;
  std::vector<bool> masked;

  const Swoosh& act = cfg.zap ? kSwash : kSwooshR;
  ggml_tensor* e = g.convs(x, act);  // [128, 19, tc]
  const int64_t tc = e->ne[2];
  ggml_tensor* rows;
  if (stream) {
    // 3 cached frames and the window's tc = chunk + 3: the chunk is followed by its 3 frames of right context
    ggml_tensor* cache = ggml_reshape_3d(c, g.input(st->embed, kRow, 3), kChannels, kBands, 3);
    rows = ggml_concat(c, cache, e, 2);
    const int64_t chunk = tc - 3;
    g.output(g.frames(ggml_reshape_2d(c, rows, kRow, tc + 3), chunk, 3), &st->embed);
    for (int64_t j = 0; j < cfg.left; ++j) masked.push_back(j + st->processed < cfg.left);
    st->processed += chunk;
  } else {
    ggml_tensor* none = ggml_reshape_3d(c, g.zeros(kRow, 3), kChannels, kBands, 3);
    rows = ggml_concat(c, ggml_concat(c, none, e, 2), none, 2);
  }
  ggml_tensor* y = g.convnext(rows, cfg.zap ? kSwash : kSwooshL);
  y = cfg.zap ? ggml_scale(c, y, 0.15f) : g.bias_norm(y, "embed.norm");
  y = ggml_add(c, y, g.input(std::move(lang_vec), d0));
  ggml_tensor* enc = cfg.zap ? g.zapformer(y, zap_chunked ? cfg.chunk : 0, zap_chunked ? cfg.left : 0)
                             : g.zipformer(y, st, masked);
  ggml_tensor* ep = g.linear(enc, "join.enc");

  Encoded out;
  out.t = static_cast<int>(enc->ne[1]);
  g.output(enc, &out.enc);
  g.output(ep, &out.ep);
  if (!ggml_gallocr_alloc_graph(alloc_, graph)) fail("out of memory for the encoder graph");
  for (auto& [tensor, data] : g.in) {
    ggml_backend_tensor_set(tensor, data.data(), 0, data.size() * sizeof(float));
    std::vector<float>().swap(data);  // the graph has its own copy now
  }
  if (launch(backend_, graph) != GGML_STATUS_SUCCESS) fail("the encoder graph failed");
  for (const auto& [tensor, dst] : g.out) {
    dst->resize(static_cast<size_t>(ggml_nelements(tensor)));
    ggml_backend_tensor_get(tensor, dst->data(), 0, ggml_nbytes(tensor));
  }
  return out;
}

Encoded Encoder::full(const float* feats, int t, int lang) {
  if (t < 16) return {};
  return run(feats, t, lang, nullptr, false);
}

Encoded Encoder::step(const float* feats, int lang, EncoderState& st, int64_t* frame0) {
  const Config& c = w_.cfg;
  const int win = window(), stride = 2 * c.chunk;
  if (!c.zap) {
    Encoded out = run(feats, win, lang, &st, false);
    *frame0 = st.chunks * c.chunk / 2;
    ++st.chunks;
    return out;
  }
  // Zapformer: a sliding window of about left context + chunk, encoded again with the chunk mask.
  const size_t max_frames = static_cast<size_t>(2 * (c.left + c.chunk) + 16);
  auto& zf = st.zap_feats;
  if (zf.empty()) {
    zf.assign(feats, feats + static_cast<size_t>(win) * kBins);
  } else {
    zf.insert(zf.end(), feats + static_cast<size_t>(win - stride) * kBins, feats + static_cast<size_t>(win) * kBins);
    if (zf.size() / kBins > max_frames) zf.erase(zf.begin(), zf.begin() + static_cast<std::ptrdiff_t>(zf.size() - max_frames * kBins));
  }
  Encoded all = run(zf.data(), static_cast<int>(zf.size() / kBins), lang, nullptr, true);
  const int out_step = std::max(c.chunk / 2, 1), take = std::min(out_step, all.t);
  *frame0 = st.chunks * out_step;
  ++st.chunks;
  Encoded out;
  out.t = take;
  const size_t je = all.ep.size() / std::max(all.t, 1);
  out.enc.assign(all.enc.end() - static_cast<std::ptrdiff_t>(take) * enc_dim_, all.enc.end());
  out.ep.assign(all.ep.end() - static_cast<std::ptrdiff_t>(take * je), all.ep.end());
  return out;
}

}  // namespace tinyasr
