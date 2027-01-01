#include "cpu_kernels.h"

#include <cmath>
#if defined(__APPLE__)
#include <Accelerate/Accelerate.h>
#endif
#include <cstring>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define POKKA_NEON 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define POKKA_AVX2 1
#endif

namespace mm_pokka::cpu {
namespace {

constexpr int kBlasFrames = 8;

// A vector of floats: 8 with AVX2, 4 with NEON. Only the operations the kernels below need.
#if POKKA_AVX2
using V = __m256;
constexpr int kV = 8;
inline V load(const float* p) { return _mm256_loadu_ps(p); }
inline V load(const uint16_t* p) { return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))); }
inline void store(float* p, V a) { _mm256_storeu_ps(p, a); }
inline V set1(float a) { return _mm256_set1_ps(a); }
inline V zero() { return _mm256_setzero_ps(); }
inline V add(V a, V b) { return _mm256_add_ps(a, b); }
inline V sub(V a, V b) { return _mm256_sub_ps(a, b); }
inline V mul(V a, V b) { return _mm256_mul_ps(a, b); }
inline V div(V a, V b) { return _mm256_div_ps(a, b); }
inline V fma(V a, V b, V c) { return _mm256_fmadd_ps(a, b, c); }
inline V vmin(V a, V b) { return _mm256_min_ps(a, b); }
inline V vmax(V a, V b) { return _mm256_max_ps(a, b); }
inline V vabs(V a) { return _mm256_andnot_ps(set1(-0.0f), a); }
inline V copy_sign(V magnitude, V sign) { return _mm256_or_ps(magnitude, _mm256_and_ps(set1(-0.0f), sign)); }
inline float hsum(V a) {
  __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
  s = _mm_add_ps(s, _mm_movehl_ps(s, s));
  return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
inline V pow2(V a, V& rounded) {  // 2^round(a)
  const __m256i n = _mm256_cvtps_epi32(a);
  rounded = _mm256_cvtepi32_ps(n);
  return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(n, 23), _mm256_set1_epi32(0x3f800000)));
}
// The vector forms on one value: MSVC has no scalar _cvtsh_ss and _cvtss_sh.
inline float half(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h))); }
inline void prefetch(const void* p) { _mm_prefetch(static_cast<const char*>(p), _MM_HINT_T0); }
inline float round_to_half(float a) {
  return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtps_ph(_mm_set_ss(a), _MM_FROUND_TO_NEAREST_INT)));
}
#elif POKKA_NEON
using V = float32x4_t;
constexpr int kV = 4;
inline V load(const float* p) { return vld1q_f32(p); }
inline V load(const uint16_t* p) { return vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p))); }
inline void store(float* p, V a) { vst1q_f32(p, a); }
inline V set1(float a) { return vdupq_n_f32(a); }
inline V zero() { return vdupq_n_f32(0.0f); }
inline V add(V a, V b) { return vaddq_f32(a, b); }
inline V sub(V a, V b) { return vsubq_f32(a, b); }
inline V mul(V a, V b) { return vmulq_f32(a, b); }
inline V div(V a, V b) { return vdivq_f32(a, b); }
inline V fma(V a, V b, V c) { return vfmaq_f32(c, a, b); }
inline V vmin(V a, V b) { return vminq_f32(a, b); }
inline V vmax(V a, V b) { return vmaxq_f32(a, b); }
inline V vabs(V a) { return vabsq_f32(a); }
inline V copy_sign(V magnitude, V sign) { return vbslq_f32(vdupq_n_u32(0x80000000u), sign, magnitude); }
inline float hsum(V a) { return vaddvq_f32(a); }
inline V pow2(V a, V& rounded) {
  const int32x4_t n = vcvtnq_s32_f32(a);
  rounded = vcvtq_f32_s32(n);
  return vreinterpretq_f32_s32(vaddq_s32(vshlq_n_s32(n, 23), vdupq_n_s32(0x3f800000)));
}
inline float half(uint16_t h) { return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(h))), 0); }
inline void prefetch(const void* p) { __builtin_prefetch(p); }
inline float round_to_half(float a) { return vgetq_lane_f32(vcvt_f32_f16(vcvt_f16_f32(vdupq_n_f32(a))), 0); }
#endif

#if POKKA_AVX2 || POKKA_NEON

inline V vexp(V x) {
  x = vmin(vmax(x, set1(-87.0f)), set1(87.0f));
  V n;
  const V scale = pow2(mul(x, set1(1.44269504088896341f)), n);
  const V r = fma(n, set1(2.12194440e-4f), fma(n, set1(-0.693359375f), x));
  V p = set1(1.0f / 5040.0f);
  p = fma(p, r, set1(1.0f / 720.0f));
  p = fma(p, r, set1(1.0f / 120.0f));
  p = fma(p, r, set1(1.0f / 24.0f));
  p = fma(p, r, set1(1.0f / 6.0f));
  p = fma(p, r, set1(0.5f));
  p = fma(p, r, set1(1.0f));
  p = fma(p, r, set1(1.0f));
  return mul(p, scale);
}

inline V vsigmoid(V x) { return div(set1(1.0f), add(set1(1.0f), vexp(sub(zero(), x)))); }
inline V vsilu(V x) { return mul(x, vsigmoid(x)); }
// x/2 (1 + erf(x / sqrt 2)), erf by Abramowitz and Stegun 7.1.26 (error below 1.5e-7).
inline V vgelu(V x) {
  const V z = mul(vabs(x), set1(0.70710678118654752f));
  const V t = div(set1(1.0f), fma(z, set1(0.3275911f), set1(1.0f)));
  V p = set1(1.061405429f);
  p = fma(p, t, set1(-1.453152027f));
  p = fma(p, t, set1(1.421413741f));
  p = fma(p, t, set1(-0.284496736f));
  p = fma(p, t, set1(0.254829592f));
  const V erf = sub(set1(1.0f), mul(mul(p, t), vexp(sub(zero(), mul(z, z)))));
  return mul(mul(set1(0.5f), x), add(set1(1.0f), copy_sign(erf, x)));
}

template <V (*F)(V)>
void map(float* x, int n) {
  int i = 0;
  for (; i + kV <= n; i += kV) store(x + i, F(load(x + i)));
  if (i < n) {
    float rest[kV] = {};
    std::memcpy(rest, x + i, (n - i) * sizeof(float));
    store(rest, F(load(rest)));
    std::memcpy(x + i, rest, (n - i) * sizeof(float));
  }
}

// NX rows of x against NW rows of weights, all dot products accumulated together: the weights stream past once
// and the multiply-adds, not the loads, bound the loop.
template <int NX, int NW, class T>
inline void dots(const uint8_t* w, std::size_t w_stride, const float* x, std::size_t x_stride, int n, float* y,
                 std::size_t y_stride) {
  V sum[NX][NW];
  for (int a = 0; a < NX; ++a)
    for (int b = 0; b < NW; ++b) sum[a][b] = zero();
  for (int i = 0; i < n; i += kV) {
    V row[NW];
    for (int b = 0; b < NW; ++b) row[b] = load(reinterpret_cast<const T*>(w + b * w_stride) + i);
    for (int a = 0; a < NX; ++a) {
      const V value = load(x + a * x_stride + i);
      for (int b = 0; b < NW; ++b) sum[a][b] = fma(value, row[b], sum[a][b]);
    }
  }
  for (int a = 0; a < NX; ++a)
    for (int b = 0; b < NW; ++b) y[a * y_stride + b] = hsum(sum[a][b]);
}

// Q8_0: 32 int8 values and a float16 scale per block, the activations quantized the same way.
template <int NW>
inline void dots_q8(const uint8_t* w, std::size_t w_stride, const int8_t* q, const float* q_scale, int n, float* y) {
  constexpr int kBlock = 32, kBytes = 34;
  V sum[NW];
  for (int b = 0; b < NW; ++b) sum[b] = zero();
  for (int block = 0; block < n / kBlock; ++block) {
#if POKKA_AVX2
    const __m256i x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q + block * kBlock));
    const __m256i ax = _mm256_sign_epi8(x, x);
#else
    const int8x16_t lo = vld1q_s8(q + block * kBlock), hi = vld1q_s8(q + block * kBlock + 16);
#endif
    for (int b = 0; b < NW; ++b) {
      const uint8_t* at = w + b * w_stride + block * kBytes;
      prefetch(at + NW * w_stride);  // the next call's row of this stream, which the hardware does not see coming
      uint16_t d;
      std::memcpy(&d, at, 2);
      const auto* values = reinterpret_cast<const int8_t*>(at + 2);
      const V scale = set1(half(d) * q_scale[block]);
#if POKKA_AVX2
      const __m256i sw = _mm256_sign_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(values)), x);
      const __m256i pairs = _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sw), _mm256_set1_epi16(1));
      sum[b] = fma(_mm256_cvtepi32_ps(pairs), scale, sum[b]);
#else
      const int8x16_t wl = vld1q_s8(values), wh = vld1q_s8(values + 16);
#if defined(__ARM_FEATURE_DOTPROD)
      const int32x4_t s = vdotq_s32(vdotq_s32(vdupq_n_s32(0), lo, wl), hi, wh);
#else
      int32x4_t s = vpaddlq_s16(vmull_s8(vget_low_s8(lo), vget_low_s8(wl)));
      s = vpadalq_s16(s, vmull_s8(vget_high_s8(lo), vget_high_s8(wl)));
      s = vpadalq_s16(s, vmull_s8(vget_low_s8(hi), vget_low_s8(wh)));
      s = vpadalq_s16(s, vmull_s8(vget_high_s8(hi), vget_high_s8(wh)));
#endif
      sum[b] = fma(vcvtq_f32_s32(s), scale, sum[b]);
#endif
    }
  }
  for (int b = 0; b < NW; ++b) y[b] = hsum(sum[b]);
}

template <class T>
void project_float(const Matrix& w, const float* x, std::size_t x_stride, int frames, float* y, std::size_t y_stride,
                   int first, int last) {
  const uint8_t* rows = w.data + first * w.stride;
  int t = 0;
  for (; t + 4 <= frames; t += 4) {
    int o = first;
    // Three rows of weights to four of x: the weights are read (and, in float16, converted) once for 12 multiply-adds.
    for (; o + 3 <= last; o += 3)
      dots<4, 3, T>(rows + (o - first) * w.stride, w.stride, x + t * x_stride, x_stride, w.in, y + t * y_stride + o, y_stride);
    for (; o < last; ++o)
      dots<4, 1, T>(rows + (o - first) * w.stride, w.stride, x + t * x_stride, x_stride, w.in, y + t * y_stride + o, y_stride);
  }
  for (; t < frames; ++t) {
    int o = first;
    for (; o + 8 <= last; o += 8)
      dots<1, 8, T>(w.data + o * w.stride, w.stride, x + t * x_stride, 0, w.in, y + t * y_stride + o, 0);
    for (; o < last; ++o) dots<1, 1, T>(w.data + o * w.stride, w.stride, x + t * x_stride, 0, w.in, y + t * y_stride + o, 0);
  }
}

void project(const Matrix& w, const float* x, std::size_t x_stride, int frames, const int8_t* q, const float* q_scale,
             float* y, std::size_t y_stride, int first, int last) {
#if defined(__APPLE__)
  // Many rows of float32 go to Accelerate, whose matrix unit is several times faster than NEON.
  if (w.type == Matrix::kF32 && frames >= kBlasFrames) {
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, frames, last - first, w.in, 1.0f, x, static_cast<int>(frames > 1 ? x_stride : w.in),
                reinterpret_cast<const float*>(w.data + first * w.stride), static_cast<int>(w.stride / sizeof(float)), 0.0f,
                y + first, static_cast<int>(frames > 1 ? y_stride : w.out));
    return;
  }
#endif
  if (w.type == Matrix::kF32) return project_float<float>(w, x, x_stride, frames, y, y_stride, first, last);
  if (w.type == Matrix::kF16) return project_float<uint16_t>(w, x, x_stride, frames, y, y_stride, first, last);
  int o = first;
  for (; o + 4 <= last; o += 4) dots_q8<4>(w.data + o * w.stride, w.stride, q, q_scale, w.in, y + o);
  for (; o < last; ++o) dots_q8<1>(w.data + o * w.stride, w.stride, q, q_scale, w.in, y + o);
}

// ggml's rounding (to nearest even, the scale's inverse taken first), so that a frame matches ggml's. All in vector
// registers: one lrint call per value costs 30 times this, and more where the C library does not inline it.
void quantize(const float* x, int n, int8_t* q, float* q_scale) {
  for (int block = 0; block < n / 32; ++block, x += 32, q += 32) {
#if POKKA_AVX2
    const V a = load(x), b = load(x + 8), c = load(x + 16), d = load(x + 24);
    const V high = vmax(vmax(vabs(a), vabs(b)), vmax(vabs(c), vabs(d)));
    __m128 top = _mm_max_ps(_mm256_castps256_ps128(high), _mm256_extractf128_ps(high, 1));
    top = _mm_max_ps(top, _mm_movehl_ps(top, top));
    const float peak = _mm_cvtss_f32(_mm_max_ss(top, _mm_movehdup_ps(top)));
#else
    const V a = load(x), b = load(x + 4), c = load(x + 8), d = load(x + 12);
    const V e = load(x + 16), f = load(x + 20), g = load(x + 24), h = load(x + 28);
    const float peak = vmaxvq_f32(vmax(vmax(vmax(vabs(a), vabs(b)), vmax(vabs(c), vabs(d))),
                                       vmax(vmax(vabs(e), vabs(f)), vmax(vabs(g), vabs(h)))));
#endif
    const float inverse = peak > 0.0f ? 127.0f / peak : 0.0f;
    q_scale[block] = peak > 0.0f ? round_to_half(1.0f / inverse) : 0.0f;  // ggml keeps the block scale in float16
    const V k = set1(inverse);
#if POKKA_AVX2
    const auto to_int = [&](V v) { return _mm256_cvtps_epi32(mul(v, k)); };
    const __m256i bytes = _mm256_packs_epi16(_mm256_packs_epi32(to_int(a), to_int(b)), _mm256_packs_epi32(to_int(c), to_int(d)));
    // The packs work within each half of a register; this puts the 32 bytes back in order.
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(q),
                        _mm256_permutevar8x32_epi32(bytes, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7)));
#else
    const auto to_short = [&](V low, V top) {
      return vcombine_s16(vqmovn_s32(vcvtnq_s32_f32(mul(low, k))), vqmovn_s32(vcvtnq_s32_f32(mul(top, k))));
    };
    vst1q_s8(q, vcombine_s8(vqmovn_s16(to_short(a, b)), vqmovn_s16(to_short(c, d))));
    vst1q_s8(q + 16, vcombine_s8(vqmovn_s16(to_short(e, f)), vqmovn_s16(to_short(g, h))));
#endif
  }
}

// RMS norm (centre false) or layer norm (centre true), then scale and bias.
void norm(const float* x, const float* scale, const float* bias, float* y, int n, bool centre) {
  float mean = 0.0f;
  if (centre) {
    V sum = zero();
    for (int i = 0; i < n; i += kV) sum = add(sum, load(x + i));
    mean = hsum(sum) / n;
  }
  const V m = set1(mean);
  V squares = zero();
  for (int i = 0; i < n; i += kV) {
    const V d = sub(load(x + i), m);
    squares = fma(d, d, squares);
  }
  const V inverse = set1(1.0f / std::sqrt(hsum(squares) / n + 1.0e-6f));
  for (int i = 0; i < n; i += kV) {
    V v = mul(mul(sub(load(x + i), m), inverse), load(scale + i));
    if (bias) v = add(v, load(bias + i));
    store(y + i, v);
  }
}

void attend(const float* query, const float* keys, const float* values, int rows, std::size_t stride, float* out) {
  constexpr int kHead = 64, kBlock = 32;
  V q[kHead / kV], sum[kHead / kV];
  for (int j = 0; j < kHead / kV; ++j) {
    q[j] = load(query + j * kV);
    sum[j] = zero();
  }
  // One pass with a running maximum: the sums are rescaled when a later block holds a larger score.
  float scores[kBlock], highest = -INFINITY, total = 0.0f;
  for (int start = 0; start < rows; start += kBlock) {
    const int count = rows - start < kBlock ? rows - start : kBlock;
    float peak = -INFINITY;
    for (int r = 0; r < count; ++r) {
      const float* k = keys + (start + r) * stride;
      V dot = zero();
      for (int j = 0; j < kHead / kV; ++j) dot = fma(q[j], load(k + j * kV), dot);
      scores[r] = hsum(dot) * 0.125f;
      peak = std::fmax(peak, scores[r]);
    }
    for (int r = count; r < kBlock; ++r) scores[r] = -87.0f;
    if (peak > highest) {
      const float rescale = std::exp(highest - peak);
      total *= rescale;
      for (auto& s : sum) s = mul(s, set1(rescale));
      highest = peak;
    }
    for (int r = 0; r < kBlock; r += kV) store(scores + r, vexp(sub(load(scores + r), set1(highest))));
    for (int r = 0; r < count; ++r) {
      total += scores[r];
      const V p = set1(scores[r]);
      const float* v = values + (start + r) * stride;
      for (int j = 0; j < kHead / kV; ++j) sum[j] = fma(p, load(v + j * kV), sum[j]);
    }
  }
  const V inverse = set1(1.0f / total);
  for (int j = 0; j < kHead / kV; ++j) store(out + j * kV, mul(sum[j], inverse));
}

#endif

}  // namespace

const Kernels* kernels() {
#if POKKA_AVX2 || POKKA_NEON
  #if defined(__APPLE__)
  constexpr int blas = kBlasFrames;
#else
  constexpr int blas = 0;
#endif
  static const Kernels table{blas, project, quantize, norm, map<vsilu>, map<vgelu>, map<vsigmoid>, attend};
  return &table;
#else
  return nullptr;
#endif
}

}  // namespace mm_pokka::cpu
