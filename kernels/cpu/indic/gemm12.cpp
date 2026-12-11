#include "gemm12.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace indic_phone::k12 {
namespace {
constexpr int MR = 8, NR = 12;
inline int64_t rup(int64_t x, int64_t m) { return (x + m - 1) / m * m; }

inline float epi(float acc, const vc::cpu::Epilogue* ep, const float* bias, int j, const float* res) {
  if (bias) acc = acc + bias[j];
  if (res) acc = acc + *res;
  if (ep && ep->act == vc::cpu::Act::kRelu) acc = acc > 0.0f ? acc : 0.0f;
  else if (ep && ep->act == vc::cpu::Act::kLeakyRelu) acc = acc > 0.0f ? acc : acc * ep->slope;
  return acc;
}

// One tile: C[mr x nr] (+)= Apanel[kc][8] * Bpanel[kc][12]; epilogue only when ep != nullptr (last KC block).
void tile(const float* ap, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr, bool accumulate,
          const vc::cpu::Epilogue* ep, const float* bias, const float* res, int64_t ldr) {
#if defined(__aarch64__)
  float32x4_t acc[MR][3];
  if (accumulate && mr == MR && nr == NR) {
    for (int r = 0; r < MR; ++r)
      for (int v = 0; v < 3; ++v) acc[r][v] = vld1q_f32(c + r * ldc + 4 * v);
  } else if (accumulate) {
    for (int r = 0; r < MR; ++r)
      for (int v = 0; v < 3; ++v) {
        float t[4] = {0, 0, 0, 0};
        if (r < mr)
          for (int l = 0; l < 4; ++l)
            if (4 * v + l < nr) t[l] = c[r * ldc + 4 * v + l];
        acc[r][v] = vld1q_f32(t);
      }
  } else {
    for (int r = 0; r < MR; ++r)
      for (int v = 0; v < 3; ++v) acc[r][v] = vdupq_n_f32(0.0f);
  }
#pragma clang loop unroll_count(4)
  for (int k = 0; k < kc; ++k) {
    const float32x4_t a0 = vld1q_f32(ap), a1 = vld1q_f32(ap + 4);
    const float32x4_t b0 = vld1q_f32(bp), b1 = vld1q_f32(bp + 4), b2 = vld1q_f32(bp + 8);
#define K12_ROW(r, a, lane)                                  \
    acc[r][0] = vfmaq_laneq_f32(acc[r][0], b0, a, lane);     \
    acc[r][1] = vfmaq_laneq_f32(acc[r][1], b1, a, lane);     \
    acc[r][2] = vfmaq_laneq_f32(acc[r][2], b2, a, lane);
    K12_ROW(0, a0, 0) K12_ROW(1, a0, 1) K12_ROW(2, a0, 2) K12_ROW(3, a0, 3)
    K12_ROW(4, a1, 0) K12_ROW(5, a1, 1) K12_ROW(6, a1, 2) K12_ROW(7, a1, 3)
#undef K12_ROW
    ap += MR;
    bp += NR;
  }
  const bool vec_ok = !ep || ep->act != vc::cpu::Act::kLeakyRelu;
  const float32x4_t zero = vdupq_n_f32(0.0f);
  for (int r = 0; r < mr; ++r)
    for (int v = 0; v < 3; ++v) {
      const int valid = nr - 4 * v;
      if (valid <= 0) break;
      float* dst = c + r * ldc + 4 * v;
      const float* rr = (ep && res) ? res + r * ldr + 4 * v : nullptr;
      if (valid >= 4 && vec_ok) {
        float32x4_t a = acc[r][v];
        if (ep) {
          if (bias) a = vaddq_f32(a, vld1q_f32(bias + 4 * v));
          if (rr) a = vaddq_f32(a, vld1q_f32(rr));
          if (ep->act == vc::cpu::Act::kRelu) a = vbslq_f32(vcgtq_f32(a, zero), a, zero);
        }
        vst1q_f32(dst, a);
      } else {
        float t[4];
        vst1q_f32(t, acc[r][v]);
        for (int l = 0; l < 4 && l < valid; ++l) dst[l] = ep ? epi(t[l], ep, bias, 4 * v + l, rr ? rr + l : nullptr) : t[l];
      }
    }
#else
  for (int r = 0; r < mr; ++r)
    for (int j = 0; j < nr; ++j) {
      float acc = accumulate ? c[r * ldc + j] : 0.0f;
      for (int k = 0; k < kc; ++k) acc = std::fma(ap[k * MR + r], bp[k * NR + j], acc);
      c[r * ldc + j] = ep ? epi(acc, ep, bias, j, res ? res + r * ldr + j : nullptr) : acc;
    }
#endif
}

struct Scratch {
  vc::cpu::FloatBuf buf;
  size_t cap = 0;
  float* get(size_t n) {
    if (n > cap) { buf = vc::cpu::alloc_floats(n); cap = n; }
    return buf.get();
  }
};
thread_local Scratch g_apack;  // per calling thread (attention runs single-threaded GEMMs on several threads at once)
}  // namespace

PackedB pack_b(const float* B, int K, int N, int64_t ldb, bool b_is_nk, float scale) {
  PackedB p;
  p.K = K; p.N = N; p.n_pad = int(rup(N, NR));
  p.data = vc::cpu::alloc_floats(size_t(p.n_pad) * K);
  for (int pn = 0; pn < p.n_pad / NR; ++pn) {
    float* dst = p.data.get() + size_t(pn) * K * NR;
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < NR; ++j) {
        const int n = pn * NR + j;
        float v = n < N ? (b_is_nk ? B[int64_t(n) * ldb + k] : B[int64_t(k) * ldb + n]) : 0.0f;
        dst[size_t(k) * NR + j] = scale == 1.0f ? v : v * scale;
      }
  }
  return p;
}

void gemm(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const vc::cpu::Epilogue& ep,
          vc::platform::ThreadPool* pool, Tuning tn) {
  const int K = B.K, N = B.N;
  if (M <= 0 || N <= 0) return;
  const int threads = pool ? pool->size() : 1;
  static const int env_kc = std::getenv("VCN_KC") ? std::atoi(std::getenv("VCN_KC")) : 0;
  static const int env_nc = std::getenv("VCN_NC") ? std::atoi(std::getenv("VCN_NC")) : 0;
  static const int env_mc = std::getenv("VCN_MC") ? std::atoi(std::getenv("VCN_MC")) : 0;
  int KC = tn.kc ? tn.kc : env_kc ? env_kc : 512;
  KC = std::min(KC, K);
  const int m_pan = int((M + MR - 1) / MR);
  int MC = tn.mc ? tn.mc : env_mc ? env_mc : 256;
  MC = int(std::max<int64_t>(MR, rup(std::min(MC, m_pan * MR), MR)));
  const int n_mt = (m_pan * MR + MC - 1) / MC;
  int NC = tn.nc ? tn.nc : env_nc;
  if (!NC) {  // >= 3 tasks per thread for dynamic balance across unequal cores, but >= 2 panels per task
    const int64_t want = std::max<int64_t>(1, (3LL * threads + n_mt - 1) / n_mt);
    NC = int(std::max<int64_t>(2 * NR, rup((N + want - 1) / want, NR)));
  }
  NC = int(rup(NC, NR));
  const int n_nt = (N + NC - 1) / NC;
  // 1. pack A once: [panel][K][8], rows past M are zero
  float* ap = g_apack.get(size_t(m_pan) * K * MR);
  auto pack = [&](int64_t p, int) {
    float* dst = ap + size_t(p) * K * MR;
    for (int r = 0; r < MR; ++r) {
      const int64_t m = p * MR + r;
      if (m < M) {
        const float* src = A + m * lda;
        for (int k = 0; k < K; ++k) dst[size_t(k) * MR + r] = src[k];
      } else {
        for (int k = 0; k < K; ++k) dst[size_t(k) * MR + r] = 0.0f;
      }
    }
  };
  if (pool) pool->parallel_for(m_pan, pack);
  else for (int p = 0; p < m_pan; ++p) pack(p, 0);
  // 2. compute tasks
  auto body = [&](int64_t task, int) {
    const int mt = int(task % n_mt), nt = int(task / n_mt);
    const int pm0 = mt * (MC / MR), pm1 = std::min(m_pan, pm0 + MC / MR);
    const int n0 = nt * NC, n1 = std::min(N, n0 + NC);
    for (int k0 = 0; k0 < K; k0 += KC) {
      const int kc = std::min(KC, K - k0);
      const bool last = k0 + kc == K;
      for (int pn = n0 / NR; pn * NR < n1; ++pn) {
        const float* bp = B.ptr() + size_t(pn) * K * NR + size_t(k0) * NR;
        const int nr = std::min(NR, n1 - pn * NR);
        const float* bias = ep.bias ? ep.bias + pn * NR : nullptr;
        for (int pmi = pm0; pmi < pm1; ++pmi) {
          const int m = pmi * MR;
          const int mr = std::min(MR, M - m);
          if (mr <= 0) break;
          const float* res = ep.residual ? ep.residual + int64_t(m) * ep.ld_residual + pn * NR : nullptr;
          tile(ap + size_t(pmi) * K * MR + size_t(k0) * MR, bp, kc, C + int64_t(m) * ldc + pn * NR, ldc, mr, nr, k0 > 0,
               last ? &ep : nullptr, bias, res, ep.ld_residual);
        }
      }
    }
  };
  const int64_t tasks = int64_t(n_mt) * n_nt;
  if (pool) pool->parallel_for(tasks, body);
  else for (int64_t t = 0; t < tasks; ++t) body(t, 0);
}

}  // namespace indic_phone::k12
