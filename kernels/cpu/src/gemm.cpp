// Multimodal.cpp CPU GEMM driver: packing, blocking, threading and ISA dispatch (portable TU).
//
// Blocking (BLIS order): task = (MC rows) x (NC cols); inside, for each KC block of the reduction:
// pack A[MC x KC] into 6-row micro-panels (L2), then for every 16-col B micro-panel (KC x 16, L1)
// run the 6x16 microkernel over all A micro-panels. Partial sums are stored to C between KC blocks
// and re-loaded, which keeps one unbroken fp32 FMA chain per output (bit-exact vs gemm_ref).
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#if defined(_MSC_VER)
#include <malloc.h>
#endif

#include "epilogue.h"
#include "vc/cpu/kernels.h"

namespace vc::cpu {

void AlignedFree::operator()(float* p) const {
#if defined(_MSC_VER)
  _aligned_free(p);
#else
  std::free(p);
#endif
}

FloatBuf alloc_floats(size_t n) {
  const size_t bytes = std::max<size_t>(64, detail::round_up(int64_t(n * sizeof(float)), 64));
#if defined(_MSC_VER)
  void* p = _aligned_malloc(bytes, 64);
#elif defined(__ANDROID__) && __ANDROID_API__ < 28
  // bionic has aligned_alloc only from API 28; the android-arm64 preset targets API 24 (as tts08's fp16_store.cpp).
  void* p = nullptr;
  if (posix_memalign(&p, 64, bytes) != 0) p = nullptr;
#else
  void* p = std::aligned_alloc(64, bytes);
#endif
  if (!p) throw std::bad_alloc();
  std::memset(p, 0, bytes);
  return FloatBuf(static_cast<float*>(p));
}

namespace {
constexpr int kMR = 6, kNR = 16;
// Reduction block: the whole K up to 1024 (Zen 2 screens: KC 128/256/384/512/768 on m148 n4096
// k1024 -> 99.7/110.6/112.5/114.2/114.6 GFLOP/s; on m148 n1024 k4096 KC 512 -> 1024: 10.73 -> 10.39 ms).
inline int pick_kc(int K) { return K <= 1024 ? K : 1024; }

struct ThreadScratch {
  FloatBuf buf;
  size_t cap = 0;
  float* get(size_t n) {
    if (n > cap) { buf = alloc_floats(n); cap = n; }
    return buf.get();
  }
};
thread_local ThreadScratch tl_a_pack;
}  // namespace

PackedB pack_b_nr(const float* B, int K, int N, int64_t ldb, bool b_is_nk, int nr) {
  PackedB p;
  p.K = K;
  p.N = N;
  p.nr = nr;
  p.n_pad = int(detail::round_up(N, nr));
  p.data = alloc_floats(size_t(p.n_pad) * K);
  for (int pn = 0; pn < p.n_pad / nr; ++pn) {
    float* dst = p.data.get() + size_t(pn) * K * nr;
    for (int k = 0; k < K; ++k)
      for (int j = 0; j < nr; ++j) {
        const int n = pn * nr + j;
        dst[size_t(k) * nr + j] = n < N ? (b_is_nk ? B[int64_t(n) * ldb + k] : B[int64_t(k) * ldb + n]) : 0.0f;
      }
  }
  return p;
}

PackedB pack_b(const float* B, int K, int N, int64_t ldb, bool b_is_nk, Isa isa) {
  static const int env_nr = std::getenv("MM_GEMM_NR") ? std::atoi(std::getenv("MM_GEMM_NR")) : 0;
  int nr = isa == Isa::kNeon ? 12 : kNR;
  if (env_nr == 12 || env_nr == 16) nr = env_nr;
  return pack_b_nr(B, K, N, ldb, b_is_nk, nr);
}

namespace detail {

void gemm_tile_scalar(const float* ap, const float* bp, int kc, float* c, int64_t ldc, int mr, int nr,
                      bool accumulate, const Epilogue* ep, const float* bias, bool row_bias, int64_t res_off) {
  Epilogue e2;
  if (ep) { e2 = *ep; e2.bias = bias; }
  for (int r = 0; r < mr; ++r)
    for (int j = 0; j < nr; ++j) {
      float acc = accumulate ? c[r * ldc + j] : 0.0f;
      for (int k = 0; k < kc; ++k) acc = std::fma(ap[k * kMR + r], bp[k * kNR + j], acc);
      if (ep) acc = apply_epilogue(acc, e2, row_bias ? r : j, ep->residual ? ep->residual + res_off + r * ep->ld_residual + j : nullptr);
      c[r * ldc + j] = acc;
    }
}

}  // namespace detail


namespace {
// GEMM on 12-wide B panels with the 8x12 tile (NEON; a portable twin elsewhere). Driver adopted from lane
// indic-phone (kernels/arm/indic/gemm12.cpp): A packed ONCE per call into [panel][K][8] (in parallel), then
// tasks = N chunks x M blocks claimed dynamically, sized for >= 3 tasks per thread so fast and slow phone
// cores finish together. KC blocking stores exact partial sums: bit-identical to gemm_ref.
thread_local ThreadScratch tl_a_pack12;
void gemm_nr12(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const Epilogue& ep,
               ThreadPool* pool) {
  constexpr int MR = 8, NR = 12;
  const int K = B.K, N = B.N;
  const int threads = pool ? pool->size() : 1;
  static const int env_kc = std::getenv("MM_GEMM12_KC") ? std::atoi(std::getenv("MM_GEMM12_KC")) : 0;
  static const int env_order = std::getenv("MM_GEMM12_ORDER") ? std::atoi(std::getenv("MM_GEMM12_ORDER")) : 0;
  static const int env_tpt = std::getenv("MM_GEMM12_TPT") ? std::atoi(std::getenv("MM_GEMM12_TPT")) : 0;
  // >= 8 tasks per lane when threaded (S25 + A36 screens at 8 threads: 7-17% / up to 1.4x faster than 3 per lane on
  // unequal cores; neutral at 2 threads).
  const int tpt = env_tpt > 0 ? env_tpt : (threads > 1 ? 8 : 3);
  int KC = std::min(env_kc > 0 ? env_kc : 512, K);
  const int m_pan = (M + MR - 1) / MR;
  const int MC = int(std::max<int64_t>(MR, detail::round_up(std::min(256, m_pan * MR), MR)));
  const int n_mt = (m_pan * MR + MC - 1) / MC;
  const int64_t want = std::max<int64_t>(1, (int64_t(tpt) * threads + n_mt - 1) / n_mt);
  int NC = int(std::max<int64_t>(2 * NR, detail::round_up((N + want - 1) / want, NR)));
  const int n_nt = (N + NC - 1) / NC;
  float* ap = tl_a_pack12.get(size_t(m_pan) * K * MR);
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
  auto body = [&](int64_t task, int) {
    const int mt = int(task % n_mt), nt = int(task / n_mt);
    const int pm0 = mt * (MC / MR), pm1 = std::min(m_pan, pm0 + MC / MR);
    const int n0 = nt * NC, n1 = std::min(N, n0 + NC);
    for (int k0 = 0; k0 < K; k0 += KC) {
      const int kc = std::min(KC, K - k0);
      const bool last = k0 + kc == K;
      if (env_order == 1) {  // A-panel outer: one 8 x KC A slice (L1) across the task's B panels (screen knob)
        for (int pmi = pm0; pmi < pm1; ++pmi) {
          const int m = pmi * MR;
          const int mr = std::min(MR, M - m);
          if (mr <= 0) break;
          for (int pn = n0 / NR; pn * NR < n1; ++pn) {
            const float* bp = B.data.get() + size_t(pn) * K * NR + size_t(k0) * NR;
            const int nr = std::min(NR, n1 - pn * NR);
            const float* bias = ep.bias ? ep.bias + pn * NR : nullptr;
            const float* res = ep.residual ? ep.residual + int64_t(m) * ep.ld_residual + pn * NR : nullptr;
            detail::gemm_tile_neon_8x12(ap + size_t(pmi) * K * MR + size_t(k0) * MR, bp, kc, C + int64_t(m) * ldc + pn * NR,
                                        ldc, mr, nr, k0 > 0, last ? &ep : nullptr, bias, res, ep.ld_residual);
          }
        }
        continue;
      }
      for (int pn = n0 / NR; pn * NR < n1; ++pn) {
        const float* bp = B.data.get() + size_t(pn) * K * NR + size_t(k0) * NR;
        const int nr = std::min(NR, n1 - pn * NR);
        const float* bias = ep.bias ? ep.bias + pn * NR : nullptr;
        for (int pmi = pm0; pmi < pm1; ++pmi) {
          const int m = pmi * MR;
          const int mr = std::min(MR, M - m);
          if (mr <= 0) break;
          const float* res = ep.residual ? ep.residual + int64_t(m) * ep.ld_residual + pn * NR : nullptr;
          detail::gemm_tile_neon_8x12(ap + size_t(pmi) * K * MR + size_t(k0) * MR, bp, kc, C + int64_t(m) * ldc + pn * NR,
                                      ldc, mr, nr, k0 > 0, last ? &ep : nullptr, bias, res, ep.ld_residual);
        }
      }
    }
  };
  const int64_t tasks = int64_t(n_mt) * n_nt;
  if (pool) pool->parallel_for(tasks, body, 0, detail::sched_for_bytes(4.0 * (double(M) * (K + N) + double(K) * N)));
  else for (int64_t t = 0; t < tasks; ++t) body(t, 0);
}
}  // namespace

namespace {
// The 16-wide (6x16 tile) GEMM. Threads: `pool`, or (pool == nullptr) participant `rank` of `nrank` callers that bring
// their own threads, each running the tasks t = rank, rank + nrank, ... of the same grid (same tiles, same bits).
void gemm16(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const Epilogue& ep,
            ThreadPool* pool, Isa isa, int rank, int nrank) {
  const int K = B.K, N = B.N;
  auto tile = detail::gemm_tile_scalar;
#if defined(__x86_64__) || defined(_M_X64)
  if (isa == Isa::kAvx2Fma || isa == Isa::kAvx512) tile = detail::gemm_tile_avx2;
#elif defined(__aarch64__)
  if (isa == Isa::kNeon) tile = detail::gemm_tile_neon;
#endif
  const int threads = pool ? pool->size() : nrank;
  // Task grid: all rows in one M block when M <= 288 (the weights B then stream from memory once; the
  // A block MC x KC stays in L2); NC chosen for the best makespan over the threads (multiples of 16).
  int MC = int(std::min<int64_t>(detail::round_up(M, kMR), 288));
  static constexpr int kNcCands[] = {256, 192, 128, 96, 64, 48, 32, 16};
  int NC = threads > 1 ? detail::pick_block_makespan(N, (M + MC - 1) / MC, threads, kNcCands) : 256;
  // Loop order inside a task: 0 = B-panel outer (one KC x 16 B panel reused by every 6-row tile), 1 = A-slice outer
  // (one 6 x KC A slice in L1 reused across the task's NC/16 B panels). Zen 2 screens (3700X, 2 passes):
  // order 1 is 0.4-4.5% faster at 5 threads (small NC tasks) and 0.2-2% slower at 1 thread, so 1 when threaded.
  static const int env_order = std::getenv("MM_GEMM_ORDER") ? std::atoi(std::getenv("MM_GEMM_ORDER")) : -1;
  const int order = env_order >= 0 ? env_order : (threads > 1 ? 1 : 0);
  int g_kc = pick_kc(K);
  if (const char* e = std::getenv("MM_GEMM_KC")) g_kc = std::max(16, std::atoi(e));
  if (const char* e = std::getenv("MM_GEMM_MC")) MC = std::max(kMR, std::atoi(e) / kMR * kMR);
  if (const char* e = std::getenv("MM_GEMM_NC")) NC = std::max(kNR, std::atoi(e) / kNR * kNR);
  const int n_mt = (M + MC - 1) / MC, n_nt = (N + NC - 1) / NC;
#if defined(__x86_64__) || defined(_M_X64)
  const bool rows_direct = (isa == Isa::kAvx2Fma || isa == Isa::kAvx512) && !std::getenv("MM_GEMM_PACK_A");
#else
  const bool rows_direct = false;
#endif
  auto body = [&](int64_t task, int) {
    const int mt = int(task / n_nt), nt = int(task % n_nt);
    const int m0 = mt * MC, m1 = std::min(M, m0 + MC);
    const int n0 = nt * NC, n1 = std::min(N, n0 + NC);
    const int n_mp = (m1 - m0 + kMR - 1) / kMR;
    float* apack = rows_direct ? nullptr : tl_a_pack.get(size_t(n_mp) * g_kc * kMR);
    for (int k0 = 0; k0 < K; k0 += g_kc) {
      const int kc = std::min(g_kc, K - k0);
      const bool last = k0 + kc == K;
      if (!rows_direct) {
        // Pack A rows [m0, m1) x cols [k0, k0+kc) as [panel][k][6], zero rows past M.
        for (int ip = 0; ip < n_mp; ++ip) {
          float* dst = apack + size_t(ip) * g_kc * kMR;
          for (int r = 0; r < kMR; ++r) {
            const int m = m0 + ip * kMR + r;
            if (m < m1) {
              const float* src = A + int64_t(m) * lda + k0;
              for (int k = 0; k < kc; ++k) dst[k * kMR + r] = src[k];
            } else {
              for (int k = 0; k < kc; ++k) dst[k * kMR + r] = 0.0f;
            }
          }
        }
      }
      if (order == 1) {
        // A-slice-outer order (as MLAS): one 6-row A slice (6 x KC, L1) is reused across all B panels of the
        // task (NC x KC, L2); B panels stream from L2 instead of A rows from L3.
        for (int ip = 0; ip < n_mp; ++ip) {
          const int mrow = m0 + ip * kMR;
          const int mr = std::min(kMR, m1 - mrow);
          for (int pn = n0 / kNR; pn * kNR < n1; ++pn) {
            const float* bpanel = B.data.get() + size_t(pn) * K * kNR + size_t(k0) * kNR;
            const int nr = std::min(kNR, n1 - pn * kNR);
            const float* bias = ep.bias ? ep.bias + pn * kNR : nullptr;
            float* cp = C + int64_t(mrow) * ldc + pn * kNR;
            const int64_t ro = int64_t(mrow) * ep.ld_residual + pn * kNR;
#if defined(__x86_64__) || defined(_M_X64)
            if (rows_direct) {
              detail::gemm_tile_avx2_rows(A + int64_t(mrow) * lda + k0, lda, bpanel, kc, cp, ldc, mr, nr, k0 > 0,
                                          last ? &ep : nullptr, bias, false, ro);
              continue;
            }
#endif
            tile(apack + size_t(ip) * g_kc * kMR, bpanel, kc, cp, ldc, mr, nr, k0 > 0, last ? &ep : nullptr, bias, false, ro);
          }
        }
        continue;
      }
      for (int pn = n0 / kNR; pn * kNR < n1; ++pn) {
        const float* bpanel = B.data.get() + size_t(pn) * K * kNR + size_t(k0) * kNR;
        const int nr = std::min(kNR, n1 - pn * kNR);
        const float* bias = ep.bias ? ep.bias + pn * kNR : nullptr;
        for (int ip = 0; ip < n_mp; ++ip) {
          const int mrow = m0 + ip * kMR;
          const int mr = std::min(kMR, m1 - mrow);
          float* cp = C + int64_t(mrow) * ldc + pn * kNR;
          const int64_t ro = int64_t(mrow) * ep.ld_residual + pn * kNR;
#if defined(__x86_64__) || defined(_M_X64)
          if (rows_direct) {
            detail::gemm_tile_avx2_rows(A + int64_t(mrow) * lda + k0, lda, bpanel, kc, cp, ldc, mr, nr, k0 > 0,
                                        last ? &ep : nullptr, bias, false, ro);
            continue;
          }
#endif
          tile(apack + size_t(ip) * g_kc * kMR, bpanel, kc, cp, ldc, mr, nr, k0 > 0, last ? &ep : nullptr, bias, false, ro);
        }
      }
    }
  };
  if (pool) pool->parallel_for(int64_t(n_mt) * n_nt, body, 0, detail::sched_for_bytes(4.0 * (double(M) * (K + N) + double(K) * N)));
  else for (int64_t t = rank; t < int64_t(n_mt) * n_nt; t += nrank) body(t, 0);
}
}  // namespace

void gemm(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const Epilogue& ep,
          ThreadPool* pool, Isa isa) {
  if (M <= 0 || B.N <= 0) return;
  if (B.nr == 12) return gemm_nr12(A, lda, B, C, ldc, M, ep, pool);
  gemm16(A, lda, B, C, ldc, M, ep, pool, isa, 0, 1);
}

void gemm_rank(const float* A, int64_t lda, const PackedB& B, float* C, int64_t ldc, int M, const Epilogue& ep,
               int rank, int nrank, Isa isa) {
  if (M <= 0 || B.N <= 0 || rank >= nrank) return;
  if (B.nr != 16) std::abort();  // the 8x12 NEON grid has no rank split; pack with pack_b_nr(..., 16)
  gemm16(A, lda, B, C, ldc, M, ep, nullptr, isa, rank, nrank);
}

void gemm_ref(const float* A, int64_t lda, const float* B, int64_t ldb, float* C, int64_t ldc, int M, int N, int K,
              const Epilogue& ep) {
  for (int m = 0; m < M; ++m)
    for (int n = 0; n < N; ++n) {
      float acc = 0.0f;
      for (int k = 0; k < K; ++k) acc = std::fma(A[int64_t(m) * lda + k], B[int64_t(k) * ldb + n], acc);
      C[int64_t(m) * ldc + n] =
          detail::apply_epilogue(acc, ep, n, ep.residual ? ep.residual + int64_t(m) * ep.ld_residual + n : nullptr);
    }
}

}  // namespace vc::cpu
