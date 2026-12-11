// Comparator only: kt2n's large-row FFMA conv1d, copied from
// engines/tts2/src/render/hift/hift.cu:255-322 @ 9624ffa (conv1d_big_k, block tile 64 co x 128 t,
// 8 input channels per step, 8 co x 4 t per thread), with the epilogue reduced to bias (+ residual),
// exactly as conv_store does when add_before/y_act are unused. Pre-activation: none or Snake, via the same
// act() formula. This is a standalone reference for comparison with libvck.
#include <cuda_runtime.h>
#include <cstddef>

namespace {
enum Pre : int { PRE_NONE = 0, PRE_LEAKY = 1, PRE_ELU = 2, PRE_SNAKE = 3 };
constexpr int WK_MAX = 16;
struct ConvP {
  const float* x; int cin; int lin;
  float* y; int cout; int lout;
  const float* w;  // [cin][K][cout]
  const float* bias;
  int K, dil, pad;
  int pre; float slope; const float* alpha; const float* inv;
  const float* res;
};
__device__ __forceinline__ float act(int pre, float v, float slope, float a, float inv) {
  if (pre == PRE_LEAKY) return v > 0.f ? v : __fmul_rn(v, slope);
  if (pre == PRE_SNAKE) {
    const float s = sinf(__fmul_rn(v, a));
    return __fadd_rn(v, __fmul_rn(inv, __fmul_rn(s, s)));
  }
  return v;
}
__device__ __forceinline__ void conv_store(const ConvP& p, int b, int co, int t, float s) {
  float v = __fadd_rn(s, p.bias[co]);
  const size_t idx = ((size_t)b * p.cout + co) * p.lout + t;
  if (p.res) v = __fadd_rn(v, p.res[idx]);
  p.y[idx] = v;
}
constexpr int BG_CO = 64, BG_T = 128, BG_CI = 8;
constexpr int BG_XW = 128 + 50 + 2;
__global__ void __launch_bounds__(256) conv1d_big_k(ConvP p) {
  __shared__ float xs[BG_CI][BG_XW];
  __shared__ __align__(16) float ws[BG_CI][WK_MAX][BG_CO];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int t0 = blockIdx.x * BG_T, co0 = blockIdx.y * BG_CO, b = blockIdx.z;
  const int win = BG_T + (p.K - 1) * p.dil;
  float acc[8][4];
#pragma unroll
  for (int c = 0; c < 8; ++c)
#pragma unroll
    for (int r = 0; r < 4; ++r) acc[c][r] = 0.f;
  const size_t xb = (size_t)b * p.cin * p.lin;
  for (int c0 = 0; c0 < p.cin; c0 += BG_CI) {
    for (int i = threadIdx.x; i < BG_CI * win; i += blockDim.x) {
      const int cc = i / win, k = i % win;
      const int ci = c0 + cc;
      const int src = t0 - p.pad + k;
      float v = 0.f;
      if (src >= 0 && src < p.lin) {
        float a = 0.f, iv = 0.f;
        if (p.pre == PRE_SNAKE) { a = p.alpha[ci]; iv = p.inv[ci]; }
        v = act(p.pre, p.x[xb + (size_t)ci * p.lin + src], p.slope, a, iv);
      }
      xs[cc][k] = v;
    }
    const int nw = BG_CI * p.K * BG_CO;
    for (int i = threadIdx.x; i < nw; i += blockDim.x) {
      const int c = i % BG_CO, jk = i / BG_CO;
      const int j = jk % p.K, cc = jk / p.K;
      ws[cc][j][c] = (co0 + c < p.cout) ? p.w[((size_t)(c0 + cc) * p.K + j) * p.cout + co0 + c] : 0.f;
    }
    __syncthreads();
#pragma unroll 1
    for (int cc = 0; cc < BG_CI; ++cc) {
      for (int j = 0; j < p.K; ++j) {
        float xv[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) xv[r] = xs[cc][lane + 32 * r + j * p.dil];
        const float4 wa = *reinterpret_cast<const float4*>(&ws[cc][j][warp * 8]);
        const float4 wb = *reinterpret_cast<const float4*>(&ws[cc][j][warp * 8 + 4]);
        const float wv[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
        for (int c = 0; c < 8; ++c)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[c][r] = fmaf(wv[c], xv[r], acc[c][r]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int c = 0; c < 8; ++c) {
    const int co = co0 + warp * 8 + c;
    if (co >= p.cout) continue;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int t = t0 + lane + 32 * r;
      if (t < p.lout) conv_store(p, b, co, t, acc[c][r]);
    }
  }
}
}  // namespace

extern "C" {
// w_ckc: weights in kt2n layout [cin][K][cout]. Returns 0, or -1 when kt2n's own dispatcher would not
// use this kernel (cin % 8, K > 16, dil*(K-1) > 50).
int kt2n_conv1d_big(const float* x, int B, int cin, int lin, float* y, int cout, int lout, const float* w_ckc,
                    const float* bias, int K, int dil, int pad, int pre, const float* alpha, const float* inv,
                    const float* res, void* stream) {
  if (cin % BG_CI || K > WK_MAX || dil * (K - 1) > 50) return -1;
  ConvP p{x, cin, lin, y, cout, lout, w_ckc, bias, K, dil, pad, pre, 0.f, alpha, inv, res};
  const dim3 grid((lout + BG_T - 1) / BG_T, (cout + BG_CO - 1) / BG_CO, B);
  conv1d_big_k<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(p);
  return cudaGetLastError() == cudaSuccess ? 0 : -4;
}
}
