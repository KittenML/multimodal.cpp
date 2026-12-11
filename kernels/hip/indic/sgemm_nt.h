// FP32 SIMT GEMM for RDNA3 (gfx1100), "NT" layout: Y[M,N] = X[M,K] * W[N,K]^T (+ fused epilogue).
// Both operands are K-contiguous (activations row-major, weights in PyTorch [out, in] layout).
// Reduction order: every output element is owned by exactly one thread, which accumulates k = 0..K-1 in order with
// one FMA chain. The order does not depend on the tile configuration or on M, so results are bit-identical for any
// batch composition and any (BM, BN, TM, TN) choice: batch-invariant by construction.
// Requirements: K % BK == 0, N % BN == 0, 16-byte aligned rows (K % 4 == 0, ldy % 4 == 0). M is arbitrary.
// Split-K: gridDim.z = S splits, each over K consecutive columns starting at z*K of rows with stride ldk; split z
// writes a partial plane Y + z*M*ldy (EPI_NONE only). The consumer (res_ln) adds the S planes in order z = 0..S-1.
// The split structure depends only on the layer's K, so a fixed S per shape keeps the reduction order independent
// of M (batch-invariant), but it is a different (fixed) order than the unsplit kernel.
#pragma once
#include <hip/hip_runtime.h>

namespace vci {

enum Epi { EPI_NONE = 0, EPI_BIAS = 1, EPI_BIAS_SWISH = 2, EPI_BIAS_RELU = 3, EPI_BIAS_GLU = 4 };

// EPI_BIAS_GLU expects W rows interleaved (a0, g0, a1, g1, ...) and bias interleaved the same way; it writes
// Y[row][n/2] = (a + ba) * sigmoid(g + bg) with ldy = N/2 (fuses ConformerConvolution's GLU into pointwise_conv1).
template <int BM, int BN, int BK, int TM, int TN, int EPI>
__global__ __launch_bounds__((BM / TM) * (BN / TN)) void sgemm_nt(const float* __restrict__ X, const float* __restrict__ W,
                                                                   const float* __restrict__ bias, float* __restrict__ Y,
                                                                   int M, int N, int K, int ldy, int ldk) {
  constexpr int NT = (BM / TM) * (BN / TN);
  constexpr int TX = BN / TN;
  constexpr int A4 = BM * BK / 4, B4 = BN * BK / 4;            // float4 loads per tile
  constexpr int AL = (A4 + NT - 1) / NT, BL = (B4 + NT - 1) / NT;
  __shared__ float As[2][BK][BM + 4];
  __shared__ float Bs[2][BK][BN + 4];
  const int tid = threadIdx.x, tx = tid % TX, ty = tid / TX;
  const int bm = blockIdx.y * BM, bn = blockIdx.x * BN;
  X += (size_t)blockIdx.z * K;
  W += (size_t)blockIdx.z * K;
  Y += (size_t)blockIdx.z * M * ldy;
  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.f;
  float4 ra[AL], rb[BL];
  auto gload = [&](int k0) {
#pragma unroll
    for (int l = 0; l < AL; ++l) {
      const int idx = tid + l * NT;
      if (idx < A4) {
        const int r = idx / (BK / 4), c4 = idx % (BK / 4), row = bm + r;
        ra[l] = row < M ? *reinterpret_cast<const float4*>(X + (size_t)row * ldk + k0 + c4 * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#pragma unroll
    for (int l = 0; l < BL; ++l) {
      const int idx = tid + l * NT;
      if (idx < B4) {
        const int r = idx / (BK / 4), c4 = idx % (BK / 4);
        rb[l] = *reinterpret_cast<const float4*>(W + (size_t)(bn + r) * ldk + k0 + c4 * 4);
      }
    }
  };
  auto sstore = [&](int buf) {
#pragma unroll
    for (int l = 0; l < AL; ++l) {
      const int idx = tid + l * NT;
      if (idx < A4) {
        const int r = idx / (BK / 4), c = (idx % (BK / 4)) * 4;
        As[buf][c][r] = ra[l].x; As[buf][c + 1][r] = ra[l].y; As[buf][c + 2][r] = ra[l].z; As[buf][c + 3][r] = ra[l].w;
      }
    }
#pragma unroll
    for (int l = 0; l < BL; ++l) {
      const int idx = tid + l * NT;
      if (idx < B4) {
        const int r = idx / (BK / 4), c = (idx % (BK / 4)) * 4;
        Bs[buf][c][r] = rb[l].x; Bs[buf][c + 1][r] = rb[l].y; Bs[buf][c + 2][r] = rb[l].z; Bs[buf][c + 3][r] = rb[l].w;
      }
    }
  };
  gload(0);
  sstore(0);
  __syncthreads();
  int buf = 0;
  for (int k0 = 0; k0 < K; k0 += BK) {
    const bool more = k0 + BK < K;
    if (more) gload(k0 + BK);
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
#pragma unroll
      for (int i = 0; i < TM; ++i) a[i] = As[buf][kk][ty * TM + i];
#pragma unroll
      for (int j = 0; j < TN; ++j) b[j] = Bs[buf][kk][tx * TN + j];
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
    }
    if (more) {
      sstore(buf ^ 1);
      __syncthreads();
      buf ^= 1;
    }
  }
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int row = bm + ty * TM + i;
    if (row >= M) continue;
    if constexpr (EPI == EPI_BIAS_GLU) {
#pragma unroll
      for (int j = 0; j < TN; j += 2) {
        const int col = bn + tx * TN + j;
        const float a = acc[i][j] + bias[col], g = acc[i][j + 1] + bias[col + 1];
        Y[(size_t)row * ldy + col / 2] = a * (1.0f / (1.0f + expf(-g)));
      }
    } else {
#pragma unroll
      for (int j = 0; j < TN; ++j) {
        const int col = bn + tx * TN + j;
        float v = acc[i][j];
        if constexpr (EPI == EPI_BIAS) v += bias[col];
        if constexpr (EPI == EPI_BIAS_SWISH) { v += bias[col]; v = v * (1.0f / (1.0f + expf(-v))); }
        if constexpr (EPI == EPI_BIAS_RELU) { v += bias[col]; v = v > 0.f ? v : 0.f; }
        Y[(size_t)row * ldy + col] = v;
      }
    }
  }
}

}  // namespace vci
