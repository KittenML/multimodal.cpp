// FlashAttention-2 (v2.6.3, BSD-3) forward for the Whisper encoder: fp16, head dim 64, non-causal,
// no dropout. Same kernel family PyTorch's SDPA flash backend runs for the reference encoder.
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <cutlass/numeric_types.h>
#include "flash.h"

template <> void run_mha_fwd_<cutlass::half_t, 64, false>(Flash_fwd_params& params, cudaStream_t stream);
void vcw_fa2_run_m64(Flash_fwd_params& params, cudaStream_t stream);  // fa2_m64.cu

void vcw_fa2_fwd_hdim64(const void* q, const void* k, const void* v, void* o, float* lse, int B, int T, int H,
                        long long qkv_row_stride, long long qkv_batch_stride, long long o_row_stride,
                        long long o_batch_stride, float scale, cudaStream_t stream) {
  Flash_fwd_params p;
  std::memset(&p, 0, sizeof(p));
  p.is_bf16 = false;
  p.q_ptr = const_cast<void*>(q); p.k_ptr = const_cast<void*>(k); p.v_ptr = const_cast<void*>(v); p.o_ptr = o;
  p.q_row_stride = p.k_row_stride = p.v_row_stride = qkv_row_stride;
  p.q_head_stride = p.k_head_stride = p.v_head_stride = 64;
  p.q_batch_stride = p.k_batch_stride = p.v_batch_stride = qkv_batch_stride;
  p.o_row_stride = o_row_stride; p.o_head_stride = 64; p.o_batch_stride = o_batch_stride;
  p.softmax_lse_ptr = lse;
  p.b = B; p.h = H; p.h_k = H; p.h_h_k_ratio = 1;
  p.seqlen_q = T; p.seqlen_k = T;
  p.seqlen_q_rounded = (T + 127) / 128 * 128; p.seqlen_k_rounded = (T + 127) / 128 * 128;
  p.d = 64; p.d_rounded = 64;
  p.softcap = 0.f;
  p.scale_softmax = scale; p.scale_softmax_log2 = scale * (float)M_LOG2E;
  p.p_dropout = 1.f; p.p_dropout_in_uint8_t = 255; p.rp_dropout = 1.f; p.scale_softmax_rp_dropout = scale;
  p.is_causal = false; p.window_size_left = -1; p.window_size_right = -1;
  p.is_seqlens_k_cumulative = true;
  p.num_splits = 1;
  static const bool m64 = [] { const char* v = getenv("VCW_FA2_M64"); return v && v[0] == '1'; }();
  if (m64) vcw_fa2_run_m64(p, stream);
  else run_mha_fwd_<cutlass::half_t, 64, false>(p, stream);
}
