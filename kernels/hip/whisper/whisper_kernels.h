// Multimodal.cpp Whisper HIP kernel launchers (lane-owned). All activations fp16, math fp32.
#pragma once
#include <hip/hip_runtime.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

void vcwk_layernorm(const void* x, void* y, const float* g, const float* b, int rows, int n, float eps, hipStream_t st);
void vcwk_bias_act(void* y, const float* bias, size_t rows, int cols, int gelu, hipStream_t st);
void vcwk_bias_residual(void* x, const void* t, const float* bias, size_t rows, int cols, hipStream_t st);
void vcwk_im2col_k3(const void* in, void* out, int cin, int tin, int tout, int stride, int cin_major, hipStream_t st);
void vcwk_conv_gelu_pos(void* y, const float* bias, const float* pos, size_t rows, int cols, hipStream_t st);
void vcwk_softmax_rows(const float* s, void* p, int rows, int n, hipStream_t st);
void vcwk_embed(const void* tok_emb, const float* pos_emb, const int* tokens, const int* positions, void* x, int rows, int d, hipStream_t st);
void vcwk_self_attn(const void* qkv, void* out, void* cache, const int* slots, const int* positions, int layer, int ctx,
                   size_t slot_stride, int rows, int D, int H, float scale, hipStream_t st);
void vcwk_cross_attn(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                    int groups, int max_rows, size_t cross_slot_stride, int layer, int T, int KVW, int D, int H, float scale, hipStream_t st);
void vcwk_logsoftmax_top6(const void* logits, int rows, int V, const int* suppress, int nsup, const int* blank_rows, const int* blank_ids,
                         int nblank, float* out_lp, int* out_id, hipStream_t st);
void vcwk_enc_flash_attn(const void* qkv, void* out, int T, int D, int H, int batch, float scale, hipStream_t st);
void vcwk_cross_attn_split(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                          int groups, size_t cross_slot_stride, int layer, int T, int KVW, int D, int H, float scale, float* part, hipStream_t st);
void vcwk_cross_attn_v3(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                       int groups, size_t cross_slot_stride, int layer, int T, int KVW, int D, int H, float scale, float* part, hipStream_t st);
size_t vcwk_cross_attn_part_floats(int groups, int H);
void vcwk_resid_ln(void* x, const void* t, const float* bias, const float* g, const float* b, void* y, int rows, int n, float eps, hipStream_t st);
void vcwk_logsoftmax_top6_v2(const void* logits, int rows, int V, const unsigned int* supmask, const int* blank_rows, const int* blank_ids,
                            int nblank, float* out_lp, int* out_id, hipStream_t st);
void vcwk_enc_flash_attn2(const void* qkv, const float* bqkv, void* out, int T, int D, int H, int batch, float scale, int waves, hipStream_t st);
// v3: transposed scores, softmax in registers (no P round trip through LDS); bitwise equal to v2 when checked
void vcwk_enc_flash_attn3(const void* qkv, const float* bqkv, void* out, int T, int D, int H, int batch, float scale, hipStream_t st);
void vcwk_cross_relayout(const void* in, const float* bias, void* out, int T, int L, int D, int H, hipStream_t st);
void vcwk_cross_attn_v4(const void* q, void* out, const void* cross, const int* grp_row0, const int* grp_nrows, const int* grp_slot,
                       int groups, size_t cross_slot_stride, int layer, int T, int D, int H, float scale, float* part, hipStream_t st);
void vcwk_kv_copy(void* cache, const int* dst, const int* src, const int* lens, int pairs, size_t slot_stride, int layers, int ctx, int D, hipStream_t st);

#ifdef __cplusplus
}
#endif
