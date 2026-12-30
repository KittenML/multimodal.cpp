// What audio.cpp's ggml copy declares and the shared ggml does not. Force-included into audio.cpp's C++ sources.
#pragma once

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

// Values upstream does not use; only code for model families this package leaves out compares against them.
static constexpr ggml_prec GGML_PREC_DEFAULT = GGML_PREC_UNDEFINED;
static constexpr ggml_type GGML_TYPE_I8_S = static_cast<ggml_type>(61);
static constexpr ggml_type GGML_TYPE_I2_S = static_cast<ggml_type>(62);
static constexpr ggml_type GGML_TYPE_TQ2_1 = static_cast<ggml_type>(63);
static constexpr ggml_unary_op GGML_UNARY_OP_RSQRT = static_cast<ggml_unary_op>(30);

// The hint sdk-apple-cpu-sgemm.patch adds; it does nothing off Apple.
struct ggml_apple_accelerate_hint {};
static constexpr ggml_apple_accelerate_hint GGML_HINT_APPLE_ACCELERATE_F32{};
inline void ggml_mul_mat_set_hint(ggml_tensor *, ggml_apple_accelerate_hint) {}

enum ggml_concat_lowering { GGML_CONCAT_LOWERING_DEFAULT, GGML_CONCAT_LOWERING_CUDA_CONTIGUOUS_4D };
enum ggml_conv_3d_concat_pad_spatial_gemm_lowering {
    GGML_CONV_3D_CONCAT_PAD_SPATIAL_GEMM_LOWERING_DEFAULT,
    GGML_CONV_3D_CONCAT_PAD_SPATIAL_GEMM_LOWERING_CUDA_C48,
    GGML_CONV_3D_CONCAT_PAD_SPATIAL_GEMM_LOWERING_CUDA_TILED_C48,
};
enum ggml_im2col_2d_lowering {
    GGML_IM2COL_2D_LOWERING_DEFAULT,
    GGML_IM2COL_2D_LOWERING_CUDA_N_K3_PAD1_X8,
    GGML_IM2COL_2D_LOWERING_CUDA_N_K3_NOPAD_X8,
    GGML_IM2COL_2D_LOWERING_CUDA_F32_K3_TILED,
    GGML_IM2COL_2D_LOWERING_METAL_TILED,
};
enum ggml_im2col_3d_lowering { GGML_IM2COL_3D_LOWERING_DEFAULT, GGML_IM2COL_3D_LOWERING_CUDA_N1_K3_NOPAD_X8 };
enum ggml_mul_mat_lowering {
    GGML_MUL_MAT_LOWERING_DEFAULT                    = 0,
    GGML_MUL_MAT_LOWERING_CUDA_NVFP4_F16_ACTIVATION  = 2,
    GGML_MUL_MAT_LOWERING_CUDA_TILE_F16_ACCUM_OUTPUT = 3,
    GGML_MUL_MAT_LOWERING_VULKAN_F32_INPUTS          = 4,
    GGML_MUL_MAT_LOWERING_METAL_F32_INPUTS           = 5,
};
enum ggml_rms_norm_channels_lowering {
    GGML_RMS_NORM_CHANNELS_LOWERING_DEFAULT,
    GGML_RMS_NORM_CHANNELS_LOWERING_CUDA_COALESCED,
};
enum ggml_ssm_conv_fusion { GGML_SSM_CONV_FUSION_NONE, GGML_SSM_CONV_FUSION_CAUSAL_PAD };
enum ggml_ssm_scan_fusion { GGML_SSM_SCAN_FUSION_NONE, GGML_SSM_SCAN_FUSION_GATE };
enum ggml_backend_graph_fusion {
    GGML_BACKEND_GRAPH_FUSION_NORM_AFFINE     = 1u << 0,
    GGML_BACKEND_GRAPH_FUSION_BIAS_ACTIVATION = 1u << 1,
    GGML_BACKEND_GRAPH_FUSION_GATED_RESIDUAL  = 1u << 2,
};
typedef uint32_t (*ggml_backend_set_graph_fusions_t)(ggml_backend_t backend, ggml_cgraph * graph, uint32_t mask);
typedef ggml_status (*ggml_backend_region_callback)(ggml_backend_t backend, ggml_cgraph * region, void * user_data);
struct ggml_backend_graph_region {
    ggml_tensor * const * nodes;
    size_t n_nodes;
    ggml_tensor * const * outputs;
    size_t n_outputs;
    ggml_tensor * const * deferred_eval;
    size_t n_deferred_eval;
    ggml_backend_region_callback compute;
    void * user_data;
};

extern "C" {
// Added to the shared ggml by tools/ggml_graph_slice.patch.
GGML_API ggml_cgraph * ggml_graph_slice(ggml_context * ctx, ggml_cgraph * graph, int begin, int end);
GGML_API void ggml_graph_set_n_nodes(ggml_cgraph * cgraph, int n_nodes);
}

bool ggml_backend_sched_set_regions(ggml_backend_sched_t sched, const ggml_backend_graph_region * regions, size_t count);
ggml_backend_t ggml_backend_dev_init_with_impl(ggml_backend_dev_t device, const char * impl, const char * params);
void ggml_mul_mat_set_prec(ggml_tensor * a, ggml_prec prec);
void ggml_flash_attn_ext_set_prec(ggml_tensor * a, ggml_prec prec);
ggml_tensor * ggml_diag_mask_inf(ggml_context * ctx, ggml_tensor * a, int n_past);

// Kernel choices and hints: the shared ggml picks its own kernel.
void ggml_concat_set_lowering(ggml_tensor * tensor, ggml_concat_lowering lowering);
void ggml_conv_3d_concat_pad_spatial_gemm_set_lowering(ggml_tensor * tensor, ggml_conv_3d_concat_pad_spatial_gemm_lowering lowering);
void ggml_conv_2d_direct_set_cudnn(ggml_tensor * tensor);
void ggml_conv_2d_direct_set_metal_implicit(ggml_context * ctx, ggml_tensor * tensor);
void ggml_im2col_2d_set_lowering(ggml_tensor * tensor, ggml_im2col_2d_lowering lowering);
void ggml_im2col_3d_set_lowering(ggml_tensor * tensor, ggml_im2col_3d_lowering lowering);
void ggml_mul_mat_set_lowering(ggml_tensor * a, ggml_mul_mat_lowering lowering);
void ggml_norm_set_cuda_f16(ggml_tensor * tensor);
void ggml_rms_norm_channels_set_lowering(ggml_tensor * tensor, ggml_rms_norm_channels_lowering lowering);

// Ops only other model families build. Each throws.
void ggml_conv_2d_direct_set_cudnn_bias(ggml_tensor * tensor, ggml_tensor * bias);
void ggml_conv_3d_direct_set_cudnn(ggml_tensor * tensor, ggml_tensor * bias = nullptr, bool round_bf16 = false,
                                   bool prepacked_weights = false, int replicate_depth_left = -1);
void ggml_group_norm_set_cuda_affine_f16(ggml_tensor * tensor, ggml_tensor * scale, ggml_tensor * bias);
void ggml_ssm_conv_set_fusion(ggml_tensor * tensor, ggml_ssm_conv_fusion fusion);
void ggml_ssm_scan_set_fusion(ggml_tensor * tensor, ggml_ssm_scan_fusion fusion);
ggml_tensor * ggml_conv_1d_fast_1d_im2col(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int p0, int d0);
ggml_tensor * ggml_conv_3d_concat_pad_spatial_gemm_ex(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, ggml_tensor * w,
        int lp0, int rp0, int lp1, int rp1, int lp2, int rp2, ggml_type dst_type);
ggml_tensor * ggml_conv_3d_direct_f16(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int s1, int s2,
        int p0, int p1, int p2, int d0, int d1, int d2, int n_channels, int n_batch, int n_channels_out);
ggml_tensor * ggml_flash_attn_ext_with_bias_mask(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * bias, ggml_tensor * mask, float scale, float max_bias, float logit_softcap);
ggml_tensor * ggml_flash_attn_f16_head40(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, float scale);
ggml_tensor * ggml_gelu_erf_approx(ggml_context * ctx, ggml_tensor * a);
ggml_tensor * ggml_mul_mat_acc(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, ggml_tensor * acc);
ggml_tensor * ggml_mul_mat_f16(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b);
ggml_tensor * ggml_mul_mat_pack4(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b);
ggml_tensor * ggml_rms_norm_channels(ggml_context * ctx, ggml_tensor * a, ggml_tensor * gamma, float eps);
ggml_tensor * ggml_rms_norm_channels_add_bias_silu(ggml_context * ctx, ggml_tensor * a, ggml_tensor * bias, ggml_tensor * gamma, float eps);
ggml_tensor * ggml_rms_norm_channels_silu(ggml_context * ctx, ggml_tensor * a, ggml_tensor * gamma, float eps);
ggml_tensor * ggml_rms_norm_channels_silu_f16(ggml_context * ctx, ggml_tensor * a, ggml_tensor * gamma, float eps);
ggml_tensor * ggml_rope_interleaved_pairs(ggml_context * ctx, ggml_tensor * even, ggml_tensor * odd, ggml_tensor * cos, ggml_tensor * sin);
ggml_tensor * ggml_ssm_conv_causal_silu(ggml_context * ctx, ggml_tensor * x, ggml_tensor * w, ggml_tensor * bias);
ggml_tensor * ggml_ssm_scan_mamba1(ggml_context * ctx, ggml_tensor * state, ggml_tensor * x, ggml_tensor * projected,
        ggml_tensor * A, ggml_tensor * ids, ggml_tensor * dt_w, ggml_tensor * dt_bias, ggml_tensor * D, ggml_tensor * gate);
// Upstream has these two names with one more argument.
ggml_tensor * ggml_ssm_scan(ggml_context * ctx, ggml_tensor * s, ggml_tensor * x, ggml_tensor * dt, ggml_tensor * A,
        ggml_tensor * B, ggml_tensor * C, ggml_tensor * ids);
ggml_tensor * ggml_gated_delta_net(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g,
        ggml_tensor * beta, ggml_tensor * state);

// Upstream builds a convolution's columns in F16 (F32 for a BF16 kernel) and the product runs in the columns' type, so
// an F32 kernel was rounded to F16. audio.cpp's copy built them in the kernel's own type. Only audio.cpp is redirected.
#define ggml_conv_1d mm_ggml_conv_1d
#define ggml_conv_1d_dw mm_ggml_conv_1d_dw
#define ggml_conv_2d mm_ggml_conv_2d
ggml_tensor * mm_ggml_conv_1d(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int p0, int d0);
ggml_tensor * mm_ggml_conv_1d_dw(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int p0, int d0);
ggml_tensor * mm_ggml_conv_2d(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s0, int s1, int p0, int p1, int d0, int d1);
