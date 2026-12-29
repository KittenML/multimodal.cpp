// audio.cpp's own ggml calls on the shared (upstream) ggml. See compat.h.
#include "compat.h"

#include <cmath>
#include <stdexcept>
#include <string>

ggml_backend_t ggml_backend_dev_init_with_impl(ggml_backend_dev_t device, const char * impl, const char * params) {
    if (impl != nullptr && impl[0] != '\0' && std::string(impl) != "default") {
        return nullptr;
    }
    return ggml_backend_dev_init(device, params);
}

// Upstream renamed the setters and kept the stored value (F32 = 10, default = 0).
void ggml_mul_mat_set_prec(ggml_tensor * a, ggml_prec prec) { GGML_ASSERT(ggml_prec_set_acc(a, prec)); }
void ggml_flash_attn_ext_set_prec(ggml_tensor * a, ggml_prec prec) { GGML_ASSERT(ggml_prec_set_acc(a, prec)); }

// Row j (query) may see columns (keys) up to n_past + j: add -inf to the rest.
ggml_tensor * ggml_diag_mask_inf(ggml_context * ctx, ggml_tensor * a, int n_past) {
    const int64_t width = a->ne[0] - n_past;
    if (width <= 1) {
        return ggml_dup(ctx, a);
    }
    ggml_tensor * shape = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, a->ne[1]);
    ggml_tensor * mask = ggml_tri(ctx, ggml_fill(ctx, shape, -INFINITY), GGML_TRI_TYPE_UPPER);
    if (n_past > 0) {
        mask = ggml_pad_ext(ctx, mask, n_past, 0, 0, 0, 0, 0, 0, 0);
    }
    return ggml_add(ctx, a, mask);
}

bool ggml_backend_sched_set_regions(ggml_backend_sched_t, const ggml_backend_graph_region *, size_t count) {
    return count == 0;
}

// audio.cpp passes the state as (S*S*heads, snapshots = 1, sequences); upstream takes it as [S, S, heads, sequences].
// The values and the output are laid out alike.
ggml_tensor * ggml_gated_delta_net(ggml_context * ctx, ggml_tensor * q, ggml_tensor * k, ggml_tensor * v, ggml_tensor * g,
        ggml_tensor * beta, ggml_tensor * state) {
    GGML_ASSERT(state->ne[1] == 1);
    return ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, ggml_reshape_4d(ctx, state, v->ne[0], v->ne[0], v->ne[1], v->ne[3]),
            nullptr, nullptr, nullptr, nullptr, false);
}

// The pairs (even, odd) turned by (cos, sin) and written next to each other: each input has one value per row, the result
// two. Drama's codec encoder rotates with it when it reads a voice to clone.
ggml_tensor * ggml_rope_interleaved_pairs(ggml_context * ctx, ggml_tensor * even, ggml_tensor * odd, ggml_tensor * cos, ggml_tensor * sin) {
    even = ggml_cont(ctx, even);
    odd  = ggml_cont(ctx, odd);
    return ggml_concat(ctx, ggml_sub(ctx, ggml_mul(ctx, even, cos), ggml_mul(ctx, odd, sin)),
            ggml_add(ctx, ggml_mul(ctx, odd, cos), ggml_mul(ctx, even, sin)), 0);
}

void ggml_concat_set_lowering(ggml_tensor *, ggml_concat_lowering) {}
void ggml_conv_3d_concat_pad_spatial_gemm_set_lowering(ggml_tensor *, ggml_conv_3d_concat_pad_spatial_gemm_lowering) {}
void ggml_conv_2d_direct_set_cudnn(ggml_tensor *) {}
void ggml_conv_2d_direct_set_metal_implicit(ggml_context *, ggml_tensor *) {}
void ggml_im2col_2d_set_lowering(ggml_tensor *, ggml_im2col_2d_lowering) {}
void ggml_im2col_3d_set_lowering(ggml_tensor *, ggml_im2col_3d_lowering) {}
void ggml_mul_mat_set_lowering(ggml_tensor *, ggml_mul_mat_lowering) {}
void ggml_norm_set_cuda_f16(ggml_tensor *) {}
void ggml_rms_norm_channels_set_lowering(ggml_tensor *, ggml_rms_norm_channels_lowering) {}

#define UNAVAILABLE throw std::runtime_error(std::string(__func__) + " is not in the shared ggml build")

void ggml_conv_2d_direct_set_cudnn_bias(ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
void ggml_conv_3d_direct_set_cudnn(ggml_tensor *, ggml_tensor *, bool, bool, int) { UNAVAILABLE; }
void ggml_group_norm_set_cuda_affine_f16(ggml_tensor *, ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
void ggml_ssm_conv_set_fusion(ggml_tensor *, ggml_ssm_conv_fusion) { UNAVAILABLE; }
void ggml_ssm_scan_set_fusion(ggml_tensor *, ggml_ssm_scan_fusion) { UNAVAILABLE; }
ggml_tensor * ggml_conv_1d_fast_1d_im2col(ggml_context *, ggml_tensor *, ggml_tensor *, int, int, int) { UNAVAILABLE; }
ggml_tensor * ggml_conv_3d_concat_pad_spatial_gemm_ex(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
        int, int, int, int, int, int, ggml_type) { UNAVAILABLE; }
ggml_tensor * ggml_conv_3d_direct_f16(ggml_context *, ggml_tensor *, ggml_tensor *, int, int, int, int, int, int,
        int, int, int, int, int, int) { UNAVAILABLE; }
ggml_tensor * ggml_flash_attn_ext_with_bias_mask(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
        ggml_tensor *, ggml_tensor *, float, float, float) { UNAVAILABLE; }
ggml_tensor * ggml_flash_attn_f16_head40(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, float) { UNAVAILABLE; }
ggml_tensor * ggml_gelu_erf_approx(ggml_context *, ggml_tensor *) { UNAVAILABLE; }
ggml_tensor * ggml_mul_mat_acc(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
ggml_tensor * ggml_mul_mat_f16(ggml_context *, ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
ggml_tensor * ggml_mul_mat_pack4(ggml_context *, ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
ggml_tensor * ggml_rms_norm_channels(ggml_context *, ggml_tensor *, ggml_tensor *, float) { UNAVAILABLE; }
ggml_tensor * ggml_rms_norm_channels_add_bias_silu(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, float) { UNAVAILABLE; }
ggml_tensor * ggml_rms_norm_channels_silu(ggml_context *, ggml_tensor *, ggml_tensor *, float) { UNAVAILABLE; }
ggml_tensor * ggml_rms_norm_channels_silu_f16(ggml_context *, ggml_tensor *, ggml_tensor *, float) { UNAVAILABLE; }
ggml_tensor * ggml_ssm_conv_causal_silu(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
ggml_tensor * ggml_ssm_scan_mamba1(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
        ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
ggml_tensor * ggml_ssm_scan(ggml_context *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *,
        ggml_tensor *, ggml_tensor *) { UNAVAILABLE; }
