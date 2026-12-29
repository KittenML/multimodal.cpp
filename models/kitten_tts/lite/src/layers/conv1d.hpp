#pragma once
#include "engine/layer.hpp"

class Conv1dFp32 : public ILayer {
public:
    // set by InferenceModel for one forward call: add this [T_out, C_out] tensor to the output.
    const float* fused_residual = nullptr;
    bool fused_residual_done = false;  // the K-split GEMM added it (else the model adds it after the call)
    bool kfused_path = false;  // kernel_size > 1 runs the K-fused GEMM on a padded copy of the input (set at load)
    int C_out = 0, C_in = 0, kernel_size = 1;
    int stride = 1, padding = 0, dilation = 1, groups = 1;

    std::vector<float> weight_fp32;
    std::vector<float> bias_fp32;
    Buffer w_packed_f32;
    std::vector<Buffer> w_per_k_packed_;
    std::vector<Buffer> w_wino_packed_;
    std::vector<Buffer> w_wino2_packed_;  // blocked Winograd F(4,r) panels (fp32_conv1d_wino2.cpp), r = wino2_r_
    int wino2_r_ = 0;                     // 7 or 11 when this layer runs the blocked Winograd kernel (set at load), else 0
    Buffer w_kmerged_packed_;
    Buffer w_kmerged_h_;  // fp16 copy for KITTEN_FP16_COMPUTE=1 (then w_kmerged_packed_ stays empty)
    mutable std::vector<float> pad_buf_;
    mutable std::vector<float> tmp_buf_;

    void     load_weights(const ReadTensorFn&) override;
    void     upload_weights(Allocator&) override;
    Shape forward(const TensorView*, int, BufferView, ScratchPads&) override;
    void release_runtime_scratch() override;
    DType out_dtype() const override { return DType::fp32(); }
    MemSpace required_mem_space() const override {
        return active_backend()->mem_space;
    }
    Shape output_shape(Shape in) const override {
        int oT = (in.d1 + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1;
        return {C_out, oT, 1};
    }
    void scratch_needed(Shape in, size_t out[Scratch::N]) const override {
        int oT = output_shape(in).d1;
        int C_in_g = C_in / std::max(groups, 1);
        size_t orig = (size_t)oT * kernel_size * C_in_g;
        size_t needed = orig;
        if (active_backend()->mem_space == MemSpace::CUDA) needed = 0;   // the CUDA convolutions need no im2col scratch
        if (active_backend()->mem_space != MemSpace::CUDA &&
            active_backend()->mem_space != MemSpace::HIP) {
            if (wino2_r_ != 0) {
                needed = 0;  // the blocked Winograd kernel keeps its blocks in thread-private scratch
            } else if (groups == 1 && stride == 1) {
                int pad_rows = in.d1 + 2 * padding;
                if (kernel_size == 3 && dilation == 1) {
                    int n_tiles = (oT + 3) / 4;
                    int pad_ext = std::max(pad_rows, 4 * n_tiles + 2);
                    needed = std::max(orig, (size_t)pad_ext * C_in_g
                        + (size_t)6 * n_tiles * (C_in_g + C_out));
                } else if (kernel_size == 7 && dilation == 1) {
                    int n_tiles = (oT + 1) / 2;
                    int pad_ext = std::max(pad_rows, 2 * n_tiles + 6);
                    needed = std::max(orig, (size_t)pad_ext * C_in_g
                        + (size_t)8 * n_tiles * (C_in_g + C_out));
                } else if (kernel_size == 11 && dilation == 1) {
                    int n_tiles = (oT + 1) / 2;
                    int pad_ext = std::max(pad_rows, 2 * n_tiles + 10);
                    needed = std::max(orig, (size_t)pad_ext * C_in_g
                        + (size_t)12 * n_tiles * (C_in_g + C_out));
                } else {
                    needed = std::max(orig, (size_t)(in.d1 + 2 * padding) * C_in_g);
                }
            }
        }
        out[Scratch::F32_A] = std::max(out[Scratch::F32_A], needed * sizeof(float));
    }
};

class Conv1dInt8 : public ILayer {
public:
    int C_out = 0, C_in = 0, kernel_size = 1;
    int stride = 1, padding = 0, dilation = 1, groups = 1;

    std::vector<float>   w_scales;
    std::vector<float>   bias_fp32;
    std::vector<int64_t> eff_zeros;

    std::vector<Buffer> w_per_k_packed_;
    std::vector<std::vector<int32_t>> w_per_k_row_sums_;
    std::vector<int32_t> w_full_row_sums_;
    bool tiny_ = false;  // loaded for a Kitten TTS 2 tiny model
    // x86-64: quantize once and run every tap per 64-row output block (see forward); no padded input copy and no per-tap
    // float buffer. All int8 convs on Linux with OpenMP. Elsewhere only the tiny models', as before: Windows audio is
    // untested.
#if defined(__linux__) && defined(__x86_64__) && defined(_OPENMP)
    static constexpr bool int8_rows_split() { return true; }
#elif defined(__x86_64__) || defined(_M_X64)
    bool int8_rows_split() const { return tiny_; }
#else
    static constexpr bool int8_rows_split() { return false; }
#endif
    Buffer w_packed_full_;
    mutable std::vector<float>   im2col_buf_;

    Buffer w_gpu_packed_;

    mutable std::vector<float>   pad_buf_;
    mutable std::vector<float>   tmp_buf_;
    mutable std::vector<int8_t>  inp_scratch_;
    mutable std::vector<float>   req_scratch_;
    mutable std::vector<float>   row_scale_buf_;

    void     load_weights(const ReadTensorFn&) override;
    void     upload_weights(Allocator&) override;
    Shape forward(const TensorView*, int, BufferView, ScratchPads&) override;
    void scratch_needed(Shape in, size_t out[Scratch::N]) const override;
    void release_runtime_scratch() override;
    DType out_dtype() const override { return DType::fp32(); }
    MemSpace required_mem_space() const override {
        return active_backend()->mem_space;
    }
    Shape output_shape(Shape in) const override {
        int oT = (in.d1 + 2*padding - dilation*(kernel_size-1) - 1) / stride + 1;
        return {C_out, oT, 1};
    }
};

class ConvTranspose1dFp32 : public ILayer {
public:
    int C_out = 0, C_in = 0, kernel_size = 1;
    int stride = 1, padding = 0, output_padding = 0, groups = 1;

    std::vector<float> weight_fp32;
    std::vector<float> bias_fp32;
    std::vector<Buffer> w_packed_k;
    mutable std::vector<float> pad_buf_;
    std::vector<float> w_gpu_data;

    void     load_weights(const ReadTensorFn&) override;
    Shape forward(const TensorView*, int, BufferView, ScratchPads&) override;
    void release_runtime_scratch() override;
    void scratch_needed(Shape in, size_t out[Scratch::N]) const override {
        if (required_mem_space() != MemSpace::Host || groups != 1) return;
        const int T = std::max(in.d1, 1);
        const int C_out_g = C_out / std::max(groups, 1);
        out[Scratch::F32_A] = std::max(out[Scratch::F32_A],
                                       (size_t)T * C_out_g * sizeof(float));
    }
    DType out_dtype() const override { return DType::fp32(); }
    MemSpace required_mem_space() const override {
        MemSpace ms = active_backend()->mem_space;
        if (ms == MemSpace::CUDA) {
            const int C_in_g  = C_in  / std::max(groups, 1);
            const int C_out_g = C_out / std::max(groups, 1);
            const bool is_depthwise = (groups > 1 && C_in_g == 1 && C_out_g == 1);
            return ((groups == 1 || is_depthwise) && active_backend()->conv_transpose1d_fp32_nhwc)
                   ? MemSpace::CUDA : MemSpace::Host;
        }
        if (ms == MemSpace::HIP) return MemSpace::Host;
        if (ms == MemSpace::Metal) {
            const int C_in_g  = C_in  / std::max(groups, 1);
            const int C_out_g = C_out / std::max(groups, 1);
            const bool is_depthwise = (groups > 1 && C_in_g == 1 && C_out_g == 1);
            return ((groups == 1 || is_depthwise) &&
                    active_backend()->conv_transpose1d_fp32_nhwc)
                 ? MemSpace::Metal : MemSpace::Host;
        }
        return ms;
    }
    Shape output_shape(Shape in) const override {
        int oT = (in.d1 - 1)*stride + kernel_size - 2*padding + output_padding;
        return {C_out, oT, 1};
    }
};

// the memory mode of the model being loaded; on ARM the low-memory modes use direct fp32 conv1d
// instead of Winograd (see conv1d.cpp conv1d_direct_by_default). Set by InferenceModel before it loads weights.
void kitten_conv1d_set_low_memory_hint(bool low_memory);
// Set by InferenceModel before it loads weights: true for the Kitten TTS 2 tiny models (arch name kitten_tts_2_*). Only they use the
// blocked Winograd conv1d (TTS 0.8 output stays byte-identical).
void kitten_conv1d_set_tiny_hint(bool tiny);
// Set by InferenceModel before it loads weights: true only for the extreme-low-memory mode (the blocked Winograd conv, whose weights are 1.3-1.4x
// the direct kernel's, stays off there; the low-memory mode uses it).
void kitten_conv1d_set_extreme_memory_hint(bool extreme);
