// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling, not the serving path)
//
// SANO-23 competitor arms: the KittenML ONNX export of Sano (bench/onnx/export_onnx.py) executed by a generic
// runtime, ONNX Runtime CUDA EP or TensorRT FP32 (TF32 off). They plug into the standalone server (src/server.cpp
// --backend ort|trt) so they share its HTTP layer, eSpeak front end and cross-request batcher: the only thing that
// differs from the Multimodal.cpp arm is the GPU executor. Durations are rounded on the host with the reference's
// float32 numpy semantics (same code as cuda/engine.cu). Batches are padded with explicit length masks (the graphs
// multiply every k>1 conv input by the mask), so a padded request sees the zero padding it sees alone.
#pragma once
#include "engine.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sano::arms {

struct ArmOptions {
    std::string kind;            // "ort" | "trt" | "vendor"
    std::string model_dir;       // sano_duration.onnx + sano_acoustic.onnx (ort) or *.plan (trt)
    int device = 0;
    int max_rows = 32;           // rows per acoustic launch (P0)
    int64_t max_frames_p0 = 1024;  // frames per row in profile 0; longer rows go to profile 1 (trt) / alone (ort)
    int pad_frames = 32;         // pad F up to a multiple (shape buckets: cuDNN algo cache, TRT shapes)
    int pad_tokens = 16;
    bool pad_rows_pow2 = false;  // ort: pad B to a power of two (fewer shapes for EXHAUSTIVE search)
    std::string ort_algo = "EXHAUSTIVE";  // cudnn_conv_algo_search
    bool ort_pad_nc1d = true;    // cudnn_conv1d_pad_to_nc1d
    int64_t max_tokens = 265;    // duration length hint denominator
    float length_scale = 1.08f;
    int max_duration = 80;
    int dur_vocab = 129, ac_vocab = 145;
    int vendor_workers = 10;     // vendor arm: concurrent CPU renders per batch
};

using SynthFn = std::function<std::vector<Result>(const std::vector<const std::vector<int32_t> *> &,
                                                  const std::vector<Window> &)>;

/** Builds the arm; `describe` receives a JSON fragment for /identity (runtime name, version, options). */
SynthFn make_arm(const ArmOptions & o, std::string * describe);

// ---- shared host side (arm_host.cpp) -------------------------------------------------------
struct DurInputs {
    int B = 0, N = 0;
    std::vector<int64_t> ids;     // [B,N]
    std::vector<float> feats;     // [B,3,N]
    std::vector<float> mask;      // [B,1,N]
};
struct AcInputs {
    int B = 0, N = 0, F = 0;
    std::vector<int64_t> ids;        // [B,N]
    std::vector<float> tok_feats;    // [B,2,N]
    std::vector<float> tok_mask;     // [B,1,N]
    std::vector<int64_t> frame_tok;  // [B,F]
    std::vector<float> frame_feats;  // [B,3,F]
    std::vector<float> frame_mask;   // [B,1,F]
};
DurInputs duration_inputs(const std::vector<const std::vector<int32_t> *> & rows, const ArmOptions & o, int pad_rows_to);
std::vector<int64_t> round_durations(const float * log_dur, int64_t n, const ArmOptions & o);
AcInputs acoustic_inputs(const std::vector<const std::vector<int32_t> *> & rows,
                         const std::vector<const std::vector<int64_t> *> & durs, const ArmOptions & o, int pad_rows_to);
void to_pcm16(const float * audio, int64_t samples, std::vector<int16_t> & out);
int round_up(int v, int m);
int pow2_at_least(int v);

}  // namespace sano::arms
