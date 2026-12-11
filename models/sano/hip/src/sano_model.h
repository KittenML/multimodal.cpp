// Multimodal.cpp Sano (piperlite "amy") model: weights, config, host-side stages.
//
// Lane: sano-hip (GPL build only; plan D7). The math mirrors audio.cpp @ 44ec8089
// src/community_models/sanotts/{graph_common.h,piper_runtime.cpp}, which in turn
// mirrors the numpy reference (ampixa/sanoTTS). Differences are only in fp32
// summation order inside convolutions.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vc::sano {

// ---- GGUF (F32 only; this model has 108 F32 tensors) -----------------------
struct GgufTensor {
    std::vector<int64_t> dims;  // ggml order: dims[0] is the fastest-varying
    const float * data = nullptr;
    size_t count = 0;
};

class Gguf {
public:
    explicit Gguf(const std::string & path);
    ~Gguf();
    Gguf(const Gguf &) = delete;
    Gguf & operator=(const Gguf &) = delete;
    const GgufTensor & at(const std::string & name) const;
    bool has(const std::string & name) const { return tensors_.count(name) != 0; }
    size_t tensor_count() const { return tensors_.size(); }
    std::string string_kv(const std::string & key) const;

private:
    void * map_ = nullptr;
    size_t bytes_ = 0;
    std::unordered_map<std::string, GgufTensor> tensors_;
    std::unordered_map<std::string, std::string> strings_;
};

// ---- config (companion config.json of the voice package) --------------------
struct SanoConfig {
    int sample_rate = 22050;
    std::string espeak_voice = "en-us";
    double duration_length_scale = 1.08;  // stored as double(float(x)) like audio.cpp
    int duration_vocab = 129, duration_hidden = 64, duration_depth = 3, duration_kernel = 5;
    int duration_max_tokens = 265, duration_max_frames = 80;
    int acoustic_vocab = 145, acoustic_hidden = 64, acoustic_depth = 4, acoustic_token_depth = 3;
    int acoustic_kernel = 5, acoustic_out = 192;
    int channels[4] = {192, 96, 48, 24};
    int post_filter_channels = 0;
    std::unordered_map<std::string, int32_t> phoneme_id_map;
};

SanoConfig load_config(const std::string & config_json_path);

// A dense conv1d weight in PyTorch layout w[co][ci][k] plus bias[co].
struct ConvW {
    int cin = 0, cout = 0, k = 0;
    std::vector<float> w;
    std::vector<float> b;
};

// ConvTranspose1d weight in PyTorch layout w[ci][co][k] plus bias[co].
struct ConvTW {
    int cin = 0, cout = 0, k = 0;
    std::vector<float> w;
    std::vector<float> b;
};

struct ResBlockW {  // x + scale * conv2(silu(conv1(x)))
    ConvW conv1, conv2;
    float scale = 1.0F;
};

struct SanoWeights {
    // token-level stages (run on the host)
    std::vector<float> dur_embedding;   // [vocab][hidden]
    ConvW dur_input_proj;               // 67 -> 64, k1
    std::vector<ResBlockW> dur_blocks;
    ConvW dur_output;                   // 64 -> 1, k1
    std::vector<float> ac_embedding;    // [vocab][hidden]
    ConvW ac_token_input_proj;          // 66 -> 64, k1
    std::vector<ResBlockW> ac_token_blocks;
    // frame-level acoustic stage + decoder (run on the GPU)
    ConvW ac_frame_input_proj;          // 67 -> 64, k1
    std::vector<ResBlockW> ac_frame_blocks;
    ConvW ac_output;                    // 64 -> 192, k1
    ConvW dec_pre;                      // 192 -> 192, k7
    ConvTW dec_up[3];
    ConvW dec_res[3][3][2];             // [stage][branch][conv1|conv2]
    ConvW dec_post;                     // 24 -> 1, k7
};

SanoWeights load_weights(const Gguf & gguf, const SanoConfig & cfg);

// ---- host stages ------------------------------------------------------------
// Everything up to the frame-stage input. Output is ready to upload.
struct PreparedSegment {
    int64_t tokens = 0;
    int64_t frames = 0;
    std::vector<int64_t> durations;
    std::vector<float> frame_input;  // [67][frames]: expanded token context (64) + frame feats (3)
};

class HostStages {
public:
    HostStages(const SanoWeights & w, const SanoConfig & c) : w_(w), c_(c) {}
    // speaking_rate = 1/speed. Throws on out-of-range totals like audio.cpp.
    PreparedSegment prepare(const std::vector<int32_t> & ids, float speaking_rate) const;
    // Exposed for the reference checker.
    std::vector<float> log_durations(const std::vector<int32_t> & ids) const;

private:
    const SanoWeights & w_;
    const SanoConfig & c_;
};

// fp32 scalar reference of the GPU part (frame stage + decoder), for kernel checks only.
std::vector<float> reference_decoder(const SanoWeights & w, const SanoConfig & c,
                                     const std::vector<float> & frame_input, int64_t frames);

// Shared helpers (exact copies of audio.cpp graph_common.h host math).
void linspace01(float * dst, int64_t n);

}  // namespace vc::sano
