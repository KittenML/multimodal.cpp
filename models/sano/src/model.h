// SPDX-License-Identifier: Apache-2.0
// SanoTTS PiperLite weights, config and the staged forward pass.
#pragma once
#include <cstdint>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "kernels.h"
#include "sched.h"

namespace sano {

struct Config {
    std::string voice, language, espeak_voice;
    int64_t sample_rate = 22050;
    double length_scale = 1.0;  // double(float(duration_length_scale)), as audio.cpp parses it
    int64_t dur_vocab = 0, dur_hidden = 0, dur_depth = 0, dur_kernel = 0, max_tokens = 0, max_duration = 0;
    int64_t ac_vocab = 0, ac_hidden = 0, ac_depth = 0, ac_token_depth = 0, ac_kernel = 0, ac_out = 0;
    std::vector<int64_t> channels;  // decoder channels [192, 96, 48, 24]
    std::unordered_map<std::string, int32_t> phoneme_id_map;
    int64_t hop = 256;
};

struct ResBlockW {
    k::ConvW c1, c2;
    float scale = 1.0f;
};
struct PostFilterW {
    k::ConvW input, output;
    ResBlockW unit;
    float scale = 0.0f;
    int radius() const { return input.k / 2 + unit.c1.k / 2 + unit.c2.k / 2 + output.k / 2; }
};
struct FrontW {
    std::vector<float> embedding;  // [vocab][hidden]
    int64_t vocab = 0, hidden = 0;
    k::ConvW input_proj;
    std::vector<ResBlockW> blocks;
    k::ConvW output;  // duration only
};

struct Weights {
    FrontW duration, token;
    k::ConvW frame_input_proj, ac_output;
    std::vector<ResBlockW> frame_blocks;
    k::ConvW pre, post;
    PostFilterW post_filter;
    std::vector<k::ConvW> up_phases[3];
    int up_stride[3] = {8, 8, 4};
    int up_pad[3] = {4, 4, 2};
    k::ConvW bank[3][3][2];  // [stage][branch][conv1/conv2]
};

// Render [t0, t1) of the waveform, with total utterance length and decoder input including the required halo.
void render_audio(const Weights & w, const k::Act & in, int total, int t0, int t1, float * audio);

struct RawVoicePack {
    std::string manifest, package, voice;
};

class Model {
public:
    Model(const std::string & weights_path, const std::string & config_path, const RawVoicePack & raw = {});
    const Config & config() const { return cfg_; }
    const Weights & weights() const { return w_; }
    // Writes the pre-packed weight file (GGUF v3 with packed ConvW blocks, see model.cpp load_packed); loading it
    // gives byte-identical weights without the load-time repack.
    void write_packed(const std::string & path) const;
    // Load timing (ms): [0] map + parse the GGUF header, [1] read + pack every tensor.
    const double * load_ms() const { return load_ms_; }

private:
    Config cfg_;
    Weights w_;
    double load_ms_[2] = {0, 0};
};

// Reusable scratch arenas (avoid page-faulting ~100 MB per request).
class ArenaPool {
public:
    std::shared_ptr<k::Buf> get(size_t floats);
    void put(std::shared_ptr<k::Buf> b);

private:
    std::mutex m_;
    std::vector<std::shared_ptr<k::Buf>> free_;
};

struct StageTimes {
    // accumulated wall-clock ms per stage group (front, frame, pre, up0..2, bank0..2, post)
    double ms[12] = {0};
};

// Streaming hand-off: unit sample ranges are published after the prefix stages, then each
// unit is flagged as it completes (units can finish out of order; the reader emits in order).
struct StreamState {
    std::mutex m;
    std::condition_variable cv;
    bool laid_out = false;
    std::vector<std::pair<int64_t, int64_t>> units;  // sample ranges [a, b)
    std::vector<char> done;
    const float * audio = nullptr;
    bool finished = false;
    std::exception_ptr error;
    std::atomic<bool> cancelled{false};  // client went away: remaining units are skipped
};

// One text chunk: token ids -> float waveform in [-1, 1] (tanh output, unclamped).
class ChunkJob : public Job {
public:
    ChunkJob(const Model & model, ArenaPool & pool, std::vector<int32_t> ids, double speaking_rate, int workers,
             std::function<void(std::vector<float> &&, std::exception_ptr)> done, int fused_stages = 0);
    int begin_stage(int i) override;
    void run_tile(int stage, int tile) override;
    void finish(std::exception_ptr error) override;

    int64_t frames() const { return frames_; }
    int64_t deadline(int stage, int tile) const override;
    // Streaming mode: decoder stages 1-2 + post run per unit (halo-tiled, exact); call before submit.
    // unit_stages 2: decoder stage 0 is a global tiled stage, units run stages 1-2 + post.
    // unit_stages 3: units run all decoder stages; prefix_tiled=false runs the frame-rate prefix as one task.
    void enable_streaming(std::shared_ptr<StreamState> st, std::vector<int> unit_frames, int64_t arrival_ns,
                          int64_t offset_ns, int unit_stages = 2, bool prefix_tiled = true, bool edf = true,
                          int lazy_prefix = 0);
    StageTimes times;
    bool profile = false;
    std::mutex prof_mu_;

private:
    enum Kind { Front, FrameProj, FrameConv1, FrameConv2, AcOut, Pre, Up, Bank1, Bank2, Post, BankFused, Units };
    struct Step {
        Kind kind;
        int a = 0, b = 0;  // block / stage / branch indices
        int T = 0;         // length of the tiled axis
        int tile = 0;      // tile length (multiple of 24)
    };
    void plan_steps();
    void run_front();
    void run_bank_fused(int s, int t0, int t1);
    void run_unit(int u);
    std::shared_ptr<StreamState> stream_;
    std::vector<int> unit_frames_;   // requested unit sizes in frames (last value repeats)
    std::vector<std::pair<int, int>> units_;  // frame ranges
    int64_t arrival_ns_ = 0, offset_ns_ = 0;
    int unit_stages_ = 2;
    bool prefix_tiled_ = true;
    bool edf_ = true;  // false: oldest-first (buffered responses computed through the unit path)
    void run_frame_inline();
    // Lazy frame prefix (streaming, unit_stages 3, single-task prefix): the frame-rate stack is computed per frame
    // tile when the first unit that needs it runs (exact halos in per-thread windows), instead of for the whole
    // utterance before the first unit. First tile lazy_prefix_ frames, then 3x that. Bytes are unchanged.
    void ensure_frames(int fa, int fb);
    void frame_range(int a, int b);
    int lazy_prefix_ = 0;
    std::vector<int> ftile_lo_;                          // tile start frames (+ F at the end)
    std::unique_ptr<std::atomic<int>[]> ftile_state_;    // 0 todo, 1 running, 2 done, 3 failed
    int fused_stages_ = 0;  // banks s < fused_stages_ ... see plan_steps (bitmask: bit s = fuse bank s)
    int tiles_of(const Step & s) const { return (s.T + s.tile - 1) / s.tile; }

    const Model & m_;
    ArenaPool & pool_;
    std::vector<int32_t> ids_;
    double rate_;
    int workers_;
    std::function<void(std::vector<float> &&, std::exception_ptr)> done_;

    std::vector<Step> steps_;
    int64_t frames_ = 0;
    std::shared_ptr<k::Buf> arena_;
    // activations
    k::Act xf_, h_, h2_, a_, lat_, A0_;
    k::Act X_[3], LX_[3], Y1_[3], LY1_[3], S_[3];
    std::vector<float> audio_;
};

}  // namespace sano
