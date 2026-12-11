// Multimodal.cpp Sano GPU part (frame-level acoustic stage + ConvTranspose/residual-bank decoder), HIP/RDNA3.
// Host interface only; kernels live in sano_gpu.hip.
#pragma once

#include "sano_model.h"  // models/sano/hip/src (include path set by CMake)

#include <array>
#include <cstdint>
#include <memory>
#include <vector>

namespace vc::sano {

struct GpuSegment {
    const float * frame_input = nullptr;  // [67][frames], host memory
    int64_t frames = 0;
    int16_t * pcm_out = nullptr;          // frames * 256 samples, host memory
};

// Stage ids for the optional per-stage GPU timer (hipEvent based).
enum GpuStage : int {
    kStageUpload = 0, kStageFrame, kStagePre, kStageUp0, kStageRes0, kStageUp1, kStageRes1,
    kStageUp2, kStageRes2, kStagePost, kStageDownload, kStageCount
};
const char * gpu_stage_name(int stage);

class SanoGpu {
public:
    SanoGpu(const SanoWeights & w, int device, int64_t max_frames, bool profile_stages);
    ~SanoGpu();
    SanoGpu(const SanoGpu &) = delete;
    SanoGpu & operator=(const SanoGpu &) = delete;

    // Synchronous: packs, uploads, runs every stage for all segments as one ragged batch,
    // downloads int16 PCM into each segment's pcm_out. Sum of frames must be <= max_frames().
    void run(const std::vector<GpuSegment> & segments);

    // Asynchronous form (run-ahead): launch() packs and queues one batch on the stream and returns its staging
    // slot; at most slots() batches may be in flight; finish(slot) waits for it (oldest first) and writes each
    // segment's pcm_out; ready(slot) does not block. frame_input must stay valid until launch() returns and
    // pcm_out until finish() returns. Per-stage profiling (profile_stages) is valid with one batch in flight.
    int launch(const std::vector<GpuSegment> & segments);
    bool ready(int slot);
    void finish(int slot);
    int slots() const;

    // Debug: keep the float waveform (pre-int16) of the next runs, for the reference checker.
    void set_debug_wave(bool on);
    std::vector<float> debug_waveform(int64_t total_samples);

    int64_t max_frames() const { return max_frames_; }
    // Milliseconds per stage of the last run (only when profile_stages).
    std::array<float, kStageCount> last_stage_ms{};
    bool profiling() const { return profile_; }

    struct Impl;  // public only so the .hip launch-plan helpers can take it; opaque to every other file

private:
    std::unique_ptr<Impl> impl_;
    int64_t max_frames_;
    bool profile_;
};

}  // namespace vc::sano
