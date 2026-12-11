// SPDX-License-Identifier: Apache-2.0
// Sano ARM/phone engine: in-process text -> float PCM over the Sano CPU engine (models/sano/src:
// Model, ChunkJob, Scheduler, Frontend) with the NEON kernels on AArch64. Used by the "sano" Multimodal.cpp plugin
// (models/sano/arm/plugin.cc, multimodal.h), the initial direct JNI arm of the A/B app harness and the adb-shell CLI.
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace sano {

struct PhoneOptions {
    std::string model, config, espeak_lib, espeak_data;
    int threads = 2;
    std::vector<int> pin;        // optional CPU list (one per worker, round robin); empty = OS placement
    int fuse_banks = 7;          // bitmask over decoder stages 0..2 (time-tiled fused residual banks)
    int64_t chunk_size = 280;    // audio.cpp default text_chunk_size (codepoints)
    bool profile = false;        // per-stage CPU ms
    // Decoder schedule. false: whole-utterance tiled stages (full-length X/LX tensors, a barrier per stage).
    // true: exact halo-tiled units (every decoder stage + post per unit in per-thread L2 windows; units are
    // claimed dynamically by the workers, oldest first). Same bytes either way (models/sano/src/model.cpp run_unit).
    bool units = false;
    std::vector<int> unit_frames = {16, 32, 64};  // unit sizes in frames (last repeats)
    bool prefix_single = false;  // units mode: frame-rate prefix as one task instead of ~11 tiled barrier stages
    int spin_us = 0;             // idle workers poll this long before sleeping (0 = sleep at once, CPU-lane default)
};

struct PhoneResult {
    std::vector<float> pcm;  // tanh output clamped to [-1, 1], 22050 Hz mono, pauses inserted (empty with a sink)
    size_t samples = 0;      // samples produced (also with a sink)
    double g2p_ms = 0;       // text split + eSpeak + id mapping, all chunks
    double synth_ms = 0;     // model (durations + decoder) for all chunks, wall
    double first_ms = -1;    // request start -> first PCM available (units: first unit; tiled with a sink: first chunk)
    double stage_ms[12] = {0};  // with profile: summed per-stage CPU ms (front, frame, pre, -, up0..2, bank0..2, post)
    int64_t frames = 0;
    size_t tokens = 0;
    bool cancelled = false;
};

// Load-time attribution (ms): GGUF map+parse, tensor pack, eSpeak dlopen+init (+voice), scheduler threads, total.
struct LoadTimes {
    double gguf_ms = 0, pack_ms = 0, frontend_ms = 0, sched_ms = 0, total_ms = 0;
};

// PCM sink: called in output order with clamped float samples; return false to cancel the request.
using PcmSink = std::function<bool(const float *, size_t)>;

class PhoneEngine {
public:
    explicit PhoneEngine(const PhoneOptions & o);
    ~PhoneEngine();
    // sink == nullptr: buffered, PhoneResult.pcm holds the utterance. Otherwise PCM goes to the sink in order (per
    // unit in units mode, per text chunk in tiled mode) and PhoneResult.pcm stays empty. `cancel` (optional) is polled
    // between pieces/units; a cancelled request stops its remaining units and returns with cancelled = true.
    // units_mode: -1 = PhoneOptions.units, 0 = tiled stages, 1 = exact units (same bytes either way).
    PhoneResult synthesize(const std::string & text, double speed = 1.0, const PcmSink * sink = nullptr,
                           const std::atomic<bool> * cancel = nullptr, int64_t chunk_size = 0, int units_mode = -1);
    int workers() const;
    int sample_rate() const;
    const LoadTimes & load_times() const;
    const PhoneOptions & options() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace sano
