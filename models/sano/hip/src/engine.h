// Multimodal.cpp Sano engine (HIP lane): text -> int16 PCM with cross-request GPU batching.
//
// Request path (asynchronous; the plugin and the tools share it):
//   submit() -> host worker pool: split_text -> eSpeak front end (process-global lock, as in audio.cpp) -> host
//   duration + token stages (fp32) -> GPU units -> one GPU thread packs every queued unit into one ragged batch
//   (FIFO, up to max_frames) -> int16 PCM -> host worker: pauses/joins as audio.cpp -> done callback (exactly once).
//
// Bounded device memory (updated): the device arena holds max_frames frames (~75 KiB per frame). A segment longer
// than tile_frames is cut into halo tiles: each tile is computed on [a - H, b + H) of the segment's frame input and
// only [a, b) is kept. H covers the whole GPU receptive field (frame stage + decoder, ~29 frames; default 40), and
// every output sample's arithmetic does not depend on its position in the batch, so tiled output is byte-identical
// to untiled output (checked by sano_bench --check-tiling).
#pragma once

#include "sano_model.h"
#include "sano_gpu.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace engine::models::sanotts {
class SanoTtsPiperFrontend;
}

namespace vc::sano {

struct EngineOptions {
    std::string gguf_path;
    std::string config_path;
    std::string espeak_library;
    std::string espeak_data;
    int device = 0;
    int64_t max_frames = 8192;   // frames per GPU batch = device arena size (~75 KiB/frame)
    int64_t tile_frames = 4096;  // segments longer than this are computed as halo tiles of this many kept frames
    int64_t halo_frames = 40;    // >= the GPU receptive field radius in frames
    int host_threads = 0;        // front end + host stages + joins; 0 = hardware threads - 1 (at least 2)
    int run_ahead = 2;           // GPU batches in flight (1 = launch, wait, complete; 2 = pack/complete overlapped)
    int64_t run_ahead_frames = 0;  // queue a batch behind a running one only with >= this many frames queued
                                   // (0 = max_frames / 2)
    std::string executor = "kernels";  // "kernels" (Multimodal.cpp HIP kernels); "migraphx" = the SANO-23 competitor
                                       // executor, only in bench builds with MM_SANO_HIP_MIGRAPHX=ON
    std::string migx_dir;              // migraphx: sano_frame.onnx + compiled program cache (*.mxr)
    bool profile = false;        // per-stage hipEvent timers (forces run_ahead 1)
};

// The GPU part (frame stage + decoder) behind the engine's batcher. Default: the Multimodal.cpp HIP kernels (SanoGpu).
// The MIGraphX executor exists only for the SANO-23 competitor arm (same front end, host stages, batcher and server;
// only the GPU executor differs), compiled in bench builds only (models/sano/hip/bench/migx_backend.cpp).
class GpuBackend {
public:
    virtual ~GpuBackend() = default;
    virtual int launch(const std::vector<GpuSegment> & segments) = 0;
    virtual bool ready(int slot) = 0;
    virtual void finish(int slot) = 0;
    virtual int slots() const = 0;
    virtual bool profiling() const { return false; }
    virtual const float * stage_ms() const { return nullptr; }  // kStageCount entries when profiling()
};
struct EngineOptions;
std::unique_ptr<GpuBackend> make_migraphx_backend(const EngineOptions & opt);  // SANO_HIP_MIGRAPHX builds only

struct EngineStats {
    std::atomic<uint64_t> requests{0}, segments{0}, units{0}, tiled_segments{0}, batches{0}, frames{0}, errors{0};
    std::atomic<uint64_t> cancelled{0}, gpu_units_skipped{0};
    std::atomic<uint64_t> frontend_us{0}, host_stage_us{0}, queue_us{0}, gpu_us{0}, request_us{0};
    std::atomic<uint64_t> stage_us[kStageCount]{};
    std::atomic<uint64_t> max_batch_units{0};
    std::atomic<int64_t> inflight{0};
};

// Terminal status of one request (the plugin maps it onto mm_status).
enum class SynthStatus : int { kOk = 0, kInvalid = 1, kCancelled = 2, kDeadline = 3, kInternal = 4 };

struct SynthResult {
    SynthStatus status = SynthStatus::kOk;
    std::string error;
    std::vector<int16_t> pcm;  // whole utterance (OK only)
    int64_t frontend_us = 0, host_us = 0, queue_us = 0, total_us = 0;
    int segments = 0, units = 0;
};

struct SynthRequest {
    std::string text;
    float speed = 1.0F;              // [0.5, 2]
    int64_t chunk_size = 280;        // audio.cpp text_chunk_size (codepoints)
    int64_t deadline_us = 0;         // absolute steady-clock microseconds (now_us()); 0 = none
    std::function<void(SynthResult &&)> done;  // called exactly once, from an engine thread
};

class SanoEngine {
public:
    explicit SanoEngine(const EngineOptions & opt);
    ~SanoEngine();  // cancels everything still queued (done(kCancelled)) and joins the threads

    // Validates synchronously (throws std::invalid_argument), then queues. Never waits for the device.
    // Returns a ticket for cancel().
    uint64_t submit(SynthRequest && req);
    // Idempotent. If the request has not finished, its done() runs now with kCancelled; queued GPU units are
    // dropped at the next batch boundary (a batch already on the device completes and is discarded).
    bool cancel(uint64_t ticket);
    // Stops admitting and cancels everything (shutdown path).
    void cancel_all();

    // Blocking convenience wrapper (tools, warm-up). Throws on error.
    std::vector<int16_t> synthesize(const std::string & text, float speed, int64_t chunk_size = 280);

    const SanoConfig & config() const { return cfg_; }
    const EngineStats & stats() const { return stats_; }
    const EngineOptions & options() const { return opt_; }
    std::string model_sha256() const { return model_sha256_; }
    uint64_t device_bytes() const;

private:
    struct Job;
    struct Unit {
        std::shared_ptr<Job> job;
        GpuSegment seg;      // frame_input points into the job's prepared segment; pcm_out into the job's scratch
        int item = 0;        // index of the segment item in the job
        int64_t keep_from = 0, keep_frames = 0;  // kept frames, relative to this unit's first frame
        int64_t dst_frame = 0;                   // first kept frame's position in the segment
        int64_t enqueued_us = 0;
    };
    struct Batch {
        std::vector<Unit> units;
        int slot = -1;
        int64_t t0 = 0;
    };
    void host_loop();
    void gpu_loop();
    void complete_batch(Batch & b, const std::string & error);
    void run_frontend(const std::shared_ptr<Job> & job);
    void finish_job(const std::shared_ptr<Job> & job);  // joins PCM and calls done (host worker)
    bool complete(const std::shared_ptr<Job> & job, SynthResult && r);  // exactly-once terminal

    EngineOptions opt_;
    SanoConfig cfg_;
    std::unique_ptr<Gguf> gguf_;
    SanoWeights weights_;
    std::unique_ptr<HostStages> host_;
    std::unique_ptr<engine::models::sanotts::SanoTtsPiperFrontend> frontend_;
    std::unique_ptr<GpuBackend> gpu_;
    std::string model_sha256_;

    // host work: new jobs (front end) and finished jobs (join + callback); finished first
    std::mutex host_mu_;
    std::condition_variable host_cv_;
    std::deque<std::shared_ptr<Job>> fe_queue_, join_queue_;
    std::vector<std::thread> host_threads_;

    // GPU work
    std::mutex mu_;
    std::condition_variable cv_;
    std::deque<Unit> queue_;
    std::thread gpu_thread_;

    std::mutex jobs_mu_;
    std::unordered_map<uint64_t, std::weak_ptr<Job>> jobs_;
    std::atomic<uint64_t> next_ticket_{1};
    std::atomic<bool> stop_{false};
    EngineStats stats_;
};

int64_t now_us();
std::string sha256_file(const std::string & path);

}  // namespace vc::sano
