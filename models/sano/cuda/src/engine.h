// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
#pragma once
#include "pack.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace sano {

/** Most token ids one utterance may have. */
inline constexpr int64_t kMaxPassTokens = 4096;

/** Arithmetic contract for the convolutions (all fp32 storage and fp32 math).
 *  kExact reproduces the numpy reference's per-output order: bias, then for
 *  each tap an inner-product over input channels (separate mul and add, as
 *  numpy's non-BLAS matmul loop does for strided weight slices), then the tap
 *  is added; 1x1 convs use a sequential FMA inner product (BLAS sgemm) and add
 *  the bias last. kFast keeps the same tap order but accumulates every tap
 *  directly with FMA into a bias-initialised accumulator (fewer instructions,
 *  still fp32, still deterministic and batch-invariant). */
enum class Arith { kExact = 0, kFast = 1 };

struct EngineOptions {
    int device = 0;
    int64_t max_frames = 16384;   // frames per decoder pass (buffers scale with this)
    Arith arith = Arith::kExact;
};

struct Result {
    std::vector<int16_t> pcm;          // 22.05 kHz mono, reference conversion
    std::vector<int64_t> durations;    // frames per token
    int64_t frames = 0;
};

/** Frame window [begin, end) of an utterance (end < 0: to the end). */
struct Window {
    int64_t begin = 0;
    int64_t end = -1;
};

struct StageTimes {
    double duration_ms = 0, host_ms = 0, decoder_ms = 0, total_ms = 0;
    int64_t frames = 0, tokens = 0, requests = 0;
};

class Engine {
public:
    Engine(const Pack & pack, EngineOptions options);
    ~Engine();
    /** Batch-invariant: each result depends only on its own ids. */
    std::vector<Result> synthesize(const std::vector<const std::vector<int32_t> *> & batch);
    /** Windowed rendering for streaming: result.pcm holds only the window's samples
     *  (byte-identical to the same samples of a whole-utterance pass). */
    std::vector<Result> synthesize(const std::vector<const std::vector<int32_t> *> & batch,
                                   const std::vector<Window> & windows);
    StageTimes last_times() const;
    const EngineOptions & options() const;
    /** Optional debug: copy the latent [192][frames] of request 0 of the last batch. */
    std::vector<float> debug_latent;
    bool keep_debug_latent = false;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace sano
