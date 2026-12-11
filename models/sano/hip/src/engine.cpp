#include "engine.h"

#include "engine/community_models/sanotts/frontend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <stdexcept>

#include <pthread.h>
#include <sched.h>

namespace vc::sano {

using engine::models::sanotts::SanoTtsEncoded;
using engine::models::sanotts::SanoTtsFrontend;
using engine::models::sanotts::SanoTtsPiperFrontend;
using engine::models::sanotts::SanoTtsTooLongError;

int64_t now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::string sha256_file(const std::string & path) {
    // Small dependency-free SHA-256 for the model identity (weights are ~6 MB).
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("sano: cannot read " + path);
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
    data.push_back(0x80);
    while (data.size() % 64 != 56) data.push_back(0);
    for (int i = 7; i >= 0; --i) data.push_back(static_cast<uint8_t>(bits >> (8 * i)));
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    auto rotr = [](uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (size_t off = 0; off < data.size(); off += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(data[off + 4 * i]) << 24) | (uint32_t(data[off + 4 * i + 1]) << 16) |
                   (uint32_t(data[off + 4 * i + 2]) << 8) | uint32_t(data[off + 4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + mj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    char out[65];
    for (int i = 0; i < 8; ++i) snprintf(out + 8 * i, 9, "%08x", h[i]);
    return std::string(out, 64);
}

namespace {
// The production executor: Multimodal.cpp HIP kernels (kernels/hip/sano).
class KernelBackend final : public GpuBackend {
public:
    KernelBackend(const SanoWeights & w, int device, int64_t max_frames, bool profile)
        : gpu_(w, device, max_frames, profile) {}
    int launch(const std::vector<GpuSegment> & s) override { return gpu_.launch(s); }
    bool ready(int slot) override { return gpu_.ready(slot); }
    void finish(int slot) override { gpu_.finish(slot); }
    int slots() const override { return gpu_.slots(); }
    bool profiling() const override { return gpu_.profiling(); }
    const float * stage_ms() const override { return gpu_.last_stage_ms.data(); }

private:
    SanoGpu gpu_;
};
}  // namespace

// One request. Lives (shared_ptr) until its last GPU unit and its terminal callback are done.
struct SanoEngine::Job {
    uint64_t ticket = 0;
    SynthRequest req;
    int64_t t_submit = 0, t_fe = 0, t_host = 0, t_gpu_first = 0;
    // front-end result: items in output order; a segment item has prepared.frames > 0, a pause item has pause_s
    struct Item {
        PreparedSegment prepared;
        bool is_segment = false;
        double pause_s = 0.0;
        std::vector<int16_t> pcm;       // segment PCM (frames * 256)
        std::vector<int16_t> scratch;   // tiled segments: per-unit device output, then the kept part is copied
        std::vector<std::vector<float>> tile_inputs;  // tiled segments: contiguous [67][n] input of each tile
    };
    std::vector<Item> items;
    std::atomic<int> remaining{0};       // GPU units not finished yet
    std::atomic<bool> cancelled{false};
    std::atomic<bool> finished{false};   // terminal callback issued
    int n_segments = 0, n_units = 0;
};

SanoEngine::SanoEngine(const EngineOptions & opt) : opt_(opt) {
    if (opt_.max_frames < 512) throw std::invalid_argument("sano: max_frames must be >= 512");
    if (opt_.halo_frames < 32) throw std::invalid_argument("sano: halo_frames must be >= 32 (receptive field)");
    if (opt_.tile_frames < 64 || opt_.tile_frames + 2 * opt_.halo_frames > opt_.max_frames)
        throw std::invalid_argument("sano: need 64 <= tile_frames and tile_frames + 2*halo_frames <= max_frames");
    cfg_ = load_config(opt_.config_path);
    gguf_ = std::make_unique<Gguf>(opt_.gguf_path);
    weights_ = load_weights(*gguf_, cfg_);
    model_sha256_ = sha256_file(opt_.gguf_path);
    host_ = std::make_unique<HostStages>(weights_, cfg_);
    frontend_ = std::make_unique<SanoTtsPiperFrontend>(opt_.espeak_library, opt_.espeak_data, cfg_.espeak_voice,
                                                       cfg_.phoneme_id_map, cfg_.duration_max_tokens);
    if (opt_.executor == "kernels") {
        gpu_ = std::make_unique<KernelBackend>(weights_, opt_.device, opt_.max_frames, opt_.profile);
    } else if (opt_.executor == "migraphx") {
#if defined(SANO_HIP_MIGRAPHX)
        gpu_ = make_migraphx_backend(opt_);
#else
        throw std::invalid_argument("sano: executor 'migraphx' is not compiled in (bench builds only)");
#endif
    } else {
        throw std::invalid_argument("sano: unknown executor '" + opt_.executor + "'");
    }
    int n = opt_.host_threads;
    if (n <= 0) {
        // CPUs this process may run on (taskset / cgroup cpuset), not the machine's: one worker per allowed CPU
        // minus one for the GPU thread. hardware_concurrency() gave 31 workers on a 32-vCPU node pinned to 10
        // CPUs, and every extra worker keeps its own malloc arena (process RSS 627 MiB at c64, ms-001).
        cpu_set_t set;
        CPU_ZERO(&set);
        int allowed = static_cast<int>(std::thread::hardware_concurrency());
        if (sched_getaffinity(0, sizeof(set), &set) == 0) allowed = CPU_COUNT(&set);
        n = std::max(2, allowed - 1);
    }
    gpu_thread_ = std::thread([this] { gpu_loop(); });
    for (int i = 0; i < n; ++i) host_threads_.emplace_back([this] { host_loop(); });
}

SanoEngine::~SanoEngine() {
    cancel_all();
    stop_ = true;
    host_cv_.notify_all();
    cv_.notify_all();
    for (auto & t : host_threads_)
        if (t.joinable()) t.join();
    if (gpu_thread_.joinable()) gpu_thread_.join();
}

uint64_t SanoEngine::device_bytes() const {
    // arena: 3 x 192 + 3 x 6144 floats per frame, plus 2 staging slots of 67 floats + 256 int16 per frame
    // (sano_gpu.hip SanoGpu::SanoGpu)
    return static_cast<uint64_t>(opt_.max_frames) * ((3 * 192 + 3 * 6144) * 4 + 2 * (67 * 4 + 256 * 2));
}

bool SanoEngine::complete(const std::shared_ptr<Job> & job, SynthResult && r) {
    if (job->finished.exchange(true)) return false;
    {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        jobs_.erase(job->ticket);
    }
    stats_.inflight -= 1;
    if (r.status == SynthStatus::kCancelled || r.status == SynthStatus::kDeadline) stats_.cancelled += 1;
    else if (r.status != SynthStatus::kOk) stats_.errors += 1;
    r.total_us = now_us() - job->t_submit;
    r.segments = job->n_segments;
    r.units = job->n_units;
    auto done = std::move(job->req.done);
    if (done) done(std::move(r));
    return true;
}

uint64_t SanoEngine::submit(SynthRequest && req) {
    if (stop_) throw std::runtime_error("sano: engine is shutting down");
    if (req.text.empty()) throw std::invalid_argument("sano: input must not be empty");
    if (!(req.speed >= 0.5F && req.speed <= 2.0F)) throw std::invalid_argument("sano: speed must be in [0.5, 2]");
    if (req.chunk_size <= 0) throw std::invalid_argument("sano: text_chunk_size must be positive");
    auto job = std::make_shared<Job>();
    job->ticket = next_ticket_.fetch_add(1);
    job->req = std::move(req);
    job->t_submit = now_us();
    stats_.inflight += 1;
    {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        jobs_[job->ticket] = job;
    }
    {
        std::lock_guard<std::mutex> lk(host_mu_);
        fe_queue_.push_back(job);
    }
    host_cv_.notify_one();
    return job->ticket;
}

bool SanoEngine::cancel(uint64_t ticket) {
    std::shared_ptr<Job> job;
    {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        auto it = jobs_.find(ticket);
        if (it == jobs_.end()) return false;
        job = it->second.lock();
    }
    if (!job) return false;
    job->cancelled = true;
    SynthResult r;
    r.status = SynthStatus::kCancelled;
    r.error = "cancelled";
    return complete(job, std::move(r));
}

void SanoEngine::cancel_all() {
    std::vector<uint64_t> tickets;
    {
        std::lock_guard<std::mutex> lk(jobs_mu_);
        for (auto & kv : jobs_) tickets.push_back(kv.first);
    }
    for (uint64_t t : tickets) cancel(t);
}

void SanoEngine::host_loop() {
    pthread_setname_np(pthread_self(), "sano-host");
    for (;;) {
        std::shared_ptr<Job> job;
        bool join = false;
        {
            std::unique_lock<std::mutex> lk(host_mu_);
            host_cv_.wait(lk, [&] { return stop_ || !join_queue_.empty() || !fe_queue_.empty(); });
            if (!join_queue_.empty()) {
                job = std::move(join_queue_.front());
                join_queue_.pop_front();
                join = true;
            } else if (!fe_queue_.empty()) {
                job = std::move(fe_queue_.front());
                fe_queue_.pop_front();
            } else {
                return;  // stop_ and nothing queued
            }
        }
        if (join) finish_job(job);
        else run_frontend(job);
    }
}

void SanoEngine::run_frontend(const std::shared_ptr<Job> & job) {
    if (job->cancelled || job->finished) return;
    if (job->req.deadline_us && now_us() > job->req.deadline_us) {
        SynthResult r;
        r.status = SynthStatus::kDeadline;
        r.error = "deadline exceeded before synthesis started";
        complete(job, std::move(r));
        return;
    }
    const int64_t start = now_us();
    const float speaking_rate = 1.0F / job->req.speed;
    try {
        // ---- front end: the same chunking / bisection / pause rules as audio.cpp session.cpp
        std::vector<std::pair<std::vector<int32_t>, double>> items;  // ids (empty => pause), pause seconds
        std::function<void(const std::string &, int)> render = [&](const std::string & chunk, int depth) {
            SanoTtsEncoded encoded;
            try {
                encoded = frontend_->encode(chunk);
            } catch (const SanoTtsTooLongError &) {
                const size_t middle = chunk.size() / 2;
                size_t split = std::string::npos;
                for (size_t offset = 0; offset < chunk.size(); ++offset) {
                    const size_t after = middle + offset;
                    if (after < chunk.size() && chunk[after] == ' ') { split = after; break; }
                    if (offset <= middle && chunk[middle - offset] == ' ') { split = middle - offset; break; }
                }
                if (depth >= 8 || split == std::string::npos) throw;
                const std::string left = chunk.substr(0, split);
                const std::string right = chunk.substr(split + 1);
                render(left, depth + 1);
                items.push_back({{}, SanoTtsFrontend::boundary_pause_seconds(left)});
                render(right, depth + 1);
                return;
            }
            items.push_back({std::move(encoded.token_ids), 0.0});
        };
        const auto chunks = SanoTtsFrontend::split_text(job->req.text, job->req.chunk_size);
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i != 0) items.push_back({{}, SanoTtsFrontend::boundary_pause_seconds(chunks[i - 1])});
            render(chunks[i], 0);
        }
        job->t_fe = now_us();
        // ---- host stages per segment
        job->items.resize(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            auto & it = job->items[i];
            if (items[i].first.empty()) {
                it.pause_s = items[i].second;
                continue;
            }
            it.is_segment = true;
            it.prepared = host_->prepare(items[i].first, speaking_rate);
            it.pcm.resize(static_cast<size_t>(it.prepared.frames) * 256);
            job->n_segments += 1;
        }
        job->t_host = now_us();
    } catch (const std::exception & e) {
        SynthResult r;
        r.status = SynthStatus::kInvalid;
        r.error = e.what();
        complete(job, std::move(r));
        return;
    }
    stats_.frontend_us += static_cast<uint64_t>(job->t_fe - start);
    stats_.host_stage_us += static_cast<uint64_t>(job->t_host - job->t_fe);
    // ---- GPU units: whole segments, or halo tiles of long segments
    std::vector<Unit> units;
    const int64_t T = opt_.tile_frames, H = opt_.halo_frames;
    for (size_t i = 0; i < job->items.size(); ++i) {
        auto & it = job->items[i];
        if (!it.is_segment) continue;
        const int64_t F = it.prepared.frames;
        if (F <= T + 2 * H) {
            Unit u;
            u.job = job;
            u.seg = {it.prepared.frame_input.data(), F, it.pcm.data()};
            u.item = static_cast<int>(i);
            u.keep_from = 0;
            u.keep_frames = F;
            u.dst_frame = 0;
            units.push_back(std::move(u));
            continue;
        }
        // Halo tiles: kept [a, b), computed on [lo, hi) = [a - H, b + H) clamped to the segment. The frame input
        // is segment-major [67][F], so a tile needs its own contiguous [67][hi - lo] copy.
        stats_.tiled_segments += 1;
        const int64_t n_tiles = (F + T - 1) / T;
        int64_t scratch_frames = 0;
        for (int64_t k = 0; k < n_tiles; ++k) {
            const int64_t a = k * T, b = std::min(F, a + T);
            scratch_frames += std::min(F, b + H) - std::max<int64_t>(0, a - H);
        }
        it.scratch.resize(static_cast<size_t>(scratch_frames) * 256);
        it.tile_inputs.resize(static_cast<size_t>(n_tiles));  // owned by the job: stable addresses
        int64_t scratch_at = 0;
        for (int64_t k = 0; k < n_tiles; ++k) {
            const int64_t a = k * T, b = std::min(F, a + T);
            const int64_t lo = std::max<int64_t>(0, a - H), hi = std::min(F, b + H), n = hi - lo;
            auto & in = it.tile_inputs[static_cast<size_t>(k)];
            in.resize(static_cast<size_t>(67 * n));
            for (int c = 0; c < 67; ++c)
                std::copy(it.prepared.frame_input.begin() + c * F + lo, it.prepared.frame_input.begin() + c * F + hi,
                          in.begin() + c * n);
            Unit u;
            u.job = job;
            u.seg = {in.data(), n, it.scratch.data() + scratch_at * 256};
            u.item = static_cast<int>(i);
            u.keep_from = a - lo;
            u.keep_frames = b - a;
            u.dst_frame = a;
            scratch_at += n;
            units.push_back(std::move(u));
        }
    }
    job->n_units = static_cast<int>(units.size());
    if (units.empty()) {  // only pauses (cannot happen with non-empty text, but stay total)
        std::lock_guard<std::mutex> lk(host_mu_);
        join_queue_.push_back(job);
        host_cv_.notify_one();
        return;
    }
    job->remaining = static_cast<int>(units.size());
    stats_.segments += static_cast<uint64_t>(job->n_segments);
    stats_.units += units.size();
    {
        std::lock_guard<std::mutex> lk(mu_);
        const int64_t t = now_us();
        for (auto & u : units) {
            u.enqueued_us = t;
            queue_.push_back(std::move(u));
        }
    }
    cv_.notify_one();
}

void SanoEngine::gpu_loop() {
    pthread_setname_np(pthread_self(), "sano-gpu");
    // Run-ahead: up to run_ahead batches are queued on the GPU stream. While batch k runs, this thread packs and
    // launches batch k+1 (if units are queued), then completes batch k when its event fires. The GPU stream is
    // never empty while work is queued, so host packing, the completion wait and the PCM copy-out no longer sit
    // between two batches. Bytes do not change: every batch runs the same kernels (batch-invariant arithmetic).
    const int depth = opt_.profile ? 1 : std::max(1, std::min(opt_.run_ahead, gpu_->slots()));
    const int64_t ahead_frames = opt_.run_ahead_frames > 0 ? opt_.run_ahead_frames : opt_.max_frames / 2;
    std::deque<Batch> inflight;
    std::vector<GpuSegment> segs;
    std::vector<std::shared_ptr<Job>> dropped;
    for (;;) {
        Batch next;
        dropped.clear();
        {
            std::unique_lock<std::mutex> lk(mu_);
            if (inflight.empty()) {
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_ && queue_.empty()) return;
            }
            bool launch = static_cast<int>(inflight.size()) < depth;
            if (launch && !inflight.empty()) {
                // Run ahead only under load: a second batch queued behind a running one waits for it anyway, so a
                // few requests are better batched with whatever arrives until the running batch completes (c4/c16
                // screens: -2% throughput and +0.8 ms p50 when every arrival ran ahead). Threshold: queued frames.
                int64_t queued = 0;
                for (const Unit & u : queue_) {
                    queued += u.seg.frames;
                    if (queued >= ahead_frames) break;
                }
                launch = queued >= ahead_frames;
            }
            if (launch) {
                int64_t frames = 0;
                // Greedy: everything queued, FIFO, up to the frame budget of one batch. Units of cancelled or
                // finished jobs are dropped here (no device work after cancel beyond the batches already queued).
                while (!queue_.empty()) {
                    Unit & u = queue_.front();
                    if (u.job->cancelled || u.job->finished) {
                        stats_.gpu_units_skipped += 1;
                        dropped.push_back(u.job);
                        queue_.pop_front();
                        continue;
                    }
                    if (!next.units.empty() && frames + u.seg.frames > opt_.max_frames) break;
                    frames += u.seg.frames;
                    next.units.push_back(std::move(u));
                    queue_.pop_front();
                }
            }
        }
        for (auto & j : dropped) j->remaining -= 1;  // nothing else to do: the terminal callback already ran
        if (!next.units.empty()) {
            next.t0 = now_us();
            segs.clear();
            for (auto & u : next.units) {
                segs.push_back(u.seg);
                stats_.queue_us += static_cast<uint64_t>(next.t0 - u.enqueued_us);
                if (!u.job->t_gpu_first) u.job->t_gpu_first = next.t0;
            }
            try {
                next.slot = gpu_->launch(segs);
                inflight.push_back(std::move(next));
            } catch (const std::exception & e) {
                complete_batch(next, e.what());
            }
            continue;  // try to queue another batch before waiting
        }
        if (inflight.empty()) continue;
        Batch & oldest = inflight.front();
        bool done = static_cast<int>(inflight.size()) >= depth;  // full: block on the oldest
        std::string error;
        try {
            if (!done) done = gpu_->ready(oldest.slot);
            if (done) gpu_->finish(oldest.slot);
        } catch (const std::exception & e) {
            error = e.what();
            done = true;
        }
        if (!done) {
            // The oldest batch is still running and nothing may be queued behind it yet: sleep up to 50 us (the
            // completion poll period), waking early when units arrive (they may reach the run-ahead threshold).
            // Without this wait the loop spun on the mutex while a few units sat below the threshold.
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait_for(lk, std::chrono::microseconds(50));
            continue;
        }
        complete_batch(oldest, error);
        inflight.pop_front();
    }
}

void SanoEngine::complete_batch(Batch & b, const std::string & error) {
    const int64_t t1 = now_us();
    stats_.batches += 1;
    stats_.gpu_us += static_cast<uint64_t>(t1 - b.t0);
    uint64_t prev = stats_.max_batch_units.load();
    while (b.units.size() > prev && !stats_.max_batch_units.compare_exchange_weak(prev, b.units.size())) {}
    if (gpu_->profiling() && gpu_->stage_ms())
        for (int s = 0; s < kStageCount; ++s)
            stats_.stage_us[s] += static_cast<uint64_t>(gpu_->stage_ms()[s] * 1000.0F);
    std::vector<std::shared_ptr<Job>> ready;
    for (auto & u : b.units) {
        stats_.frames += static_cast<uint64_t>(u.seg.frames);
        auto & job = u.job;
        if (!error.empty()) {
            SynthResult r;
            r.status = SynthStatus::kInternal;
            r.error = error;
            complete(job, std::move(r));
        } else if (!job->finished) {
            auto & it = job->items[static_cast<size_t>(u.item)];
            if (u.seg.pcm_out != it.pcm.data())  // halo tile: copy the kept frames into the segment PCM
                std::copy(u.seg.pcm_out + u.keep_from * 256, u.seg.pcm_out + (u.keep_from + u.keep_frames) * 256,
                          it.pcm.begin() + u.dst_frame * 256);
        }
        if (--job->remaining == 0 && !job->finished) ready.push_back(job);
    }
    if (!ready.empty()) {
        {
            std::lock_guard<std::mutex> lk(host_mu_);
            for (auto & j : ready) join_queue_.push_back(std::move(j));
        }
        host_cv_.notify_all();
    }
}

void SanoEngine::finish_job(const std::shared_ptr<Job> & job) {
    if (job->finished) return;
    // ---- join: segments and zero pauses (llround(seconds * sr)), as audio.cpp append_pause
    SynthResult r;
    size_t total = 0;
    for (auto & it : job->items)
        total += it.is_segment ? it.pcm.size()
                               : static_cast<size_t>(std::max<int64_t>(0, std::llround(it.pause_s * cfg_.sample_rate)));
    r.pcm.reserve(total);
    for (auto & it : job->items) {
        if (it.is_segment) r.pcm.insert(r.pcm.end(), it.pcm.begin(), it.pcm.end());
        else if (it.pause_s > 0.0)
            r.pcm.insert(r.pcm.end(), static_cast<size_t>(std::llround(it.pause_s * cfg_.sample_rate)), 0);
    }
    r.frontend_us = job->t_fe - job->t_submit;
    r.host_us = job->t_host - job->t_fe;
    r.queue_us = job->t_gpu_first ? job->t_gpu_first - job->t_host : 0;
    const int64_t end = now_us();
    if (complete(job, std::move(r))) {
        stats_.requests += 1;
        stats_.request_us += static_cast<uint64_t>(end - job->t_submit);
    }
}

std::vector<int16_t> SanoEngine::synthesize(const std::string & text, float speed, int64_t chunk_size) {
    std::promise<SynthResult> p;
    auto f = p.get_future();
    SynthRequest req;
    req.text = text;
    req.speed = speed;
    req.chunk_size = chunk_size;
    req.done = [&p](SynthResult && r) { p.set_value(std::move(r)); };
    submit(std::move(req));
    SynthResult r = f.get();
    if (r.status != SynthStatus::kOk) {
        if (r.status == SynthStatus::kInvalid) throw std::invalid_argument(r.error);
        throw std::runtime_error(r.error);
    }
    return std::move(r.pcm);
}

}  // namespace vc::sano
