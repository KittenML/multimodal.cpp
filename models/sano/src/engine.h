// SPDX-License-Identifier: Apache-2.0
// The Sano CPU engine: text -> int16 PCM through the eSpeak front end, the staged model and the
// cross-request scheduler. Used by the Multimodal.cpp plugin (models/sano/cpu/instance.cc) and by the standalone
// prototype server (models/sano/cpu/tools/sano_cpu_server.cpp, kept as the parity reference).
#pragma once
#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "frontend.h"
#include "json.h"
#include "kernels.h"
#include "model.h"
#include "sched.h"

#ifndef SANO_GIT
#define SANO_GIT "unknown"
#endif

namespace sano {

struct Options {  // engine + standalone-server options
    std::string model, config, espeak_lib, espeak_data, host = "127.0.0.1";
    RawVoicePack raw_voice;
    int port = 8130;
    int threads = 0;
    int max_active = 4;
    std::vector<int> pin;
    std::string synth_jsonl, out_dir;
    bool bench = false;
    bool profile = false;
    int64_t default_chunk = 280;
    int fuse_banks = 0;  // bitmask over decoder stages 0..2
    std::vector<int> unit_frames = {16, 32, 64};
    int max_inflight = 256;
    bool units_buffered = false;  // buffered (WAV) responses computed through the unit path  // admission: requests beyond this get 429 + Retry-After
    bool stream_synth = false;
    int unit_stages = 2;
    bool prefix_tiled = true;
    int lazy_prefix = 0;  // >0: streaming frame prefix computed lazily per tile (first tile frames; 0 = whole utterance first)
};

struct Result {
    std::vector<int16_t> pcm;
    size_t samples = 0;  // streaming: samples sent
    int64_t frames = 0;
    double ms = 0;
    double first_ms = 0;
    StageTimes times;
};

class Engine {
public:
    explicit Engine(const Options & o)
        : opt_(o), model_(o.model, o.config, o.raw_voice),
          frontend_(o.espeak_lib, o.espeak_data, model_.config().espeak_voice, model_.config().phoneme_id_map,
                    model_.config().max_tokens),
          sched_(threads_from(o), o.max_active, o.pin) {}

    // Every CPU of the affinity mask, a CPU quota or not: the threads of a request finish within one time slice, so the
    // quota does not hold them back, and fewer of them were slower (51 to 82 ms with a quota of 4).
    static int threads_from(const Options & o) {
        if (o.threads > 0) return o.threads;
#if defined(__linux__)
        cpu_set_t set;
        if (sched_getaffinity(0, sizeof(set), &set) == 0) return CPU_COUNT(&set);
#endif
        return int(std::thread::hardware_concurrency());
    }

    // sink == nullptr: buffered (Result.pcm holds everything). Otherwise PCM is pushed to sink in order as
    // units complete (exact halo-tiled streaming) and Result.pcm stays empty.
    using Sink = std::function<bool(const int16_t *, size_t)>;
    Result synthesize(const std::string & text, double speed, int64_t chunk_size, const Sink * sink = nullptr,
                      const std::atomic<bool> * cancel = nullptr) {
        if (!sink && opt_.units_buffered) {
            std::vector<int16_t> all;
            Sink collect = [&](const int16_t * p, size_t n) { all.insert(all.end(), p, p + n); return true; };
            Result r = synthesize_impl(text, speed, chunk_size, &collect, false, cancel);
            r.pcm = std::move(all);
            return r;
        }
        return synthesize_impl(text, speed, chunk_size, sink, true, cancel);
    }
    Result synthesize_impl(const std::string & text, double speed, int64_t chunk_size, const Sink * sink, bool edf,
                           const std::atomic<bool> * cancel = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        const int64_t arrival_ns =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count();
        if (text.empty()) throw std::runtime_error("input must not be empty");
        if (!(speed >= 0.5 && speed <= 2.0)) throw std::runtime_error("speed must be between 0.5 and 2.0");
        const float rate_f = 1.0F / static_cast<float>(speed);
        struct Piece { size_t pause = 0; std::vector<int32_t> ids; bool is_pause = false; };
        std::vector<Piece> pieces;
        const double sr = double(model_.config().sample_rate);
        auto add_pause = [&](double seconds) {
            Piece p;
            p.is_pause = true;
            p.pause = size_t(std::llround(seconds * sr));
            pieces.push_back(std::move(p));
        };
        std::function<void(const std::string &, int)> render = [&](const std::string & chunk, int depth) {
            Encoded enc;
            try {
                enc = frontend_.encode(chunk);
            } catch (const TooLongError &) {
                const size_t middle = chunk.size() / 2;
                size_t split = std::string::npos;
                for (size_t off = 0; off < chunk.size(); ++off) {
                    const size_t after = middle + off;
                    if (after < chunk.size() && chunk[after] == ' ') { split = after; break; }
                    if (off <= middle && chunk[middle - off] == ' ') { split = middle - off; break; }
                }
                if (depth >= 8 || split == std::string::npos) throw;
                const std::string left = chunk.substr(0, split), right = chunk.substr(split + 1);
                render(left, depth + 1);
                add_pause(Frontend::boundary_pause_seconds(left));
                render(right, depth + 1);
                return;
            }
            Piece p;
            p.ids = std::move(enc.token_ids);
            pieces.push_back(std::move(p));
        };
        const auto chunks = Frontend::split_text(text, chunk_size);
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i != 0) add_pause(Frontend::boundary_pause_seconds(chunks[i - 1]));
            render(chunks[i], 0);
        }
        // one job per piece; all share the request's priority
        (void)seq_.fetch_add(1);
        const uint64_t prio = uint64_t(arrival_ns);
        std::vector<std::shared_ptr<StreamState>> streams(pieces.size());
        int64_t offset_ns = 0;
        struct Shared {
            std::mutex m;
            std::condition_variable cv;
            int remaining = 0;
            std::exception_ptr error;
            std::vector<std::vector<float>> audio;
            std::vector<int64_t> frames;
            StageTimes times;
        };
        auto sh = std::make_shared<Shared>();
        sh->audio.resize(pieces.size());
        sh->frames.resize(pieces.size());
        std::vector<std::shared_ptr<ChunkJob>> jobs;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (pieces[i].is_pause) continue;
            ++sh->remaining;
            auto job = std::make_shared<ChunkJob>(
                model_, pool_, pieces[i].ids, double(rate_f), sched_.workers(),
                [sh, i](std::vector<float> && a, std::exception_ptr e) {
                    std::lock_guard<std::mutex> lk(sh->m);
                    if (e && !sh->error) sh->error = e;
                    sh->audio[i] = std::move(a);
                    if (--sh->remaining == 0) sh->cv.notify_all();
                },
                opt_.fuse_banks);
            job->priority = prio;
            job->order = uint32_t(i);
            job->cancel_flag = cancel;
            job->profile = opt_.profile;
            if (sink) {
                streams[i] = std::make_shared<StreamState>();
                job->enable_streaming(streams[i], opt_.unit_frames, arrival_ns, offset_ns, opt_.unit_stages,
                                      opt_.prefix_tiled, edf, opt_.lazy_prefix);
                // deadline offset of later pieces: ~2.5 frames per token (estimate; ordering only)
                offset_ns += int64_t(double(pieces[i].ids.size()) * 2.5 * 256.0 / 22050.0 * 1e9);
            }
            jobs.push_back(job);
        }
        if (sink) {
            // keep the jobs alive while their audio buffers are read
            for (auto & j : jobs) sched_.submit(j);
            Result r;
            std::vector<int16_t> buf;
            auto send = [&](const float * a, size_t n) {
                buf.resize(n);
                for (size_t k = 0; k < n; ++k)
                    buf[k] = static_cast<int16_t>(std::lrint(std::clamp(a[k], -1.0F, 1.0F) * 32767.0F));
                r.samples += n;
                return (*sink)(buf.data(), n);
            };
            bool alive = true;
            struct CancelOnExit {  // stop remaining units if the client is gone or we throw
                std::vector<std::shared_ptr<StreamState>> & s; bool & alive;
                ~CancelOnExit() { if (!alive) for (auto & x : s) if (x) x->cancelled = true; }
            } cancel_guard{streams, alive};
            for (size_t i = 0; i < pieces.size() && alive; ++i) {
                if (pieces[i].is_pause) {
                    std::vector<float> z(pieces[i].pause, 0.0f);
                    alive = send(z.data(), z.size());
                    if (!alive) for (auto & x : streams) if (x) x->cancelled = true;
                    continue;
                }
                StreamState & st = *streams[i];
                std::unique_lock<std::mutex> lk(st.m);
                st.cv.wait(lk, [&] { return st.laid_out || st.finished; });
                if (st.error) std::rethrow_exception(st.error);
                for (size_t u = 0; u < st.units.size() && alive; ++u) {
                    st.cv.wait(lk, [&] { return st.done[u] || st.finished; });
                    if (st.error) std::rethrow_exception(st.error);
                    const auto [a, b] = st.units[u];
                    const float * audio = st.audio;
                    lk.unlock();
                    alive = send(audio + a, size_t(b - a));
                    if (!alive) for (auto & x : streams) if (x) x->cancelled = true;
                    if (u == 0 && i == 0) r.first_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    lk.lock();
                }
                st.cv.wait(lk, [&] { return st.finished; });
            }
            {
                std::unique_lock<std::mutex> lk(sh->m);
                sh->cv.wait(lk, [&] { return sh->remaining == 0; });
            }
            if (sh->error) std::rethrow_exception(sh->error);
            for (auto & j : jobs) {
                r.frames += j->frames();
                for (int g = 0; g < 12; ++g) r.times.ms[g] += j->times.ms[g];
            }
            r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            completed_.fetch_add(1);
            return r;
        }
        if (jobs.empty()) throw std::runtime_error("no speakable text");
        for (auto & j : jobs) sched_.submit(j);
        {
            std::unique_lock<std::mutex> lk(sh->m);
            sh->cv.wait(lk, [&] { return sh->remaining == 0; });
        }
        if (sh->error) std::rethrow_exception(sh->error);
        Result r;
        size_t total = 0;
        for (size_t i = 0; i < pieces.size(); ++i) total += pieces[i].is_pause ? pieces[i].pause : sh->audio[i].size();
        r.pcm.reserve(total);
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (pieces[i].is_pause) {
                r.pcm.insert(r.pcm.end(), pieces[i].pause, int16_t(0));
                continue;
            }
            for (float s : sh->audio[i]) {
                s = std::clamp(s, -1.0F, 1.0F);
                r.pcm.push_back(static_cast<int16_t>(std::lrint(s * 32767.0F)));
            }
        }
        for (auto & j : jobs) {
            r.frames += j->frames();
            for (int g = 0; g < 12; ++g) r.times.ms[g] += j->times.ms[g];
        }
        r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        completed_.fetch_add(1);
        return r;
    }

    std::string identity() const {
        std::ostringstream o;
        o << "{\"model\":\"sano-multimodal-f32\",\"engine\":\"multimodal-sano-cpu\",\"engine_version\":\"" << SANO_GIT
          << "\",\"voice\":\"" << model_.config().voice << "\",\"sample_rate\":" << model_.config().sample_rate
          << ",\"dtype\":\"float32\",\"compute\":\"fp32 FMA, fixed per-output order (tile/thread/batch invariant)\""
          << ",\"backend_requested\":\"cpu\",\"isa\":\"avx2+fma\",\"workers\":" << sched_.workers()
          << ",\"max_active_jobs\":" << opt_.max_active << ",\"fuse_banks\":" << opt_.fuse_banks
          << ",\"units_buffered\":" << (opt_.units_buffered ? "true" : "false") << ",\"unit_stages\":" << opt_.unit_stages << ",\"prefix_tiled\":" << (opt_.prefix_tiled ? "true" : "false")
          << ",\"generation_mode\":\"buffered\""
          << ",\"default_text_chunk_size\":" << opt_.default_chunk
          << ",\"frontend\":\"eSpeak-ng in-process (dlopen), audio.cpp piperlite frontend port\""
          << ",\"espeak_library\":\"" << json::escape(opt_.espeak_lib) << "\",\"output_cache\":false}";
        return o.str();
    }
    uint64_t completed() const { return completed_.load(); }
    size_t g2p(const std::string & t) { return frontend_.encode(t).token_ids.size(); }
    // admission: returns false (and leaves the count unchanged) when the server is over its in-flight limit
    bool admit() {
        int cur = inflight_.load();
        while (true) {
            if (opt_.max_inflight > 0 && cur >= opt_.max_inflight) { rejected_.fetch_add(1); return false; }
            if (inflight_.compare_exchange_weak(cur, cur + 1)) return true;
        }
    }
    void release() { inflight_.fetch_sub(1); }
    int inflight() const { return inflight_.load(); }
    uint64_t rejected() const { return rejected_.load(); }
    const Options & options() const { return opt_; }
    const Config & config() const { return model_.config(); }
    int workers() const { return sched_.workers(); }

private:
    Options opt_;
    Model model_;
    Frontend frontend_;
    ArenaPool pool_;
    Scheduler sched_;
    std::atomic<uint64_t> seq_{0};
    std::atomic<uint64_t> completed_{0};
    std::atomic<int> inflight_{0};
    std::atomic<uint64_t> rejected_{0};
};

inline std::string wav_bytes(const std::vector<int16_t> & pcm, int sr) {
    const uint32_t data = uint32_t(pcm.size() * 2);
    std::string out(44 + data, '\0');
    auto put32 = [&](size_t at, uint32_t v) { std::memcpy(&out[at], &v, 4); };
    auto put16 = [&](size_t at, uint16_t v) { std::memcpy(&out[at], &v, 2); };
    std::memcpy(&out[0], "RIFF", 4); put32(4, 36 + data); std::memcpy(&out[8], "WAVE", 4);
    std::memcpy(&out[12], "fmt ", 4); put32(16, 16); put16(20, 1); put16(22, 1); put32(24, uint32_t(sr));
    put32(28, uint32_t(sr * 2)); put16(32, 2); put16(34, 16);
    std::memcpy(&out[36], "data", 4); put32(40, data);
    std::memcpy(&out[44], pcm.data(), data);
    return out;
}

}  // namespace sano
