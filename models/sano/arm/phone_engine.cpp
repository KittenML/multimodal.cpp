// SPDX-License-Identifier: Apache-2.0
#include "phone_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <fstream>
#include <functional>
#include <future>
#include <mutex>
#include <sstream>
#include <unordered_map>
#include <stdexcept>

#include "../src/frontend.h"
#include "../src/json.h"
#include "../src/model.h"
#include "../src/sched.h"

namespace sano {

namespace {
using clk = std::chrono::steady_clock;
double ms_since(clk::time_point t) { return std::chrono::duration<double, std::milli>(clk::now() - t).count(); }
}  // namespace

// eSpeak-ng setup (dlopen, espeak_Initialize, voice) and the weight load are independent, so they run in parallel:
// the front end on a helper thread, the weights on the caller's thread. Load wall time = max of the two instead of
// their sum (sano-phone updated; same objects, same bytes). The front end needs only config.json fields.
std::unique_ptr<Frontend> make_frontend(const PhoneOptions & o) {
    std::ifstream f(o.config, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + o.config);
    std::stringstream ss;
    ss << f.rdbuf();
    const json::Value root = json::parse(ss.str());
    std::unordered_map<std::string, int32_t> idmap;
    for (const auto & [sym, id] : root.at("phoneme_id_map").obj) idmap.emplace(sym, int32_t(id.num));
    return std::make_unique<Frontend>(o.espeak_lib, o.espeak_data, root.at("espeak_voice").str, std::move(idmap),
                                      int64_t(root.at("duration").at("max_tokens").num));
}

struct LoadedParts {
    std::unique_ptr<Model> model;
    std::unique_ptr<Frontend> frontend;
    LoadTimes lt;
};
LoadedParts load_parts(const PhoneOptions & o) {
    LoadedParts p;
    const auto t0 = clk::now();
    double fe_ms = 0;
    auto fe = std::async(std::launch::async, [&o, &fe_ms] {
        const auto a = clk::now();
        auto r = make_frontend(o);
        fe_ms = ms_since(a);
        return r;
    });
    try {
        p.model = std::make_unique<Model>(o.model, o.config);
    } catch (...) {
        try { (void)fe.get(); } catch (...) {}
        throw;
    }
    p.frontend = fe.get();
    p.lt.gguf_ms = p.model->load_ms()[0];
    p.lt.pack_ms = p.model->load_ms()[1];
    p.lt.frontend_ms = fe_ms;
    p.lt.total_ms = ms_since(t0);
    return p;
}

struct PhoneEngine::Impl {
    PhoneOptions opt;
    LoadedParts parts;
    Model & model;
    Frontend & frontend;
    ArenaPool pool;
    clk::time_point t_sched;
    Scheduler sched;
    LoadTimes lt;
    explicit Impl(const PhoneOptions & o)
        : opt(o), parts(load_parts(o)), model(*parts.model), frontend(*parts.frontend), t_sched(clk::now()),
          sched(o.threads < 1 ? 1 : o.threads, 1, o.pin, o.spin_us) {
        lt = parts.lt;
        lt.sched_ms = ms_since(t_sched);
        lt.total_ms += lt.sched_ms;
    }
};

PhoneEngine::PhoneEngine(const PhoneOptions & o) : p_(std::make_unique<Impl>(o)) {}
PhoneEngine::~PhoneEngine() = default;
int PhoneEngine::workers() const { return p_->sched.workers(); }
int PhoneEngine::sample_rate() const { return int(p_->model.config().sample_rate); }
const LoadTimes & PhoneEngine::load_times() const { return p_->lt; }
const PhoneOptions & PhoneEngine::options() const { return p_->opt; }

PhoneResult PhoneEngine::synthesize(const std::string & text, double speed, const PcmSink * sink,
                                    const std::atomic<bool> * cancel, int64_t chunk_size, int units_mode) {
    Impl & m = *p_;
    const bool use_units = units_mode < 0 ? m.opt.units : units_mode > 0;
    if (text.empty()) throw std::invalid_argument("input must not be empty");
    if (!(speed >= 0.5 && speed <= 2.0)) throw std::invalid_argument("speed must be between 0.5 and 2.0");
    const auto t0 = clk::now();
    const float rate_f = 1.0F / static_cast<float>(speed);
    // Same text path as the server (models/sano/src/main.cpp synthesize_impl, buffered):
    // audio.cpp chunking (<= chunk_size codepoints), whitespace bisection over the token cap, pauses.
    struct Piece { size_t pause = 0; std::vector<int32_t> ids; bool is_pause = false; };
    std::vector<Piece> pieces;
    const double sr = double(m.model.config().sample_rate);
    auto add_pause = [&](double seconds) {
        Piece p;
        p.is_pause = true;
        p.pause = size_t(std::llround(seconds * sr));
        pieces.push_back(std::move(p));
    };
    std::function<void(const std::string &, int)> render = [&](const std::string & chunk, int depth) {
        Encoded enc;
        try {
            enc = m.frontend.encode(chunk);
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
    const auto chunks = Frontend::split_text(text, chunk_size > 0 ? chunk_size : m.opt.chunk_size);
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (i != 0) add_pause(Frontend::boundary_pause_seconds(chunks[i - 1]));
        render(chunks[i], 0);
    }
    const auto t1 = clk::now();

    struct Shared {
        std::mutex mu;
        std::condition_variable cv;
        int remaining = 0;
        std::exception_ptr error;
        std::vector<std::vector<float>> audio;
        std::vector<char> done;
    };
    auto sh = std::make_shared<Shared>();
    sh->audio.resize(pieces.size());
    sh->done.assign(pieces.size(), 0);
    std::vector<std::shared_ptr<ChunkJob>> jobs;
    const uint64_t prio = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t0.time_since_epoch()).count());
    PhoneResult r;
    for (size_t i = 0; i < pieces.size(); ++i) {
        if (pieces[i].is_pause) continue;
        r.tokens += pieces[i].ids.size();
        ++sh->remaining;
        auto job = std::make_shared<ChunkJob>(
            m.model, m.pool, pieces[i].ids, double(rate_f), m.sched.workers(),
            [sh, i](std::vector<float> && a, std::exception_ptr e) {
                std::lock_guard<std::mutex> lk(sh->mu);
                if (e && !sh->error) sh->error = e;
                if (!a.empty()) sh->audio[i] = std::move(a);
                sh->done[i] = 1;
                --sh->remaining;
                sh->cv.notify_all();
            },
            m.opt.fuse_banks);
        job->priority = prio;
        job->order = uint32_t(i);
        job->profile = m.opt.profile;
        jobs.push_back(job);
    }
    if (jobs.empty()) throw std::invalid_argument("no speakable text");
    std::vector<std::shared_ptr<StreamState>> streams(pieces.size());
    if (use_units) {
        // exact unit path; oldest-first (edf=false) like --units-buffered
        const int64_t arrival = int64_t(prio);
        size_t ji = 0;
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (pieces[i].is_pause) continue;
            streams[i] = std::make_shared<StreamState>();
            jobs[ji++]->enable_streaming(streams[i], m.opt.unit_frames, arrival, 0, 3, !m.opt.prefix_single, false);
        }
    }
    for (auto & j : jobs) m.sched.submit(j);

    if (!sink) {
        // Buffered (initial path, same bytes and the same single reserve + copy).
        if (use_units) {
            for (size_t i = 0; i < pieces.size(); ++i) {
                if (pieces[i].is_pause) continue;
                StreamState & st = *streams[i];
                std::unique_lock<std::mutex> lk(st.m);
                st.cv.wait(lk, [&] { return st.laid_out || st.finished; });
                if (st.error) std::rethrow_exception(st.error);
                if (r.first_ms < 0 && !st.done.empty()) {
                    st.cv.wait(lk, [&] { return st.done[0] || st.finished; });
                    r.first_ms = ms_since(t0);
                }
                st.cv.wait(lk, [&] { return st.finished; });
                if (st.error) std::rethrow_exception(st.error);
                const size_t n = st.units.empty() ? 0 : size_t(st.units.back().second);
                sh->audio[i].assign(st.audio, st.audio + n);
            }
        }
        {
            std::unique_lock<std::mutex> lk(sh->mu);
            sh->cv.wait(lk, [&] { return sh->remaining == 0; });
        }
        if (sh->error) std::rethrow_exception(sh->error);
        size_t total = 0;
        for (size_t i = 0; i < pieces.size(); ++i) total += pieces[i].is_pause ? pieces[i].pause : sh->audio[i].size();
        r.pcm.reserve(total);
        for (size_t i = 0; i < pieces.size(); ++i) {
            if (pieces[i].is_pause) {
                r.pcm.insert(r.pcm.end(), pieces[i].pause, 0.0f);
                continue;
            }
            for (float s : sh->audio[i]) r.pcm.push_back(std::clamp(s, -1.0F, 1.0F));
        }
        r.samples = r.pcm.size();
        for (auto & j : jobs) {
            r.frames += j->frames();
            for (int g = 0; g < 12; ++g) r.stage_ms[g] += j->times.ms[g];
        }
        r.g2p_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        r.synth_ms = ms_since(t1);
        return r;
    }

    // Streaming to the sink, in order: per unit (units mode) or per text chunk (tiled mode).
    std::vector<float> clamped;
    bool alive = true;
    auto cancel_streams = [&] { for (auto & s : streams) if (s) s->cancelled = true; };
    auto emit = [&](const float * a, size_t n) {
        if (!alive) return;
        if (r.first_ms < 0) r.first_ms = ms_since(t0);
        r.samples += n;
        clamped.resize(n);
        for (size_t k = 0; k < n; ++k) clamped[k] = std::clamp(a[k], -1.0F, 1.0F);
        if (!(*sink)(clamped.data(), n)) { alive = false; cancel_streams(); }
    };
    auto check_cancel = [&] {
        if (alive && cancel && cancel->load(std::memory_order_relaxed)) { alive = false; cancel_streams(); }
    };
    try {
        for (size_t i = 0; i < pieces.size(); ++i) {
            check_cancel();
            if (!alive) break;
            if (pieces[i].is_pause) {
                std::vector<float> z(pieces[i].pause, 0.0f);
                emit(z.data(), z.size());
                continue;
            }
            if (use_units) {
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
                    emit(audio + a, size_t(b - a));
                    check_cancel();
                    lk.lock();
                }
                st.cv.wait(lk, [&] { return st.finished; });
                continue;
            }
            std::vector<float> a;
            {
                std::unique_lock<std::mutex> lk(sh->mu);
                sh->cv.wait(lk, [&] { return sh->done[i] != 0; });
                if (sh->error) std::rethrow_exception(sh->error);
                a = std::move(sh->audio[i]);
            }
            emit(a.data(), a.size());
        }
    } catch (...) {
        cancel_streams();
        std::unique_lock<std::mutex> lk(sh->mu);
        sh->cv.wait(lk, [&] { return sh->remaining == 0; });
        throw;
    }
    {
        std::unique_lock<std::mutex> lk(sh->mu);
        sh->cv.wait(lk, [&] { return sh->remaining == 0; });
    }
    if (sh->error && alive) std::rethrow_exception(sh->error);
    r.cancelled = !alive;
    for (auto & j : jobs) {
        r.frames += j->frames();
        for (int g = 0; g < 12; ++g) r.stage_ms[g] += j->times.ms[g];
    }
    const auto t2 = clk::now();
    r.g2p_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    r.synth_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return r;
}

}  // namespace sano
