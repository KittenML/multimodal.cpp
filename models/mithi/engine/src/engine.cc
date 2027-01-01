// engine.cc - Multimodal.cpp Mithi CPU engine: request slots, CPU allocator (rule v7), pinned OpenMP teams, pieces.
#include "mithi/engine.h"
#include "../../../../core/platform/include/vc/platform/usable_cpus.h"

#include <omp.h>
#if defined(__linux__)
#include <sched.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <map>
#include <mutex>
#include <new>
#include <set>
#include <sstream>
#include <system_error>
#include <thread>

#include <nlohmann/json.hpp>

#include "backend/cpu/ops_neon.hpp"   // kt_conv_6x16, kt_adain_det (tts08 opt-ins)
#include "engine/model.hpp"
#include "frontend.h"
#include "model.h"

namespace mithi {
namespace {

using json = nlohmann::json;

double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Logical CPUs of `allowed` grouped by physical core (sysfs topology), cores ordered by their lowest CPU id.
std::vector<std::vector<int>> core_groups(const std::vector<int>& allowed) {
#if defined(__linux__)
    std::map<std::pair<int, int>, std::vector<int>> g;
    for (int c : allowed) {
        auto rd = [&](const char* f) {
            std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/" + f);
            int v = -1;
            in >> v;
            return v;
        };
        const int pkg = rd("physical_package_id"), core = rd("core_id");
        g[core < 0 ? std::make_pair(0, 1000 + c) : std::make_pair(pkg, core)].push_back(c);
    }
    std::vector<std::vector<int>> out;
    for (auto& [k, v] : g) { std::sort(v.begin(), v.end()); out.push_back(v); }
    std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) { return a[0] < b[0]; });
#else
    std::vector<std::vector<int>> out;
    for (int c : allowed) out.push_back({c});
#endif
    return out;
}

std::vector<int> process_cpus() {
    std::vector<int> out;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof(set), &set);
    for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &set)) out.push_back(c);
#else
    const auto logical = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned c = 0; c < logical; ++c) out.push_back(static_cast<int>(c));
#endif
    return out;
}

// Physical-core allocator (port of the initial cores.py CoreAllocator, in-process): whole free cores (both SMT
// siblings) while the request still wants >= 2 CPUs, then one CPU of an idle core, then any free CPU.
class CoreAllocator {
 public:
    explicit CoreAllocator(const std::vector<int>& cpus) {
        for (auto& g : core_groups(cpus)) groups_.push_back(g);
        for (auto& g : groups_) for (int c : g) all_.push_back(c);
    }
    int logical() const { return (int)all_.size(); }
    int physical() const { return (int)groups_.size(); }
    const std::vector<int>& all() const { return all_; }
    // Claims up to k CPUs; waits (bounded) while none is free, so teams never oversubscribe a CPU.
    std::vector<int> claim(int k, double* waited) {
        std::unique_lock<std::mutex> lk(mu_);
        const double t0 = now_s();
        cv_.wait_for(lk, std::chrono::seconds(30), [&] { return (int)busy_.size() < (int)all_.size(); });
        *waited = now_s() - t0;
        std::vector<int> got;
        auto free_ = [&](int c) { return !busy_.count(c); };
        for (auto& g : groups_) {   // whole free cores
            if (k - (int)got.size() >= (int)g.size() && g.size() >= 2 && std::all_of(g.begin(), g.end(), free_))
                for (int c : g) { got.push_back(c); busy_.insert(c); }
        }
        for (auto& g : groups_)     // one CPU on an otherwise idle core
            if ((int)got.size() < k && std::all_of(g.begin(), g.end(), free_)) { got.push_back(g[0]); busy_.insert(g[0]); }
        for (int c : all_)          // anything left
            if ((int)got.size() < k && free_(c)) { got.push_back(c); busy_.insert(c); }
        return got;
    }
    void release(const std::vector<int>& cpus) {
        std::lock_guard<std::mutex> lk(mu_);
        for (int c : cpus) busy_.erase(c);
        cv_.notify_all();
    }

 private:
    std::vector<std::vector<int>> groups_;
    std::vector<int> all_;
    std::set<int> busy_;
    std::mutex mu_;
    std::condition_variable cv_;
};

struct Job {
    uint64_t id = 0;
    Request req;
    DoneFn done;
    std::atomic<bool> cancelled{false};
    std::atomic<int> cancel_i{0};   // the decoder graph's cooperative cancel flag (InferenceModel::set_cancel_flag)
    double t_submit = 0;
};

struct Completion {
    int status = 0;
    const char* code = nullptr;
    std::string message;
    Result result;
};

class EngineImpl final : public Engine {
 public:
    bool init(const EngineConfig& cfg, std::string* err) {
        cfg_ = cfg;
        model_ = Model::load(cfg.pack_dir, cfg.weights, err);
        if (!model_) return false;
        cpus_ = cfg.cpus.empty() ? process_cpus() : cfg.cpus;
        std::vector<int> compute = cpus_;
        const int wanted = cfg.threads > 0 ? cfg.threads : vc::platform::within_cpu_limit((int)compute.size());
        if (wanted < (int)compute.size()) compute.resize(wanted);
        // Under a limit the CPUs we would pin to are only the first of those we see, and others on this computer may
        // be pinned to the same ones, so the system places the threads.
        pin_ = compute.size() == cpus_.size();
        alloc_ = std::make_unique<CoreAllocator>(compute);
        slots_ = cfg.slots > 0 ? cfg.slots : alloc_->logical();
        if (cfg.rule.rfind("fixed:", 0) == 0) fixed_ = std::max(1, std::atoi(cfg.rule.c_str() + 6));
        if (model_->voice_index(cfg.default_voice) < 0) { *err = "unknown default voice " + cfg.default_voice; return false; }
        const double t0 = now_s();
        fe_ = std::make_unique<FrontEndPool>(cfg.helper_python, cfg.helper_script, cfg.assets_dir, cfg.helpers,
                                             cfg.helper_cpus.empty() ? cpus_ : cfg.helper_cpus);
        if (!fe_->start(err)) return false;
        // tts08 opt-ins from the Kokoro CPU lane (the iSTFTNet decoder stage's owner; models/kitten_tts/tts08, default-off for
        // other models, process-wide): kt_conv_6x16 = 6x16 AVX2 conv tile (same FMAs in the same order as the 4x24
        // tile: identical values), kt_adain_det = AdaIN statistics in fixed 256-row blocks (output bytes do not depend
        // on the team size, so c1 (10 threads) and c64 (1 thread) give the same PCM). MITHI_CONV_6X16=0 /
        // MITHI_ADAIN_DET=0 turn them off (A/B screens only).
        auto env_on = [](const char* k) { const char* v = std::getenv(k); return !(v && v[0] == '0'); };
        kt_conv_6x16 = env_on("MITHI_CONV_6X16");
        kt_adain_det = env_on("MITHI_ADAIN_DET");
        // One tts08 graph instance per slot (activations, scratch); every instance after the first points its packed
        // weights at the first one's (InferenceModel::share_weights_from, byte-compared): one ~213 MB decoder weight
        // copy instead of one per slot.
        decoders_.resize(slots_);
        for (int i = 0; i < slots_; ++i) {
            decoders_[i] = model_->new_decoder();
            if (i > 0 && env_on("MITHI_SHARE_WEIGHTS")) shared_bytes_ += decoders_[i]->share_weights_from(*decoders_[0]).bytes;
        }
        load_s_ = now_s() - t0;
        for (int i = 0; i < slots_; ++i) threads_.emplace_back([this, i] { slot_loop(i); });
        return true;
    }

    ~EngineImpl() override { shutdown(); }

    bool submit(const Request& r, DoneFn done, uint64_t* id, int* http, std::string* code, std::string* msg) override {
        auto fail = [&](int h, const char* c, std::string m) { *http = h; *code = c; *msg = std::move(m); return false; };
        if (stop_) return fail(503, "service_unavailable", "engine is shutting down");
        if (r.text.find_first_not_of(" \t\r\n") == std::string::npos) return fail(400, "invalid_input", "input is empty");
        const std::string lang = r.lang.empty() ? cfg_.default_lang : r.lang;
        if (!model_->has_language(lang) || model_->writer_lang_index(lang) < 0)
            return fail(400, "invalid_language", "unsupported language " + lang);
        const std::string voice = r.voice.empty() ? cfg_.default_voice : r.voice;
        if (model_->voice_index(voice) < 0) return fail(400, "voice_not_found", "unknown voice " + voice);
        auto j = std::make_shared<Job>();
        j->req = r;
        j->req.lang = lang;
        j->req.voice = voice;
        j->done = std::move(done);
        j->t_submit = now_s();
        {
            std::lock_guard<std::mutex> lk(mu_);
            j->id = next_id_++;
            jobs_[j->id] = j;
            queue_.push_back(j);
        }
        cv_.notify_one();
        *id = j->id;
        return true;
    }

    void cancel(uint64_t id) override {
        std::shared_ptr<Job> j;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = jobs_.find(id);
            if (it == jobs_.end()) return;
            j = it->second;
        }
        j->cancel_i = 1;
        j->cancelled = true;
    }

    std::string info_json() const override {
        json v = json::array();
        for (auto& s : model_->voices()) v.push_back(s);
        return json{{"engine", "multimodal-mithi-cpu"}, {"model", "Oomni/mithi-v1-flash"}, {"sample_rate", 24000},
                    {"voices", v}, {"languages", model_->languages()}, {"default_voice", cfg_.default_voice},
                    {"slots", slots_}, {"cpus", cpus_}, {"rule", cfg_.rule}, {"helpers", fe_ ? fe_->size() : 0},
                    {"physical_cores", alloc_->physical()}, {"load_s", load_s_}, {"small_weight_bytes", model_->weight_bytes()},
                    {"decoder_weight_bytes_shared", shared_bytes_}, {"conv_6x16", kt_conv_6x16}, {"adain_det", kt_adain_det},
                    {"dtype", "float32"}, {"tier", "X"},
                    {"frontend", "publisher Python front end in out-of-process helpers (Maya norm, misaki/espeak-ng, SentencePiece)"},
                    {"stages", "IndicBERT, writer encoder, KV-cached writer + exact torch-CPU sampler, decode(), text encoder, "
                               "SineGen/STFT: native C++; decoder: tts08 CPU graph (fp32)"},
                    {"manifest", json::parse(model_->manifest_json())}}
            .dump();
    }

    std::string stats_json() const override {
        std::lock_guard<std::mutex> lk(mu_);
        return json{{"active_requests", active_}, {"queued_requests", (int)queue_.size()}, {"requests_done", done_},
                    {"requests_failed", failed_}, {"requests_cancelled", cancelled_},
                    {"frontend_restarts", fe_ ? fe_->restarts() : 0}}
            .dump();
    }

    void shutdown() override {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stop_) return;
            stop_ = true;
            for (auto& [id, j] : jobs_) { j->cancel_i = 1; j->cancelled = true; }
        }
        cv_.notify_all();
        if (fe_) fe_->stop();
        for (auto& t : threads_) if (t.joinable()) t.join();
        std::deque<std::shared_ptr<Job>> left;
        {
            std::lock_guard<std::mutex> lk(mu_);
            left.swap(queue_);
            jobs_.clear();
        }
        for (auto& j : left) j->done(503, "service_unavailable", "engine shut down", Result{});
    }

 private:
    int want_cpus(int n) const {
        if (fixed_) return fixed_;
        const int L = alloc_->logical(), P = alloc_->physical();
        if (cfg_.rule == "even") return std::max(1, L / std::max(1, n));
        // v7 (initial screens): alone -> every logical CPU; 2..P requests -> L / n (whole SMT pairs); more -> 1 CPU
        if (n <= 1) return L;
        if (n <= P) return std::max(1, L / n);
        return 1;
    }

    void slot_loop(int slot) {
        omp_set_dynamic(0);
        for (;;) {
            std::shared_ptr<Job> j;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (stop_) return;
                j = queue_.front();
                queue_.pop_front();
                ++active_;
            }
            Completion completion;
#if defined(__linux__) && !defined(__ANDROID__)
            // Scope the OpenMP team to the request worker so idle slots do not retain teams.
            std::thread worker;
            try {
                worker = std::thread([this, slot, &j, &completion] {
                    omp_set_dynamic(0);
                    completion = run(slot, *j);
                });
            } catch (const std::system_error&) {
                // The OS could not start a worker. Let the slot handle the request.
            } catch (const std::bad_alloc&) {
                // The worker could not allocate its callable state. Use the same fallback.
            }
            if (worker.joinable()) {
                worker.join();
            } else {
                completion = run(slot, *j);
            }
#else
            completion = run(slot, *j);
#endif
            // Deliver completion on the persistent slot after request resources have been released.
            finish(*j, completion.status, completion.code, completion.message, std::move(completion.result));
            {
                std::lock_guard<std::mutex> lk(mu_);
                --active_;
                jobs_.erase(j->id);
            }
        }
    }

    void finish(Job& j, int http, const char* code, const std::string& msg, Result&& r) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (http == 200) ++done_;
            else if (http == 499) ++cancelled_;
            else ++failed_;
        }
        j.done(http, code, msg, std::move(r));
    }

    Completion run(int slot, Job& j) {
        const double t0 = now_s();
        if (j.cancelled) return {499, "request_cancelled", "cancelled", {}};
        Settings s = model_->defaults();
        s.pin = pin_;
        if (j.req.writer_temp) s.writer_temp = *j.req.writer_temp;
        if (j.req.top_p) s.top_p = *j.req.top_p;
        const uint64_t seed = j.req.seed ? *j.req.seed : s.seed;
        // 1. text front end (out of process)
        std::vector<Piece> pieces;
        std::string err;
        bool user_error = false;
        if (!fe_->run(j.req.text, j.req.lang, s.max_phonemes, &pieces, &err, &user_error))
            return {user_error ? 400 : 500, user_error ? "invalid_input" : "speech_generation_failed", std::move(err), {}};
        if (pieces.empty()) return {400, "invalid_input", "no speakable text", {}};
        const double t_fe = now_s();
        if (j.cancelled) return {499, "request_cancelled", "cancelled", {}};
        // 2. CPUs for this request (rule v7), team pinned one thread per CPU (not under a limit)
        int n;
        {
            std::lock_guard<std::mutex> lk(mu_);
            n = std::min(slots_, active_ + (int)queue_.size());
        }
        double waited = 0;
        std::vector<int> cpus = alloc_->claim(want_cpus(n), &waited);
        if (cpus.empty()) cpus = {alloc_->all()[slot % alloc_->logical()]};   // allocator timeout: never an empty team
        bind_team(cpus, pin_);
        const int threads = (int)cpus.size();   // synth_piece re-pins the team before its parallel stages
        Result res;
        PieceTiming tm;
        std::vector<float> audio;
        int status = 200;
        const char* code = "ok";
        std::string msg;
        // The decoder pass stops before its next graph node when the request is cancelled (tts08 cooperative cancel,
        // kokoro-cpu eff16f6): work after a cancel is at most one node, not one whole decoder pass.
        decoders_[slot]->set_cancel_flag(&j.cancel_i);
        try {
            const int spk = model_->voice_index(j.req.voice), lang = model_->writer_lang_index(j.req.lang);
            const size_t gap = (size_t)std::llround(s.gap_s * 24000);   // int(gap * SR)
            for (size_t p = 0; p < pieces.size(); ++p) {
                if (j.cancelled) { status = 499; code = "request_cancelled"; msg = "cancelled"; break; }
                PieceTrace tr;
                auto a = model_->synth_piece(pieces[p], spk, lang, spk, s, seed, cpus, *decoders_[slot], &tm,
                                             cfg_.trace ? &tr : nullptr, &j.cancelled);
                if (p > 0) audio.insert(audio.end(), gap, 0.f);
                audio.insert(audio.end(), a.begin(), a.end());
                if (cfg_.trace) { res.dec_ids.push_back(tr.dec_ids); res.codes.push_back(tr.codes); }
            }
        } catch (const Cancelled&) {
            status = 499;
            code = "request_cancelled";
            msg = "cancelled";
        } catch (const InferenceCancelled&) {
            status = 499;
            code = "request_cancelled";
            msg = "cancelled";
        } catch (const std::exception& e) {
            status = 500;
            code = "speech_generation_failed";
            msg = e.what();
        }
        decoders_[slot]->set_cancel_flag(nullptr);
        alloc_->release(cpus);
        const double t_end = now_s();
        if (status == 200) {
            res.pcm.resize(audio.size());
            for (size_t i = 0; i < audio.size(); ++i) {   // np.clip(-1,1) then clip(rint(x * 32768), -32768, 32767)
                double x = std::min(1.0, std::max(-1.0, (double)audio[i]));
                double v = std::nearbyint(x * 32768.0);
                res.pcm[i] = (int16_t)std::min(32767.0, std::max(-32768.0, v));
            }
        }
        json tj{{"rid", j.id}, {"slot", slot}, {"inflight", n}, {"threads", threads}, {"cpus", cpus},
                {"queue_s", t0 - j.t_submit}, {"frontend_s", t_fe - t0}, {"claim_wait_s", waited}, {"bert_s", tm.bert},
                {"read_s", tm.read}, {"writer_s", tm.writer}, {"textenc_s", tm.textenc}, {"source_s", tm.source},
                {"decoder_s", tm.decoder}, {"total_s", t_end - t0}, {"pieces", pieces.size()}, {"n_dec", tm.n_dec},
                {"audio_s", audio.size() / 24000.0}};
        res.timing_json = tj.dump();
        if (cfg_.timing_log) std::fprintf(stderr, "{\"event\":\"mithi_request\",%s\n", res.timing_json.c_str() + 1);
        return {status, code, std::move(msg), std::move(res)};
    }

    EngineConfig cfg_;
    std::unique_ptr<Model> model_;
    std::unique_ptr<FrontEndPool> fe_;
    std::unique_ptr<CoreAllocator> alloc_;
    std::vector<int> cpus_;
    bool pin_ = true;
    std::vector<std::unique_ptr<InferenceModel>> decoders_;
    std::vector<std::thread> threads_;
    int slots_ = 1, fixed_ = 0;
    size_t shared_bytes_ = 0;
    double load_s_ = 0;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::map<uint64_t, std::shared_ptr<Job>> jobs_;
    uint64_t next_id_ = 1;
    int active_ = 0;
    long done_ = 0, failed_ = 0, cancelled_ = 0;
    std::atomic<bool> stop_{false};
};

}  // namespace

std::unique_ptr<Engine> Engine::create(const EngineConfig& cfg, std::string* err) {
    auto e = std::make_unique<EngineImpl>();
    if (!e->init(cfg, err)) return nullptr;
    return e;
}

}  // namespace mithi
