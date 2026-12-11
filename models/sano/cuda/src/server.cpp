// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
//
// sano_server: one process, one CUDA context, one GPU worker that drains every
// queued request into one ragged batch per step. Connection threads run the
// eSpeak front end concurrently with the GPU. OpenAI-style
// POST /v1/audio/speech (response_format wav|pcm), GET /health, /identity,
// /metrics. Placeholder for the implementation server (see lane DECISIONS.md #6).
#include "engine.h"
#include "frontend.h"
#include "json_lite.h"
#include "pack.h"
#include "text_modes.h"
#ifdef SANO_WITH_ARMS
#include "arms.h"
#endif

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <fstream>
#include <future>
#include <map>
#include <random>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifndef SANO_ENGINE_REVISION
#define SANO_ENGINE_REVISION "unknown"
#endif

using namespace sano;

namespace {

struct Job {
    std::vector<int32_t> ids;
    Window window;
    std::promise<Result> done;
};

struct Scheduler {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job *> queue;
    std::function<std::vector<Result>(const std::vector<const std::vector<int32_t> *> &, const std::vector<Window> &)> synth;
    int max_batch = 64;
    std::atomic<long long> completed{0}, batches{0}, failed{0};
    std::atomic<long long> batch_hist[8] = {};

    void run() {
        for (;;) {
            std::vector<Job *> jobs;
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&] { return !queue.empty(); });
                while (!queue.empty() && static_cast<int>(jobs.size()) < max_batch) {
                    jobs.push_back(queue.front());
                    queue.pop_front();
                }
            }
            std::vector<const std::vector<int32_t> *> b;
            std::vector<Window> w;
            for (auto * j : jobs) { b.push_back(&j->ids); w.push_back(j->window); }
            try {
                auto res = synth(b, w);
                for (size_t i = 0; i < jobs.size(); ++i) jobs[i]->done.set_value(std::move(res[i]));
                completed += static_cast<long long>(jobs.size());
            } catch (...) {
                for (auto * j : jobs) j->done.set_exception(std::current_exception());
                failed += static_cast<long long>(jobs.size());
            }
            ++batches;
            int bucket = 0;
            for (size_t n = jobs.size(); n > 1 && bucket < 7; n >>= 1) ++bucket;
            ++batch_hist[bucket];
        }
    }
    Result submit(std::vector<int32_t> ids, Window window = {}) {
        Job job;
        job.ids = std::move(ids);
        job.window = window;
        auto fut = job.done.get_future();
        {
            std::lock_guard<std::mutex> lock(mu);
            queue.push_back(&job);
        }
        cv.notify_one();
        return fut.get();
    }
};

struct Server {
    Scheduler * sched = nullptr;
    const Frontend * fe = nullptr;
    std::string identity;
    int sample_rate = 22050;
    std::string default_text_mode = "reference";
    int64_t stream_first_frames = 32;
    std::atomic<long long> http_requests{0};
};

bool send_all(int fd, const char * p, size_t n) {
    while (n > 0) {
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) return false;
        p += w;
        n -= static_cast<size_t>(w);
    }
    return true;
}

bool respond(int fd, int code, const char * reason, const std::string & type, const std::string & body) {
    char head[256];
    const int n = std::snprintf(head, sizeof head,
                                "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n",
                                code, reason, type.c_str(), body.size());
    return send_all(fd, head, static_cast<size_t>(n)) && send_all(fd, body.data(), body.size());
}

std::string wav_bytes(const std::vector<int16_t> & pcm, int rate) {
    const uint32_t data = static_cast<uint32_t>(pcm.size() * 2);
    std::string out(44 + data, '\0');
    auto put32 = [&](size_t at, uint32_t v) { std::memcpy(&out[at], &v, 4); };
    auto put16 = [&](size_t at, uint16_t v) { std::memcpy(&out[at], &v, 2); };
    std::memcpy(&out[0], "RIFF", 4);
    put32(4, 36 + data);
    std::memcpy(&out[8], "WAVEfmt ", 8);
    put32(16, 16);
    put16(20, 1);
    put16(22, 1);
    put32(24, static_cast<uint32_t>(rate));
    put32(28, static_cast<uint32_t>(rate) * 2);
    put16(32, 2);
    put16(34, 16);
    std::memcpy(&out[36], "data", 4);
    put32(40, data);
    std::memcpy(&out[44], pcm.data(), data);
    return out;
}

void handle_connection(Server * srv, int fd) {
    std::string buf;
    char tmp[65536];
    for (;;) {
        size_t header_end;
        while ((header_end = buf.find("\r\n\r\n")) == std::string::npos) {
            const ssize_t r = ::recv(fd, tmp, sizeof tmp, 0);
            if (r <= 0) { ::close(fd); return; }
            buf.append(tmp, static_cast<size_t>(r));
            if (buf.size() > (1 << 20)) { ::close(fd); return; }
        }
        const std::string head = buf.substr(0, header_end);
        size_t content_length = 0;
        {
            std::string lower = head;
            for (auto & c : lower) c = static_cast<char>(tolower(static_cast<unsigned char>(c)));
            const auto p = lower.find("\r\ncontent-length:");
            if (p != std::string::npos) content_length = std::stoul(lower.substr(p + 17));
        }
        if (content_length > (1 << 20)) { respond(fd, 413, "Too Large", "application/json", "{\"error\":\"body too large\"}"); ::close(fd); return; }
        while (buf.size() < header_end + 4 + content_length) {
            const ssize_t r = ::recv(fd, tmp, sizeof tmp, 0);
            if (r <= 0) { ::close(fd); return; }
            buf.append(tmp, static_cast<size_t>(r));
        }
        const std::string body = buf.substr(header_end + 4, content_length);
        buf.erase(0, header_end + 4 + content_length);
        const auto sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
        const std::string method = head.substr(0, sp1);
        std::string path = head.substr(sp1 + 1, sp2 - sp1 - 1);
        if (auto q = path.find('?'); q != std::string::npos) path.resize(q);
        ++srv->http_requests;
        bool ok = true;
        if (method == "GET" && path == "/health") {
            ok = respond(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}");
        } else if (method == "GET" && path == "/identity") {
            ok = respond(fd, 200, "OK", "application/json", srv->identity);
        } else if (method == "GET" && path == "/metrics") {
            const long long c = srv->sched->completed.load();
            std::string m = "{\"completed\":" + std::to_string(c) + ",\"failed\":" + std::to_string(srv->sched->failed.load()) +
                            ",\"batches\":" + std::to_string(srv->sched->batches.load()) + ",\"batch_hist_log2\":[";
            for (int i = 0; i < 8; ++i) m += (i ? "," : "") + std::to_string(srv->sched->batch_hist[i].load());
            m += "],\"replicas\":[{\"completed\":" + std::to_string(c) + "}]}";
            ok = respond(fd, 200, "OK", "application/json", m);
        } else if (method == "POST" && path == "/v1/audio/speech") {
            const auto text = json::get_string(body, "input");
            const std::string fmt = json::get_string(body, "response_format").value_or("wav");
            const double speed = json::get_number(body, "speed").value_or(1.0);
            if (!text || text->empty()) {
                ok = respond(fd, 400, "Bad Request", "application/json", "{\"error\":\"input required\"}");
            } else if (speed != 1.0) {
                ok = respond(fd, 400, "Bad Request", "application/json", "{\"error\":\"only speed 1.0 is supported\"}");
            } else if (fmt != "wav" && fmt != "pcm") {
                ok = respond(fd, 400, "Bad Request", "application/json", "{\"error\":\"response_format must be wav or pcm\"}");
            } else {
                const bool stream = json::get_bool(body, "stream").value_or(false);
                if (stream && fmt == "pcm") {
                    // Exact halo-windowed streaming: a small urgent first unit, then the rest.
                    try {
                        auto ids = srv->fe->encode(*text, nullptr, false);
                        Result first = srv->sched->submit(ids, Window{0, srv->stream_first_frames});
                        const char * head = "HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n";
                        auto chunk = [&](const std::vector<int16_t> & pcm) {
                            if (pcm.empty()) return true;
                            char len[32];
                            const int n = std::snprintf(len, sizeof len, "%zx\r\n", pcm.size() * 2);
                            return send_all(fd, len, static_cast<size_t>(n)) &&
                                   send_all(fd, reinterpret_cast<const char *>(pcm.data()), pcm.size() * 2) &&
                                   send_all(fd, "\r\n", 2);
                        };
                        ok = send_all(fd, head, std::strlen(head)) && chunk(first.pcm);
                        int64_t at = srv->stream_first_frames;
                        while (ok && at < first.frames) {
                            Result part = srv->sched->submit(ids, Window{at, -1});
                            ok = chunk(part.pcm);
                            at = first.frames;
                        }
                        ok = ok && send_all(fd, "0\r\n\r\n", 5);
                    } catch (const std::exception & e) {
                        ok = respond(fd, 500, "Internal Server Error", "application/json",
                                     std::string("{\"error\":\"") + json::escape(e.what()) + "\"}");
                    }
                    if (!ok) { ::close(fd); return; }
                    continue;
                }
                try {
                    const std::string mode = json::get_string(body, "text_mode").value_or(srv->default_text_mode);
                    Result r;
                    if (mode == "production") {
                        std::vector<std::pair<std::vector<int32_t>, double>> pieces;
                        const auto chunks = split_text(*text, 280);
                        for (size_t c = 0; c < chunks.size(); ++c) {
                            encode_production(*srv->fe, chunks[c], 0, pieces);
                            if (c + 1 < chunks.size()) pieces.back().second = boundary_pause_seconds(chunks[c]);
                        }
                        for (auto & piece : pieces) {
                            Result part = srv->sched->submit(std::move(piece.first));
                            r.pcm.insert(r.pcm.end(), part.pcm.begin(), part.pcm.end());
                            r.pcm.insert(r.pcm.end(), static_cast<size_t>(std::llround(piece.second * srv->sample_rate)), 0);
                        }
                    } else if (mode == "reference") {
                        r = srv->sched->submit(srv->fe->encode(*text, nullptr, false));
                    } else {
                        throw std::runtime_error("text_mode must be reference or production");
                    }
                    if (fmt == "wav") {
                        ok = respond(fd, 200, "OK", "audio/wav", wav_bytes(r.pcm, srv->sample_rate));
                    } else {
                        ok = respond(fd, 200, "OK", "audio/pcm",
                                     std::string(reinterpret_cast<const char *>(r.pcm.data()), r.pcm.size() * 2));
                    }
                } catch (const std::exception & e) {
                    ok = respond(fd, 500, "Internal Server Error", "application/json",
                                 std::string("{\"error\":\"") + json::escape(e.what()) + "\"}");
                }
            }
        } else {
            ok = respond(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}");
        }
        if (!ok) { ::close(fd); return; }
    }
}

}  // namespace

int main(int argc, char ** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const char * k, const std::string & d = "") { auto it = a.find(k); return it == a.end() ? d : it->second; };
    signal(SIGPIPE, SIG_IGN);
    try {
        const auto t_load = std::chrono::steady_clock::now();
        Pack pack = load_pack(get("--pack"));
        const std::string backend = get("--backend", "vc");
        EngineOptions eo;
        eo.arith = get("--arith", "exact") == "fast" ? Arith::kFast : Arith::kExact;
        eo.max_frames = std::stoll(get("--max-frames", "16384"));
        Frontend fe(get("--espeak-lib"), get("--espeak-data"), pack.config.at("espeak_voice"), pack.phoneme_ids,
                    pack.cfg_i("duration_max_tokens"));
        std::unique_ptr<Engine> engine;
        Scheduler sched;
        std::string arm_desc;
        if (backend == "vc") {
            engine = std::make_unique<Engine>(pack, eo);
            Engine * e = engine.get();
            sched.synth = [e](const std::vector<const std::vector<int32_t> *> & b, const std::vector<Window> & w) {
                return e->synthesize(b, w);
            };
        } else {
#ifdef SANO_WITH_ARMS
            arms::ArmOptions ao;
            ao.kind = backend;
            ao.model_dir = get("--arm-dir");
            ao.max_rows = std::stoi(get("--arm-max-rows", "32"));
            ao.max_frames_p0 = std::stoll(get("--arm-max-frames-p0", "1024"));
            ao.pad_frames = std::stoi(get("--arm-pad-frames", "32"));
            ao.pad_rows_pow2 = get("--arm-pad-rows-pow2", "0") == "1";
            ao.ort_algo = get("--ort-algo", "EXHAUSTIVE");
            ao.ort_pad_nc1d = get("--ort-pad-nc1d", "1") == "1";
            ao.max_tokens = pack.cfg_i("duration_max_tokens");
            ao.length_scale = static_cast<float>(pack.cfg_d("duration_length_scale"));
            ao.max_duration = static_cast<int>(pack.cfg_i("duration_max_frames"));
            ao.dur_vocab = static_cast<int>(pack.cfg_i("duration_vocab"));
            ao.ac_vocab = static_cast<int>(pack.cfg_i("acoustic_vocab"));
            ao.vendor_workers = std::stoi(get("--vendor-workers", "10"));
            sched.synth = arms::make_arm(ao, &arm_desc);
#else
            throw std::runtime_error("--backend " + backend + " needs a build with SANO_WITH_ARMS");
#endif
        }
        // warm up (module load, smem attributes; for arms: kernel/algorithm selection over the batch shapes)
        {
            auto ids = fe.encode("Warm up the engine.");
            std::vector<const std::vector<int32_t> *> b{&ids};
            sched.synth(b, {});
            const std::string wf = get("--warmup-file");
            if (!wf.empty()) {
                std::vector<std::vector<int32_t>> texts;
                std::ifstream in(wf);
                for (std::string line; std::getline(in, line);) {
                    auto t = json::get_string(line, "text");
                    if (t) texts.push_back(fe.encode(*t, nullptr, false));
                }
                const int reps = std::stoi(get("--warmup-reps", "8"));
                std::mt19937 rng(1234);
                for (int bs = 1; bs <= std::stoi(get("--max-batch", "64")) && !texts.empty(); bs *= 2) {
                    const auto tb = std::chrono::steady_clock::now();
                    for (int k = 0; k < reps; ++k) {
                        std::vector<const std::vector<int32_t> *> wb;
                        for (int j = 0; j < bs; ++j) wb.push_back(&texts[rng() % texts.size()]);
                        sched.synth(wb, {});
                    }
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb).count();
                    std::fprintf(stderr, "warmup batch %d: %.3f ms/batch, %.2f req/s (%d reps, no HTTP/G2P)\n", bs,
                                 ms / reps, 1e3 * bs * reps / ms, reps);
                }
            }
            if (get("--exit-after-warmup", "0") == "1") return 0;   // offline bench / profiling of any backend
        }
        sched.max_batch = std::stoi(get("--max-batch", "64"));
        std::thread gpu([&] { sched.run(); });
        gpu.detach();
        Server srv;
        srv.sched = &sched;
        srv.fe = &fe;
        srv.default_text_mode = get("--text-mode", "reference");
        srv.stream_first_frames = std::stoll(get("--stream-first-frames", "32"));
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load).count();
        srv.identity = std::string("{\"model\":\"") + get("--model-name", "sano-multimodal-f32") +
                       "\",\"hf_model\":\"ampixa/sanoTTS\",\"model_revision\":\"4a8194aa1dd958033ee449b3ad30c37e536b216e\","
                       "\"engine\":\"" + std::string(backend == "vc" ? "multimodal-sano-cuda" : "sano-arm-" + backend) + "\",\"engine_version\":\"" SANO_ENGINE_REVISION "\"," + (arm_desc.empty() ? std::string() : arm_desc + ",") +
                       "\"dtype\":\"float32\",\"weight_storage\":\"float16 widened to float32 (exact)\",\"quant\":\"none\","
                       "\"arith\":\"" + (backend == "vc" ? get("--arith", "exact") : std::string("runtime")) + "\",\"text_mode\":\"" + get("--text-mode", "reference") + "\",\"voice\":\"amy\",\"sample_rate\":22050,"
                       "\"model_sha256\":\"" + pack.config.at("weights_sha256") + "\","
                       "\"batching\":\"" + std::string(backend == "vc" ? "one process, ragged cross-request batches" : backend == "vendor" ? "one process, cross-request batches split over CPU workers" : "one process, cross-request batches, length-sorted padded row groups with masks") + "\",\"max_batch\":" + std::to_string(sched.max_batch) +
                       ",\"max_frames\":" + std::to_string(eo.max_frames) + ",\"generation_mode\":\"buffered\","
                       "\"seed_policy\":\"not_applicable_deterministic_amy_piperlite\",\"model_instances\":1,"
                       "\"threads\":1,\"backend_requested\":\"cuda\","
                       "\"load_seconds\":" + std::to_string(load_s) + "}";
        const int port = std::stoi(get("--port", "8130"));
        const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        int one = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (::bind(lfd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) { perror("bind"); return 1; }
        if (::listen(lfd, 1024) != 0) { perror("listen"); return 1; }
        std::fprintf(stderr, "sano_server ready on 127.0.0.1:%d (load %.2f s)\n", port, load_s);
        for (;;) {
            const int fd = ::accept(lfd, nullptr, nullptr);
            if (fd < 0) continue;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
            std::thread(handle_connection, &srv, fd).detach();
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "sano_server error: %s\n", e.what());
        return 1;
    }
}
