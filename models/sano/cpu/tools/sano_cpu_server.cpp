// SPDX-License-Identifier: Apache-2.0
// sano_cpu_server (was multimodal-sano): the initial standalone HTTP server over the Sano CPU engine. Kept as the
// parity reference for the Multimodal.cpp plugin (same engine, own minimal HTTP), and for --synth-jsonl / --bench.
//   POST /v1/audio/speech  {"input", "response_format": "wav"|"pcm", "speed", "text_chunk_size"}
//   GET  /health, /identity, /metrics
// Modes: --serve (default), --synth-jsonl FILE --out-dir DIR, --bench.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "../../src/engine.h"

namespace sano {

// ---- HTTP ---------------------------------------------------------------------
bool send_all(int fd, const char * p, size_t n) {
    while (n) {
        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        p += k;
        n -= size_t(k);
    }
    return true;
}

bool respond(int fd, int code, const char * reason, const std::string & ctype, const std::string & body, bool keep) {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + reason + "\r\nContent-Type: " + ctype +
                    "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: " +
                    (keep ? "keep-alive" : "close") + "\r\n\r\n";
    return send_all(fd, h.data(), h.size()) && send_all(fd, body.data(), body.size());
}

std::string lower(std::string s) {
    for (auto & c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

void serve_connection(Engine & eng, int fd) {
    std::string buf;
    char tmp[65536];
    while (true) {
        size_t hdr_end;
        while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > 65536) { ::close(fd); return; }
            const ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
            if (k <= 0) { ::close(fd); return; }
            buf.append(tmp, size_t(k));
        }
        std::istringstream hs(buf.substr(0, hdr_end));
        std::string line, method, path, version;
        std::getline(hs, line);
        {
            std::istringstream ls(line);
            ls >> method >> path >> version;
        }
        size_t content_length = 0;
        bool keep = version == "HTTP/1.1";
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string k = lower(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            while (!v.empty() && v.front() == ' ') v.erase(v.begin());
            if (k == "content-length") content_length = size_t(std::stoull(v));
            else if (k == "connection") keep = lower(v) != "close";
        }
        if (content_length > (8u << 20)) { respond(fd, 413, "Payload Too Large", "application/json", "{}", false); ::close(fd); return; }
        buf.erase(0, hdr_end + 4);
        while (buf.size() < content_length) {
            const ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
            if (k <= 0) { ::close(fd); return; }
            buf.append(tmp, size_t(k));
        }
        const std::string body = buf.substr(0, content_length);
        buf.erase(0, content_length);
        bool ok = true;
        if (method == "GET" && path == "/health") {
            ok = respond(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}", keep);
        } else if (method == "GET" && path == "/identity") {
            ok = respond(fd, 200, "OK", "application/json", eng.identity(), keep);
        } else if (method == "GET" && path == "/metrics") {
            const std::string m = "{\"completed\":" + std::to_string(eng.completed()) + ",\"inflight\":" +
                                  std::to_string(eng.inflight()) + ",\"rejected\":" + std::to_string(eng.rejected()) +
                                  ",\"replicas\":[{\"completed\":" + std::to_string(eng.completed()) + "}]}";
            ok = respond(fd, 200, "OK", "application/json", m, keep);
        } else if (method == "POST" && path == "/v1/audio/speech" && !eng.admit()) {
            const std::string b = "{\"error\":\"server at capacity\"}";
            const std::string h = std::string("HTTP/1.1 429 Too Many Requests\r\nContent-Type: application/json\r\nRetry-After: 1\r\nContent-Length: ") +
                                  std::to_string(b.size()) + "\r\nConnection: " + (keep ? "keep-alive" : "close") + "\r\n\r\n";
            ok = send_all(fd, h.data(), h.size()) && send_all(fd, b.data(), b.size());
        } else if (method == "POST" && path == "/v1/audio/speech") {
            struct Release { Engine & e; ~Release() { e.release(); } } release_guard{eng};
            try {
                const json::Value req = json::parse(body);
                const json::Value * in = req.find("input");
                if (!in || in->kind != json::Value::String) throw std::runtime_error("input must be a string");
                std::string fmt = "wav";
                if (const auto * f = req.find("response_format")) fmt = f->str;
                if (fmt != "wav" && fmt != "pcm") throw std::runtime_error("response_format must be wav or pcm");
                double speed = 1.0;
                if (const auto * s = req.find("speed")) speed = s->num;
                int64_t chunk = eng.options().default_chunk;
                if (const auto * c = req.find("text_chunk_size")) chunk = int64_t(c->num);
                if (chunk <= 0) throw std::runtime_error("text_chunk_size must be positive");
                bool stream = false;
                if (const auto * st = req.find("stream")) stream = st->kind == json::Value::Bool && st->b;
                if (stream && fmt != "pcm") throw std::runtime_error("stream=true requires response_format=pcm");
                if (stream) {
                    bool headers_sent = false;
                    Engine::Sink sink = [&](const int16_t * p, size_t n) {
                        if (!headers_sent) {
                            const std::string h = std::string("HTTP/1.1 200 OK\r\nContent-Type: audio/pcm\r\nTransfer-Encoding: chunked\r\nConnection: ") +
                                                  (keep ? "keep-alive" : "close") + "\r\n\r\n";
                            if (!send_all(fd, h.data(), h.size())) return false;
                            headers_sent = true;
                        }
                        if (n == 0) return true;
                        char hex[32];
                        const int k = std::snprintf(hex, sizeof hex, "%zx\r\n", n * 2);
                        return send_all(fd, hex, size_t(k)) &&
                               send_all(fd, reinterpret_cast<const char *>(p), n * 2) && send_all(fd, "\r\n", 2);
                    };
                    try {
                        Result r = eng.synthesize(in->str, speed, chunk, &sink);
                        ok = headers_sent && send_all(fd, "0\r\n\r\n", 5);
                        if (eng.options().profile)
                            std::fprintf(stderr, "[TIMING] stream frames=%lld first_ms=%.2f wall_ms=%.2f\n", (long long)r.frames, r.first_ms, r.ms);
                    } catch (...) {
                        if (headers_sent) { ::close(fd); return; }  // cannot report an error mid-stream
                        throw;
                    }
                    if (!ok || !keep) { ::close(fd); return; }
                    continue;
                }
                Result r = eng.synthesize(in->str, speed, chunk);
                if (fmt == "wav") {
                    ok = respond(fd, 200, "OK", "audio/wav", wav_bytes(r.pcm, 22050), keep);
                } else {
                    ok = respond(fd, 200, "OK", "audio/pcm",
                                 std::string(reinterpret_cast<const char *>(r.pcm.data()), r.pcm.size() * 2), keep);
                }
                if (eng.options().profile) {
                    std::fprintf(stderr, "[TIMING] frames=%lld wall_ms=%.2f cpu_ms front=%.2f frame=%.2f pre=%.2f up=%.2f/%.2f/%.2f bank=%.2f/%.2f/%.2f post=%.2f\n",
                                 (long long)r.frames, r.ms, r.times.ms[0], r.times.ms[1], r.times.ms[2], r.times.ms[4],
                                 r.times.ms[5], r.times.ms[6], r.times.ms[7], r.times.ms[8], r.times.ms[9], r.times.ms[10]);
                }
            } catch (const std::exception & e) {
                ok = respond(fd, 400, "Bad Request", "application/json",
                             std::string("{\"error\":\"") + json::escape(e.what()) + "\"}", keep);
            }
        } else {
            ok = respond(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}", keep);
        }
        if (!ok || !keep) { ::close(fd); return; }
    }
}

static int g_listen_fd = -1;
static volatile sig_atomic_t g_stop = 0;
extern "C" void on_term(int) {
    g_stop = 1;
    if (g_listen_fd >= 0) ::shutdown(g_listen_fd, SHUT_RDWR);  // async-signal-safe; unblocks accept()
}

int serve(Engine & eng, const Options & o) {
    signal(SIGPIPE, SIG_IGN);
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    g_listen_fd = s;
    struct sigaction sa{};
    sa.sa_handler = on_term;
    sigaction(SIGTERM, &sa, nullptr);
    sigaction(SIGINT, &sa, nullptr);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(o.port));
    inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr);
    if (::bind(s, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) { std::perror("bind"); return 1; }
    if (::listen(s, 256) != 0) { std::perror("listen"); return 1; }
    std::fprintf(stderr, "multimodal-sano listening on %s:%d workers=%d max_active=%d\n", o.host.c_str(), o.port,
                 Engine::threads_from(o), o.max_active);
    while (!g_stop) {
        const int c = ::accept(s, nullptr, nullptr);
        if (c < 0) continue;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        std::thread([&eng, c] { serve_connection(eng, c); }).detach();
    }
    // drain: wait (bounded) for in-flight requests, then exit
    for (int i = 0; i < 300 && eng.inflight() > 0; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::fprintf(stderr, "multimodal-sano: drained (inflight=%d), exiting\n", eng.inflight());
    std::_Exit(0);
}

int synth_jsonl(Engine & eng, const Options & o) {
    std::ifstream in(o.synth_jsonl);
    std::string line;
    int idx = 0;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        const json::Value v = json::parse(line);
        const std::string text = v.at("text").str;
        std::vector<int16_t> streamed;
        Engine::Sink sink = [&](const int16_t * p, size_t n) { streamed.insert(streamed.end(), p, p + n); return true; };
        Result r = eng.synthesize(text, 1.0, o.default_chunk, o.stream_synth ? &sink : nullptr);
        if (o.stream_synth) r.pcm = std::move(streamed);
        char name[64];
        std::snprintf(name, sizeof name, "/%07d.pcm", idx);
        std::ofstream out(o.out_dir + name, std::ios::binary);
        out.write(reinterpret_cast<const char *>(r.pcm.data()), std::streamsize(r.pcm.size() * 2));
        std::printf("{\"index\":%d,\"id\":\"%s\",\"samples\":%zu,\"frames\":%lld,\"ms\":%.3f,\"cpu_ms\":"
                    "{\"front\":%.3f,\"frame\":%.3f,\"pre\":%.3f,\"up0\":%.3f,\"up1\":%.3f,\"up2\":%.3f,"
                    "\"bank0\":%.3f,\"bank1\":%.3f,\"bank2\":%.3f,\"post\":%.3f}}\n", idx,
                    json::escape(v.find("id") ? v.at("id").str : "").c_str(), r.pcm.size(), (long long)r.frames, r.ms,
                    r.times.ms[0], r.times.ms[1], r.times.ms[2], r.times.ms[4], r.times.ms[5], r.times.ms[6],
                    r.times.ms[7], r.times.ms[8], r.times.ms[9], r.times.ms[10]);
        std::fflush(stdout);
        ++idx;
    }
    return 0;
}

}  // namespace sano

int main(int argc, char ** argv) {
    using namespace sano;
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--model") o.model = next();
        else if (a == "--config") o.config = next();
        else if (a == "--espeak-library") o.espeak_lib = next();
        else if (a == "--espeak-data") o.espeak_data = next();
        else if (a == "--host") o.host = next();
        else if (a == "--port") o.port = std::stoi(next());
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--max-active") o.max_active = std::stoi(next());
        else if (a == "--pin") {
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ',')) o.pin.push_back(std::stoi(tok));
        } else if (a == "--synth-jsonl") o.synth_jsonl = next();
        else if (a == "--out-dir") o.out_dir = next();
        else if (a == "--bench") o.bench = true;
        else if (a == "--profile") o.profile = true;
        else if (a == "--text-chunk-size") o.default_chunk = std::stoll(next());
        else if (a == "--fuse-banks") o.fuse_banks = std::stoi(next());
        else if (a == "--units") {
            o.unit_frames.clear();
            std::stringstream ss(next());
            std::string tok;
            while (std::getline(ss, tok, ',')) o.unit_frames.push_back(std::stoi(tok));
        } else if (a == "--stream") o.stream_synth = true;
        else if (a == "--unit-stages") o.unit_stages = std::stoi(next());
        else if (a == "--prefix-single") o.prefix_tiled = false;
        else if (a == "--lazy-prefix") o.lazy_prefix = std::stoi(next());
        else if (a == "--max-inflight") o.max_inflight = std::stoi(next());
        else if (a == "--units-buffered") o.units_buffered = true;
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (o.bench && o.threads > 1) {
        // aggregate throughput with N concurrent single-thread benches (one per CPU in the pin list)
        struct C { int cin, cout, k, d, T; const char * name; };
        const C cases[] = {{24, 24, 7, 12, 160000, "res2 k7 d12 T=160k (DRAM)"}, {24, 24, 7, 12, 2048, "res2 k7 d12 T=2k (L2)"},
                           {24, 24, 3, 1, 160000, "res2 k3 T=160k (DRAM)"}, {24, 24, 3, 1, 2048, "res2 k3 T=2k (L2)"},
                           {48, 48, 7, 12, 40000, "res1 k7 T=40k"}, {48, 48, 7, 12, 1024, "res1 k7 T=1k"}};
        for (const auto & c : cases) {
            std::vector<double> g(size_t(o.threads));
            std::vector<std::thread> th;
            const int reps = std::max(2, int(3e9 / (2.0 * c.cin * c.cout * c.k * c.T)));
            for (int t = 0; t < o.threads; ++t)
                th.emplace_back([&, t] {
#if defined(__linux__)
                    if (!o.pin.empty()) {
                        cpu_set_t set; CPU_ZERO(&set); CPU_SET(o.pin[size_t(t) % o.pin.size()], &set);
#if defined(__ANDROID__)
                        sched_setaffinity(0, sizeof set, &set);
#else
                        pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
                    }
#endif
                    g[size_t(t)] = k::bench_conv(c.cin, c.cout, c.k, c.d, c.T, reps);
                });
            for (auto & x : th) x.join();
            double sum = 0; for (double x : g) sum += x;
            std::printf("%-28s threads=%d aggregate %.1f GFLOP/s (%.1f per thread)\n", c.name, o.threads, sum, sum / o.threads);
        }
        return 0;
    }
    if (o.bench) {
        struct C { int cin, cout, k, d, T; const char * name; };
        const C cases[] = {{24, 24, 7, 12, 160000, "res2 k7 d12"}, {24, 24, 3, 1, 160000, "res2 k3 d1"},
                           {48, 48, 7, 12, 40000, "res1 k7 d12"}, {96, 96, 7, 3, 5000, "res0 k7 d3"},
                           {192, 192, 7, 1, 626, "pre k7"}, {64, 64, 5, 1, 626, "frame k5"}};
        for (const auto & c : cases) {
            const int reps = std::max(1, int(2e9 / (2.0 * c.cin * c.cout * c.k * c.T)));
            std::printf("%-14s cin=%d cout=%d k=%d d=%d T=%d : %.1f GFLOP/s (1 thread)\n", c.name, c.cin, c.cout, c.k,
                        c.d, c.T, k::bench_conv(c.cin, c.cout, c.k, c.d, c.T, reps));
        }
        return 0;
    }
    if (o.model.empty() || o.config.empty() || o.espeak_lib.empty() || o.espeak_data.empty()) {
        std::fprintf(stderr, "usage: multimodal-sano --model amy-f32.gguf --config config.json --espeak-library "
                             "libespeak-ng.so --espeak-data espeak-ng-data [--port N --threads N --max-active N "
                             "--pin 0,1,.. --profile] [--synth-jsonl F --out-dir D] | --bench\n");
        return 2;
    }
    try {
        Engine eng(o);
        if (!o.synth_jsonl.empty()) return synth_jsonl(eng, o);
        if (const char * g = std::getenv("SANO_G2P_LOOP")) {  // diagnostic: RSS vs repeated G2P calls
            const int n = std::atoi(g);
            auto rss = [] { std::ifstream f("/proc/self/status"); std::string l; while (std::getline(f, l)) if (l.rfind("VmRSS", 0) == 0) return l; return std::string(); };
            for (int i = 0; i <= n; ++i) {
                eng.g2p("Hello Skyler. Your collection is scheduled for Friday at eleven. Please let us know if you need to change the time.");
                if (i % (n / 5) == 0) std::printf("g2p %d %s\n", i, rss().c_str());
            }
            return 0;
        }
        return serve(eng, o);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
}
