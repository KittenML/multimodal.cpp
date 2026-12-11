// mithi_cli - run the Multimodal.cpp Mithi engine on a fixture file (parity, smoke, closed-loop timing; not the server).
// usage: mithi_cli --pack DIR --assets DIR --helper PY [--python BIN] --fixtures F.jsonl --out DIR [--concurrency C]
//                  [--first N] [--seed S] [--voice V] [--lang L] [--cpus 0-4,6-10] [--rule v7] [--trace] [--repeat R]
// Writes <out>/<id>.pcm (s16le), <out>/<id>.codes.json (with --trace), one JSON line per request on stdout.
#include <sched.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "mithi/engine.h"

using json = nlohmann::json;

static std::string arg(int argc, char** argv, const char* k, const char* def = "") {
    for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], k)) return argv[i + 1];
    return def;
}
static bool flag(int argc, char** argv, const char* k) {
    for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], k)) return true;
    return false;
}
static std::vector<int> parse_cpus(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const auto d = tok.find('-');
        if (d == std::string::npos) out.push_back(std::stoi(tok));
        else for (int c = std::stoi(tok.substr(0, d)); c <= std::stoi(tok.substr(d + 1)); ++c) out.push_back(c);
    }
    return out;
}
static long proc_kb(const char* key) {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind(key, 0) == 0) return std::atol(line.c_str() + std::strlen(key));
    return -1;
}

int main(int argc, char** argv) {
    mithi::EngineConfig cfg;
    cfg.pack_dir = arg(argc, argv, "--pack");
    cfg.assets_dir = arg(argc, argv, "--assets");
    cfg.helper_script = arg(argc, argv, "--helper");
    cfg.helper_python = arg(argc, argv, "--python", "python3");
    cfg.helpers = std::atoi(arg(argc, argv, "--helpers", "2").c_str());
    cfg.cpus = parse_cpus(arg(argc, argv, "--cpus"));
    cfg.helper_cpus = parse_cpus(arg(argc, argv, "--helper-cpus"));
    cfg.rule = arg(argc, argv, "--rule", "v7");
    cfg.slots = std::atoi(arg(argc, argv, "--slots", "0").c_str());
    cfg.trace = flag(argc, argv, "--trace");
    cfg.timing_log = flag(argc, argv, "--timing-log");
    const std::string out = arg(argc, argv, "--out"), fx = arg(argc, argv, "--fixtures");
    const int conc = std::atoi(arg(argc, argv, "--concurrency", "1").c_str());
    const int first = std::atoi(arg(argc, argv, "--first", "0").c_str());
    const int repeat = std::atoi(arg(argc, argv, "--repeat", "1").c_str());
    const std::string seed_s = arg(argc, argv, "--seed", ""), voice = arg(argc, argv, "--voice", ""), lang = arg(argc, argv, "--lang", "");
    std::string err;
    const auto t0 = std::chrono::steady_clock::now();
    auto eng = mithi::Engine::create(cfg, &err);
    if (!eng) { std::fprintf(stderr, "engine: %s\n", err.c_str()); return 1; }
    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("%s\n", json{{"event", "load"}, {"s", load_s}, {"vmhwm_kb", proc_kb("VmHWM:")}, {"vmrss_kb", proc_kb("VmRSS:")},
                             {"info", json::parse(eng->info_json())}}.dump().c_str());
    std::fflush(stdout);
    struct Fx { std::string id, text, lang, voice; long seed = -1; };
    std::vector<Fx> fxs;
    {
        std::ifstream in(fx);
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            auto j = json::parse(line);
            Fx f;
            f.id = j.value("id", std::to_string(fxs.size()));
            f.text = j.value("text", j.value("input", std::string()));
            f.lang = j.value("language", j.value("lang", lang));
            f.voice = j.value("voice", voice);
            if (j.contains("seed") && j["seed"].is_number()) f.seed = j["seed"].get<long>();
            fxs.push_back(f);
            if (first > 0 && (int)fxs.size() >= first) break;
        }
    }
    std::mutex mu;
    std::condition_variable cv;
    size_t next = 0, total = fxs.size() * (size_t)std::max(1, repeat);
    int inflight = 0;
    long ok = 0, bad = 0;
    double audio_s = 0;
    const auto tb = std::chrono::steady_clock::now();
    auto launch = [&](size_t k) {
        const Fx& f = fxs[k % fxs.size()];
        mithi::Request r;
        r.text = f.text;
        r.lang = f.lang;
        r.voice = f.voice;
        if (!seed_s.empty()) r.seed = std::stoull(seed_s);
        else if (f.seed >= 0) r.seed = (uint64_t)f.seed;
        const auto ts = std::chrono::steady_clock::now();
        uint64_t id;
        int http;
        std::string code, msg;
        const bool last_pass = k >= fxs.size() * (size_t)(std::max(1, repeat) - 1);
        bool accepted = eng->submit(r, [&, f, ts, last_pass](int st, const std::string& c, const std::string& m, mithi::Result&& res) {
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - ts).count();
            if (st == 200 && !out.empty() && last_pass) {
                std::ofstream o(out + "/" + f.id + ".pcm", std::ios::binary);
                o.write((const char*)res.pcm.data(), (std::streamsize)(res.pcm.size() * 2));
                if (!res.codes.empty()) {
                    json cj{{"id", f.id}, {"dec_ids", res.dec_ids}, {"codes", res.codes}};
                    std::ofstream oc(out + "/" + f.id + ".codes.json");
                    oc << cj.dump();
                }
            }
            std::lock_guard<std::mutex> lk(mu);
            std::printf("%s\n", json{{"event", "request"}, {"id", f.id}, {"status", st}, {"code", c}, {"message", m}, {"s", s},
                                     {"samples", res.pcm.size()}, {"timing", res.timing_json.empty() ? json() : json::parse(res.timing_json)}}
                                    .dump().c_str());
            std::fflush(stdout);
            (st == 200 ? ok : bad)++;
            audio_s += res.pcm.size() / 24000.0;
            --inflight;
            cv.notify_all();
        }, &id, &http, &code, &msg);
        if (!accepted) {
            std::lock_guard<std::mutex> lk(mu);
            std::printf("%s\n", json{{"event", "rejected"}, {"id", f.id}, {"http", http}, {"code", code}, {"message", msg}}.dump().c_str());
            ++bad;
            --inflight;
            cv.notify_all();
        }
    };
    {
        std::unique_lock<std::mutex> lk(mu);
        while (next < total) {
            cv.wait(lk, [&] { return inflight < conc; });
            ++inflight;
            const size_t k = next++;
            lk.unlock();
            launch(k);
            lk.lock();
        }
        cv.wait(lk, [&] { return inflight == 0; });
    }
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - tb).count();
    std::printf("%s\n", json{{"event", "summary"}, {"ok", ok}, {"failed", bad}, {"wall_s", wall}, {"req_per_s", ok / wall},
                             {"audio_s", audio_s}, {"vmhwm_kb", proc_kb("VmHWM:")}, {"vmrss_kb", proc_kb("VmRSS:")},
                             {"stats", json::parse(eng->stats_json())}}.dump().c_str());
    eng->shutdown();
    return bad ? 2 : 0;
}
