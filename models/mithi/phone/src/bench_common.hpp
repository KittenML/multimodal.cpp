// bench_common.hpp - shared fixture loading, timing and reporting for the Mithi phone stage benches.
// Both arms (Multimodal.cpp: mithi_phone_cli, competitor: mithi_ort_cli) use this file unchanged, so the timed span,
// the inputs, the warmup rule and the output checks are identical. Only the engine call differs.
#pragma once
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mb {

inline std::vector<float> read_f32(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open " + path);
    std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<float> v((size_t)n / 4);
    if (n > 0 && std::fread(v.data(), 1, (size_t)n, f) != (size_t)n) throw std::runtime_error("short read " + path);
    std::fclose(f);
    return v;
}

inline void write_f32(const std::string& path, const std::vector<float>& v) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path);
    std::fwrite(v.data(), 4, v.size(), f);
    std::fflush(f);
    fsync(fileno(f));
    std::fclose(f);
}

// fixtures.idx is written by tools/capture_fixtures.py: one line per fixture "id T F n_samples".
struct Fx { std::string id; int T = 0, F = 0; long n = 0; };

inline std::vector<Fx> read_manifest(const std::string& dir) {
    std::ifstream in(dir + "/fixtures.idx");
    if (!in) throw std::runtime_error("no fixtures.idx in " + dir);
    std::vector<Fx> out;
    Fx f;
    while (in >> f.id >> f.T >> f.F >> f.n) out.push_back(f);
    if (out.empty()) throw std::runtime_error("empty fixtures.idx");
    return out;
}

struct Inputs { std::vector<float> asr, f0, n, style, har, ref, asr_cf, har_cf; };  // *_cf: channels-first copies (prep, untimed)

inline Inputs load_inputs(const std::string& dir, const Fx& f) {
    Inputs x;
    const std::string d = dir + "/" + f.id + "/";
    x.asr = read_f32(d + "asr.f32");
    x.f0 = read_f32(d + "f0.f32");
    x.n = read_f32(d + "n.f32");
    x.style = read_f32(d + "style.f32");
    x.har = read_f32(d + "har.f32");
    x.ref = read_f32(d + "ref.f32");
    if ((int)x.asr.size() != f.T * 512 || (int)x.f0.size() != 2 * f.T || (int)x.har.size() != f.F * 22)
        throw std::runtime_error("fixture shape mismatch " + f.id);
    return x;
}

inline double now_s() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

inline long proc_kb(const char* key) {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind(key, 0) == 0) return std::strtol(line.c_str() + std::strlen(key), nullptr, 10);
    return -1;
}

// "6,7" or "0-7"; empty = leave the inherited affinity. Applied to the calling thread before any pool exists, so
// every worker thread either arm creates inherits it.
inline std::string pin_process(const std::string& spec) {
    if (spec.empty()) return "inherited";
#if !defined(__linux__)
    return "pin-unsupported:" + spec;  // no CPU affinity API on Apple platforms
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    std::stringstream ss(spec);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t dash = tok.find('-');
        int a = std::atoi(tok.c_str()), b = dash == std::string::npos ? a : std::atoi(tok.c_str() + dash + 1);
        for (int c = a; c <= b; ++c) CPU_SET(c, &set);
    }
    if (sched_setaffinity(0, sizeof(set), &set) != 0) return "pin-failed:" + spec;
    return spec;
#endif
}

// --auto: per-device engine configuration from what the OS reports for the CPUs this process may run on.
//  * NEON conv tile (bit-identical choices): 7x12 when every allowed core is a Qualcomm Oryon core (implementer 0x51,
//    part 0x001; S25: +4.9% measured), else the default 8x8 (Cortex-X4/A720/A78 measured faster with 8x8).
//  * dynamic tile split (--dyn 4) when the allowed cores differ in cpu_capacity (mixed-speed sets: S24 X4+A720 pair,
//    any 8-core set); values never change, only which thread computes which tile.
// Environment variables already set by the caller win. Returns a JSON fragment describing the choice.
inline std::string auto_config(int threads, int& dyn_out) {
    std::vector<int> cpus;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    sched_getaffinity(0, sizeof(set), &set);
    for (int c = 0; c < CPU_SETSIZE; ++c) if (CPU_ISSET(c, &set)) cpus.push_back(c);
#endif
    std::vector<long> cap;
    for (int c : cpus) {
        std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cpu_capacity");
        long v = -1;
        if (f >> v) cap.push_back(v);
    }
    // /proc/cpuinfo: "processor : N" ... "CPU implementer : 0x51" ... "CPU part : 0x001"
    std::ifstream ci("/proc/cpuinfo");
    std::string line;
    int proc = -1;
    std::map<int, std::pair<std::string, std::string>> id;
    while (std::getline(ci, line)) {
        auto val = [&]() { size_t k = line.find(':'); return k == std::string::npos ? std::string() : line.substr(k + 2); };
        if (line.rfind("processor", 0) == 0) proc = std::atoi(val().c_str());
        else if (line.rfind("CPU implementer", 0) == 0 && proc >= 0) id[proc].first = val();
        else if (line.rfind("CPU part", 0) == 0 && proc >= 0) id[proc].second = val();
    }
    bool all_oryon = !cpus.empty();
    for (int c : cpus) all_oryon &= id.count(c) && id[c].first == "0x51" && id[c].second == "0x001";
    bool hetero = false;
    for (long v : cap) hetero |= v != cap.front();
    const char* tile = std::getenv("KITTEN_NEON_CONV_TILE");
    if (!tile && all_oryon) setenv("KITTEN_NEON_CONV_TILE", "7x12", 0);
    dyn_out = (hetero && threads > 1) ? 4 : 0;
    char buf[256];
    std::snprintf(buf, sizeof buf, "\"auto\":{\"cpus\":%zu,\"oryon\":%s,\"hetero\":%s,\"tile\":\"%s\",\"dyn\":%d}",
                  cpus.size(), all_oryon ? "true" : "false", hetero ? "true" : "false",
                  std::getenv("KITTEN_NEON_CONV_TILE") ? std::getenv("KITTEN_NEON_CONV_TILE") : "8x8", dyn_out);
    return buf;
}

struct Cmp { double snr_db = 0, max_abs = 0; long len = 0, ref_len = 0; double rms = 0; };

inline Cmp compare(const std::vector<float>& ref, const float* y, long ny) {
    Cmp c;
    c.len = ny;
    c.ref_len = (long)ref.size();
    const long n = std::min<long>(ny, (long)ref.size());
    double e = 0, s = 0, mx = 0, sy = 0;
    for (long i = 0; i < n; ++i) {
        double d = (double)ref[i] - (double)y[i];
        e += d * d;
        s += (double)ref[i] * ref[i];
        sy += (double)y[i] * y[i];
        mx = std::max(mx, std::fabs(d));
    }
    c.snr_db = e == 0 ? 999.0 : 10.0 * std::log10(s / e);
    c.max_abs = mx;
    c.rms = n ? std::sqrt(sy / n) : 0;
    return c;
}

inline std::string arg(int argc, char** argv, const char* k, const char* def = "") {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], k) == 0) return argv[i + 1];
    return def;
}
inline bool flag(int argc, char** argv, const char* k) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], k) == 0) return true;
    return false;
}

// The run loop shared by both arms. `prep(f, inputs)` (untimed) adapts the input layout to the engine's graph;
// `run(f, inputs, out)` performs exactly one stage forward and fills `out` (the timed span).
// Warmup: the longest fixture once (untimed), so neither engine allocates inside a timed request.
template <class PrepFn, class RunFn>
int run_bench(const char* arm, int argc, char** argv, const std::string& config, PrepFn prep, RunFn run) {
    const std::string dir = arg(argc, argv, "--fixtures");
    const std::string outdir = arg(argc, argv, "--out");
    const int reps = std::atoi(arg(argc, argv, "--reps", "1").c_str());
    auto fx = read_manifest(dir);
    const std::string only = arg(argc, argv, "--only");
    if (!only.empty()) fx.erase(std::remove_if(fx.begin(), fx.end(), [&](const Fx& f) { return f.id != only; }), fx.end());
    const int first = std::atoi(arg(argc, argv, "--first", "0").c_str());   // tuning screens: the first N fixtures only
    if (first > 0 && (size_t)first < fx.size()) fx.resize((size_t)first);
    size_t longest = 0;
    for (size_t i = 0; i < fx.size(); ++i) if (fx[i].n > fx[longest].n) longest = i;
    std::vector<float> out;
    double t_warm = 0;
    {
        Inputs x = load_inputs(dir, fx[longest]);
        prep(fx[longest], x);
        const double t0 = now_s();
        run(fx[longest], x, out);
        t_warm = now_s() - t0;
    }
    std::printf("{\"arm\":\"%s\",\"event\":\"warmup\",\"id\":\"%s\",\"s\":%.4f,\"vmhwm_kb\":%ld,\"vmrss_kb\":%ld,%s}\n", arm,
                fx[longest].id.c_str(), t_warm, proc_kb("VmHWM:"), proc_kb("VmRSS:"), config.c_str());
    std::fflush(stdout);
    double tot_s = 0, tot_audio = 0, min_snr = 1e9;
    for (int r = 0; r < reps; ++r) {
        for (const Fx& f : fx) {
            Inputs x = load_inputs(dir, f);
            prep(f, x);
            const double t0 = now_s();
            run(f, x, out);
            const double dt = now_s() - t0;
            const double audio_s = (double)out.size() / 24000.0;
            Cmp c = compare(x.ref, out.data(), (long)out.size());
            tot_s += dt;
            tot_audio += audio_s;
            min_snr = std::min(min_snr, c.snr_db);
            std::printf("{\"arm\":\"%s\",\"event\":\"req\",\"rep\":%d,\"id\":\"%s\",\"s\":%.5f,\"audio_s\":%.4f,\"rtf\":%.5f,"
                        "\"len\":%ld,\"ref_len\":%ld,\"snr_db\":%.2f,\"max_abs\":%.3g,\"rms\":%.5f}\n",
                        arm, r, f.id.c_str(), dt, audio_s, dt / audio_s, c.len, c.ref_len, c.snr_db, c.max_abs, c.rms);
            std::fflush(stdout);
            if (!outdir.empty() && r == 0) write_f32(outdir + "/" + f.id + ".f32", out);
        }
    }
    std::printf("{\"arm\":\"%s\",\"event\":\"summary\",\"n\":%zu,\"reps\":%d,\"total_s\":%.4f,\"audio_s\":%.4f,\"rtf\":%.5f,"
                "\"min_snr_db\":%.2f,\"vmhwm_kb\":%ld,\"vmrss_kb\":%ld,%s}\n",
                arm, fx.size(), reps, tot_s, tot_audio, tot_s / tot_audio, min_snr, proc_kb("VmHWM:"), proc_kb("VmRSS:"),
                config.c_str());
    std::fflush(stdout);
    return 0;
}

}  // namespace mb
