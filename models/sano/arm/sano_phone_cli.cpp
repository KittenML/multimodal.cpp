// SPDX-License-Identifier: Apache-2.0
// sano-phone-cli: adb-shell probe for the Sano phone engine (attribution only; the timed bar comparison
// runs inside the Android app harness, the same harness as the Phase-1 bar).
//   synth : sano-phone-cli --model M --config C --espeak-library L --espeak-data D --fixtures fixtures.json
//           [--threads N] [--pin 7,6] [--fuse-banks 7] [--units 16,32,64 [--prefix-single]] [--profile]
//           [--out DIR] [--repeat R]
//           one JSON line per request: g2p_ms, synth_ms, write_ms (f32le + fsync), total_ms, rtf, stage CPU ms
//   bench : sano-phone-cli --bench [--pin 7]   per-shape conv GFLOP/s on one thread
//   pack  : sano-phone-cli --model M --config C --write-packed OUT.gguf   pre-packed weight file (same bytes, no load-time repack)
//   loop  : --loop-seconds S repeats warmup+timed until S seconds have passed (sustained-load drift)
#include <fcntl.h>
#include <sched.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../src/json.h"
#include "../src/kernels.h"
#include "../src/model.h"
#include "phone_engine.h"

namespace {

std::string status_field(const char * key) {
    std::ifstream f("/proc/self/status");
    std::string l;
    while (std::getline(f, l))
        if (l.rfind(key, 0) == 0) {
            size_t i = l.find_first_of("0123456789");
            return i == std::string::npos ? "" : l.substr(i, l.find(' ', i) - i);
        }
    return "";
}

double write_f32(const std::string & path, const std::vector<float> & pcm) {
    const auto t0 = std::chrono::steady_clock::now();
    const int fd = ::open(path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fd < 0) throw std::runtime_error("open " + path);
    const char * p = reinterpret_cast<const char *>(pcm.data());
    size_t left = pcm.size() * sizeof(float);
    while (left) {
        const ssize_t n = ::write(fd, p, left);
        if (n <= 0) throw std::runtime_error("write");
        p += n;
        left -= size_t(n);
    }
    ::fsync(fd);
    ::close(fd);
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

std::vector<int> parse_list(const std::string & s) {
    std::vector<int> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) v.push_back(std::stoi(tok));
    return v;
}

}  // namespace

int main(int argc, char ** argv) {
    sano::PhoneOptions o;
    std::string fixtures, out_dir;
    bool bench = false;
    std::string write_packed;
    int repeat = 1;
    double loop_s = 0;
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
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--pin") o.pin = parse_list(next());
        else if (a == "--fuse-banks") o.fuse_banks = std::stoi(next());
        else if (a == "--profile") o.profile = true;
        else if (a == "--fixtures") fixtures = next();
        else if (a == "--out") out_dir = next();
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--loop-seconds") loop_s = std::stod(next());
        else if (a == "--bench") bench = true;
        else if (a == "--write-packed") write_packed = next();
        else if (a == "--units") { o.units = true; o.unit_frames = parse_list(next()); }
        else if (a == "--prefix-single") o.prefix_single = true;
        else if (a == "--spin-us") o.spin_us = std::stoi(next());
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (!write_packed.empty()) {
        try {
            sano::Model(o.model, o.config).write_packed(write_packed);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "fatal: %s\n", e.what());
            return 1;
        }
        std::printf("{\"event\":\"packed\",\"out\":\"%s\"}\n", write_packed.c_str());
        return 0;
    }
    if (bench) {
#if defined(__linux__)
        if (!o.pin.empty()) {
            cpu_set_t set; CPU_ZERO(&set); CPU_SET(o.pin[0], &set);
            sched_setaffinity(0, sizeof set, &set);
        }
#endif
        struct C { int cin, cout, k, d, T; const char * name; };
        const C cases[] = {{24, 24, 7, 12, 70000, "res2 k7 d12"}, {24, 24, 3, 1, 70000, "res2 k3 d1"},
                           {48, 48, 7, 12, 17500, "res1 k7 d12"}, {96, 96, 7, 3, 2200, "res0 k7 d3"},
                           {192, 192, 7, 1, 280, "pre k7"}, {64, 64, 5, 1, 280, "frame k5"},
                           {24, 24, 7, 12, 2048, "res2 k7 d12 L2"}};
        for (const auto & c : cases) {
            const int reps = std::max(2, int(6e8 / (2.0 * c.cin * c.cout * c.k * c.T)));
            std::printf("{\"bench\":\"%s\",\"cin\":%d,\"cout\":%d,\"k\":%d,\"d\":%d,\"T\":%d,\"gflops\":%.2f}\n", c.name,
                        c.cin, c.cout, c.k, c.d, c.T, sano::k::bench_conv(c.cin, c.cout, c.k, c.d, c.T, reps));
            std::fflush(stdout);
        }
        // polyphase ConvTranspose1d (the decoder's up0/up1/up2 shapes; Tin = input positions)
        struct U { int cin, cout, stride, pad, Tin; const char * name; };
        const U ups[] = {{192, 96, 8, 4, 330, "up0 192->96 s8"}, {96, 48, 8, 4, 2640, "up1 96->48 s8"},
                         {48, 24, 4, 2, 21000, "up2 48->24 s4"}};
        for (const auto & u : ups) {
            std::mt19937 rng(1);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            const int K = 2 * u.stride, Tout = u.Tin * u.stride;
            std::vector<float> w(size_t(u.cin) * u.cout * K), b(size_t(u.cout));
            for (auto & v : w) v = dist(rng) * 0.1f;
            for (auto & v : b) v = dist(rng);
            const auto ph = sano::k::pack_convt_phases(w.data(), b.data(), u.cin, u.cout, K, u.stride);
            sano::k::Buf bi(size_t(u.cin) * sano::k::stride_for(u.Tin + 1)), bx(size_t(u.cout) * sano::k::stride_for(Tout)),
                bl(size_t(u.cout) * sano::k::stride_for(Tout));
            auto ai = sano::k::make_act(bi.p, u.cin, u.Tin);
            auto ax = sano::k::make_act(bx.p, u.cout, Tout), al = sano::k::make_act(bl.p, u.cout, Tout);
            for (int c = 0; c < u.cin; ++c) for (int t = 0; t < u.Tin; ++t) ai.row(c)[t] = dist(rng);
            const double flop = 2.0 * u.cin * 2 * double(u.cout) * Tout;
            const int reps = std::max(2, int(6e8 / flop));
            sano::k::convt(ai, ph, u.stride, u.pad, 0, u.Tin + 1, Tout, ax, al, 0.1f);
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) sano::k::convt(ai, ph, u.stride, u.pad, 0, u.Tin + 1, Tout, ax, al, 0.1f);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            std::printf("{\"bench\":\"%s\",\"cin\":%d,\"cout\":%d,\"stride\":%d,\"Tin\":%d,\"gflops\":%.2f}\n", u.name, u.cin,
                        u.cout, u.stride, u.Tin, flop * reps / sec / 1e9);
            std::fflush(stdout);
        }
        return 0;
    }
    try {
        const std::string hwm0 = status_field("VmHWM"), rss0 = status_field("VmRSS");
        const auto tl0 = std::chrono::steady_clock::now();
        sano::PhoneEngine eng(o);
        const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
        const auto & lt = eng.load_times();
        std::printf("{\"event\":\"loaded\",\"load_ms\":%.3f,\"workers\":%d,\"vmhwm_kb_preload\":%s,\"vmrss_kb_preload\":%s,"
                    "\"vmhwm_kb_loaded\":%s,\"load_parts_ms\":{\"gguf\":%.3f,\"pack\":%.3f,\"frontend\":%.3f,"
                    "\"sched\":%.3f,\"engine_total\":%.3f}}\n",
                    load_ms, eng.workers(), hwm0.c_str(), rss0.c_str(), status_field("VmHWM").c_str(), lt.gguf_ms,
                    lt.pack_ms, lt.frontend_ms, lt.sched_ms, lt.total_ms);
        std::ifstream f(fixtures);
        std::stringstream ss;
        ss << f.rdbuf();
        const auto root = sano::json::parse(ss.str());
        std::vector<std::pair<std::string, const sano::json::Value *>> reqs;
        reqs.push_back({"cold", &root.at("cold")});
        for (const auto & x : root.at("warmup").arr) reqs.push_back({"warmup", &x});
        for (const auto & x : root.at("timed").arr) reqs.push_back({"timed", &x});
        const auto loop0 = std::chrono::steady_clock::now();
        for (int rep = 0;; ++rep) {
            if (loop_s <= 0 && rep >= repeat) break;
            if (loop_s > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - loop0).count() > loop_s) break;
            for (const auto & [phase, v] : reqs) {
                if (rep > 0 && phase == "cold") continue;
                const std::string id = v->at("id").str, text = v->at("text").str;
                const auto t0 = std::chrono::steady_clock::now();
                sano::PhoneResult r = eng.synthesize(text);
                double wms = 0;
                if (!out_dir.empty() && (loop_s <= 0 || rep == 0)) wms = write_f32(out_dir + "/" + phase + "-" + id + "-r" + std::to_string(rep) + ".f32le", r.pcm);
                const double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                const double dur = double(r.pcm.size()) / 22050.0;
                std::printf("{\"t_s\":%.3f,\"rep\":%d,\"phase\":\"%s\",\"id\":\"%s\",\"samples\":%zu,\"tokens\":%zu,\"frames\":%lld,"
                            "\"g2p_ms\":%.3f,\"synth_ms\":%.3f,\"first_ms\":%.3f,\"write_ms\":%.3f,\"total_ms\":%.3f,\"rtf\":%.5f,"
                            "\"cpu_ms\":{\"front\":%.3f,\"frame\":%.3f,\"pre\":%.3f,\"up0\":%.3f,\"up1\":%.3f,\"up2\":%.3f,"
                            "\"bank0\":%.3f,\"bank1\":%.3f,\"bank2\":%.3f,\"post\":%.3f,\"units\":%.3f}}\n",
                            std::chrono::duration<double>(std::chrono::steady_clock::now() - loop0).count(), rep, phase.c_str(), id.c_str(), r.pcm.size(), r.tokens, (long long)r.frames, r.g2p_ms,
                            r.synth_ms, r.first_ms, wms, total, total / 1000.0 / dur, r.stage_ms[0], r.stage_ms[1], r.stage_ms[2],
                            r.stage_ms[4], r.stage_ms[5], r.stage_ms[6], r.stage_ms[7], r.stage_ms[8], r.stage_ms[9],
                            r.stage_ms[10], r.stage_ms[11]);
                std::fflush(stdout);
            }
        }
        std::printf("{\"event\":\"end\",\"vmhwm_kb\":%s,\"vmrss_kb\":%s}\n", status_field("VmHWM").c_str(),
                    status_field("VmRSS").c_str());
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
