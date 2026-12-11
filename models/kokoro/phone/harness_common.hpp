// harness_common.hpp - shared pieces of the kokoro-phone CLI harnesses (Multimodal.cpp, ONNX Runtime, sherpa-onnx arms).
// Every arm reads the same fixture file, times the same span (one synthesis call: token ids or text in, float PCM
// out, steady_clock around the call only), writes the same JSON lines and reads the same memory metric
// (VmHWM / VmRSS from /proc/self/status). PCM files are written after the timed span.
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace kph {

struct Fixture {
    std::string id;
    int style_row = 0;              // pack row = len(phonemes) - 1 (KPipeline)
    std::vector<int32_t> ids;       // token ids incl. leading/trailing 0
    std::string text;               // raw text (sherpa-onnx arm only)
    std::string phonemes;           // misaki phoneme string (multimodal.h plugin arm), optional 6th column
};

// Fixture file: one line per fixture, tab separated: id \t style_row \t n_ids \t "i0 i1 ..." \t text [\t phonemes]
inline std::vector<Fixture> read_fixtures(const std::string& path) {
    std::vector<Fixture> out;
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> col;
        size_t a = 0;
        while (true) {
            size_t b = line.find('\t', a);
            col.push_back(line.substr(a, b == std::string::npos ? std::string::npos : b - a));
            if (b == std::string::npos) break;
            a = b + 1;
        }
        if (col.size() < 4) continue;
        Fixture x;
        x.id = col[0];
        x.style_row = std::atoi(col[1].c_str());
        const int n = std::atoi(col[2].c_str());
        std::istringstream is(col[3]);
        int v;
        while (is >> v) x.ids.push_back(v);
        if ((int)x.ids.size() != n) { std::fprintf(stderr, "bad id count for %s\n", x.id.c_str()); std::exit(2); }
        if (col.size() > 4) x.text = col[4];
        if (col.size() > 5) x.phonemes = col[5];
        out.push_back(std::move(x));
    }
    return out;
}

inline std::vector<float> read_f32(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(2); }
    f.seekg(0, std::ios::end);
    const size_t n = (size_t)f.tellg() / sizeof(float);
    f.seekg(0);
    std::vector<float> v(n);
    f.read((char*)v.data(), (std::streamsize)(n * sizeof(float)));
    return v;
}

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// kB values of VmHWM and VmRSS (peak / current resident set) from /proc/self/status.
inline void mem_kb(long* hwm, long* rss) {
    *hwm = *rss = -1;
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (!line.compare(0, 6, "VmHWM:")) *hwm = std::atol(line.c_str() + 6);
        if (!line.compare(0, 6, "VmRSS:")) *rss = std::atol(line.c_str() + 6);
    }
}

inline void write_pcm(const std::string& dir, const std::string& id, const float* a, size_t n) {
    if (dir.empty()) return;
    const std::string p = dir + "/" + id + ".f32";
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f) return;
    std::fwrite(a, sizeof(float), n, f);
    std::fclose(f);
}

// Allowed cpus of this process (after any taskset), as a compact string, for the record.
inline std::string cpus_allowed() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line))
        if (!line.compare(0, 18, "Cpus_allowed_list:")) {
            size_t i = 18;
            while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) ++i;
            return line.substr(i);
        }
    return "?";
}

// Per-request record and the end-of-process summary (JSON lines on stdout).
struct Recorder {
    std::string arm, label;
    double total_ms = 0, total_audio_s = 0, rtf_sum = 0;
    double t0 = now_ms();   // process-relative timestamps for the thermal-loop time series
    int n = 0;
    void request(const Fixture& x, bool warm, double ms, size_t samples, int sr) {
        const double audio_s = (double)samples / sr;
        const double rtf = audio_s > 0 ? (ms / 1000.0) / audio_s : -1;
        std::printf("{\"arm\":\"%s\",\"label\":\"%s\",\"id\":\"%s\",\"warmup\":%s,\"n_ids\":%zu,\"samples\":%zu,"
                    "\"ms\":%.3f,\"audio_s\":%.4f,\"rtf\":%.5f,\"t_end_s\":%.3f}\n",
                    arm.c_str(), label.c_str(), x.id.c_str(), warm ? "true" : "false", x.ids.size(), samples, ms,
                    audio_s, rtf, (now_ms() - t0) / 1000.0);
        std::fflush(stdout);
        if (!warm) { total_ms += ms; total_audio_s += audio_s; rtf_sum += rtf; ++n; }
    }
    void summary(double load_ms, int threads, const char* extra) {
        long hwm, rss;
        mem_kb(&hwm, &rss);
        std::printf("{\"summary\":true,\"arm\":\"%s\",\"label\":\"%s\",\"threads\":%d,\"cpus\":\"%s\",\"load_ms\":%.1f,"
                    "\"timed\":%d,\"total_ms\":%.2f,\"total_audio_s\":%.4f,\"rtf_agg\":%.5f,\"rtf_mean\":%.5f,"
                    "\"vmhwm_kb\":%ld,\"vmrss_kb\":%ld%s%s}\n",
                    arm.c_str(), label.c_str(), threads, cpus_allowed().c_str(), load_ms, n, total_ms, total_audio_s,
                    total_audio_s > 0 ? total_ms / 1000.0 / total_audio_s : -1, n ? rtf_sum / n : -1, hwm, rss,
                    extra && extra[0] ? "," : "", extra ? extra : "");
        std::fflush(stdout);
    }
};

// Minimal argv helper: --key value / --flag
struct Args {
    int argc; char** argv;
    const char* get(const char* k, const char* def = nullptr) const {
        for (int i = 1; i + 1 < argc; ++i) if (!std::strcmp(argv[i], k)) return argv[i + 1];
        return def;
    }
    bool has(const char* k) const {
        for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], k)) return true;
        return false;
    }
};

}  // namespace kph
