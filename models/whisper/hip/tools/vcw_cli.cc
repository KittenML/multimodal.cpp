// Offline test driver: vcw_cli MODEL TOKENS MAX_ACTIVE CONCURRENCY file1.wav [file2.wav ...]
// Prints one JSON line per file: {"file","text","queue_ms","mel_ms","enc_ms","dec_ms","total_ms","tokens"} then stats.
#include "vcwhisper.h"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static std::vector<int16_t> read_wav(const char* path) {
    std::ifstream f(path, std::ios::binary);
    std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t p = 12;
    while (p + 8 <= b.size()) {
        uint32_t sz; std::memcpy(&sz, &b[p + 4], 4);
        if (std::memcmp(&b[p], "data", 4) == 0) {
            std::vector<int16_t> s(sz / 2); std::memcpy(s.data(), &b[p + 8], sz / 2 * 2); return s;
        }
        p += 8 + sz + (sz & 1);
    }
    return {};
}

static std::string jesc(const std::string& s) {
    std::string o;
    for (char c : s) { if (c == '"' || c == '\\') { o += '\\'; o += c; } else if ((unsigned char)c < 0x20) o += ' '; else o += c; }
    return o;
}

int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: vcw_cli MODEL TOKENS MAX_ACTIVE CONCURRENCY files...\n"); return 2; }
    char err[512] = {0};
    auto t0 = std::chrono::steady_clock::now();
    vcw_engine* e = vcw_create(argv[1], argv[2], std::atoi(argv[3]), err, sizeof(err));
    if (!e) { std::fprintf(stderr, "create failed: %s\n", err); return 1; }
    double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "load_ms %.1f\n", load_ms);
    int conc = std::atoi(argv[4]);
    std::vector<const char*> files(argv + 5, argv + argc);
    std::atomic<size_t> next{0};
    std::mutex om;
    auto t1 = std::chrono::steady_clock::now();
    std::vector<std::thread> th;
    for (int c = 0; c < conc; ++c) th.emplace_back([&] {
        while (true) {
            size_t i = next++;
            if (i >= files.size()) break;
            auto pcm = read_wav(files[i]);
            static thread_local char text[8192];
            double tm[6] = {0};
            int rc = vcw_transcribe_pcm16(e, pcm.data(), (int)pcm.size(), text, sizeof(text), tm);
            std::lock_guard<std::mutex> lk(om);
            std::printf("{\"file\":\"%s\",\"rc\":%d,\"text\":\"%s\",\"queue_ms\":%.2f,\"mel_ms\":%.2f,\"enc_ms\":%.2f,\"dec_ms\":%.2f,\"total_ms\":%.2f,\"tokens\":%d}\n",
                        files[i], rc, jesc(text).c_str(), tm[0], tm[1], tm[2], tm[3], tm[4], (int)tm[5]);
            std::fflush(stdout);
        }
    });
    for (auto& t : th) t.join();
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
    static char st[16384]; vcw_stats(e, st, sizeof(st));
    std::fprintf(stderr, "files %zu wall_s %.3f req_per_s %.3f stats %s\n", files.size(), wall, files.size() / wall, st);
    vcw_destroy(e);
    return 0;
}
