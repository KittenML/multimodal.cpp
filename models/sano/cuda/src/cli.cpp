// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
//
// sano_cli: offline correctness and kernel-level benchmark driver.
//   --fixtures f.jsonl --out DIR        render every fixture (frontend or --ids-dir), write <id>.pcm16/.ids/.dur
//   --batch N                           render in batches of N (batch-invariance check: compare outputs of N=1 vs N>1)
//   --bench-batch N --bench-iters I     time Engine::synthesize on N fixtures, I iterations (after 3 warmups)
//   --arith exact|fast
#include "engine.h"
#include "frontend.h"
#include "json_lite.h"
#include "pack.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

using namespace sano;

int main(int argc, char ** argv) {
    std::map<std::string, std::string> a;
    for (int i = 1; i + 1 < argc; i += 2) a[argv[i]] = argv[i + 1];
    auto get = [&](const char * k, const std::string & d = "") { auto it = a.find(k); return it == a.end() ? d : it->second; };
    try {
        Pack pack = load_pack(get("--pack"));
        EngineOptions eo;
        eo.arith = get("--arith", "exact") == "fast" ? Arith::kFast : Arith::kExact;
        eo.max_frames = std::stoll(get("--max-frames", "16384"));
        Engine engine(pack, eo);
        Frontend fe(get("--espeak-lib"), get("--espeak-data"), pack.config.at("espeak_voice"), pack.phoneme_ids,
                    pack.cfg_i("duration_max_tokens"));
        std::vector<std::pair<std::string, std::string>> fixtures;
        {
            std::ifstream in(get("--fixtures"));
            std::string line;
            while (std::getline(in, line)) {
                if (line.empty()) continue;
                fixtures.emplace_back(*json::get_string(line, "id"), *json::get_string(line, "text"));
            }
        }
        const int limit = std::stoi(get("--limit", "0"));
        if (limit > 0 && static_cast<int>(fixtures.size()) > limit) fixtures.resize(limit);
        std::vector<std::vector<int32_t>> ids(fixtures.size());
        const std::string ids_dir = get("--ids-dir");
        double fe_ms = 0;
        for (size_t i = 0; i < fixtures.size(); ++i) {
            if (!ids_dir.empty()) {
                std::ifstream in(ids_dir + "/" + fixtures[i].first + ".ids");
                int v;
                while (in >> v) ids[i].push_back(v);
            } else {
                const auto t0 = std::chrono::steady_clock::now();
                ids[i] = fe.encode(fixtures[i].second);
                fe_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        }
        std::fprintf(stderr, "frontend: %zu texts, %.3f ms/text\n", fixtures.size(), fixtures.empty() ? 0.0 : fe_ms / fixtures.size());
        const int bench = std::stoi(get("--bench-batch", "0"));
        if (bench > 0) {
            const int iters = std::stoi(get("--bench-iters", "20"));
            std::vector<const std::vector<int32_t> *> b;
            for (int i = 0; i < bench; ++i) b.push_back(&ids[i % ids.size()]);
            for (int w = 0; w < 3; ++w) engine.synthesize(b);
            std::vector<double> ts;
            double frames = 0;
            for (int it = 0; it < iters; ++it) {
                const auto t0 = std::chrono::steady_clock::now();
                auto res = engine.synthesize(b);
                ts.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                frames = 0;
                for (auto & r : res) frames += r.frames;
            }
            std::sort(ts.begin(), ts.end());
            const auto st = engine.last_times();
            std::printf("{\"bench_batch\":%d,\"iters\":%d,\"arith\":\"%s\",\"ms_p50\":%.3f,\"ms_min\":%.3f,\"ms_max\":%.3f,"
                        "\"req_per_s_p50\":%.2f,\"audio_s_per_req\":%.4f,\"frames\":%.0f,"
                        "\"last\":{\"duration_ms\":%.3f,\"host_ms\":%.3f,\"decoder_ms\":%.3f}}\n",
                        bench, iters, get("--arith", "exact").c_str(), ts[ts.size() / 2], ts.front(), ts.back(),
                        bench * 1000.0 / ts[ts.size() / 2], frames * 256.0 / 22050.0 / bench, frames,
                        st.duration_ms, st.host_ms, st.decoder_ms);
            return 0;
        }
        if (get("--stream-test", "0") == "1") {
            // Windowed rendering must be byte-identical to the whole-utterance pass.
            int identical = 0, total = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                std::vector<const std::vector<int32_t> *> one{&ids[i]};
                const auto whole = engine.synthesize(one)[0];
                for (int64_t first : {8, 16, 32, 48}) {
                    std::vector<int16_t> joined;
                    int64_t a0 = 0;
                    int64_t unit = first;
                    while (a0 < whole.frames) {
                        const int64_t b0 = std::min<int64_t>(whole.frames, a0 + unit);
                        auto part = engine.synthesize(one, {Window{a0, b0}})[0];
                        joined.insert(joined.end(), part.pcm.begin(), part.pcm.end());
                        a0 = b0;
                        unit = std::min<int64_t>(unit * 2, 256);
                    }
                    ++total;
                    if (joined == whole.pcm) ++identical;
                    else {
                        size_t k = 0;
                        while (k < joined.size() && k < whole.pcm.size() && joined[k] == whole.pcm[k]) ++k;
                        std::fprintf(stderr, "stream mismatch %s first=%lld at sample %zu (frame %zu)\n",
                                     fixtures[i].first.c_str(), static_cast<long long>(first), k, k / 256);
                    }
                }
            }
            std::printf("{\"stream_test\":{\"identical\":%d,\"total\":%d}}\n", identical, total);
            return identical == total ? 0 : 3;
        }
        const std::string out = get("--out");
        const int batch = std::stoi(get("--batch", "1"));
        const bool latent = get("--dump-latent", "0") == "1";
        engine.keep_debug_latent = latent;
        for (size_t i = 0; i < fixtures.size(); i += batch) {
            std::vector<const std::vector<int32_t> *> b;
            for (size_t j = i; j < std::min(fixtures.size(), i + batch); ++j) b.push_back(&ids[j]);
            auto res = engine.synthesize(b);
            for (size_t j = 0; j < res.size(); ++j) {
                const auto & id = fixtures[i + j].first;
                std::ofstream(out + "/" + id + ".pcm16", std::ios::binary)
                    .write(reinterpret_cast<const char *>(res[j].pcm.data()), res[j].pcm.size() * 2);
                std::ofstream f(out + "/" + id + ".ids");
                for (size_t k = 0; k < ids[i + j].size(); ++k) f << (k ? " " : "") << ids[i + j][k];
                f << "\n";
                std::ofstream d(out + "/" + id + ".dur");
                for (size_t k = 0; k < res[j].durations.size(); ++k) d << (k ? " " : "") << res[j].durations[k];
                d << "\n";
            }
            if (latent && batch == 1) {
                std::ofstream(out + "/" + fixtures[i].first + ".latent.f32", std::ios::binary)
                    .write(reinterpret_cast<const char *>(engine.debug_latent.data()), engine.debug_latent.size() * 4);
            }
        }
        std::printf("{\"rendered\":%zu,\"batch\":%d}\n", fixtures.size(), batch);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "sano_cli error: %s\n", e.what());
        return 1;
    }
    return 0;
}
