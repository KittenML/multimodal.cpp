// sano_bench: kernel correctness (vs fp32 scalar reference), batch invariance and GPU-only throughput.
//
//   sano_bench --gguf G --config C --espeak-library L --espeak-data D --fixtures F.jsonl
//              [--n 64] [--batches 1,4,16,32] [--reps 3] [--check 2] [--profile] [--write-pcm DIR]
// Prints one JSON object per line (screens are cheap S0/S1 evidence; never a claim by themselves).
#include "../src/sano_model.h"
#include "sano_gpu.h"

#include "engine/community_models/sanotts/frontend.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using nlohmann::json;
using namespace vc::sano;
using engine::models::sanotts::SanoTtsFrontend;
using engine::models::sanotts::SanoTtsPiperFrontend;

static const char * arg(int argc, char ** argv, const char * name, const char * dflt) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return dflt;
}
static bool flag(int argc, char ** argv, const char * name) {
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return true;
    return false;
}
static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

int main(int argc, char ** argv) {
    const std::string gguf_path = arg(argc, argv, "--gguf", "");
    const std::string config_path = arg(argc, argv, "--config", "");
    const std::string lib = arg(argc, argv, "--espeak-library", "");
    const std::string data = arg(argc, argv, "--espeak-data", "");
    const std::string fixtures = arg(argc, argv, "--fixtures", "");
    const int n = std::atoi(arg(argc, argv, "--n", "64"));
    const int reps = std::atoi(arg(argc, argv, "--reps", "3"));
    const int check = std::atoi(arg(argc, argv, "--check", "0"));
    const bool profile = flag(argc, argv, "--profile");
    const std::string write_pcm = arg(argc, argv, "--write-pcm", "");
    const std::string dump_ids = arg(argc, argv, "--dump-ids", "");
    std::vector<int> batches;
    {
        std::stringstream ss(arg(argc, argv, "--batches", "1,4,16,32"));
        std::string item;
        while (std::getline(ss, item, ',')) batches.push_back(std::stoi(item));
    }
    const auto cfg = load_config(config_path);
    Gguf gguf(gguf_path);
    const auto weights = load_weights(gguf, cfg);
    HostStages host(weights, cfg);
    SanoTtsPiperFrontend fe(lib, data, cfg.espeak_voice, cfg.phoneme_id_map, cfg.duration_max_tokens);

    // ---- front end + host stages (single thread, per-request CPU cost)
    std::vector<std::string> texts;
    std::vector<std::string> ids_seen;
    {
        std::ifstream in(fixtures);
        std::string line;
        while (std::getline(in, line) && static_cast<int>(texts.size()) < n) {
            if (line.empty()) continue;
            const auto j = json::parse(line);
            texts.push_back(j.at("text").get<std::string>());
            ids_seen.push_back(j.value("id", std::string()));
        }
    }
    std::vector<PreparedSegment> segs;
    std::vector<std::string> seg_fixture;
    std::ofstream ids_out;
    if (!dump_ids.empty()) ids_out.open(dump_ids);
    double fe_ms = 0, host_ms = 0;
    for (size_t i = 0; i < texts.size(); ++i) {
        for (const auto & chunk : SanoTtsFrontend::split_text(texts[i], 280)) {
            auto t0 = std::chrono::steady_clock::now();
            const auto enc = fe.encode(chunk);
            fe_ms += ms_since(t0);
            t0 = std::chrono::steady_clock::now();
            segs.push_back(host.prepare(enc.token_ids, 1.0F));
            host_ms += ms_since(t0);
            seg_fixture.push_back(ids_seen[i]);
            if (ids_out)
                ids_out << json{{"fixture", ids_seen[i]}, {"ids", enc.token_ids}, {"frames", segs.back().frames},
                                {"durations", segs.back().durations}}
                               .dump()
                        << "\n";
        }
    }
    int64_t total_frames = 0, max_frames = 0;
    for (auto & s : segs) {
        total_frames += s.frames;
        max_frames = std::max(max_frames, s.frames);
    }
    std::cout << json{{"kind", "host_cost"},
                      {"requests", texts.size()},
                      {"segments", segs.size()},
                      {"frontend_ms_per_request", fe_ms / texts.size()},
                      {"host_stages_ms_per_request", host_ms / texts.size()},
                      {"mean_frames", static_cast<double>(total_frames) / segs.size()},
                      {"max_frames", max_frames},
                      {"mean_audio_s", static_cast<double>(total_frames) * 256 / cfg.sample_rate / segs.size()}}
                     .dump()
              << std::endl;

    int64_t cap = 0;
    for (int b : batches) {
        int64_t worst = 0;
        for (size_t i = 0; i < segs.size(); i += b) {
            int64_t f = 0;
            for (size_t j = i; j < std::min(segs.size(), i + b); ++j) f += segs[j].frames;
            worst = std::max(worst, f);
        }
        cap = std::max(cap, worst);
    }
    SanoGpu gpu(weights, 0, std::max<int64_t>(cap, 32768), profile);

    std::vector<std::vector<int16_t>> pcm(segs.size());
    for (size_t i = 0; i < segs.size(); ++i) pcm[i].resize(static_cast<size_t>(segs[i].frames) * 256);
    auto as_gpu = [&](size_t i) { return GpuSegment{segs[i].frame_input.data(), segs[i].frames, pcm[i].data()}; };

    // ---- correctness: GPU vs fp32 scalar reference, one segment at a time
    if (check > 0) {
        gpu.set_debug_wave(true);
        for (int i = 0; i < check && i < static_cast<int>(segs.size()); ++i) {
            gpu.run({as_gpu(i)});
            const auto wave = gpu.debug_waveform(segs[i].frames * 256);
            const auto t0 = std::chrono::steady_clock::now();
            const auto ref = reference_decoder(weights, cfg, segs[i].frame_input, segs[i].frames);
            const double ref_ms = ms_since(t0);
            double max_abs = 0, sum_abs = 0, ref_rms = 0;
            int64_t pcm_diff = 0, pcm_diff_gt1 = 0;
            for (size_t k = 0; k < ref.size(); ++k) {
                const float r = std::min(1.0F, std::max(-1.0F, ref[k]));
                const double d = std::fabs(static_cast<double>(wave[k]) - r);
                max_abs = std::max(max_abs, d);
                sum_abs += d;
                ref_rms += static_cast<double>(r) * r;
                const auto rp = static_cast<int16_t>(std::lrint(r * 32767.0F));
                const int dd = std::abs(static_cast<int>(rp) - static_cast<int>(pcm[i][k]));
                if (dd != 0) ++pcm_diff;
                if (dd > 1) ++pcm_diff_gt1;
            }
            std::cout << json{{"kind", "ref_check"},
                              {"segment", i},
                              {"fixture", seg_fixture[i]},
                              {"samples", ref.size()},
                              {"max_abs_diff", max_abs},
                              {"mean_abs_diff", sum_abs / ref.size()},
                              {"ref_rms", std::sqrt(ref_rms / ref.size())},
                              {"int16_mismatch_fraction", static_cast<double>(pcm_diff) / ref.size()},
                              {"int16_mismatch_gt1", pcm_diff_gt1},
                              {"ref_ms", ref_ms}}
                             .dump()
                      << std::endl;
        }
        gpu.set_debug_wave(false);
    }

    // ---- batch invariance: each segment alone vs inside the largest batch -> bytes must match
    {
        const size_t m = std::min<size_t>(segs.size(), 16);
        std::vector<std::vector<int16_t>> alone(m);
        for (size_t i = 0; i < m; ++i) {
            gpu.run({as_gpu(i)});
            alone[i] = pcm[i];
        }
        std::vector<GpuSegment> b;
        for (size_t i = 0; i < m; ++i) b.push_back(as_gpu(m - 1 - i));  // reversed order, different offsets
        gpu.run(b);
        size_t mismatched = 0;
        for (size_t i = 0; i < m; ++i)
            if (alone[i] != pcm[i]) ++mismatched;
        std::cout << json{{"kind", "batch_invariance"}, {"segments", m}, {"mismatched_segments", mismatched}}.dump()
                  << std::endl;
    }

    if (!write_pcm.empty()) {
        // Fresh full pass over every segment (batches of 16) so each written file is this build's output.
        for (size_t i = 0; i < segs.size(); i += 16) {
            std::vector<GpuSegment> g;
            for (size_t j = i; j < std::min(segs.size(), i + 16); ++j) g.push_back(as_gpu(j));
            gpu.run(g);
        }
        for (size_t i = 0; i < segs.size(); ++i) {
            std::ofstream out(write_pcm + "/" + seg_fixture[i] + ".s16le", std::ios::binary);
            out.write(reinterpret_cast<const char *>(pcm[i].data()), pcm[i].size() * 2);
        }
    }

    // ---- GPU-only throughput per batch size
    for (int b : batches) {
        std::vector<std::vector<GpuSegment>> groups;
        for (size_t i = 0; i < segs.size(); i += b) {
            std::vector<GpuSegment> g;
            for (size_t j = i; j < std::min(segs.size(), i + b); ++j) g.push_back(as_gpu(j));
            groups.push_back(std::move(g));
        }
        gpu.run(groups[0]);  // warm
        std::vector<double> stage(kStageCount, 0.0);
        const auto t0 = std::chrono::steady_clock::now();
        int runs = 0;
        for (int r = 0; r < reps; ++r)
            for (auto & g : groups) {
                gpu.run(g);
                ++runs;
                if (profile)
                    for (int s = 0; s < kStageCount; ++s) stage[s] += gpu.last_stage_ms[s];
            }
        const double ms = ms_since(t0);
        const double audio_s = static_cast<double>(total_frames) * 256 / cfg.sample_rate * reps;
        json st = json::object();
        if (profile)
            for (int s = 0; s < kStageCount; ++s) st[gpu_stage_name(s)] = stage[s] / runs;
        std::cout << json{{"kind", "gpu_throughput"},
                          {"batch", b},
                          {"batches_run", runs},
                          {"wall_ms_per_batch", ms / runs},
                          {"segments_per_s", segs.size() * reps / (ms / 1000.0)},
                          {"audio_s_per_s", audio_s / (ms / 1000.0)},
                          {"gflop_per_s_est", audio_s * 2.26 / (ms / 1000.0)},
                          {"stage_ms_per_batch", st}}
                         .dump()
                  << std::endl;
    }
    return 0;
}
