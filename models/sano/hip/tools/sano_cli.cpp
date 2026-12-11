// sano_cli: the Sano HIP engine in process (no HTTP), for byte checks, tiling checks, listening clips and an
// engine-only throughput probe. Lane tool (sano-hip); never part of the serving path.
//
//   sano_cli --gguf G --config C --espeak-library L --espeak-data D --fixtures F.jsonl [--n N] [--offset K]
//            [--out DIR] [--max-frames 8192] [--tile-frames 4096] [--halo-frames 40] [--host-threads 0] [--run-ahead 2]
//            [--concurrency 1] [--speed 1.0] [--chunk 280] [--repeat 1]
//
// Fixtures: JSON lines with "text" (or "input") and optional "id". --out writes <id>.s16le per fixture and
// manifest.json (sha256, samples). --concurrency C keeps C requests in flight (closed loop) and reports req/s.
#include "engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

using nlohmann::json;
using namespace vc::sano;

namespace {
const char * arg(int argc, char ** argv, const char * name, const char * dflt) {
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], name) == 0) return argv[i + 1];
    return dflt;
}

std::string sha256_bytes(const void * p, size_t n, const std::string & tmpdir) {
    const std::string path = tmpdir + "/.sha_tmp";
    {
        std::ofstream o(path, std::ios::binary);
        o.write(static_cast<const char *>(p), static_cast<std::streamsize>(n));
    }
    std::string h = sha256_file(path);
    std::remove(path.c_str());
    return h;
}
}  // namespace

int main(int argc, char ** argv) {
    EngineOptions opt;
    opt.gguf_path = arg(argc, argv, "--gguf", "");
    opt.config_path = arg(argc, argv, "--config", "");
    opt.espeak_library = arg(argc, argv, "--espeak-library", "");
    opt.espeak_data = arg(argc, argv, "--espeak-data", "");
    opt.max_frames = std::atoll(arg(argc, argv, "--max-frames", "8192"));
    opt.tile_frames = std::atoll(arg(argc, argv, "--tile-frames", "4096"));
    opt.halo_frames = std::atoll(arg(argc, argv, "--halo-frames", "40"));
    opt.host_threads = std::atoi(arg(argc, argv, "--host-threads", "0"));
    opt.run_ahead = std::atoi(arg(argc, argv, "--run-ahead", "2"));
    opt.run_ahead_frames = std::atoll(arg(argc, argv, "--run-ahead-frames", "0"));
    const std::string fixtures = arg(argc, argv, "--fixtures", "");
    const int n = std::atoi(arg(argc, argv, "--n", "64"));
    const int offset = std::atoi(arg(argc, argv, "--offset", "0"));
    const std::string out = arg(argc, argv, "--out", "");
    const int conc = std::max(1, std::atoi(arg(argc, argv, "--concurrency", "1")));
    const float speed = std::stof(arg(argc, argv, "--speed", "1.0"));
    const int64_t chunk = std::atoll(arg(argc, argv, "--chunk", "280"));
    const int repeat = std::max(1, std::atoi(arg(argc, argv, "--repeat", "1")));
    if (opt.gguf_path.empty() || fixtures.empty()) {
        std::fprintf(stderr, "usage: see the header of tools/sano_cli.cpp\n");
        return 2;
    }
    std::vector<std::string> ids, texts;
    {
        std::ifstream in(fixtures);
        std::string line;
        int k = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            if (k++ < offset) continue;
            const json j = json::parse(line);
            texts.push_back(j.contains("text") ? j["text"].get<std::string>() : j.at("input").get<std::string>());
            ids.push_back(j.contains("id") ? j["id"].get<std::string>() : std::to_string(k - 1));
            if (static_cast<int>(texts.size()) >= n) break;
        }
    }
    const int64_t t_load = now_us();
    SanoEngine engine(opt);
    (void)engine.synthesize("Warm up.", 1.0F, chunk);
    std::fprintf(stderr, "loaded in %.1f ms; %zu fixtures; max_frames %lld tile %lld halo %lld\n",
                 (now_us() - t_load) / 1e3, texts.size(), (long long)opt.max_frames, (long long)opt.tile_frames,
                 (long long)opt.halo_frames);

    std::vector<std::vector<int16_t>> pcm(texts.size());
    std::vector<std::string> errors(texts.size());
    std::mutex mu;
    std::condition_variable cv;
    int64_t t0 = 0;
    double best_rps = 0.0;
    for (int rep = 0; rep < repeat; ++rep) {
        size_t next = 0, done = 0;
        int inflight = 0;
        t0 = now_us();
        std::unique_lock<std::mutex> lk(mu);
        while (done < texts.size()) {
            while (inflight < conc && next < texts.size()) {
                const size_t i = next++;
                ++inflight;
                SynthRequest r;
                r.text = texts[i];
                r.speed = speed;
                r.chunk_size = chunk;
                r.done = [&, i](SynthResult && res) {
                    std::lock_guard<std::mutex> g(mu);
                    if (res.status == SynthStatus::kOk) pcm[i] = std::move(res.pcm);
                    else errors[i] = res.error.empty() ? "error" : res.error;
                    --inflight;
                    ++done;
                    cv.notify_all();
                };
                lk.unlock();
                engine.submit(std::move(r));
                lk.lock();
            }
            // Wake only when a slot can be refilled or everything finished; a predicate that is already true
            // (inflight < conc after the last submit) would spin while holding mu and starve the done callbacks.
            cv.wait(lk, [&] { return (inflight < conc && next < texts.size()) || done == texts.size(); });
        }
        const double s = (now_us() - t0) / 1e6;
        const double rps = texts.size() / s;
        best_rps = std::max(best_rps, rps);
        std::fprintf(stderr, "rep %d: %zu requests in %.3f s = %.2f req/s (concurrency %d)\n", rep, texts.size(), s,
                     rps, conc);
    }
    int n_err = 0;
    for (auto & e : errors) n_err += !e.empty();
    json manifest = {{"fixtures", fixtures},
                     {"offset", offset},
                     {"n", texts.size()},
                     {"errors", n_err},
                     {"max_frames", opt.max_frames},
                     {"tile_frames", opt.tile_frames},
                     {"halo_frames", opt.halo_frames},
                     {"concurrency", conc},
                     {"best_req_per_s", best_rps},
                     {"model_sha256", engine.model_sha256()},
                     {"stats",
                      {{"segments", engine.stats().segments.load()},
                       {"units", engine.stats().units.load()},
                       {"tiled_segments", engine.stats().tiled_segments.load()},
                       {"batches", engine.stats().batches.load()},
                       {"max_batch_units", engine.stats().max_batch_units.load()}}},
                     {"items", json::array()}};
    if (!out.empty()) {
        std::filesystem::create_directories(out);
        for (size_t i = 0; i < texts.size(); ++i) {
            json it = {{"id", ids[i]}, {"samples", pcm[i].size()}};
            if (!errors[i].empty()) it["error"] = errors[i];
            else {
                std::ofstream o(out + "/" + ids[i] + ".s16le", std::ios::binary);
                o.write(reinterpret_cast<const char *>(pcm[i].data()),
                        static_cast<std::streamsize>(pcm[i].size() * 2));
                it["sha256"] = sha256_bytes(pcm[i].data(), pcm[i].size() * 2, out);
            }
            manifest["items"].push_back(it);
        }
        std::ofstream(out + "/manifest.json") << manifest.dump(1) << "\n";
    }
    std::cout << manifest.dump() << std::endl;
    return n_err ? 1 : 0;
}
