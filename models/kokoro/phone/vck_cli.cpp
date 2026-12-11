// vck_cli.cpp - Multimodal.cpp Kokoro-82M phone CLI. One fresh process = one round:
// load, warm up on the warm-up fixtures, then time each timed fixture (one vck_synthesize call each).
//   vck-cli --arch kokoro_fp32_arch.json --weights kokoro_fp32.bin --voice af_heart.f32 \
//           --timed timed.tsv [--warm warm.tsv] [--threads 2] [--label x] [--out DIR] [--seed 0]
//           [--profile] [--repeat R] [--ab-opt KEY=V1,V2,...]
// --ab-opt: within-process A/B of a vck_set_option switch that acts at call time (e.g. wino_block): request i of every
// pass runs with V[i % n] (alternating, so both variants see the same thermal state); the label gets ":KEY=V".
// Token ids and the style row come from the fixture file (misaki on the build host, identical for every arm).
#include "harness_common.hpp"
#include "mm_kokoro.h"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    kph::Args a{argc, argv};
    const char* arch = a.get("--arch");
    const char* weights = a.get("--weights");
    const char* voice = a.get("--voice");
    const char* timed = a.get("--timed");
    if (!arch || !weights || !voice || !timed) {
        std::fprintf(stderr, "usage: vck-cli --arch A --weights W --voice V.f32 --timed T.tsv [--warm W.tsv] [--threads N] "
                             "[--label L] [--out DIR] [--seed S] [--profile] [--repeat R]\n");
        return 2;
    }
    const int threads = std::atoi(a.get("--threads", "2"));
    const uint64_t seed = std::strtoull(a.get("--seed", "0"), nullptr, 10);
    const int repeat = std::max(1, std::atoi(a.get("--repeat", "1")));
    const std::string out = a.get("--out", "");
    const bool profile = a.has("--profile");
    kph::Recorder rec{"multimodal", a.get("--label", "vc")};
    const std::string base_label = rec.label;
    std::string ab_key;
    std::vector<std::string> ab_vals;
    if (const char* ab = a.get("--ab-opt")) {
        const std::string s = ab;
        const size_t eq = s.find('=');
        ab_key = s.substr(0, eq);
        std::string rest = s.substr(eq + 1);
        size_t b = 0;
        while (true) { size_t e = rest.find(',', b); ab_vals.push_back(rest.substr(b, e == std::string::npos ? e : e - b)); if (e == std::string::npos) break; b = e + 1; }
    }
    int ab_i = 0, ab_pass = 0, ab_fx = 0;
    size_t ab_last = 0;

    const std::vector<float> pack = kph::read_f32(voice);
    const int rows = (int)(pack.size() / 256);
    auto timed_fx = kph::read_fixtures(timed);
    std::vector<kph::Fixture> warm_fx;
    if (a.get("--warm")) warm_fx = kph::read_fixtures(a.get("--warm"));

    const double t0 = kph::now_ms();
    vck_model* m = nullptr;
    if (vck_load(arch, weights, threads, &m)) { std::fprintf(stderr, "load: %s\n", vck_last_error()); return 1; }
    const double load_ms = kph::now_ms() - t0;

    auto run = [&](const kph::Fixture& x, bool warm, bool save) {
        const int r = std::min(std::max(x.style_row, 0), rows - 1);
        if (!ab_vals.empty()) {
            // variant = (pass + fixture index) mod n: with --repeat n every fixture runs once under every variant, and
            // consecutive requests alternate variants (warm-up requests use variant 0)
            const size_t vi = warm ? 0 : (size_t)(ab_pass + ab_fx) % ab_vals.size();
            ++ab_i;
            const std::string& v = ab_vals[vi];
            ab_last = vi;
            if (vck_set_option(ab_key.c_str(), v.c_str())) { std::fprintf(stderr, "bad --ab-opt %s=%s\n", ab_key.c_str(), v.c_str()); std::exit(2); }
            rec.label = base_label + ":" + ab_key + "=" + v;
        }
        vck_rng* rng = vck_rng_new(seed);
        float* audio = nullptr;
        size_t n = 0;
        const double s = kph::now_ms();
        const int rc = vck_synthesize(m, x.ids.data(), x.ids.size(), pack.data() + (size_t)r * 256, 1.0f, rng, &audio, &n);
        const double ms = kph::now_ms() - s;
        vck_rng_free(rng);
        if (rc) { std::fprintf(stderr, "synth %s: %s\n", x.id.c_str(), vck_last_error()); std::exit(1); }
        rec.request(x, warm, ms, n, 24000);
        if (save) kph::write_pcm(out, ab_vals.empty() ? x.id : x.id + "." + ab_key + "=" + ab_vals[ab_last], audio, n);
        vck_free(audio);
    };
    for (const auto& x : warm_fx) run(x, true, false);
    if (profile) vck_set_profile(m, 1);
    // --duration-s D: keep cycling the timed set until D seconds of timed work have passed (thermal loop).
    const double dur_s = std::atof(a.get("--duration-s", "0"));
    const double loop_t0 = kph::now_ms();
    for (int k = 0; k < repeat || (dur_s > 0 && kph::now_ms() - loop_t0 < dur_s * 1000.0); ++k)
        for (size_t j = 0; j < timed_fx.size(); ++j) {
            const auto& x = timed_fx[j];
            ab_pass = k; ab_fx = (int)j;
            run(x, false, k == 0 || !ab_vals.empty());
            if (dur_s > 0 && k >= repeat - 1 && kph::now_ms() - loop_t0 >= dur_s * 1000.0) break;
        }
    rec.label = base_label;
    char extra[256];
    std::snprintf(extra, sizeof extra, "\"build\":\"%s\",\"profile\":%s", vck_build_info(), profile ? "true" : "false");
    rec.summary(load_ms, threads, extra);
    if (profile) {
        const size_t need = vck_profile_dump(m, nullptr, 0, 0);
        std::vector<char> buf(need + 1);
        vck_profile_dump(m, buf.data(), buf.size(), 1);
        // "layer\top\tms" lines -> stderr-free JSON lines on stdout, tagged
        std::istringstream is(buf.data());
        std::string line;
        while (std::getline(is, line)) {
            const size_t t1 = line.find('\t'), t2 = line.find('\t', t1 + 1);
            if (t1 == std::string::npos || t2 == std::string::npos) continue;
            std::printf("{\"prof\":true,\"layer\":\"%s\",\"op\":\"%s\",\"ms\":%s}\n", line.substr(0, t1).c_str(),
                        line.substr(t1 + 1, t2 - t1 - 1).c_str(), line.substr(t2 + 1).c_str());
        }
    }
    vck_free_model(m);
    return 0;
}
