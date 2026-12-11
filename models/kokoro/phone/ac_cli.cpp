// ac_cli.cpp - kokoro-phone competitor arm: audio.cpp (pinned 44ec8089) Kokoro through its C API (audiocpp.h), the
// in-process path its docs recommend for embedding (warm session, graph reuse). Same fixture files, timed span (one
// audiocpp_session_run per fixture), records and VmHWM as vck-cli / ort-cli (harness_common.hpp). Input = the fixture's
// misaki phoneme string through audio.cpp's own "phonemes" request option (its phoneme-input path, so the work matches
// the other arms'); voice af_heart, seed 0. Precision is the GGUF's (audio.cpp ships q8_0 and bf16 Kokoro weights).
//   ac-cli --model kokoro.gguf --timed T.tsv [--warm W.tsv] [--threads 2] [--label L] [--out DIR] [--seed 0]
#include "harness_common.hpp"
#include "audiocpp.h"

#include <string>
#include <vector>

int main(int argc, char** argv) {
    kph::Args a{argc, argv};
    const char* model_path = a.get("--model");
    const char* timed = a.get("--timed");
    if (!model_path || !timed) {
        std::fprintf(stderr, "usage: ac-cli --model M.gguf --timed T.tsv [--warm W.tsv] [--threads N] [--label L] [--out DIR]\n");
        return 2;
    }
    const int threads = std::atoi(a.get("--threads", "2"));
    const std::string seed = a.get("--seed", "0");
    const std::string out = a.get("--out", "");
    kph::Recorder rec{"audiocpp", a.get("--label", "ac")};
    auto timed_fx = kph::read_fixtures(timed);
    std::vector<kph::Fixture> warm_fx;
    if (a.get("--warm")) warm_fx = kph::read_fixtures(a.get("--warm"));

    const double t0 = kph::now_ms();
    audiocpp_registry* reg = nullptr;
    if (audiocpp_registry_create(nullptr, &reg) != AUDIOCPP_OK) { std::fprintf(stderr, "registry: %s\n", audiocpp_last_error()); return 1; }
    audiocpp_model* model = nullptr;
    audiocpp_model_config mc{};
    mc.family_hint = "kokoro_tts";
    if (audiocpp_model_load(reg, model_path, &mc, nullptr, &model) != AUDIOCPP_OK) {
        std::fprintf(stderr, "model: %s\n", audiocpp_last_error());
        return 1;
    }
    audiocpp_backend_config bc{};
    bc.backend = "cpu";
    bc.device = 0;
    bc.threads = threads;
    audiocpp_session* sess = nullptr;
    if (audiocpp_session_create(model, "tts", "offline", &bc, nullptr, &sess) != AUDIOCPP_OK) {
        std::fprintf(stderr, "session: %s\n", audiocpp_last_error());
        return 1;
    }
    const double load_ms = kph::now_ms() - t0;

    auto run = [&](const kph::Fixture& x, bool warm, bool save) {
        if (x.phonemes.empty()) { std::fprintf(stderr, "fixture %s has no phonemes column\n", x.id.c_str()); std::exit(2); }
        audiocpp_request* req = audiocpp_request_create();
        audiocpp_request_set_text(req, x.text.empty() ? "." : x.text.c_str(), "en-us");
        audiocpp_request_set_voice_id(req, "af_heart");
        audiocpp_request_set_option(req, "seed", seed.c_str());
        const char* ps[1] = {x.phonemes.c_str()};
        if (audiocpp_request_set_option_array(req, "phonemes", ps, 1) != AUDIOCPP_OK) {
            std::fprintf(stderr, "phonemes option: %s\n", audiocpp_last_error());
            std::exit(1);
        }
        audiocpp_result* res = nullptr;
        const double s = kph::now_ms();
        const audiocpp_status st = audiocpp_session_run(sess, req, &res);
        const double ms = kph::now_ms() - s;
        if (st != AUDIOCPP_OK) { std::fprintf(stderr, "run %s: %s\n", x.id.c_str(), audiocpp_last_error()); std::exit(1); }
        const float* pcm = nullptr;
        size_t frames = 0;
        int sr = 0, ch = 0;
        audiocpp_result_audio(res, &pcm, &frames, &sr, &ch);
        rec.request(x, warm, ms, frames, sr > 0 ? sr : 24000);
        if (save && ch == 1) kph::write_pcm(out, x.id, pcm, frames);
        audiocpp_result_free(res);
        audiocpp_request_free(req);
    };
    for (const auto& x : warm_fx) run(x, true, false);
    for (const auto& x : timed_fx) run(x, false, true);
    char extra[256];
    std::snprintf(extra, sizeof extra, "\"build\":\"audio.cpp %s\",\"model\":\"%s\"", audiocpp_build_version(), model_path);
    rec.summary(load_ms, threads, extra);
    audiocpp_session_free(sess);
    audiocpp_model_free(model);
    audiocpp_registry_free(reg);
    return 0;
}
