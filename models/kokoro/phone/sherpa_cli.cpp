// sherpa_cli.cpp - sherpa-onnx Kokoro arm (its C API: its own text front end, sentence split and ONNX Runtime),
// same fixture file (the text column), same timed span (one SherpaOnnxOfflineTtsGenerate call per fixture) and same
// records as vck_cli. One fresh process = one round.
//   sherpa-cli --dir kokoro-multi-lang-v1_0 --timed T.tsv [--warm W.tsv] [--threads 2] [--sid 3] [--label x] [--out DIR]
#include "harness_common.hpp"

#include "sherpa-onnx/c-api/c-api.h"

#include <string>
#include <vector>

int main(int argc, char** argv) {
    kph::Args a{argc, argv};
    const char* dir = a.get("--dir");
    const char* timed = a.get("--timed");
    if (!dir || !timed) {
        std::fprintf(stderr, "usage: sherpa-cli --dir MODEL_DIR --timed T.tsv [--warm W.tsv] [--threads N] [--sid S] "
                             "[--label L] [--out DIR] [--model model.onnx] [--lexicon a,b]\n");
        return 2;
    }
    const int threads = std::atoi(a.get("--threads", "2"));
    const int sid = std::atoi(a.get("--sid", "3"));
    const std::string out = a.get("--out", "");
    const std::string d = dir;
    const std::string model = d + "/" + a.get("--model", "model.onnx");
    const std::string voices = d + "/voices.bin", tokens = d + "/tokens.txt", data = d + "/espeak-ng-data",
                      dict = d + "/dict";
    std::string lex = a.get("--lexicon", "");
    if (lex.empty()) lex = d + "/lexicon-us-en.txt";
    kph::Recorder rec{"sherpa", a.get("--label", "sherpa")};
    auto timed_fx = kph::read_fixtures(timed);
    std::vector<kph::Fixture> warm_fx;
    if (a.get("--warm")) warm_fx = kph::read_fixtures(a.get("--warm"));

    const double t0 = kph::now_ms();
    SherpaOnnxOfflineTtsConfig cfg;
    std::memset(&cfg, 0, sizeof cfg);
    cfg.model.kokoro.model = model.c_str();
    cfg.model.kokoro.voices = voices.c_str();
    cfg.model.kokoro.tokens = tokens.c_str();
    cfg.model.kokoro.data_dir = data.c_str();
    cfg.model.kokoro.dict_dir = dict.c_str();
    cfg.model.kokoro.lexicon = lex.c_str();
    cfg.model.kokoro.length_scale = 1.0f;
#ifdef KPH_SHERPA_HAS_LANG
    cfg.model.kokoro.lang = "en-us";
#endif
    cfg.model.num_threads = threads;
    cfg.model.debug = a.has("--debug") ? 1 : 0;
    cfg.model.provider = "cpu";
    cfg.max_num_sentences = 1;
    const SherpaOnnxOfflineTts* tts = SherpaOnnxCreateOfflineTts(&cfg);
    if (!tts) { std::fprintf(stderr, "sherpa: create failed\n"); return 1; }
    const double load_ms = kph::now_ms() - t0;
    const int sr = SherpaOnnxOfflineTtsSampleRate(tts);

    auto run = [&](const kph::Fixture& x, bool warm, bool save) {
        const double s = kph::now_ms();
        const SherpaOnnxGeneratedAudio* au = SherpaOnnxOfflineTtsGenerate(tts, x.text.c_str(), sid, 1.0f);
        const double ms = kph::now_ms() - s;
        if (!au) { std::fprintf(stderr, "sherpa: generate failed for %s\n", x.id.c_str()); std::exit(1); }
        rec.request(x, warm, ms, (size_t)au->n, au->sample_rate);
        if (save) kph::write_pcm(out, x.id, au->samples, (size_t)au->n);
        SherpaOnnxDestroyOfflineTtsGeneratedAudio(au);
    };
    for (const auto& x : warm_fx) run(x, true, false);
    for (const auto& x : timed_fx) run(x, false, true);
    std::string extra = "\"sid\":" + std::to_string(sid) + ",\"sample_rate\":" + std::to_string(sr) + ",\"model\":\"" +
                        a.get("--model", "model.onnx") + "\"";
    rec.summary(load_ms, threads, extra.c_str());
    SherpaOnnxDestroyOfflineTts(tts);
    return 0;
}
