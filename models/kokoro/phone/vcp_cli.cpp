// vcp_cli.cpp - kokoro-phone harness arm that runs Kokoro through the production path: libmultimodal's C ABI
// (multimodal.h) with the "kokoro" plugin (models/kokoro/plugin.cc), the same calls an app makes through the AAR.
// One fresh process = one round: mm_engine_create + mm_model_load, warm-up, then each timed fixture as one request
// (timed span: mm_tts_submit -> the request's DONE event, steady_clock). Same fixture files, records and memory metric
// (VmHWM) as vck-cli / ort-cli (harness_common.hpp). Input = the fixture's phoneme string (misaki on the build host).
//   vcp-cli --pack DIR --lanes lanes.json --timed T.tsv [--warm W.tsv] [--threads 2] [--mode default] [--options JSON]
//           [--label L] [--out DIR] [--seed 0] [--repeat R] [--duration-s D] [--voice af_heart]
#include "harness_common.hpp"
#include "multimodal.h"

#include <algorithm>
#include <string>
#include <vector>

namespace {
struct Done {
    std::vector<uint8_t> audio;
    int32_t status = -1;
    bool finished = false;
};
}  // namespace

int main(int argc, char** argv) {
    kph::Args a{argc, argv};
    const char* pack = a.get("--pack");
    const char* timed = a.get("--timed");
    if (!pack || !timed) {
        std::fprintf(stderr, "usage: vcp-cli --pack DIR --timed T.tsv [--lanes L.json] [--warm W.tsv] [--threads N] "
                             "[--mode M] [--options JSON] [--label L] [--out DIR] [--seed S] [--repeat R]\n");
        return 2;
    }
    const int threads = std::atoi(a.get("--threads", "2"));
    const uint64_t seed = std::strtoull(a.get("--seed", "0"), nullptr, 10);
    const int repeat = std::max(1, std::atoi(a.get("--repeat", "1")));
    const std::string out = a.get("--out", "");
    const std::string mode = a.get("--mode", "default");
    std::string opts = a.get("--options", "");
    if (opts.empty()) opts = "{\"input\":\"phonemes\",\"threads\":" + std::to_string(threads) + "}";
    kph::Recorder rec{"multimodal-abi", a.get("--label", "vcp")};
    auto timed_fx = kph::read_fixtures(timed);
    std::vector<kph::Fixture> warm_fx;
    if (a.get("--warm")) warm_fx = kph::read_fixtures(a.get("--warm"));

    const double t0 = kph::now_ms();
    mm_engine_config c{};
    c.struct_size = sizeof c;
    c.abi_version = MM_ABI_VERSION;
    c.device_kind = MM_DEVICE_CPU;
    c.lanes_json = a.get("--lanes");
    mm_engine* e = nullptr;
    mm_error err{};
    if (mm_engine_create(&c, &e, &err) != MM_OK) { std::fprintf(stderr, "engine: %s\n", err.message); return 1; }
    mm_model_desc d{};
    d.struct_size = sizeof d;
    d.name = "kokoro";
    d.pack = pack;
    d.mode = mode.c_str();
    d.options_json = opts.c_str();
    mm_model_id model = 0;
    if (mm_model_load(e, &d, &model, &err) != MM_OK) { std::fprintf(stderr, "load: %s\n", err.message); return 1; }
    mm_voice_id voice = MM_INVALID_ID;
    if (mm_voice_lookup(e, model, a.get("--voice", "af_heart"), &voice, &err) != MM_OK) {
        std::fprintf(stderr, "voice: %s\n", err.message);
        return 1;
    }
    const double load_ms = kph::now_ms() - t0;

    auto run = [&](const kph::Fixture& x, bool warm, bool save) {
        if (x.phonemes.empty()) { std::fprintf(stderr, "fixture %s has no phonemes column\n", x.id.c_str()); std::exit(2); }
        Done dn;
        mm_tts_params p{};
        p.struct_size = sizeof p;
        p.flags = MM_REQ_SEED;
        p.seed = seed;
        p.model = model;
        p.text = x.phonemes.data();
        p.text_len = x.phonemes.size();
        p.voice = voice;
        p.speed = 1.0;
        p.format = MM_FORMAT_F32;
        p.output = MM_OUTPUT_COMPLETE;
        mm_request_id id = 0;
        const double s = kph::now_ms();
        if (mm_tts_submit(e, &p, &id, &err) != MM_OK) { std::fprintf(stderr, "submit %s: %s\n", x.id.c_str(), err.message); std::exit(1); }
        mm_event evs[8];
        while (!dn.finished) {
            int32_t n = 0;
            mm_poll(e, evs, 8, -1, &n);
            for (int i = 0; i < n; ++i) {
                if (evs[i].id != id) continue;
                if (evs[i].kind == MM_EVENT_AUDIO) dn.audio.insert(dn.audio.end(), evs[i].data, evs[i].data + evs[i].data_len);
                if (evs[i].kind == MM_EVENT_DONE) { dn.finished = true; dn.status = evs[i].status; }
            }
            mm_events_release(e, evs, n);
        }
        const double ms = kph::now_ms() - s;
        mm_release(e, id);
        if (dn.status != MM_OK) { std::fprintf(stderr, "synth %s: status %d\n", x.id.c_str(), dn.status); std::exit(1); }
        const size_t samples = dn.audio.size() / sizeof(float);
        rec.request(x, warm, ms, samples, 24000);
        if (save) kph::write_pcm(out, x.id, reinterpret_cast<const float*>(dn.audio.data()), samples);
    };
    for (const auto& x : warm_fx) run(x, true, false);
    const double dur_s = std::atof(a.get("--duration-s", "0"));
    const double loop_t0 = kph::now_ms();
    for (int k = 0; k < repeat || (dur_s > 0 && kph::now_ms() - loop_t0 < dur_s * 1000.0); ++k)
        for (const auto& x : timed_fx) {
            run(x, false, k == 0);
            if (dur_s > 0 && k >= repeat - 1 && kph::now_ms() - loop_t0 >= dur_s * 1000.0) break;
        }
    char extra[512];
    mm_model_info info{};
    info.struct_size = sizeof info;
    mm_model_info_get(e, model, &info);
    std::snprintf(extra, sizeof extra, "\"build\":\"multimodal.h kokoro plugin\",\"backend\":\"%s\",\"lane\":\"%s\",\"mode\":\"%s\"",
                  info.backend, info.lane, info.mode);
    rec.summary(load_ms, threads, extra);
    mm_model_unload(e, model);
    mm_engine_destroy(e);
    return 0;
}
