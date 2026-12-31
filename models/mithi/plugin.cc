// Multimodal.cpp model plugin "mithi": Mithi v1 Flash (Oomni/mithi-v1-flash), through core/include/multimodal.h.
// Shared file: one plugin, backends picked by the engine's device kind:
//   CPU  -> mithi::Engine::create          (models/mithi/engine)
//   CUDA -> mithi::create_cuda_engine      (models/mithi/cuda; MM_MITHI_HAS_CUDA)
//   HIP  -> mithi::create_hip_engine       (models/mithi/hip; MM_MITHI_HAS_HIP)
// Every backend implements mithi::Engine (engine/include/mithi/engine.h) and reads its own keys from options_json.
//
// The plugin is a thin adapter over the native engine in models/mithi/engine (mithi::Engine): every model stage runs
// in C++ in this process (IndicBERT, writer encoder, KV-cached writer with torch's CPU sampler replayed exactly,
// decode(), Kokoro text encoder, SineGen/STFT, iSTFTNet decoder on the tts08 CPU interpreter). The text front end
// (Maya normaliser, misaki/espeak-ng G2P, SentencePiece) runs in out-of-process helpers: the native mithi_fe_native
// (phone/frontend.cmake), which starts the GPL espeak-ng helper as a further process (never loaded here).
//
// Load: desc->pack = the published GGUF, with options_json {"text": the text data archive (tools/mithi_pack_to_gguf.py)}.
// Or desc->pack = a pack directory converted on this computer, with its own weights. options_json:
//   {"assets": "/path/to/fe_assets", "helpers": 2, "cpus": "0-4,6-10", "helper_cpus": "", "slots": 0, "rule": "v7", "timing_log": false,
//    "default_voice": "charvi", "default_language": "en"}
// "helper_python" + "helper_script" (.../mithi_fe_helper.py) run the Python reference front end instead.
// Requests: language (BCP 47 primary tag: en, hi, bn, ...), voice (charvi, satvik), seed (MM_REQ_SEED; default 0 as
// the reference), control_json {"writer_temp": f, "top_p": f}. Output: buffered (InstanceNorm runs over the whole
// utterance), one AUDIO event with the complete PCM s16le (or f32) then DONE.
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "mithi/engine.h"
#include "vc/data_archive.h"
#include "vc/model.h"
#include "vc/registry.h"
#if !defined(MM_MITHI_PHONE_ENGINE)
#if defined(_WIN32)
#include "vc/windows_process.h"
#else
#include <dlfcn.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif
#endif

namespace mithi {
#if defined(MM_MITHI_HAS_CUDA)
std::unique_ptr<Engine> create_cuda_engine(const EngineConfig& cfg, const std::string& options_json, int device,
                                           std::string* err);
#endif
#if defined(MM_MITHI_HAS_HIP)
std::unique_ptr<Engine> create_hip_engine(const EngineConfig& cfg, const std::string& options_json, int device,
                                          std::string* err);
#endif
}  // namespace mithi

namespace {

using json = nlohmann::json;
using vc::EventRecord;
using vc::Status;

#if !defined(MM_MITHI_PHONE_ENGINE)
// mithi_fe_native is installed beside the server. A program that embeds libmultimodal finds it beside the library
// or in ../bin (not on Windows: there it must be beside the program).
std::string native_front_end() {
#if defined(_WIN32)
    const auto file = (vc::win::executable_path().parent_path() / L"mithi_fe_native.exe").u8string();
    return std::string(file.begin(), file.end());
#else
    std::error_code ec;
#if defined(__APPLE__)
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string exe(size, '\0');
    if (_NSGetExecutablePath(exe.data(), &size) != 0) exe.clear();
    const std::filesystem::path self = exe.c_str();
#else
    const std::filesystem::path self = std::filesystem::read_symlink("/proc/self/exe", ec);
#endif
    const auto beside = self.parent_path() / "mithi_fe_native";
    static const int anchor = 0;
    Dl_info module{};
    if (!std::filesystem::exists(beside, ec) && dladdr(&anchor, &module) != 0 && module.dli_fname) {
        const auto lib = std::filesystem::path(module.dli_fname).parent_path();
        for (const auto& found : {lib / "mithi_fe_native", lib.parent_path() / "bin" / "mithi_fe_native"})
            if (std::filesystem::exists(found, ec)) return found.string();
    }
    return beside.string();
#endif
}
#endif

std::vector<int> parse_cpus(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        const auto d = tok.find('-');
        if (d == std::string::npos) out.push_back(std::stoi(tok));
        else for (int c = std::stoi(tok.substr(0, d)); c <= std::stoi(tok.substr(d + 1)); ++c) out.push_back(c);
    }
    return out;
}

int32_t mm_status_of_http(int http, const std::string& code) {
    if (code == "voice_not_found") return MM_ERR_INVALID_VOICE;
    if (code == "invalid_language") return MM_ERR_INVALID_LANGUAGE;
    if (http == 499) return MM_ERR_CANCELLED;
    if (http >= 400 && http < 500) return MM_ERR_INVALID_INPUT;
    if (http == 503) return MM_ERR_SERVICE_UNAVAILABLE;
    return MM_ERR_SPEECH_GENERATION_FAILED;
}

class MithiInstance final : public vc::ModelInstance {
 public:
    MithiInstance(vc::EventSink* sink, std::unique_ptr<mithi::Engine> eng) : sink_(sink), eng_(std::move(eng)) {
        info_ = json::parse(eng_->info_json());
        for (const auto& v : info_["voices"]) voices_.push_back(v.get<std::string>());
    }
    ~MithiInstance() override { shutdown(); }

    void info(mm_model_info* out) const override {
        out->task = MM_TASK_TTS;
        // No cross-request batching: every request runs alone on its own CPUs, so bytes do not depend on load;
        // same text + seed -> same bytes for any team size (checked: thread-count invariance, fresh processes).
        out->caps = MM_CAP_TTS | MM_CAP_SEEDED_DETERMINISM | MM_CAP_BATCH_INVARIANT;
        out->sample_rate = 24000;
        out->precision_tier = MM_TIER_X;
        std::snprintf(out->revision, sizeof out->revision, "%s", "01716823f690fe90d986d2deeb2d52e589fbf157");
    }
    std::string stats_json() const override { return eng_->stats_json(); }

    Status tts_submit(const vc::RequestHandle& h, const mm_tts_params& p) override {
        if (p.format != MM_FORMAT_PCM && p.format != MM_FORMAT_F32)
            return Status::Error(MM_ERR_INVALID_RESPONSE_FORMAT, "mithi emits pcm or f32; the server encodes others",
                                 "response_format");
        if (!p.text || p.text_len == 0) return Status::Error(MM_ERR_INVALID_INPUT, "input must not be blank", "input");
        if (p.speed != 0 && p.speed != 1)
            return Status::Error(MM_ERR_UNSUPPORTED, "Mithi supports speed 1.0 only", "speed");
        mithi::Request r;
        r.text.assign(p.text, p.text_len);
        if (p.language && *p.language) {
            std::string l(p.language);
            const auto dash = l.find_first_of("-_");
            if (dash != std::string::npos) l = l.substr(0, dash);
            for (auto& c : l) c = (char)std::tolower((unsigned char)c);
            r.lang = l;
        }
        if (p.voice != MM_INVALID_ID) {
            if (p.voice > voices_.size()) return Status::Error(MM_ERR_INVALID_VOICE, "unknown voice", "voice");
            r.voice = voices_[p.voice - 1];
        }
        if (p.flags & MM_REQ_SEED) r.seed = p.seed;
        if (p.control_json && *p.control_json) {
            try {
                auto c = json::parse(p.control_json);
                for (auto it = c.begin(); it != c.end(); ++it) {
                    if (it.key() == "writer_temp" && it->is_number()) r.writer_temp = it->get<float>();
                    else if (it.key() == "top_p" && it->is_number()) r.top_p = it->get<float>();
                    else return Status::Error(MM_ERR_UNSUPPORTED, "unknown control " + it.key(), "control_json");
                }
            } catch (const json::exception&) {
                return Status::Error(MM_ERR_INVALID_REQUEST, "control_json is not JSON", "control_json");
            }
        }
        const uint64_t pub = h.id;
        const bool f32 = p.format == MM_FORMAT_F32;
        uint64_t eid = 0;
        int http = 0;
        std::string code, msg;
        std::lock_guard<std::mutex> lk(mu_);   // the done callback looks the id up: register before it can run
        const bool ok = eng_->submit(r, [this, pub, f32](int st, const std::string& c, const std::string& m, mithi::Result&& res) {
            {
                std::lock_guard<std::mutex> lk2(mu_);
                ids_.erase(pub);
            }
            if (st == 200) {
                EventRecord ev;
                ev.kind = MM_EVENT_AUDIO;
                ev.sample_rate = 24000;
                ev.sample_begin = 0;
                ev.samples = (int32_t)res.pcm.size();
                ev.chunk_index = 0;
                ev.is_final = 1;
                if (f32) {
                    ev.data.resize(res.pcm.size() * 4);
                    for (size_t i = 0; i < res.pcm.size(); ++i) {
                        const float x = (float)res.pcm[i] / 32768.0f;
                        std::memcpy(ev.data.data() + i * 4, &x, 4);
                    }
                } else {
                    ev.data.resize(res.pcm.size() * 2);
                    std::memcpy(ev.data.data(), res.pcm.data(), ev.data.size());
                }
                sink_->publish(pub, std::move(ev));
                EventRecord m;
                m.kind = MM_EVENT_METRICS;
                m.name = "mithi_request";
                m.fields_json = res.timing_json;
                sink_->publish(pub, std::move(m));
            }
            EventRecord d;
            d.kind = MM_EVENT_DONE;
            d.status = st == 200 ? MM_OK : mm_status_of_http(st, c);
            if (st != 200) {
                vc::fill_error(Status::Error(d.status, m.empty() ? c : m), &d.error);
                d.has_error = true;
            }
            sink_->publish(pub, std::move(d));
        }, &eid, &http, &code, &msg);
        if (!ok) {
            if (code == "invalid_language" && info_["languages"].is_array()) {
                std::string known;
                for (const auto& name : info_["languages"])
                    if (name.is_string()) known += (known.empty() ? "" : ", ") + name.get<std::string>();
                msg += ": use one of " + known;
            }
            return Status::Error(mm_status_of_http(http, code), msg,
                                 code == "voice_not_found" ? "voice" : code == "invalid_language" ? "language" : "input");
        }
        ids_[pub] = eid;
        return Status::Ok();
    }

    Status voice_lookup(const char* name, uint64_t* out) override {
        for (size_t i = 0; i < voices_.size(); ++i)
            if (voices_[i] == name) { *out = i + 1; return Status::Ok(); }
        return Status::Error(MM_ERR_INVALID_VOICE, std::string("unknown voice '") + name + "'", "voice");
    }
    Status voice_info(uint64_t v, mm_voice_info* out) override {
        if (v < 1 || v > voices_.size()) return Status::Error(MM_ERR_INVALID_HANDLE, "unknown voice");
        std::snprintf(out->name, sizeof out->name, "%s", voices_[v - 1].c_str());
        std::snprintf(out->language, sizeof out->language, "%s", "mul");
        return Status::Ok();
    }
    Status voices_json(std::string* out) override {
        json a = json::array();
        for (const auto& v : voices_) a.push_back({{"name", v}, {"language", "mul"}, {"kind", 0}});
        *out = a.dump();
        return Status::Ok();
    }

    Status cancel(uint64_t id, int32_t) override {
        uint64_t eid = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = ids_.find(id);
            if (it == ids_.end()) return Status::Ok();
            eid = it->second;
        }
        eng_->cancel(eid);
        return Status::Ok();
    }

    void shutdown() override {
        if (eng_) eng_->shutdown();
    }

 private:
    vc::EventSink* sink_;
    std::unique_ptr<mithi::Engine> eng_;
    json info_;
    std::vector<std::string> voices_;
    std::mutex mu_;
    std::unordered_map<uint64_t, uint64_t> ids_;   // public id -> engine id
};

class MithiPlugin final : public vc::ModelPlugin {
 public:
    const char* name() const override { return "mithi"; }
    int32_t task() const override { return MM_TASK_TTS; }
    uint32_t caps() const override { return MM_CAP_TTS | MM_CAP_SEEDED_DETERMINISM | MM_CAP_BATCH_INVARIANT; }
    Status load(const vc::LoadContext& ctx, std::unique_ptr<vc::ModelInstance>* out) override {
        if (!ctx.desc || !ctx.desc->pack) return Status::Error(MM_ERR_INVALID_ARGUMENT, "mithi needs desc.pack (pack dir)");
        json o = json::object();
        try {
            o = json::parse(ctx.options_json.empty() ? "{}" : ctx.options_json);
        } catch (const json::exception&) {
            return Status::Error(MM_ERR_INVALID_ARGUMENT, "mithi: options_json is not JSON");
        }
        mithi::EngineConfig c;
        c.pack_dir = ctx.desc->pack;
        try {
            if (o.contains("text")) {
                c.weights = c.pack_dir;
                c.pack_dir = vc::resolve_data_dir(o["text"].get<std::string>());
            }
        } catch (const std::exception& e) {
            return Status::Error(MM_ERR_INVALID_ARGUMENT, std::string("mithi: ") + e.what());
        }
        c.assets_dir = o.value("assets", c.pack_dir + "/assets");
        c.helper_python = o.value("helper_python", std::string("python3"));
        c.helper_script = o.value("helper_script", c.pack_dir + "/frontend/mithi_fe_helper.py");
#if !defined(MM_MITHI_PHONE_ENGINE)
        if (!o.contains("helper_python") && !o.contains("helper_script")) {
            c.helper_python = native_front_end();
            c.assets_dir = o.value("assets", c.pack_dir + "/fe_assets");
            std::error_code ec;
            if (!std::filesystem::exists(std::filesystem::path(c.assets_dir) / "vocab.json", ec))
                return Status::Error(MM_ERR_INVALID_ARGUMENT,
                                     "mithi: no text front-end data in " + c.assets_dir +
                                         " (run `multimodal rm mithi`, then `multimodal pull mithi`)");
        }
#endif
        c.helpers = o.value("helpers", 2);
        c.cpus = parse_cpus(o.value("cpus", std::string()));
        c.helper_cpus = parse_cpus(o.value("helper_cpus", std::string()));
        c.threads = o.value("threads", 0);   // --threads
        c.slots = o.value("slots", 0);
        c.rule = o.value("rule", std::string("v7"));
        c.timing_log = o.value("timing_log", false);
        c.default_voice = o.value("default_voice", std::string("charvi"));
        c.default_lang = o.value("default_language", std::string("en"));
        std::string err;
        std::unique_ptr<mithi::Engine> eng;
        if (ctx.device_kind == MM_DEVICE_CUDA) {
#if defined(MM_MITHI_HAS_CUDA)
            eng = mithi::create_cuda_engine(c, ctx.options_json, ctx.device, &err);
#else
            return Status::Error(MM_ERR_NO_BACKEND, "mithi plugin: this build has no CUDA backend");
#endif
        } else if (ctx.device_kind == MM_DEVICE_HIP) {
#if defined(MM_MITHI_HAS_HIP)
            eng = mithi::create_hip_engine(c, ctx.options_json, ctx.device, &err);
#else
            return Status::Error(MM_ERR_NO_BACKEND, "mithi plugin: this build has no HIP backend");
#endif
        } else {
#if defined(MM_MITHI_HAS_CPU)
            eng = mithi::Engine::create(c, &err);
#else
            return Status::Error(MM_ERR_NO_BACKEND, "mithi plugin: this build has no CPU backend");
#endif
        }
        if (!eng) return Status::Error(MM_ERR_INTERNAL, "mithi engine: " + err);
        *out = std::make_unique<MithiInstance>(ctx.sink, std::move(eng));
        return Status::Ok();
    }
};

}  // namespace

MM_DECLARE_PLUGINS(mithi) {
    static MithiPlugin plugin;
    registry.add(&plugin);
}
