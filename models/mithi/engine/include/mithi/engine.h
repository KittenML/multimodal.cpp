// mithi/engine.h - Multimodal.cpp Mithi v1 Flash CPU engine (C++ API used by the Multimodal.cpp plugin and server backend).
//
// One process, one copy of the small-stage weights, one tts08 decoder instance per concurrent request slot. Requests
// run on slot threads; each request claims CPUs from a shared allocator (rule v7, measured in initial):
//   n = requests in flight (<= slots): n == 1 -> every logical CPU; 2..physical -> whole SMT sibling pairs
//   (cpus / n per request); above that -> one logical CPU each.
// The request's OpenMP team is pinned one thread per claimed CPU (under a CPU limit the system places them). The text front end (Maya normaliser, misaki /
// espeak-ng G2P, SentencePiece) runs in out-of-process helpers (frontend/mithi_fe_helper.py; GPL espeak-ng stays out
// of this process). Output = Mithi.synthesize(): pieces of <= 400 phonemes, 0.15 s silence between them, clip to
// [-1, 1], PCM s16le = clip(rint(x * 32768)) as the board transport.
#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace mithi {

struct EngineConfig {
    std::string pack_dir;                 // manifest.json, mithi_small.msw, decoder graph (tools/export_mithi_pack.py)
    std::string weights;                  // the published GGUF; empty: the weights are inside pack_dir
    std::string assets_dir;               // publisher assets (front-end helper: mithi_tts/, model/indic_encoder/)
    std::string helper_python = "python3";
    std::string helper_script;            // frontend/mithi_fe_helper.py
    int helpers = 2;                      // front-end helper processes
    std::vector<int> cpus;                // logical CPUs for compute (empty = this process's affinity)
    int threads = 0;                      // use at most this many of them (0 = what a CPU limit allows)
    std::vector<int> helper_cpus;         // CPUs for the helpers (empty = same as cpus)
    int slots = 0;                        // requests computing at once (0 = number of cpus)
    std::string rule = "v7";              // v7 | fixed:<n> | even
    bool timing_log = false;              // one JSON line per request on stderr (stage timings, cpus)
    bool trace = false;                   // keep writer codes in Result (parity tools)
    std::string default_voice = "charvi";
    std::string default_lang = "en";
};

struct Request {
    std::string text, lang, voice;
    std::optional<uint64_t> seed;
    std::optional<float> writer_temp, top_p;
};

struct Result {
    std::vector<int16_t> pcm;             // 24 kHz mono s16le
    std::string timing_json;              // {"frontend_s":..,"bert_s":..,...}
    std::vector<std::vector<int>> dec_ids;               // per piece (trace only)
    std::vector<std::vector<std::array<int, 12>>> codes; // per piece (trace only)
};

// status 0 = ok; otherwise a public error code (400 invalid_input / voice_not_found ..., 499 cancelled, 500 ...)
using DoneFn = std::function<void(int http_status, const std::string& code, const std::string& message, Result&& r)>;

class Engine {
 public:
    static std::unique_ptr<Engine> create(const EngineConfig& cfg, std::string* err);
    virtual ~Engine() = default;
    // Validates synchronously (returns false + http/code/message on a bad request); otherwise queues the request and
    // calls done exactly once from a slot thread.
    virtual bool submit(const Request& r, DoneFn done, uint64_t* id, int* http, std::string* code, std::string* msg) = 0;
    virtual void cancel(uint64_t id) = 0;          // idempotent; done() still called once (499 if not finished)
    virtual std::string info_json() const = 0;
    virtual std::string stats_json() const = 0;
    virtual void shutdown() = 0;                   // cancels queued work, joins threads, stops helpers
};

}  // namespace mithi
