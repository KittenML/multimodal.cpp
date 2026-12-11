// SPDX-License-Identifier: Apache-2.0
// sano-arm-server: competitor arms for the Sano CPU lane (updated), behind the same HTTP surface,
// text front end (audio.cpp piperlite port: identical ids, chunking and pauses) and int16 conversion
// (lrint(clamp(x)*32767)) as multimodal-sano, so only the model runtime differs.
//   --backend vendor : Ampixa sanoTTS MIT C runtime (mcu/src/snt_front_f32.c + snt_piperlite.c, fp32), composed
//                      exactly as the vendor's own web runtime (mcu/ports/wasm/snt_voice_wasm.c:snt_voice_synthesize).
//                      Single-threaded per request; --workers W requests run concurrently (one per worker).
//   --backend ort    : ONNX Runtime CPU EP on the KittenML export (bench/export_piper_onnx.py: Piper I/O signature,
//                      ids -> PCM, one graph per text chunk); --workers W sessions, each with --intra T threads.
//   --backend sherpa : sherpa-onnx (vits/piper model type) on the same ONNX graph through its C API; sherpa runs its
//                      OWN text front end (espeak-ng fork + tokens.txt) and sentence splitting, so ids and pauses
//                      can differ from audio.cpp's (descriptive quality row). --workers W instances x --intra T.
// Competitor-arm tooling (bench/, never in the serving path); built by bench/build_arms.sh.
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "frontend.h"
#include "json.h"

#ifdef ARM_WITH_VENDOR
extern "C" int snt_voice_synthesize(const uint8_t * front_blob, const uint8_t * dec_blob, const int32_t * ids,
                                    int n_ids, float length_scale, float * out, int out_cap);
#endif
#ifdef ARM_WITH_ORT
#include <onnxruntime_cxx_api.h>
#endif
#ifdef ARM_WITH_SHERPA
#include "sherpa-onnx/c-api/c-api.h"
#endif

using namespace sano;

struct Opt {
    std::string backend, config, espeak_lib, espeak_data, host = "127.0.0.1";
    std::string vendor_front, vendor_dec, onnx, tokens, sherpa_data;
    int sherpa_sentences = 1;
    int port = 8140, workers = 1, intra = 1;
    bool spin = true;
    int64_t chunk = 280;
    std::string synth_jsonl, out_dir;
};

static std::string read_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

// One model runtime instance per worker slot.
struct Runtime {
    virtual ~Runtime() = default;
    virtual std::vector<float> run(const std::vector<int32_t> & ids) = 0;
    // engines with their own text front end (sherpa): text -> float PCM; empty optional = not supported
    virtual bool text_frontend() const { return false; }
    virtual std::vector<float> run_text(const std::string &) { return {}; }
};

#ifdef ARM_WITH_VENDOR
struct VendorRT : Runtime {
    const std::string & front;
    const std::string & dec;
    float ls;
    VendorRT(const std::string & f, const std::string & d, float l) : front(f), dec(d), ls(l) {}
    std::vector<float> run(const std::vector<int32_t> & ids) override {
        // max_duration 80 frames per token x hop 256
        std::vector<float> out(ids.size() * 80 * 256 + 256);
        const int n = snt_voice_synthesize(reinterpret_cast<const uint8_t *>(front.data()),
                                           reinterpret_cast<const uint8_t *>(dec.data()), ids.data(),
                                           int(ids.size()), ls, out.data(), int(out.size()));
        if (n < 0) throw std::runtime_error("snt_voice_synthesize failed: " + std::to_string(n));
        out.resize(size_t(n));
        return out;
    }
};
#endif

#ifdef ARM_WITH_ORT
static Ort::Env & ort_env() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "sano-arm");
    return env;
}
struct OrtRT : Runtime {
    Ort::Session session{nullptr};
    float ls;
    OrtRT(const std::string & path, int intra, bool spin, float l) : ls(l) {
        Ort::SessionOptions so;
        so.SetIntraOpNumThreads(intra);
        so.SetInterOpNumThreads(1);
        so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        so.AddConfigEntry("session.intra_op.allow_spinning", spin ? "1" : "0");
        session = Ort::Session(ort_env(), path.c_str(), so);
    }
    std::vector<float> run(const std::vector<int32_t> & ids32) override {
        std::vector<int64_t> ids(ids32.begin(), ids32.end());
        int64_t len = int64_t(ids.size());
        float scales[3] = {0.667f, ls, 0.8f};
        auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        const int64_t s_in[2] = {1, len}, s_len[1] = {1}, s_sc[1] = {3};
        Ort::Value in[3] = {Ort::Value::CreateTensor<int64_t>(mem, ids.data(), ids.size(), s_in, 2),
                            Ort::Value::CreateTensor<int64_t>(mem, &len, 1, s_len, 1),
                            Ort::Value::CreateTensor<float>(mem, scales, 3, s_sc, 1)};
        const char * in_names[3] = {"input", "input_lengths", "scales"};
        const char * out_names[1] = {"output"};
        auto out = session.Run(Ort::RunOptions{nullptr}, in_names, in, 3, out_names, 1);
        const auto info = out[0].GetTensorTypeAndShapeInfo();
        const size_t n = info.GetElementCount();
        const float * p = out[0].GetTensorData<float>();
        return std::vector<float>(p, p + n);
    }
};
#endif

#ifdef ARM_WITH_SHERPA
struct SherpaRT : Runtime {
    const SherpaOnnxOfflineTts * tts = nullptr;
    SherpaRT(const Opt & o, float ls) {
        SherpaOnnxOfflineTtsConfig c;
        std::memset(&c, 0, sizeof c);
        c.model.vits.model = o.onnx.c_str();
        c.model.vits.tokens = o.tokens.c_str();
        c.model.vits.data_dir = o.sherpa_data.c_str();
        c.model.vits.noise_scale = 0.667f;
        c.model.vits.noise_scale_w = 0.8f;
        c.model.vits.length_scale = ls;  // the voice's duration_length_scale: the graph multiplies durations by scales[1]
        c.model.num_threads = o.intra;
        c.model.debug = 0;
        c.model.provider = "cpu";
        c.max_num_sentences = o.sherpa_sentences;
        tts = SherpaOnnxCreateOfflineTts(&c);
        if (!tts) throw std::runtime_error("SherpaOnnxCreateOfflineTts failed");
    }
    ~SherpaRT() override { if (tts) SherpaOnnxDestroyOfflineTts(tts); }
    std::vector<float> run(const std::vector<int32_t> &) override { throw std::runtime_error("sherpa: text only"); }
    bool text_frontend() const override { return true; }
    std::vector<float> run_text(const std::string & text) override {
        const SherpaOnnxGeneratedAudio * a = SherpaOnnxOfflineTtsGenerate(tts, text.c_str(), 0, 1.0f);
        if (!a) throw std::runtime_error("sherpa generate failed");
        std::vector<float> out(a->samples, a->samples + a->n);
        SherpaOnnxDestroyOfflineTtsGeneratedAudio(a);
        return out;
    }
};
#endif

class ArmEngine {
public:
    explicit ArmEngine(const Opt & o) : opt_(o) {
        const json::Value root = json::parse(read_file(o.config));
        sr_ = int(root.at("sample_rate").num);
        ls_ = float(root.at("duration_length_scale").num);
        std::unordered_map<std::string, int32_t> idmap;
        for (const auto & [sym, id] : root.at("phoneme_id_map").obj) idmap.emplace(sym, int32_t(id.num));
        fe_ = std::make_unique<Frontend>(o.espeak_lib, o.espeak_data, root.at("espeak_voice").str, idmap,
                                         int64_t(root.at("duration").at("max_tokens").num));
#ifdef ARM_WITH_VENDOR
        if (o.backend == "vendor") {
            front_ = read_file(o.vendor_front);
            dec_ = read_file(o.vendor_dec);
            for (int i = 0; i < o.workers; ++i) free_.push_back(std::make_unique<VendorRT>(front_, dec_, ls_));
        }
#endif
#ifdef ARM_WITH_ORT
        if (o.backend == "ort")
            for (int i = 0; i < o.workers; ++i) free_.push_back(std::make_unique<OrtRT>(o.onnx, o.intra, o.spin, ls_));
#endif
#ifdef ARM_WITH_SHERPA
        if (o.backend == "sherpa")
            for (int i = 0; i < o.workers; ++i) free_.push_back(std::make_unique<SherpaRT>(o, ls_));
#endif
        if (free_.empty()) throw std::runtime_error("backend not compiled in or no workers: " + o.backend);
    }

    std::vector<int16_t> synthesize(const std::string & text, int64_t chunk_size) {
        if (text.empty()) throw std::runtime_error("input must not be empty");
        if (opt_.backend == "sherpa") {
            std::unique_ptr<Runtime> rt = take();
            struct Back { ArmEngine & e; std::unique_ptr<Runtime> & r; ~Back() { e.give(std::move(r)); } } back{*this, rt};
            std::vector<int16_t> pcm;
            for (float s : rt->run_text(text)) pcm.push_back(int16_t(std::lrint(std::clamp(s, -1.0F, 1.0F) * 32767.0F)));
            if (pcm.empty()) throw std::runtime_error("no speakable text");
            completed_.fetch_add(1);
            return pcm;
        }
        struct Piece { size_t pause = 0; std::vector<int32_t> ids; bool is_pause = false; };
        std::vector<Piece> pieces;
        auto add_pause = [&](double s) { Piece p; p.is_pause = true; p.pause = size_t(std::llround(s * sr_)); pieces.push_back(p); };
        std::function<void(const std::string &, int)> render = [&](const std::string & chunk, int depth) {
            Encoded enc;
            try {
                enc = fe_->encode(chunk);
            } catch (const TooLongError &) {
                const size_t middle = chunk.size() / 2;
                size_t split = std::string::npos;
                for (size_t off = 0; off < chunk.size(); ++off) {
                    const size_t after = middle + off;
                    if (after < chunk.size() && chunk[after] == ' ') { split = after; break; }
                    if (off <= middle && chunk[middle - off] == ' ') { split = middle - off; break; }
                }
                if (depth >= 8 || split == std::string::npos) throw;
                const std::string left = chunk.substr(0, split), right = chunk.substr(split + 1);
                render(left, depth + 1);
                add_pause(Frontend::boundary_pause_seconds(left));
                render(right, depth + 1);
                return;
            }
            Piece p;
            p.ids = std::move(enc.token_ids);
            pieces.push_back(std::move(p));
        };
        const auto chunks = Frontend::split_text(text, chunk_size);
        for (size_t i = 0; i < chunks.size(); ++i) {
            if (i != 0) add_pause(Frontend::boundary_pause_seconds(chunks[i - 1]));
            render(chunks[i], 0);
        }
        // one worker slot for the whole request (the vendor runtime and an ORT session are per-slot)
        std::unique_ptr<Runtime> rt = take();
        struct Back { ArmEngine & e; std::unique_ptr<Runtime> & r; ~Back() { e.give(std::move(r)); } } back{*this, rt};
        std::vector<int16_t> pcm;
        bool any = false;
        for (auto & p : pieces) {
            if (p.is_pause) { pcm.insert(pcm.end(), p.pause, int16_t(0)); continue; }
            any = true;
            for (float s : rt->run(p.ids)) pcm.push_back(int16_t(std::lrint(std::clamp(s, -1.0F, 1.0F) * 32767.0F)));
        }
        if (!any) throw std::runtime_error("no speakable text");
        completed_.fetch_add(1);
        return pcm;
    }
    std::string identity() const {
        std::ostringstream o;
        o << "{\"engine\":\"sano-arm-" << opt_.backend << "\",\"backend\":\"" << opt_.backend << "\",\"workers\":" << opt_.workers
          << ",\"intra_op_threads\":" << opt_.intra << ",\"spin\":" << (opt_.spin ? "true" : "false")
          << ",\"onnx\":\"" << json::escape(opt_.onnx) << "\",\"vendor_front\":\"" << json::escape(opt_.vendor_front)
          << "\",\"isa\":\"x86-64 -O3 -march=native\",\"sample_rate\":" << sr_ << ",\"dtype\":\"float32\",\"frontend\":\"audio.cpp piperlite port (shared with multimodal-sano)\",\"output_cache\":false}";
        return o.str();
    }
    int sr() const { return sr_; }
    std::unique_ptr<Runtime> take() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return !free_.empty(); });
        auto rt = std::move(free_.back());
        free_.pop_back();
        return rt;
    }
    void give(std::unique_ptr<Runtime> r) {
        std::lock_guard<std::mutex> lk(m_);
        free_.push_back(std::move(r));
        cv_.notify_one();
    }
    uint64_t completed() const { return completed_.load(); }

private:
    Opt opt_;
    int sr_ = 22050;
    float ls_ = 1.0f;
    std::unique_ptr<Frontend> fe_;
    std::string front_, dec_;
    std::mutex m_;
    std::condition_variable cv_;
    std::vector<std::unique_ptr<Runtime>> free_;
    std::atomic<uint64_t> completed_{0};
};

static std::string wav_bytes(const std::vector<int16_t> & pcm, int sr) {
    const uint32_t data = uint32_t(pcm.size() * 2);
    std::string out(44 + data, '\0');
    auto put32 = [&](size_t at, uint32_t v) { std::memcpy(&out[at], &v, 4); };
    auto put16 = [&](size_t at, uint16_t v) { std::memcpy(&out[at], &v, 2); };
    std::memcpy(&out[0], "RIFF", 4); put32(4, 36 + data); std::memcpy(&out[8], "WAVE", 4);
    std::memcpy(&out[12], "fmt ", 4); put32(16, 16); put16(20, 1); put16(22, 1); put32(24, uint32_t(sr));
    put32(28, uint32_t(sr * 2)); put16(32, 2); put16(34, 16);
    std::memcpy(&out[36], "data", 4); put32(40, data);
    if (data) std::memcpy(&out[44], pcm.data(), data);
    return out;
}

static bool send_all(int fd, const char * p, size_t n) {
    while (n) {
        const ssize_t k = ::send(fd, p, n, MSG_NOSIGNAL);
        if (k <= 0) return false;
        p += k;
        n -= size_t(k);
    }
    return true;
}
static bool respond(int fd, int code, const char * reason, const std::string & ctype, const std::string & body, bool keep) {
    std::string h = "HTTP/1.1 " + std::to_string(code) + " " + reason + "\r\nContent-Type: " + ctype +
                    "\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: " + (keep ? "keep-alive" : "close") + "\r\n\r\n";
    return send_all(fd, h.data(), h.size()) && send_all(fd, body.data(), body.size());
}
static std::string lower(std::string s) { for (auto & c : s) c = char(std::tolower((unsigned char)c)); return s; }

static void serve_connection(ArmEngine & eng, const Opt & o, int fd) {
    std::string buf;
    char tmp[65536];
    while (true) {
        size_t hdr_end;
        while ((hdr_end = buf.find("\r\n\r\n")) == std::string::npos) {
            if (buf.size() > 65536) { ::close(fd); return; }
            const ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
            if (k <= 0) { ::close(fd); return; }
            buf.append(tmp, size_t(k));
        }
        std::istringstream hs(buf.substr(0, hdr_end));
        std::string line, method, path, version;
        std::getline(hs, line);
        { std::istringstream ls(line); ls >> method >> path >> version; }
        size_t content_length = 0;
        bool keep = version == "HTTP/1.1";
        while (std::getline(hs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            const auto colon = line.find(':');
            if (colon == std::string::npos) continue;
            const std::string k = lower(line.substr(0, colon));
            std::string v = line.substr(colon + 1);
            while (!v.empty() && v.front() == ' ') v.erase(v.begin());
            if (k == "content-length") content_length = size_t(std::stoull(v));
            else if (k == "connection") keep = lower(v) != "close";
        }
        if (content_length > (8u << 20)) { ::close(fd); return; }
        buf.erase(0, hdr_end + 4);
        while (buf.size() < content_length) {
            const ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
            if (k <= 0) { ::close(fd); return; }
            buf.append(tmp, size_t(k));
        }
        const std::string body = buf.substr(0, content_length);
        buf.erase(0, content_length);
        bool ok = true;
        if (method == "GET" && path == "/health") ok = respond(fd, 200, "OK", "application/json", "{\"status\":\"ok\"}", keep);
        else if (method == "GET" && path == "/identity") ok = respond(fd, 200, "OK", "application/json", eng.identity(), keep);
        else if (method == "GET" && path == "/metrics")
            ok = respond(fd, 200, "OK", "application/json", "{\"completed\":" + std::to_string(eng.completed()) + ",\"replicas\":[{\"completed\":" + std::to_string(eng.completed()) + "}]}", keep);
        else if (method == "POST" && path == "/v1/audio/speech") {
            try {
                const json::Value req = json::parse(body);
                const json::Value * in = req.find("input");
                if (!in || in->kind != json::Value::String) throw std::runtime_error("input must be a string");
                std::string fmt = "wav";
                if (const auto * f = req.find("response_format")) fmt = f->str;
                if (fmt != "wav" && fmt != "pcm") throw std::runtime_error("response_format must be wav or pcm");
                if (const auto * s = req.find("speed"); s && s->num != 1.0) throw std::runtime_error("only speed 1.0");
                if (const auto * st = req.find("stream"); st && st->kind == json::Value::Bool && st->b) throw std::runtime_error("buffered arm: stream=false only");
                int64_t chunk = o.chunk;
                if (const auto * c = req.find("text_chunk_size")) chunk = int64_t(c->num);
                const auto pcm = eng.synthesize(in->str, chunk);
                if (fmt == "wav") ok = respond(fd, 200, "OK", "audio/wav", wav_bytes(pcm, eng.sr()), keep);
                else ok = respond(fd, 200, "OK", "audio/pcm", std::string(reinterpret_cast<const char *>(pcm.data()), pcm.size() * 2), keep);
            } catch (const std::exception & e) {
                ok = respond(fd, 400, "Bad Request", "application/json", std::string("{\"error\":\"") + json::escape(e.what()) + "\"}", keep);
            }
        } else ok = respond(fd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}", keep);
        if (!ok || !keep) { ::close(fd); return; }
    }
}

int main(int argc, char ** argv) {
    Opt o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("missing value for " + a); return argv[++i]; };
        if (a == "--backend") o.backend = next();
        else if (a == "--config") o.config = next();
        else if (a == "--espeak-library") o.espeak_lib = next();
        else if (a == "--espeak-data") o.espeak_data = next();
        else if (a == "--vendor-front") o.vendor_front = next();
        else if (a == "--vendor-dec") o.vendor_dec = next();
        else if (a == "--onnx") o.onnx = next();
        else if (a == "--tokens") o.tokens = next();
        else if (a == "--sherpa-data") o.sherpa_data = next();
        else if (a == "--sherpa-sentences") o.sherpa_sentences = std::stoi(next());
        else if (a == "--port") o.port = std::stoi(next());
        else if (a == "--host") o.host = next();
        else if (a == "--workers") o.workers = std::stoi(next());
        else if (a == "--intra") o.intra = std::stoi(next());
        else if (a == "--no-spin") o.spin = false;
        else if (a == "--text-chunk-size") o.chunk = std::stoll(next());
        else if (a == "--synth-jsonl") o.synth_jsonl = next();
        else if (a == "--out-dir") o.out_dir = next();
        else { std::fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    ArmEngine eng(o);
    if (!o.synth_jsonl.empty()) {  // offline: one .pcm per line (same layout as multimodal-sano --synth-jsonl)
        std::ifstream in(o.synth_jsonl);
        std::string line;
        int idx = 0;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            const json::Value v = json::parse(line);
            const auto t0 = std::chrono::steady_clock::now();
            const auto pcm = eng.synthesize(v.at("text").str, o.chunk);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            char name[64];
            std::snprintf(name, sizeof name, "/%07d.pcm", idx);
            std::ofstream out(o.out_dir + name, std::ios::binary);
            out.write(reinterpret_cast<const char *>(pcm.data()), std::streamsize(pcm.size() * 2));
            std::printf("{\"index\":%d,\"samples\":%zu,\"ms\":%.3f}\n", idx, pcm.size(), ms);
            std::fflush(stdout);
            ++idx;
        }
        return 0;
    }
    signal(SIGPIPE, SIG_IGN);
    const int s = ::socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(o.port));
    inet_pton(AF_INET, o.host.c_str(), &addr.sin_addr);
    if (::bind(s, reinterpret_cast<sockaddr *>(&addr), sizeof addr) != 0) { std::perror("bind"); return 1; }
    if (::listen(s, 1024) != 0) { std::perror("listen"); return 1; }
    std::fprintf(stderr, "sano-arm-server %s listening on %s:%d workers=%d intra=%d\n", o.backend.c_str(), o.host.c_str(), o.port, o.workers, o.intra);
    while (true) {
        const int c = ::accept(s, nullptr, nullptr);
        if (c < 0) continue;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        std::thread([&eng, &o, c] { serve_connection(eng, o, c); }).detach();
    }
}
