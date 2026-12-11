// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano bench tooling, not the serving path)
// SANO-22 arm: the vendor's MIT C runtime for piperlite voices (Ampixa/sanoTTS @ c1fc3589: mcu/src/snt_front_f32.c +
// snt_piperlite.c, composed exactly as the vendor's own web runtime mcu/ports/wasm/snt_voice_wasm.c
// snt_voice_synthesize), compiled natively with -O3 -march=native, fp32 blobs web/voices/amy/{front,dec}_f32.bin.
// It is a CPU runtime (no GPU path exists), so in the CUDA comparison it runs on the host CPU: each request is
// single-threaded inside the vendor code; --vendor-workers W requests of one batch run concurrently (a persistent
// pool), which is how the runtime scales on a multi-core host. Same standalone server, eSpeak front end and batcher as
// every other arm; the vendor runtime computes its own durations (length_scale from the pack config).
#include "arms.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <thread>

extern "C" int snt_voice_synthesize(const uint8_t * front_blob, const uint8_t * dec_blob, const int32_t * ids,
                                    int n_ids, float length_scale, float * out, int out_cap);

namespace sano::arms {

namespace {

std::vector<uint8_t> read_blob(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("vendor arm: cannot open " + p);
    std::vector<uint8_t> b((std::istreambuf_iterator<char>(f)), {});
    b.resize(b.size() + 16, 0);
    return b;
}

struct Pool {
    std::vector<std::thread> threads;
    std::mutex mu;
    std::condition_variable cv, done_cv;
    const std::vector<const std::vector<int32_t> *> * batch = nullptr;
    std::vector<Result> * out = nullptr;
    size_t next = 0, finished = 0, total = 0;
    uint64_t generation = 0;
    std::string error;
    std::vector<uint8_t> front, dec;
    float ls = 1.08f;
    int max_dur = 80;

    void render(size_t i) {
        const auto & ids = *(*batch)[i];
        std::vector<float> buf(ids.size() * static_cast<size_t>(max_dur) * 256 + 4096);
        const int n = snt_voice_synthesize(front.data(), dec.data(), ids.data(), static_cast<int>(ids.size()), ls,
                                           buf.data(), static_cast<int>(buf.size()));
        if (n <= 0) throw std::runtime_error("snt_voice_synthesize failed: " + std::to_string(n));
        Result & r = (*out)[i];
        to_pcm16(buf.data(), n, r.pcm);
        r.frames = n / 256;
    }

    void worker() {
        uint64_t seen = 0;
        for (;;) {
            size_t i;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return generation != seen && next < total; });
                i = next++;
                if (next >= total) seen = generation;
            }
            std::string err;
            try { render(i); } catch (const std::exception & e) { err = e.what(); }
            std::lock_guard<std::mutex> lk(mu);
            if (!err.empty() && error.empty()) error = err;
            if (++finished == total) done_cv.notify_all();
        }
    }

    std::vector<Result> run(const std::vector<const std::vector<int32_t> *> & b) {
        std::vector<Result> res(b.size());
        if (b.empty()) return res;
        std::unique_lock<std::mutex> lk(mu);
        batch = &b;
        out = &res;
        next = 0;
        finished = 0;
        total = b.size();
        error.clear();
        ++generation;
        cv.notify_all();
        done_cv.wait(lk, [&] { return finished == total; });
        total = 0;
        if (!error.empty()) throw std::runtime_error("vendor arm: " + error);
        return res;
    }
};

}  // namespace

SynthFn make_vendor_arm(const ArmOptions & o, std::string * describe) {
    auto p = std::make_shared<Pool>();
    p->front = read_blob(o.model_dir + "/front_f32.bin");
    p->dec = read_blob(o.model_dir + "/dec_f32.bin");
    p->ls = o.length_scale;
    p->max_dur = o.max_duration;
    const int w = std::max(1, o.vendor_workers);
    for (int i = 0; i < w; ++i) {
        p->threads.emplace_back([p] { p->worker(); });
        p->threads.back().detach();
    }
    if (describe)
        *describe = std::string("\"runtime\":\"ampixa-sanotts-mcu-c (MIT)\",\"runtime_version\":\"c1fc3589\",") +
                    "\"vendor_options\":{\"workers\":" + std::to_string(w) + ",\"blobs\":\"web/voices/amy/{front,dec}_f32.bin\"," +
                    "\"length_scale\":" + std::to_string(o.length_scale) + ",\"compile\":\"-O3 -march=native\"}";
    auto mu = std::make_shared<std::mutex>();
    return [p, mu](const std::vector<const std::vector<int32_t> *> & b, const std::vector<Window> & w) {
        for (auto & x : w)
            if (x.begin != 0 || x.end >= 0) throw std::runtime_error("vendor arm: windowed rendering not supported");
        std::lock_guard<std::mutex> lk(*mu);
        return p->run(b);
    };
}

}  // namespace sano::arms
