// SPDX-License-Identifier: Apache-2.0
// vendor-cli: the vendor MIT runtime arm (android/native/vendor_arm.h) on Linux (x86-64 / AArch64 under qemu) for
// parity checks against Multimodal.cpp and audio.cpp: one f32le file per fixture and one JSON line per request.
//   vendor-cli --config C --front F --dec D --espeak-library L --espeak-data E --fixtures fixtures.json --out DIR
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "../android/native/vendor_arm.h"

int main(int argc, char ** argv) {
    std::string config, front, dec, lib, data, fixtures, out;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string k = argv[i], v = argv[i + 1];
        if (k == "--config") config = v; else if (k == "--front") front = v; else if (k == "--dec") dec = v;
        else if (k == "--espeak-library") lib = v; else if (k == "--espeak-data") data = v;
        else if (k == "--fixtures") fixtures = v; else if (k == "--out") out = v;
        else { std::fprintf(stderr, "unknown option %s\n", k.c_str()); return 2; }
    }
    try {
        const auto t0 = std::chrono::steady_clock::now();
        sano_vendor::VendorArm arm(config, front, dec, lib, data);
        std::printf("{\"event\":\"loaded\",\"load_ms\":%.3f}\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        const auto root = sano::json::parse(sano_vendor::read_file(fixtures));
        std::vector<std::pair<std::string, const sano::json::Value *>> reqs;
        if (const auto * c = root.find("cold")) reqs.push_back({"cold", c});
        for (const char * ph : {"warmup", "timed"})
            if (const auto * a = root.find(ph)) for (const auto & x : a->arr) reqs.push_back({ph, &x});
        for (const auto & [phase, v] : reqs) {
            const auto r0 = std::chrono::steady_clock::now();
            const auto pcm = arm.synthesize(v->at("text").str);
            const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count();
            if (!out.empty()) {
                std::ofstream f(out + "/" + phase + "-" + v->at("id").str + "-r0.f32le", std::ios::binary);
                f.write(reinterpret_cast<const char *>(pcm.data()), std::streamsize(pcm.size() * 4));
            }
            std::printf("{\"phase\":\"%s\",\"id\":\"%s\",\"samples\":%zu,\"ms\":%.3f,\"rtf\":%.5f}\n", phase.c_str(),
                        v->at("id").str.c_str(), pcm.size(), ms, ms / 1000.0 / (double(pcm.size()) / 22050.0));
            std::fflush(stdout);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "fatal: %s\n", e.what());
        return 1;
    }
    return 0;
}
