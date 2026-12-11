// SPDX-License-Identifier: Apache-2.0
// Competitor arm (plan SANO-22): the Ampixa sanoTTS MIT C runtime (mcu/src/snt_front_f32.c + snt_piperlite.c, fp32,
// single-threaded; composed as its own web runtime, mcu/ports/wasm/snt_voice_wasm.c:snt_voice_synthesize) behind the
// same text path as the other arms: audio.cpp sentence chunking (280 codepoints), the audio.cpp-compatible eSpeak-ng
// front end (models/sano/src/frontend.cpp), whitespace bisection over the token cap and the 0.20 / 0.08 s pauses.
// Weights: the vendor's web/voices/amy front_f32.bin + dec_f32.bin. Used by vendor_jni.cpp (app) and
// tools/vendor_cli.cpp (qemu / x86 parity).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <functional>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "../../../src/frontend.h"
#include "../../../src/json.h"

extern "C" int snt_voice_synthesize(const uint8_t * front_blob, const uint8_t * dec_blob, const int32_t * ids,
                                    int n_ids, float length_scale, float * out, int out_cap);

namespace sano_vendor {
inline std::string read_file(const std::string & p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open " + p);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
// The text path every competitor arm shares with Multimodal.cpp and audio.cpp: audio.cpp sentence chunking (280
// codepoints), the audio.cpp-compatible eSpeak-ng front end, whitespace bisection over the token cap, 0.20 / 0.08 s
// pauses; `run` maps one chunk's ids to float PCM; the output is clamped to [-1, 1].
inline std::vector<float> text_path(const sano::Frontend & fe, const std::string & raw,
                                    const std::function<std::vector<float>(const std::vector<int32_t> &)> & run) {
    std::vector<float> pcm;
    auto pause = [&](double seconds) { pcm.insert(pcm.end(), size_t(std::llround(seconds * 22050.0)), 0.0F); };
    std::function<void(const std::string &, int)> render = [&](const std::string & chunk, int depth) {
        sano::Encoded enc;
        try {
            enc = fe.encode(chunk);
        } catch (const sano::TooLongError &) {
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
            pause(sano::Frontend::boundary_pause_seconds(left));
            render(right, depth + 1);
            return;
        }
        for (float s : run(enc.token_ids)) pcm.push_back(std::clamp(s, -1.0F, 1.0F));
    };
    const auto chunks = sano::Frontend::split_text(raw, 280);
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (i != 0) pause(sano::Frontend::boundary_pause_seconds(chunks[i - 1]));
        render(chunks[i], 0);
    }
    return pcm;
}

class VendorArm {
public:
    VendorArm(const std::string & config, const std::string & front, const std::string & dec,
              const std::string & espeak_lib, const std::string & espeak_data) {
        const auto cfg = sano::json::parse(read_file(config));
        std::unordered_map<std::string, int32_t> idmap;
        for (const auto & [sym, id] : cfg.at("phoneme_id_map").obj) idmap.emplace(sym, int32_t(id.num));
        length_scale_ = static_cast<float>(cfg.at("duration_length_scale").num);
        front_ = read_file(front);
        dec_ = read_file(dec);
        fe_ = std::make_unique<sano::Frontend>(espeak_lib, espeak_data, cfg.at("espeak_voice").str, std::move(idmap),
                                               int64_t(cfg.at("duration").at("max_tokens").num));
    }
    std::vector<float> synthesize(const std::string & raw) const {
        return text_path(*fe_, raw, [&](const std::vector<int32_t> & ids) {
            std::vector<float> out(ids.size() * 80 * 256 + 256);  // max_duration 80 frames per token x hop 256
            const int n = snt_voice_synthesize(reinterpret_cast<const uint8_t *>(front_.data()),
                                               reinterpret_cast<const uint8_t *>(dec_.data()), ids.data(),
                                               int(ids.size()), length_scale_, out.data(), int(out.size()));
            if (n < 0) throw std::runtime_error("snt_voice_synthesize failed: " + std::to_string(n));
            out.resize(size_t(n));
            return out;
        });
    }

private:
    std::string front_, dec_;
    float length_scale_ = 1.0F;
    std::unique_ptr<sano::Frontend> fe_;
};
}  // namespace sano_vendor
