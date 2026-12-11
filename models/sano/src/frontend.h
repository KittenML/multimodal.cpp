// SPDX-License-Identifier: Apache-2.0
// Sano piperlite front end: text -> phoneme ids (port of audio.cpp's, see frontend.cpp).
#pragma once
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sano {

struct TooLongError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Encoded {
    std::vector<int32_t> token_ids;
    std::string dropped;
};

class Frontend {
public:
    // library: path to libespeak-ng.so; data_dir: path of an "espeak-ng-data" directory.
    Frontend(const std::string & library, const std::string & data_dir, const std::string & voice,
             std::unordered_map<std::string, int32_t> phoneme_id_map, int64_t max_tokens);
    // Throws TooLongError when the ids exceed max_tokens (incl. framing).
    Encoded encode(const std::string & text) const;
    // audio.cpp SanoTtsFrontend::split_text: chunks of <= max_codepoints, cut early at
    // sentence ends once a chunk reaches budget/4 codepoints.
    static std::vector<std::string> split_text(const std::string & text, int64_t max_codepoints);
    // 0.20 s after . ! ?, else 0.08 s.
    static double boundary_pause_seconds(const std::string & chunk);

private:
    std::string phonemize(const std::string & text, int mode) const;
    std::unordered_map<std::string, int32_t> id_map_;
    int64_t max_tokens_;
    std::string voice_;
};

}  // namespace sano
