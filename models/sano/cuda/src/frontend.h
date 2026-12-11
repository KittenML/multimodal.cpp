// SPDX-License-Identifier: GPL-3.0-only (Multimodal.cpp GPL build; Sano plugin)
#pragma once
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace sano {

struct TooLong : std::runtime_error { using std::runtime_error::runtime_error; };

/** eSpeak-ng -> Piper ids, identical to audio.cpp's SanoTtsPiperFrontend. */
class Frontend {
public:
    Frontend(const std::string & espeak_library, const std::string & espeak_data_dir,
             const std::string & voice, std::unordered_map<std::string, int32_t> id_map,
             int64_t max_tokens);
    ~Frontend();
    /** enforce_limit=false is the numpy reference's behaviour (single pass, any length). */
    std::vector<int32_t> encode(const std::string & text, std::string * dropped = nullptr,
                                bool enforce_limit = true) const;
    int64_t max_tokens() const { return max_tokens_; }
private:
    std::string phonemize(const std::string & text) const;
    struct Espeak;
    std::unique_ptr<Espeak> espeak_;
    std::string voice_;
    std::unordered_map<std::string, int32_t> id_map_;
    int64_t max_tokens_;
};

}  // namespace sano
