#pragma once
#include <algorithm>
#include <cctype>
#include <string>

namespace sano {
inline bool safe_pack_id(const std::string& id) {
    return !id.empty() && id.size() < 64 &&
           id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") == std::string::npos;
}
inline std::string language_root(std::string id) {
    std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return id.substr(0, id.find_first_of("-_"));
}
inline bool matches_pack(const std::string& voice, const std::string& language,
                         const std::string& actual_voice, const std::string& actual_language, long rate) {
    return safe_pack_id(voice) && safe_pack_id(language) && voice == actual_voice &&
           safe_pack_id(actual_language) && language_root(language) == language_root(actual_language) && rate == 22050;
}
}
