#pragma once

#include <algorithm>
#include <charconv>
#include <chrono>
#include <optional>
#include <string_view>

namespace mm {

constexpr std::chrono::seconds default_request_timeout = std::chrono::hours(4);

// MULTIMODAL_REQUEST_TIMEOUT: whole seconds from 1 to a week (604800). std::nullopt for anything else.
inline std::optional<std::chrono::seconds> parse_request_timeout(std::string_view text) {
    const char* end = text.data() + text.size();
    int seconds = 0;
    const auto parsed = std::from_chars(text.data(), end, seconds);
    if (parsed.ec != std::errc() || parsed.ptr != end || seconds < 1 || seconds > 7 * 24 * 3600) return std::nullopt;
    return std::chrono::seconds(seconds);
}

// How long a command waits for the next piece of a reply: a little longer than the runner works, so that the runner's
// own error arrives. Each image of several has its own limit; a recording gets at least four hours, as the runner
// allows one for as long as it lasts.
inline std::chrono::seconds reply_wait(std::chrono::seconds limit, bool recording, int images) {
    const auto work = recording ? std::max(limit, default_request_timeout) : limit * images;
    return work + std::chrono::seconds(20);
}

}  // namespace mm
