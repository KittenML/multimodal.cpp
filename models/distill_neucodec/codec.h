#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace mm::distill_neucodec {

inline constexpr std::size_t input_hop = 320;

// The reference adds a full frame when the input is already aligned.
inline std::size_t padded_samples(std::size_t samples) {
    if (samples == 0) {
        throw std::invalid_argument("Distill-NeuCodec expects nonempty PCM");
    }
    const auto padding = input_hop - samples % input_hop;
    if (samples > std::numeric_limits<std::size_t>::max() - padding) {
        throw std::length_error("Distill-NeuCodec PCM length is too large");
    }
    return samples + padding;
}

// Decode the eight scalar levels before the decoder's learned projection.
inline std::array<float, 8> unpack_code(std::int32_t index) {
    if (index < 0 || index > std::numeric_limits<std::uint16_t>::max()) {
        throw std::invalid_argument("Distill-NeuCodec code must be in [0, 65535]");
    }
    auto bits = static_cast<std::uint16_t>(index);
    std::array<float, 8> levels{};
    for (auto & level : levels) {
        level = static_cast<float>(bits & 3u) * 0.5f - 1.0f;
        bits >>= 2;
    }
    return levels;
}

} // namespace mm::distill_neucodec
