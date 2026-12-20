#pragma once
// Match the pinned Kitten TTS 2 ONNX Python chunk finishing. Duration values
// have already been checked against the waveform size by the caller.
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace kitten_ort {

struct WaveformTrim {
  std::size_t begin;
  std::size_t count;
};

constexpr WaveformTrim trim(std::size_t size, std::int64_t total, std::int64_t first_duration,
                            std::int64_t last_duration, bool first) {
  const auto frames = static_cast<std::uint64_t>(std::max<std::int64_t>(total, 1));
  const auto whole = size / frames;
  const auto twice_remainder = 2 * (size % frames);
  // Python round() uses ties-to-even. The bounded integer waveform and
  // duration sizes make the quotient and remainder exact here.
  const auto spf = std::max<std::uint64_t>(
      1, whole + (twice_remainder > frames || (twice_remainder == frames && whole % 2 != 0)));
  const auto lead = first ? 0 : static_cast<std::uint64_t>(std::max<std::int64_t>(first_duration - 1, 0)) * spf;
  const auto trail = static_cast<std::uint64_t>(std::max<std::int64_t>(last_duration - 1, 0)) * spf;
  // The pinned Python guard requires strictly more than one frame after
  // both cuts. Keep the whole waveform if that guard rejects either cut.
  // The caller bounds size and every duration; 64-bit products remain safe.
  if (lead + trail + spf < size)
    return {static_cast<std::size_t>(lead), size - static_cast<std::size_t>(lead + trail)};
  return {0, size};
}

}  // namespace kitten_ort
