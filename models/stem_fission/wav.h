// The audio of a separation: one WAV in, one 32-bit float stereo WAV per stem and a manifest out.
#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace vc::stem_fission {

struct Audio {
  int rate = 0;
  std::vector<float> planar;  // [2][frames]; a mono input has two equal channels
  size_t frames() const { return planar.size() / 2; }
};

// PCM of 8 to 32 bits or 32-bit float, mono or stereo. Throws std::invalid_argument for anything else.
Audio read_wav(const std::string& bytes);

// Writes <dir>/<stem>.wav for every stem and <dir>/manifest.json. `dir` must not exist. Everything is written to
// <dir>.partial first and renamed at the end, so `dir` is there with every file or not at all.
void write_bundle(const std::filesystem::path& dir, int rate, const std::vector<std::string>& stems,
                  const std::vector<std::vector<float>>& planar);

}  // namespace vc::stem_fission
