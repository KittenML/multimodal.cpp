// vc/golden.h: the golden activation dump format. One file per tensor:
//   [GoldenHeader, 256 bytes][raw little-endian data, numel * dtype size]
// Golden files live in object storage; the repo keeps tests/golden/<model>/manifest.json (sha256 per file) and a
// fetch script. The kitten2 oracle uses end-to-end PCM hashes instead (tests/golden/kitten2).
#pragma once

#include <cstdint>

namespace vc {

inline constexpr char kGoldenMagic[8] = {'V', 'C', 'G', 'O', 'L', 'D', '1', '\0'};

struct GoldenHeader {
  char magic[8];         // kGoldenMagic
  uint32_t version;      // 1
  uint32_t dtype;        // vc::DType
  uint32_t ndim;
  uint32_t flags;
  int64_t shape[6];
  char model[32];        // plugin name
  char stage[32];        // stage name
  char tensor[64];       // tensor name within the stage
  uint8_t data_sha256[32];
  uint8_t reserved[24];
};
static_assert(sizeof(GoldenHeader) == 256, "GoldenHeader layout is frozen (RFC to change)");

}  // namespace vc
