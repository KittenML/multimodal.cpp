// vc/tile.h: RowDesc, the per-row descriptor a ragged or AR stage reads from device memory. Shapes live in device
// memory (rows join and leave between steps without re-recording graphs). Layout pinned below.
#pragma once

#include <cstdint>

namespace vc {

// Length domains of one row. A model uses the ones it needs; unused ones are 0.
enum RowDomain : int { kDomainText = 0, kDomainTokens = 1, kDomainFrames = 2, kDomainSamples = 3, kNumDomains = 4 };

inline constexpr int kRowExtBytes = 160;  // kitten2 / turbo keep the 160-byte kt2n render row layout here

struct RowDesc {
  uint64_t row_id;          // conductor row id (stable while the row lives)
  uint64_t request_id;      // public request / session id
  uint64_t seed;            // request seed (MM_REQ_SEED) or derived salt
  uint64_t philox_seed;     // device RNG key for this row
  uint64_t philox_offset;   // device RNG counter offset (advances per step)
  int32_t length[kNumDomains];  // per-domain lengths
  int32_t offset[kNumDomains];  // per-domain offsets into the step's ragged buffers
  int32_t page_table_offset;    // first entry of this row's page list in the step's page table
  int32_t n_pages;
  int32_t step;                 // AR step index of this row
  uint32_t flags;               // RowFlags
  uint8_t ext[kRowExtBytes];    // model extension blob
  uint8_t reserved[8];
};
static_assert(sizeof(RowDesc) == 256, "RowDesc layout is frozen (RFC to change)");
static_assert(alignof(RowDesc) == 8, "RowDesc alignment");

enum RowFlags : uint32_t {
  kRowFirstStep = 1u << 0,
  kRowLastStep = 1u << 1,
  kRowCancelled = 1u << 2,   // set by the conductor; the stage writes nothing for this row
  kRowDeterministic = 1u << 3,
};

}  // namespace vc
