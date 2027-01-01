// From the model's times at the markers to the start and end of every word.
#pragma once

#include <cstdint>
#include <vector>

namespace mm_qwen3_aligner {

// Milliseconds that never fall: the longest series of times that does not is kept, and the others are set by their
// neighbours in it, as the publisher does.
std::vector<int32_t> repair(std::vector<int32_t> times);

}  // namespace mm_qwen3_aligner
