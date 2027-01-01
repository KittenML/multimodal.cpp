#include "timing.h"

#include <algorithm>
#include <cstddef>

namespace mm_qwen3_aligner {

std::vector<int32_t> repair(std::vector<int32_t> times) {
  const int n = static_cast<int>(times.size());
  // The longest series that ends at every time. Of equal ones the publisher takes the earliest, in both places.
  std::vector<int> length(n, 1), before(n, -1);
  for (int i = 1; i < n; ++i) {
    for (int j = 0; j < i; ++j) {
      if (times[j] <= times[i] && length[j] + 1 > length[i]) length[i] = length[j] + 1, before[i] = j;
    }
  }
  std::vector<bool> kept(n, false);
  for (int i = n ? static_cast<int>(std::max_element(length.begin(), length.end()) - length.begin()) : -1; i >= 0; i = before[i]) kept[i] = true;
  for (int i = 0; i < n;) {
    if (kept[i]) {
      ++i;
      continue;
    }
    int end = i;
    while (end < n && !kept[end]) ++end;
    const int count = end - i;
    // One of the two exists, as at least one time is kept.
    const int32_t left = i > 0 ? times[i - 1] : times[end], right = end < n ? times[end] : left;
    for (int k = i; k < end; ++k) {
      const int step = k - i + 1;
      if (count <= 2) times[k] = step <= end - k ? left : right;
      else times[k] = static_cast<int32_t>(left + static_cast<double>(right - left) / (count + 1) * step);
    }
    i = end;
  }
  return times;
}

}  // namespace mm_qwen3_aligner
