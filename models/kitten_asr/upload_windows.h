#pragma once

#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

namespace vc::kitten_asr {

struct UploadWindow {
  std::size_t start;
  std::size_t end;
};

// Group the same consecutive boundaries as the existing serial chunk loop.
// The caller supplies the existing quiet-boundary calculation.
template <class Boundary>
std::vector<UploadWindow> next_upload_group(std::size_t start, std::size_t samples, std::size_t chunk_size,
                                            std::size_t slots, Boundary&& boundary) {
  std::vector<UploadWindow> windows;
  windows.reserve(slots);
  while (start < samples && windows.size() < slots) {
    const std::size_t remaining = samples - start;
    const std::size_t end = remaining <= chunk_size ? samples : boundary(start, start + chunk_size);
    windows.push_back({start, end});
    start = end;
  }
  return windows;
}

// The SDK owns each batch result until the next invocation. Convert every
// completed window to owned data before any fallback can overwrite the SDK.
template <class Result, class Convert>
auto materialize_upload_results(const std::vector<Result>& results, Convert&& convert) {
  using Owned = decltype(convert(results.front()));
  std::vector<std::optional<Owned>> copied(results.size());
  for (std::size_t i = 0; i < results.size(); ++i) {
    if (results[i].finish != -1) copied[i].emplace(convert(results[i]));
  }
  return copied;
}

// Consume outside the SDK task so a missing window may dispatch a new serial
// call without recursively submitting work from the SDK-owning thread.
template <class Owned, class Fallback, class Consume>
bool consume_owned_upload_results(std::vector<std::optional<Owned>> copied,
                                  Fallback&& fallback, Consume&& consume) {
  for (std::size_t i = 0; i < copied.size(); ++i) {
    auto part = copied[i] ? std::move(*copied[i]) : fallback(i);
    if (!consume(std::move(part))) return false;
  }
  return true;
}

template <class Result, class Convert, class Fallback, class Consume>
bool consume_upload_results(const std::vector<Result>& results, Convert&& convert,
                            Fallback&& fallback, Consume&& consume) {
  return consume_owned_upload_results(materialize_upload_results(results, std::forward<Convert>(convert)),
                                      std::forward<Fallback>(fallback), std::forward<Consume>(consume));
}

}  // namespace vc::kitten_asr
