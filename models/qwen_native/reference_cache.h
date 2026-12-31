// Encoded voice references of recent requests, keyed by the exact PCM, least recently used dropped first.
#pragma once

#include <algorithm>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace vc::qwen_native {

// Thread safe. Callers share the result, so dropping an entry never frees a reference a running request uses.
// shortcut: make() runs unlocked and is not joined, so requests that miss on one clip at the same time each encode it
// (as with one entry before); join them if the first use of a voice under load has to stall less.
template <typename Encoded>
class ReferenceCache {
 public:
  ReferenceCache(size_t max_entries, size_t max_samples) : max_entries_(max_entries), max_samples_(max_samples) {}

  // The kept encoding of pcm, else make()'s. A null result (a failed encode) is not kept, so it is tried again.
  template <typename Make>
  std::shared_ptr<Encoded> get(const std::vector<float>& pcm, const Make& make) {
    {
      std::lock_guard lock(mutex_);
      if (auto kept = find(pcm)) return kept;
    }
    std::shared_ptr<Encoded> encoded = make();
    if (!encoded || pcm.size() > max_samples_) return encoded;
    std::lock_guard lock(mutex_);
    if (auto kept = find(pcm)) return kept;  // another request added this clip meanwhile
    entries_.emplace_back(pcm, encoded);
    samples_ += pcm.size();
    while (entries_.size() > max_entries_ || samples_ > max_samples_) {
      samples_ -= entries_.front().first.size();
      entries_.pop_front();
    }
    return encoded;
  }

 private:
  // Moves a found entry to the back (most recently used). Needs mutex_.
  std::shared_ptr<Encoded> find(const std::vector<float>& pcm) {
    const auto entry = std::find_if(entries_.begin(), entries_.end(), [&](const auto& item) { return item.first == pcm; });
    if (entry == entries_.end()) return nullptr;
    std::rotate(entry, entry + 1, entries_.end());
    return entries_.back().second;
  }

  const size_t max_entries_;
  const size_t max_samples_;
  std::mutex mutex_;
  std::deque<std::pair<std::vector<float>, std::shared_ptr<Encoded>>> entries_;
  size_t samples_ = 0;
};

}  // namespace vc::qwen_native
