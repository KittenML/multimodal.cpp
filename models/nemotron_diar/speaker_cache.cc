#include "speaker_cache.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

namespace mm_diar {
namespace {

// The publisher's cache policy (config.json streaming_config), with one silence slot per speaker.
constexpr float kThreshold = 0.25f, kLatestBoost = 0.05f;
constexpr float kOut = -std::numeric_limits<float>::infinity();

// The indices of the count largest of scores[0, n). Equal scores go to the lower index: torch.topk leaves their order
// unspecified, so this is our rule, and saturated probabilities make such ties.
std::vector<int> top(const float* scores, size_t n, size_t count) {
  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  count = std::min(count, n);
  std::partial_sort(order.begin(), order.begin() + count, order.end(),
                    [scores](int a, int b) { return scores[a] > scores[b] || (scores[a] == scores[b] && a < b); });
  order.resize(count);
  return order;
}

}  // namespace

std::vector<float> SpeakerCache::state() const {
  std::vector<float> out = cache_;
  out.insert(out.end(), fifo_.begin(), fifo_.end());
  return out;
}

void SpeakerCache::update(std::span<const float> chunk, std::span<const float> probs, std::span<const float> silence) {
  const size_t cached = cache_.size() / kDim;
  fifo_.insert(fifo_.end(), chunk.begin(), chunk.end());
  const size_t queued = fifo_.size() / kDim, capacity = static_cast<size_t>(g_.fifo);
  if (queued <= capacity) return;
  const size_t popped = std::min(std::max<size_t>(g_.update, queued - capacity), queued);
  // Probabilities of the cached and the popped frames: the first rows of this step. An uncompressed cache still holds
  // plain frames in order, so their new estimates replace the old; a compressed one keeps what it stored.
  std::vector<float> next(probs.begin(), probs.begin() + (cached + popped) * kSpeakers);
  if (compressed_) std::copy(probs_.begin(), probs_.end(), next.begin());
  probs_ = std::move(next);
  cache_.insert(cache_.end(), fifo_.begin(), fifo_.begin() + popped * kDim);
  fifo_.erase(fifo_.begin(), fifo_.begin() + popped * kDim);
  if (cached + popped > static_cast<size_t>(g_.cache)) {
    compress(silence);
    compressed_ = true;
  }
}

// Keeps the g_.cache most important (frame, speaker) entries, grouped by speaker and in time order within one.
void SpeakerCache::compress(std::span<const float> silence) {
  const size_t frames = cache_.size() / kDim, rows = frames + 1;  // the extra row is silence
  const int budget = g_.cache / kSpeakers - 1;
  const int min_positive = budget / 2, strong = budget * 3 / 4, weak = budget * 3 / 2;  // rates 0.5, 0.75, 1.5

  std::vector<float> scores(rows * kSpeakers, kOut);  // speaker-major: speaker * rows + frame
  for (size_t t = 0; t < frames; ++t) {
    const float* p = probs_.data() + t * kSpeakers;
    float others = 0;
    for (int k = 0; k < kSpeakers; ++k) others += std::log(std::max(1.f - p[k], kThreshold));
    for (int k = 0; k < kSpeakers; ++k) {
      if (p[k] > 0.5f) {
        scores[k * rows + t] = std::log(std::max(p[k], kThreshold)) - std::log(std::max(1.f - p[k], kThreshold)) +
                               others - std::log(0.5f);
      }
    }
  }
  const float ln2 = std::log(2.f);
  for (int k = 0; k < kSpeakers; ++k) {
    float* s = scores.data() + k * rows;
    // A speaker with enough clean speech does not keep frames where others talk over them.
    if (std::count_if(s, s + frames, [](float v) { return v > 0; }) >= min_positive) {
      for (size_t t = 0; t < frames; ++t) {
        if (s[t] <= 0) s[t] = kOut;
      }
    }
    for (size_t t = static_cast<size_t>(g_.cache); t < frames; ++t) s[t] += kLatestBoost;  // the newly popped ones
    for (int t : top(s, frames, strong)) s[t] += 2 * ln2;
    for (int t : top(s, frames, weak)) s[t] += ln2;
    s[frames] = -kOut;  // every speaker keeps one silence slot
  }

  std::vector<int> kept = top(scores.data(), scores.size(), g_.cache);
  const int none = static_cast<int>(scores.size());
  for (int& i : kept) {
    if (scores[i] == kOut) i = none;  // a slot nobody earned is silence, after all speakers
  }
  std::sort(kept.begin(), kept.end());
  std::vector<float> cache(kept.size() * kDim), probs(kept.size() * kSpeakers, 0.f);
  for (size_t n = 0; n < kept.size(); ++n) {
    const size_t t = kept[n] == none ? frames : static_cast<size_t>(kept[n]) % rows;
    if (t == frames) {
      std::copy(silence.begin(), silence.end(), cache.begin() + n * kDim);
    } else {
      std::copy_n(cache_.begin() + t * kDim, kDim, cache.begin() + n * kDim);
      std::copy_n(probs_.begin() + t * kSpeakers, kSpeakers, probs.begin() + n * kSpeakers);
    }
  }
  cache_ = std::move(cache);
  probs_ = std::move(probs);
}

}  // namespace mm_diar
