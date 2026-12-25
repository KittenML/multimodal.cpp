#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <functional>

#include "kt2n/bf16.h"
#include "philox.h"

namespace kt2n::gg {
namespace {

constexpr int kWindow = 50;
constexpr int kAudioColumn = lm::kAudioIdBase - lm::kSpeechStart;
constexpr int kEndColumn = lm::kSpeechEnd - lm::kSpeechStart, kStopColumn = lm::kStopToken - lm::kSpeechStart;

float exponential_noise(uint32_t bits) {
  const float u = float(bits) * 0x1p-32f + 0x1p-33f;
  return u >= 1.0f - 0x1p-24f ? 0x1p-24f : -std::log(u);
}

}  // namespace

RowSampler::RowSampler(const lm::SamplerSettings& settings, uint64_t seed) : settings_(settings), seed_(seed) {}

int32_t RowSampler::draw(float* s) {
  for (int i = 0; i < kHeadRows; ++i) s[i] = round_through_bf16(s[i]);  // the CUDA head stores BF16 logits
  if (!history_.empty()) {
    const int last = history_.back();
    const int run = int(std::find_if(history_.rbegin(), history_.rend(), [&](int c) { return c != last; }) - history_.rbegin());
    if (last >= kAudioColumn && run >= 10) s[last] -= float(run - 9) * 1.3f;
    kept_.assign(history_.begin(), history_.end());
    std::sort(kept_.begin(), kept_.end());
    kept_.erase(std::unique(kept_.begin(), kept_.end()), kept_.end());
    for (int c : kept_)
      if (c != kEndColumn && c != kStopColumn) s[c] *= s[c] < 0 ? 1.1f : 1.0f / 1.1f;
  }
  const float scale = 1.0f / settings_.temperature;
  for (int i = 0; i < kHeadRows; ++i) s[i] *= scale;

  kept_.resize(kHeadRows);
  for (int i = 0; i < kHeadRows; ++i) kept_[i] = i;
  if (settings_.top_k > 0) {
    values_.assign(s, s + kHeadRows);
    const int k = std::min(settings_.top_k, 200);
    std::nth_element(values_.begin(), values_.begin() + (k - 1), values_.end(), std::greater<float>());
    const float least = values_[size_t(k - 1)];
    kept_.erase(std::remove_if(kept_.begin(), kept_.end(), [&](int i) { return s[i] < least; }), kept_.end());
  }
  // Ascending, equal values by column, as the stable sort of the reference.
  std::sort(kept_.begin(), kept_.end(), [&](int a, int b) { return s[a] < s[b] || (s[a] == s[b] && a < b); });
  const float top = s[kept_.back()];
  values_.resize(kept_.size());
  const auto softmax = [&](size_t from) {
    float sum = 0;
    for (size_t i = from; i < kept_.size(); ++i) sum += values_[i] = std::exp(s[kept_[i]] - top);
    for (size_t i = from; i < kept_.size(); ++i) values_[i] /= sum;
  };
  size_t from = 0;
  if (settings_.top_p < 1.0f) {
    softmax(0);
    const float tail = float(1.0 - double(settings_.top_p));
    float mass = 0;
    while (from + 1 < kept_.size() && (mass += values_[from]) <= tail) ++from;
  }
  if (settings_.min_p > 0) {
    softmax(from);
    const float floor = settings_.min_p * values_.back();
    while (from + 1 < kept_.size() && values_[from] < floor) ++from;
  }
  softmax(from);
  // The largest p / exponential noise is a draw from p.
  float best = -1;
  int token = kHeadRows;
  for (size_t i = from; i < kept_.size(); ++i) {
    const int column = kept_[i];
    const float score = values_[i] / exponential_noise(philox(seed_, draws_, uint64_t(column))[0]);
    if (score > best || (score == best && column < token)) best = score, token = column;
  }
  ++draws_;
  if (history_.size() == kWindow) history_.erase(history_.begin());
  history_.push_back(token);
  return lm::kSpeechStart + token;
}

}  // namespace kt2n::gg
