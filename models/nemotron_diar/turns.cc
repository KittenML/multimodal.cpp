#include "turns.h"

#include <algorithm>
#include <cmath>
#include <tuple>

namespace mm_diar {
namespace {

// Whole microseconds, so that durations equal to a limit compare exactly.
int64_t us(double seconds) { return std::llround(seconds * 1e6); }

void sort_from(std::vector<Turn>* turns, size_t first) {
  std::sort(turns->begin() + first, turns->end(), [](const Turn& a, const Turn& b) {
    return std::tie(a.start_ms, a.speaker) < std::tie(b.start_ms, b.speaker);
  });
}

}  // namespace

Turns::Turns(const PostProcessing& p)
    : onset_(static_cast<float>(p.onset)), offset_(static_cast<float>(p.offset)), pad_onset_(us(p.pad_onset)),
      pad_offset_(us(p.pad_offset)), min_on_(us(p.min_duration_on)), min_off_(us(p.min_duration_off)),
      step_(p.frame_ms * 1000), factor_(p.frame_ms / 10), speech_first_(p.speech_first) {}

void Turns::add(std::span<const float> probs, std::vector<Turn>* closed, std::vector<float>* pooled) {
  const size_t first = closed->size();
  for (size_t at = 0; at + kSpeakers <= probs.size(); at += kSpeakers) {
    for (int k = 0; k < kSpeakers; ++k) sum_[k] += probs[at + k];
    ++inputs_;
    if (++summed_ == factor_) pooled_frame(closed, pooled);
  }
  sort_from(closed, first);
}

void Turns::finish(std::vector<Turn>* closed, std::vector<float>* pooled) {
  const size_t first = closed->size();
  if (summed_) pooled_frame(closed, pooled);  // the last window is averaged over what it has
  for (int k = 0; k < kSpeakers; ++k) {
    Speaker& s = speakers_[k];
    // Speech still running ends where the audio does, as transformers ends it (NeMo stops one frame earlier).
    if (s.start >= 0) close(s, k, inputs_ * 10000 + pad_offset_, closed);
    s.start = -1;
    if (s.pending) commit(s, k, closed);
    if (s.held) release(*s.held, k, closed);
    s.held.reset();
  }
  sort_from(closed, first);
}

std::vector<Turn> Turns::open() const {
  std::vector<Turn> out;
  for (int k = 0; k < kSpeakers; ++k) {
    const Speaker& s = speakers_[k];
    if (s.start < 0) continue;
    int64_t begin = std::max<int64_t>(0, s.start - pad_onset_);
    if (s.pending && begin <= s.pending->end) begin = s.pending->begin;
    if (s.held && begin - s.held->end < min_off_) begin = s.held->begin;
    if (frames_ * step_ > begin) emit({begin, frames_ * step_}, k, &out);
  }
  sort_from(&out, 0);
  return out;
}

void Turns::pooled_frame(std::vector<Turn>* closed, std::vector<float>* pooled) {
  std::array<float, kSpeakers> mean;
  for (int k = 0; k < kSpeakers; ++k) mean[k] = sum_[k] / static_cast<float>(summed_);
  sum_ = {};
  summed_ = 0;
  if (pooled) pooled->insert(pooled->end(), mean.begin(), mean.end());
  frame(mean.data(), closed);
}

void Turns::frame(const float* probs, std::vector<Turn>* closed) {
  const int64_t now = frames_++ * step_;
  for (int k = 0; k < kSpeakers; ++k) {
    Speaker& s = speakers_[k];
    if (s.start >= 0) {
      if (probs[k] < offset_) {
        close(s, k, now + pad_offset_, closed);
        s.start = -1;
      }
    } else if (probs[k] > onset_) {
      s.start = now;
    }
    // No later run can start, after padding, before this.
    const int64_t earliest = std::max<int64_t>(0, (s.start >= 0 ? s.start : now + step_) - pad_onset_);
    if (s.pending && earliest > s.pending->end) commit(s, k, closed);
    if (s.held) {
      const int64_t next = s.pending ? s.pending->begin : earliest;
      if (next > s.held->end && next - s.held->end >= min_off_) {
        release(*s.held, k, closed);
        s.held.reset();
      }
    }
  }
}

void Turns::close(Speaker& s, int speaker, int64_t end, std::vector<Turn>* closed) {
  const int64_t begin = std::max<int64_t>(0, s.start - pad_onset_);
  if (end <= begin) return;
  if (s.pending && begin <= s.pending->end) {
    s.pending->end = std::max(s.pending->end, end);
    return;
  }
  if (s.pending) commit(s, speaker, closed);
  s.pending = Span{begin, end};
}

// NeMo's order: drop speech shorter than min_duration_on, then fill gaps shorter than min_duration_off. Without
// filter_speech_first it fills the gaps first, and release() drops what is still short.
void Turns::commit(Speaker& s, int speaker, std::vector<Turn>* closed) {
  const Span span = *s.pending;
  s.pending.reset();
  if (speech_first_ && span.end - span.begin < min_on_) return;
  if (s.held && (span.begin <= s.held->end || span.begin - s.held->end < min_off_)) {
    s.held->end = std::max(s.held->end, span.end);
    return;
  }
  if (s.held) release(*s.held, speaker, closed);
  s.held = span;
}

void Turns::release(const Span& span, int speaker, std::vector<Turn>* closed) const {
  if (span.end - span.begin >= min_on_) emit(span, speaker, closed);
}

// Times are given to 10 ms, as the publisher rounds them.
void Turns::emit(const Span& span, int speaker, std::vector<Turn>* closed) {
  closed->push_back({(span.begin + 5000) / 10000 * 10, (span.end + 5000) / 10000 * 10, speaker});
}

}  // namespace mm_diar
