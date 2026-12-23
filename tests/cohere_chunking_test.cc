#include "../models/cohere_asr/chunking.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

namespace {

constexpr size_t kSecond = 16000;
int failures = 0;

void expect(const std::vector<float>& pcm, const std::vector<mm_cohere_asr::Chunk>& expected, const char* name) {
  const auto chunks = mm_cohere_asr::split_audio(pcm);
  bool same = chunks.size() == expected.size();
  for (size_t i = 0; same && i < chunks.size(); ++i) {
    same = chunks[i].begin == expected[i].begin && chunks[i].end == expected[i].end;
  }
  if (!same) {
    std::fprintf(stderr, "%s: got", name);
    for (const auto& chunk : chunks) std::fprintf(stderr, " [%zu, %zu)", chunk.begin, chunk.end);
    std::fprintf(stderr, "\n");
    ++failures;
  }
}

}  // namespace

int main() {
  // Up to 35 seconds is one chunk.
  for (const size_t length : {size_t{320}, 30 * kSecond, 35 * kSecond}) {
    expect(std::vector<float>(length, 0.5f), {{0, length}}, "short");
  }

  // Equal energy everywhere: the first window of the search, 30 seconds in, wins.
  expect(std::vector<float>(35 * kSecond + 1, 0.5f), {{0, 30 * kSecond}, {30 * kSecond, 35 * kSecond + 1}}, "flat");

  // The quietest scored window wins. Windows are 100 ms from the start of the search, and the last one is not scored.
  std::vector<float> pcm(100 * kSecond, 0.5f);
  std::fill_n(pcm.begin() + 33 * kSecond, 1600, 0.0f);  // 30 s + 30 windows into the first search
  const size_t second = 33 * kSecond + 30 * kSecond;      // the second search, 5 s before the next limit
  std::fill_n(pcm.begin() + second + 48 * 1600, 1600, 0.01f);  // last scored window
  std::fill_n(pcm.begin() + second + 49 * 1600, 1600, 0.0f);   // unscored
  expect(pcm, {{0, 33 * kSecond}, {33 * kSecond, second + 48 * 1600}, {second + 48 * 1600, 100 * kSecond}},
         "quietest");

  // Ten minutes of noise: contiguous chunks of 30 to 35 seconds, the last one shorter.
  std::mt19937 random(7);
  std::normal_distribution<float> noise(0.0f, 0.1f);
  std::vector<float> long_audio(600 * kSecond);
  for (auto& sample : long_audio) sample = noise(random);
  const auto chunks = mm_cohere_asr::split_audio(long_audio);
  size_t next = 0;
  for (size_t i = 0; i < chunks.size(); ++i) {
    const size_t length = chunks[i].end - chunks[i].begin;
    const bool last = i + 1 == chunks.size();
    if (chunks[i].begin != next || length > 35 * kSecond || (!last && length < 30 * kSecond)) {
      std::fprintf(stderr, "noise: bad chunk %zu [%zu, %zu)\n", i, chunks[i].begin, chunks[i].end);
      ++failures;
    }
    next = chunks[i].end;
  }
  if (next != long_audio.size()) {
    std::fprintf(stderr, "noise: chunks end at %zu of %zu\n", next, long_audio.size());
    ++failures;
  }

  // Coefficients from the publisher's processor (transformers 5.27.1), as [filter, bin]. The pack's BF16 copy of
  // each is off by up to 1 part in 256, far outside this tolerance.
  const auto filters = mm_cohere_asr::mel_filters();
  if (filters.size() != 128 * 257) return 1;
  const struct { int filter, bin; float value; } published[] = {
      {0, 1, 0x1.d0f00ap-6f}, {1, 2, 0x1.ca6056p-7f}, {127, 250, 0x1.564e9p-8f}, {127, 255, 0x1.c868bep-11f},
      {40, 33, 0.0f}};
  for (const auto& [filter, bin, value] : published) {
    const float got = filters[filter * 257 + bin];
    if (std::abs(got - value) > 1e-6f * value) {
      std::fprintf(stderr, "mel filter %d bin %d: got %a, expected %a\n", filter, bin, got, value);
      ++failures;
    }
  }
  // Live audio that gets louder and louder has no quiet moment. A piece keeps the longest limit that it was given.
  vc::LiveCut live;
  std::vector<float> louder(25 * kSecond);
  for (size_t i = 0; i < louder.size(); ++i) louder[i] = float(i) / float(louder.size());
  const auto first = std::span<const float>(louder).first(24 * kSecond);
  if (live.feed(first, 30 * kSecond) || live.feed(std::span<const float>(louder).last(kSecond), 20 * kSecond)) {
    std::fprintf(stderr, "a live piece ended after %zu samples\n", live.taken());
    ++failures;
  }
  return failures == 0 ? 0 : 1;
}
