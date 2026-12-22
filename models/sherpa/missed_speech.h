#pragma once
// Parakeet sometimes skips sentences, or finds no words at all, above all in clips that start or end while someone speaks.
// The words come back when the same clip has a little silence around it. So a clip with a stretch of sound that has no
// words is tried again, and the try that leaves the least sound without words is taken.

#include <algorithm>
#include <cmath>
#include <span>
#include <utility>
#include <vector>

using Moments = std::vector<std::pair<double, double>>;  // start and end of each word or token, in seconds

// The longest stretch of sound, in seconds, that has no word within half a second. Quiet moments in it do not count, and
// a steady sound, such as rain or a hum, is not speech: the loudness of speech goes up and down.
inline double missed_speech(std::span<const float> pcm, int rate, const Moments& words) {
  const size_t step = size_t(rate / 10), count = pcm.size() / step;
  if (!count) return 0;
  std::vector<double> loudness(count);
  for (size_t i = 0; i < count; ++i) {
    double sum = 0;
    for (const float sample : pcm.subspan(i * step, step)) sum += double(sample) * sample;
    loudness[i] = std::sqrt(sum / double(step));
  }
  auto sorted = loudness;
  const auto speech = sorted.begin() + std::ptrdiff_t(count * 9 / 10);
  std::nth_element(sorted.begin(), speech, sorted.end());
  const double quiet = *speech / 5;
  size_t longest = 0, word = 0;
  std::vector<double> stretch;
  const auto finish = [&] {
    const size_t length = stretch.size();
    std::sort(stretch.begin(), stretch.end());
    if (length > longest && stretch[length / 10] < stretch[length * 9 / 10] * 0.6) longest = length;
    stretch.clear();
  };
  for (size_t i = 0; i < count; ++i) {
    const double moment = (double(i) + 0.5) / 10;
    while (word < words.size() && words[word].second + 0.5 < moment) ++word;
    if (word < words.size() && words[word].first - 0.5 <= moment) finish();
    else if (loudness[i] > quiet) stretch.push_back(loudness[i]);
  }
  finish();
  return double(longest) / 10;
}
