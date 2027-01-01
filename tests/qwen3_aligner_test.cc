// The aligner's front end against a plain transform, and its repair of times against the publisher's rules, step by step.
#include "../models/qwen3_aligner/frontend.h"
#include "../models/qwen3_aligner/timing.h"

#include "mm_test.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <numbers>
#include <vector>

namespace {

using namespace mm_qwen3_aligner;

struct Random {
  uint32_t state = 1;
  uint32_t operator()(uint32_t below) {
    state = state * 1103515245u + 12345u;
    return (state >> 16) % below;
  }
};

constexpr int kBins = kFft / 2 + 1;

std::vector<float> window() {
  std::vector<float> w(kFft);
  for (int i = 0; i < kFft; ++i) w[i] = static_cast<float>(0.5 - 0.5 * std::cos(2 * std::numbers::pi * i / kFft));
  return w;
}

std::vector<float> triangles() {  // bands that overlap, wider towards the top
  std::vector<float> f(kMels * kBins);
  for (int m = 0; m < kMels; ++m) {
    const double centre = 1 + 198.0 * m * m / (kMels * kMels), width = 1.2 + m / 20.0;
    for (int k = 0; k < kBins; ++k) f[m * kBins + k] = static_cast<float>(std::max(0.0, 1 - std::abs(k - centre) / width) / width);
  }
  return f;
}

// The features as the publisher defines them, in double precision and without a fast transform.
std::vector<double> plain(std::vector<double> x, const std::vector<float>& window, const std::vector<float>& filters) {
  if (x.size() < kShortest) x.resize(kShortest);
  const int n = static_cast<int>(x.size()), frames = n / kHop;
  std::vector<double> out(static_cast<size_t>(frames) * kMels);
  double top = -1e9;
  for (int t = 0; t < frames; ++t) {
    double power[kBins];
    for (int k = 0; k < kBins; ++k) {
      std::complex<double> sum;
      for (int i = 0; i < kFft; ++i) {
        int at = t * kHop + i - kFft / 2;
        if (at < 0) at = -at;
        if (at >= n) at = 2 * (n - 1) - at;
        sum += x[at] * window[i] * std::polar(1.0, -2 * std::numbers::pi * (k * i % kFft) / kFft);
      }
      power[k] = std::norm(sum);
    }
    for (int m = 0; m < kMels; ++m) {
      double sum = 0;
      for (int k = 0; k < kBins; ++k) sum += filters[m * kBins + k] * power[k];
      top = std::max(top, out[t * kMels + m] = std::log10(std::max(sum, 1e-10)));
    }
  }
  for (double& v : out) v = (std::max(v, top - 8) + 4) / 4;
  return out;
}

TEST(features_match_a_plain_transform) {
  const auto w = window(), f = triangles();
  const Frontend front(w, f);
  Random random;
  for (const size_t samples : {size_t{1}, size_t{4000}, size_t{8000}, size_t{16000}, size_t{19999}, size_t{35217}}) {
    std::vector<float> pcm(samples);
    for (size_t i = 0; i < samples; ++i)
      pcm[i] = static_cast<float>(0.3 * std::sin(0.05 * i + 1e-6 * i * i) * (i % 9000 > 3000) + (static_cast<int>(random(2001)) - 1000) * 1e-5);
    const auto want = plain({pcm.begin(), pcm.end()}, w, f);
    const int frames = Frontend::frames(samples), chunks = (frames + kChunk - 1) / kChunk;
    const auto got = front.features(pcm);
    CHECK(static_cast<int>(want.size()) == frames * kMels);
    CHECK(static_cast<int>(got.size()) == chunks * kChunk * kMels);
    double worst = 0;
    for (int t = 0; t < chunks * kChunk; ++t) {
      for (int m = 0; m < kMels; ++m) {
        const float value = got[(t / kChunk * kMels + m) * kChunk + t % kChunk];
        worst = std::max(worst, std::abs(value - (t < frames ? want[t * kMels + m] : 0.0)));
      }
    }
    CHECK(worst < 2e-3);
  }
}

// The publisher's repair, word for word: a longest series that does not fall, then its neighbours fill in the rest.
std::vector<int32_t> publisher(const std::vector<int32_t>& data) {
  const int n = static_cast<int>(data.size());
  std::vector<int> dp(n, 1), parent(n, -1);
  for (int i = 1; i < n; ++i)
    for (int j = 0; j < i; ++j)
      if (data[j] <= data[i] && dp[j] + 1 > dp[i]) dp[i] = dp[j] + 1, parent[i] = j;
  int at = 0;
  for (int i = 1; i < n; ++i)
    if (dp[i] > dp[at]) at = i;
  std::vector<bool> normal(n);
  for (; at != -1; at = parent[at]) normal[at] = true;
  auto result = data;
  for (int i = 0; i < n;) {
    if (normal[i]) {
      ++i;
      continue;
    }
    int j = i;
    while (j < n && !normal[j]) ++j;
    int left = -1, right = -1;
    for (int k = i - 1; k >= 0 && left < 0; --k)
      if (normal[k]) left = result[k];
    for (int k = j; k < n && right < 0; ++k)
      if (normal[k]) right = result[k];
    for (int k = i; k < j; ++k) {
      if (left < 0) result[k] = right;
      else if (right < 0) result[k] = left;
      else if (j - i <= 2) result[k] = k - (i - 1) <= j - k ? left : right;
      else result[k] = static_cast<int32_t>(left + static_cast<double>(right - left) / (j - i + 1) * (k - i + 1));
    }
    i = j;
  }
  return result;
}

TEST(times_are_repaired_as_the_publisher_does) {
  CHECK(repair({}).empty());
  CHECK((repair({80, 160, 160, 400}) == std::vector<int32_t>{80, 160, 160, 400}));
  CHECK((repair({80, 4000, 160, 240}) == std::vector<int32_t>{80, 80, 160, 240}));
  Random random;
  for (int round = 0; round < 2000; ++round) {
    std::vector<int32_t> data(1 + random(40));
    for (size_t i = 0; i < data.size(); ++i) data[i] = 80 * static_cast<int32_t>(random(4) ? 3 * i + random(5) : random(130));
    const auto got = repair(data);
    CHECK(got == publisher(data));
    CHECK(std::is_sorted(got.begin(), got.end()));
  }
}

}  // namespace

int main() { return vctest::run_all(); }
