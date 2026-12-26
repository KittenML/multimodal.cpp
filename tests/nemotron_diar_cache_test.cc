// The diarization plugin's host code with made-up numbers: the speaker cache through overflow, ties and two
// compressions, speaker turns with the post-processing settings, and the CPU GELU against libm.
#include "../models/nemotron_diar/gelu.h"
#include "../models/nemotron_diar/speaker_cache.h"
#include "../models/nemotron_diar/turns.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

namespace {

using mm_diar::kDim;
using mm_diar::kSpeakers;

int failures = 0;
constexpr int kSilence = -1;

std::string show(const std::vector<int>& values) {
  std::string out;
  for (int v : values) out += std::to_string(v) + " ";
  return out;
}

void check(const std::vector<int>& got, const std::vector<int>& want, const char* name) {
  if (got == want) return;
  std::fprintf(stderr, "%s: got %s\n%*s want %s\n", name, show(got).c_str(), static_cast<int>(std::string(name).size()),
               "", show(want).c_str());
  ++failures;
}

// Frames whose every value is their id.
std::vector<float> frames(int first, int count) {
  std::vector<float> out;
  for (int i = 0; i < count; ++i) out.insert(out.end(), kDim, static_cast<float>(first + i));
  return out;
}

std::vector<int> ids(const mm_diar::SpeakerCache& cache) {
  const auto state = cache.state();
  std::vector<int> out;
  for (size_t t = 0; t < state.size() / kDim; ++t) out.push_back(static_cast<int>(state[t * kDim]));
  return out;
}

std::vector<int> range(std::vector<int> out, int first, int end) {
  for (int i = first; i < end; ++i) out.push_back(i);
  return out;
}

void fifo() {
  mm_diar::SpeakerCache cache({.chunk = 4, .right = 0, .fifo = 4, .update = 2, .cache = 16});
  const std::vector<float> silence(kDim, kSilence);
  cache.update(frames(0, 4), std::vector<float>(4 * kSpeakers, 0.f), silence);
  check(ids(cache), range({}, 0, 4), "queued");
  cache.update(frames(4, 4), std::vector<float>(8 * kSpeakers, 0.f), silence);
  check(ids(cache), range({}, 0, 8), "popped into the cache, which comes first");
}

void compression() {
  const mm_diar::Geometry geometry{.chunk = 40, .right = 0, .fifo = 0, .update = 1, .cache = 32};
  const std::vector<float> silence(kDim, kSilence);

  mm_diar::SpeakerCache quiet(geometry);
  quiet.update(frames(0, 40), std::vector<float>(40 * kSpeakers, 0.f), silence);
  check(ids(quiet), std::vector<int>(32, kSilence), "a slot nobody earned is silence");

  // speaker_0 talks through 40 frames at probability 1, so every score ties. The 8 frames beyond the capacity of 32
  // get the latest-frame boost, the lowest indices win the other ties, and each of 8 speakers keeps a silence slot.
  std::vector<float> probs(40 * kSpeakers, 0.f);
  for (int t = 0; t < 40; ++t) probs[t * kSpeakers] = 1.f;
  mm_diar::SpeakerCache cache(geometry);
  cache.update(frames(0, 40), probs, silence);
  std::vector<int> want = range(range({}, 0, 16), 32, 40);
  want.insert(want.end(), 8, kSilence);
  check(ids(cache), want, "compressed");

  // speaker_1 appears. A compressed cache keeps the probabilities it stored, so this step's zeros for the cached
  // frames change nothing; speaker_1's frame and its silence slot push out the last tied frame of speaker_0.
  probs.assign(33 * kSpeakers, 0.f);
  probs[32 * kSpeakers + 1] = 1.f;
  cache.update(frames(100, 1), probs, silence);
  want = range(range({}, 0, 16), 32, 39);
  want.insert(want.end(), {kSilence, 100});
  want.insert(want.end(), 7, kSilence);
  check(ids(cache), want, "compressed again");
}

// Turns as (start ms, end ms, speaker) triples.
std::vector<int> flat(const std::vector<mm_diar::Turn>& turns) {
  std::vector<int> out;
  for (const auto& t : turns) {
    out.insert(out.end(), {static_cast<int>(t.start_ms), static_cast<int>(t.end_ms), t.speaker});
  }
  return out;
}

// count frames of 10 ms with one speaker at probability p.
void talk(std::vector<float>& probs, int first, int count, int speaker, float p) {
  if (probs.size() < static_cast<size_t>(first + count) * kSpeakers) probs.resize((first + count) * kSpeakers, 0.f);
  for (int t = first; t < first + count; ++t) probs[t * kSpeakers + speaker] = p;
}

void turns() {
  std::vector<float> probs;
  talk(probs, 0, 10, 0, 0.9f);
  talk(probs, 20, 10, 0, 0.9f);
  talk(probs, 5, 10, 1, 0.9f);
  mm_diar::Turns plain({});
  std::vector<mm_diar::Turn> closed;
  const std::span<const float> all(probs);
  plain.add(all.first(11 * kSpeakers), &closed);
  check(flat(closed), {0, 100, 0}, "a turn is out as soon as it cannot change");
  check(flat(plain.open()), {50, 110, 1}, "open turn");
  plain.add(all.subspan(11 * kSpeakers), &closed);
  plain.finish(&closed);
  check(flat(closed), {0, 100, 0, 50, 150, 1, 200, 300, 0}, "threshold turns");

  probs.clear();
  talk(probs, 0, 3, 2, 0.5f);    // below onset
  talk(probs, 3, 10, 2, 0.9f);   // opens at 30 ms
  talk(probs, 13, 2, 2, 0.5f);   // above offset: still speech
  talk(probs, 20, 10, 2, 0.9f);  // the padded gap to the first run is under min_duration_off
  talk(probs, 60, 1, 2, 0.9f);   // 40 ms with padding: under min_duration_on
  talk(probs, 99, 1, 2, 0.f);
  mm_diar::Turns filtered({.onset = 0.6, .offset = 0.4, .pad_onset = 0.01, .pad_offset = 0.02,
                           .min_duration_on = 0.05, .min_duration_off = 0.1});
  closed.clear();
  filtered.add(probs, &closed);
  check(flat(closed), {20, 320, 2}, "hysteresis, padding and durations");
  filtered.finish(&closed);
  check(flat(closed), {20, 320, 2}, "nothing left");

  probs.clear();
  talk(probs, 0, 4, 3, 0.9f);  // two 40 ms runs 30 ms apart, and a third alone
  talk(probs, 7, 4, 3, 0.9f);
  talk(probs, 40, 4, 3, 0.9f);
  talk(probs, 59, 1, 3, 0.f);
  for (const bool speech_first : {true, false}) {
    mm_diar::Turns order({.min_duration_on = 0.05, .min_duration_off = 0.1, .speech_first = speech_first});
    closed.clear();
    order.add(probs, &closed);
    order.finish(&closed);
    check(flat(closed), speech_first ? std::vector<int>{} : std::vector<int>{0, 110, 3}, "filter_speech_first");
  }

  probs.clear();
  talk(probs, 0, 8, 0, 1.f);
  talk(probs, 8, 3, 0, 1.f);
  talk(probs, 11, 5, 0, 0.f);
  mm_diar::Turns coarse({.frame_ms = 80});
  closed.clear();
  std::vector<float> pooled;
  coarse.add(probs, &closed, &pooled);
  coarse.finish(&closed, &pooled);
  check(flat(closed), {0, 80, 0}, "80 ms frames");
  check({static_cast<int>(pooled.size()), static_cast<int>(pooled[0] * 1000), static_cast<int>(pooled[kSpeakers] * 1000)},
        {2 * kSpeakers, 1000, 375}, "pooled probabilities");
}

void gelu() {
  std::vector<float> in;
  for (int i = -12000; i <= 12000; ++i) in.push_back(static_cast<float>(i) * 0.001f);
  std::vector<float> out(in.size());
  mm_diar::gelu_erf(in.data(), out.data(), static_cast<int64_t>(in.size()));
  for (size_t i = 0; i < in.size(); ++i) {
    const double x = in[i], exact = 0.5 * x * (1 + std::erf(x / std::numbers::sqrt2));
    if (std::fabs(out[i] - exact) <= 5e-7 * std::max(1.0, std::fabs(x))) continue;
    std::fprintf(stderr, "gelu(%g) = %g, libm %g\n", x, static_cast<double>(out[i]), exact);
    ++failures;
    return;
  }
}

}  // namespace

int main() {
  fifo();
  compression();
  turns();
  gelu();
  return failures == 0 ? 0 : 1;
}
