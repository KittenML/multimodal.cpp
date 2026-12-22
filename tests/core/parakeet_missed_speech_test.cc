// The stretch of sound without words that makes Parakeet try a clip again (models/sherpa/missed_speech.h).
#include "../../models/sherpa/missed_speech.h"
#include "mm_test.h"

namespace {
bool near(double a, double b) { return std::abs(a - b) < 0.05; }
}  // namespace

TEST(missed_speech_is_sound_without_words) {
  std::vector<float> pcm(10 * 16000);  // its loudness changes every 0.1 seconds, as in speech
  for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = i / 1600 % 2 ? 0.1f : 0.3f;
  CHECK(near(missed_speech(pcm, 16000, {}), 10));
  CHECK(near(missed_speech(pcm, 16000, {{0, 10}}), 0));
  CHECK(near(missed_speech(pcm, 16000, {{0, 3}, {3.2, 4}, {8, 10}}), 3));  // 4.5 to 7.5 s
  CHECK(near(missed_speech(pcm, 16000, {{0, 8}}), 1.5));                   // the end is missed

  // Quiet moments do not count, wherever they are.
  std::fill(pcm.begin() + 5 * 16000, pcm.begin() + 7 * 16000, 0.01f);
  CHECK(near(missed_speech(pcm, 16000, {{0, 3}, {3.2, 4}, {8, 10}}), 1));
  CHECK(missed_speech({}, 16000, {}) == 0);
  CHECK(near(missed_speech(std::vector<float>(16000), 16000, {}), 0));
  CHECK(near(missed_speech(std::vector<float>(5 * 16000, 0.3f), 16000, {}), 0));  // a steady sound
  const auto between = [](float low) {
    std::vector<float> pcm(5 * 16000, 0.3f);
    for (size_t i = 0; i < pcm.size(); ++i)
      if (i / 1600 % 2) pcm[i] = low;
    return missed_speech(pcm, 16000, {});
  };
  CHECK(near(between(0.17f), 5));  // speech after a strong compressor
  CHECK(near(between(0.2f), 0));   // pink noise
}
TEST_MAIN
