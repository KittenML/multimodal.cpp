// Sentence pieces and reference loudness of the GGML Chatterbox Turbo voice cloning route.
#include <cmath>
#include <cstdio>
#include <vector>

#include "../models/ggml_tts/clone.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
  using vc::ggml_tts::loudness, vc::ggml_tts::normalize_loudness, vc::ggml_tts::sentences;
  const auto parts = sentences("One. Two! Is 3.14 pi?\nFour");
  CHECK(parts.size() == 4 && parts[0] == "One." && parts[1] == "Two!" && parts[2] == "Is 3.14 pi?" && parts[3] == "Four");
  CHECK(sentences("no stop").size() == 1 && sentences("...").size() == 1);

  constexpr int rate = 48000;
  std::vector<float> tone(5 * rate);
  for (size_t i = 0; i < tone.size(); ++i) tone[i] = static_cast<float>(std::sin(2 * std::acos(-1.0) * 997 * i / rate));
  CHECK(std::fabs(loudness(tone, rate) + 3.01) < 0.05);  // BS.1770: a full scale 997 Hz sine reads -3.01 LUFS
  auto padded = tone;
  padded.resize(15 * rate, 0.0f);  // the gates drop the silence (a few blocks at the edge still count)
  CHECK(std::fabs(loudness(padded, rate) + 3.01) < 0.5);
  normalize_loudness(tone, rate);
  CHECK(std::fabs(loudness(tone, rate) + 27) < 0.01);
  std::vector<float> silence(rate, 0.0f);
  normalize_loudness(silence, rate);
  CHECK(!std::isfinite(loudness(silence, rate)) && silence[0] == 0.0f);
  return 0;
}
