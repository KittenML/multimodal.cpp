// VoiceDetector::hears, which keeps a model from being asked about audio that has nobody speaking in it.
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "vc/audio.h"
#include "voice_detector.h"

int main() {
  const std::string root = std::getenv("MM_SOURCE_DIR");
  const auto detector = vc::VoiceDetector::load(root + "/config/silero_vad_16k.safetensors");
  std::ifstream file(root + "/tests/golden/qwen3-tts-base-1.7b/reference.wav", std::ios::binary);
  const std::string bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  std::vector<float> speech;
  int rate = 0;
  std::string error;
  if (!detector || !vc::decode_wav(bytes, &speech, &rate, &error) || !error.empty()) return 2;
  speech = vc::resample(speech, rate, 16000);

  int failed = 0;
  const auto check = [&](const char* name, const std::vector<float>& pcm, bool expected) {
    if (detector->hears(pcm) == expected) return;
    std::cerr << name << ": expected " << (expected ? "a voice" : "no voice") << '\n';
    failed = 1;
  };
  check("speech", speech, true);
  auto quiet = speech;
  for (float& sample : quiet) sample *= 0.005f;
  check("very quiet speech", quiet, true);
  std::mt19937 random(3);
  for (const float level : {0.0002f, 0.003f, 0.05f}) {
    std::normal_distribution<float> noise(0, level);
    std::vector<float> hiss(3 * 16000);
    for (float& sample : hiss) sample = noise(random);
    check("hiss", hiss, false);
  }
  std::vector<float> tone(3 * 16000);
  for (size_t i = 0; i < tone.size(); ++i) tone[i] = 0.2f * std::sin(2.f * 3.14159265f * 440 * float(i) / 16000);
  check("tone", tone, false);
  check("nothing", {}, false);
  return failed;
}
