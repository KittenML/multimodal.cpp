// Pokka Mini with its real weights (MM_POKKA_GGUF, else skipped): the tokenizer's pieces of long lists, and that one
// long text does not make the next one slower.
#include <ggml-backend.h>
#include <gguf.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "../models/pokka_mini/english_frontend.h"
#include "../models/pokka_mini/long_text.h"
#include "../models/pokka_mini/synthesis.h"
#include "../models/pokka_mini/weights.h"

namespace {
int failures = 0;

void check(bool ok, const std::string& what) {
  if (ok) return;
  ++failures;
  std::fprintf(stderr, "%s\n", what.c_str());
}
}  // namespace

int main() {
  const char* path = std::getenv("MM_POKKA_GGUF");
  if (!path) return 77;
  std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_from_file(path, {true, nullptr}), gguf_free);
  if (!metadata) return 1;
  const mm_pokka::EnglishFrontend frontend(metadata.get());

  std::string prices, words, numbers, years;
  for (int i = 0; i < 12; ++i) prices += "$" + std::to_string(11 + i) + ";";
  for (int i = 0; i < 40; ++i) words += "apple,";
  for (int i = 0; i < 60; ++i) numbers += std::to_string(i % 10) + ",";
  for (int i = 0; i < 40; ++i) years += std::to_string(1951 + i) + ",";
  for (const auto& text : {prices, words, numbers, years}) {
    const auto parts = frontend.encode(text, "en-US", mm_pokka::kPartTokens);
    check(parts.size() > 1, "not split: " + text);
    for (const auto& part : parts)
      check(part.size() <= mm_pokka::kPartTokens, std::to_string(part.size()) + " tokens in a piece of " + text);
  }
  bool refused = false;
  try {
    frontend.encode(std::string(3000, '7'), "en-US", mm_pokka::kPartTokens);
  } catch (const mm_pokka::TextTooLong&) {
    refused = true;
  }
  check(refused, "a 3,000-digit number is refused");

  ggml_backend_load_all();
  std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
      ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), ggml_backend_free);
  if (!backend) return 1;
  // The ggml graphs and the CPU's own loops.
  mm_pokka::Weights weights(path, backend.get());
  const auto run = [&](int threads, const std::string& name) {
    mm_pokka::SynthesisRunner runner(backend.get(), weights.get(), threads);
    auto* voice = ggml_get_tensor(weights.get(), "voice.en-us-f");
    check(voice, "no voice");
    if (!voice) return;
    const auto speak = [&](const std::string& text, int32_t max_frames, std::vector<float>* audio) {
      mm_pokka::SynthesisOptions options;
      options.max_frames = max_frames;
      const auto tokens = frontend.encode(text, "en-US", mm_pokka::kPartTokens).at(0);
      return runner.synthesize(tokens, voice, options, [&](std::span<const float> pcm) {
        if (audio) audio->insert(audio->end(), pcm.begin(), pcm.end());
        return true;
      }).cache_rows;
    };
    std::string sentence;
    for (int i = 0; i < 4; ++i) sentence += "and then some more words follow, ";
    std::vector<float> first, again;
    const auto rows = speak("The train leaves at noon.", 300, &first);
    const auto long_rows = speak(sentence, 1000, nullptr);  // a frame limit that needs a larger cache
    const auto after = speak("The train leaves at noon.", 300, &again);
    check(long_rows > rows, name + ": the long text needs more rows");
    check(after == rows, name + ": after a long text a short one attends over " + std::to_string(after) +
                             " rows, not " + std::to_string(rows));
    check(first == again, name + ": the same request gives other audio after a long one");
  };
  run(0, "ggml");
  run(2, "CPU engine");
  return failures ? 1 : 0;
}
