// The sampling settings of the GGML speech models: names, limits, and an answer for what a model does not have.
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <set>
#include <string>

#include "../models/ggml_tts/sampling.h"

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
  const std::set<std::string> kitten{"preset", "temperature",        "top_p",     "top_k",
                                     "min_p",  "repetition_penalty", "max_tokens"};
  const auto ask = [&](const mm_sampler& sp) {
    return vc::ggml_tts::sampling_options(sp, [&](const char* option) { return kitten.contains(option); });
  };
  const auto preset = [&](int value) {
    mm_sampler sp{};
    sp.present = MM_SAMPLER_HAS_PRESET, sp.preset = value;
    return ask(sp);
  };
  CHECK(preset(1).options.size() == 1 && preset(1).options[0] == std::pair("preset", std::string("stable")));
  CHECK(preset(2).options.size() == 1 && preset(2).options[0].second == "expressive");
  for (const int wrong : {-1, 0, 3})
    CHECK(preset(wrong).options.empty() && preset(wrong).field == std::string("preset") &&
          preset(wrong).error == "invalid preset: use stable or expressive");
  const auto min_p = [&](double value) {
    mm_sampler sp{};
    sp.present = MM_SAMPLER_HAS_MIN_P, sp.min_p = value;
    return ask(sp);
  };
  CHECK(min_p(0).options[0].second == "0" && min_p(0.5).options[0].second == "0.5" && min_p(1).options.size() == 1);
  CHECK(min_p(-0.1).field && min_p(1.1).field && min_p(NAN).field);

  mm_sampler all{};
  CHECK(ask(all).options.empty() && !ask(all).field && !ask(all).unsupported);  // without its bit, a value was not sent
  all.present = MM_SAMPLER_HAS_PRESET | MM_SAMPLER_HAS_TEMPERATURE | MM_SAMPLER_HAS_TOP_P | MM_SAMPLER_HAS_TOP_K |
                MM_SAMPLER_HAS_MIN_P | MM_SAMPLER_HAS_REPETITION_PENALTY | MM_SAMPLER_HAS_MAX_NEW_TOKENS;
  all.preset = 2, all.temperature = 0.8, all.top_p = 0.9, all.top_k = 50, all.min_p = 0.05;
  all.repetition_penalty = 1.1, all.max_new_tokens = 400;
  CHECK(ask(all).options.size() == kitten.size() && !ask(all).field && !ask(all).unsupported);
  for (const auto& [option, value] : ask(all).options) CHECK(kitten.contains(option) && !value.empty());
  for (const double wrong : std::initializer_list<double>{NAN, INFINITY, -1.0, 5.1}) {
    auto sp = all;
    sp.temperature = wrong;
    CHECK(ask(sp).field == std::string("temperature"));
  }
  for (const double wrong : std::initializer_list<double>{NAN, 0.0, 1.1}) {
    auto sp = all;
    sp.top_p = wrong;
    CHECK(ask(sp).field == std::string("top_p"));
  }
  for (const double wrong : std::initializer_list<double>{NAN, 0.0, 5.1}) {
    auto sp = all;
    sp.repetition_penalty = wrong;
    CHECK(ask(sp).field == std::string("repetition_penalty"));
  }
  auto negative = all;
  negative.top_k = -1;
  CHECK(ask(negative).field == std::string("top_k"));

  // A field that the model does not have is refused, also one that no model here has.
  CHECK(vc::ggml_tts::sampling_options(all, [](const char* x) { return x != std::string("preset"); }).unsupported == std::string("preset"));
  all.present |= MM_SAMPLER_HAS_CFG_SCALE;
  CHECK(ask(all).unsupported == std::string("cfg_scale") && !ask(all).field);
  return 0;
}
