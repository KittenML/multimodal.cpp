#include "decoder.h"

#include <array>
#include <cstdint>
#include <stdexcept>

#include <onnxruntime_cxx_api.h>

#include "json.hpp"

namespace kitten {
namespace {
Ort::Env& environment() {
    static Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "kitten2");
    return env;
}

Ort::SessionOptions session_options(int threads) {
    Ort::SessionOptions options;
    options.SetIntraOpNumThreads(threads);
    options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
    return options;
}
}  // namespace

struct decoder::impl {
    impl(const std::string& path, int threads) : session(environment(), path.c_str(), session_options(threads)) {}
    Ort::Session session;
    std::uint32_t next_seed = 0;
};

decoder::decoder(const std::string& path, int threads, int) : p(std::make_unique<impl>(path, threads)) {}
decoder::~decoder() = default;

void decoder::seed(int seed) {
    p->next_seed = static_cast<std::uint32_t>(seed);
}

std::vector<float> decoder::decode(const std::vector<int>& ids, const std::string& conditioning_json) {
    if (ids.empty()) return {};
    const auto conditioning = nlohmann::json::parse(conditioning_json);
    std::vector<int64_t> tokens(ids.begin(), ids.end());
    tokens.insert(tokens.end(), 3, 4299);
    auto prompt = conditioning.at("prompt_token").at(0).get<std::vector<int64_t>>();
    std::vector<float> features;
    for (const auto& frame : conditioning.at("prompt_feat").at(0)) {
        auto values = frame.get<std::vector<float>>();
        if (values.size() != 80) throw std::runtime_error("invalid KittenTTS 2 feature dimension");
        features.insert(features.end(), values.begin(), values.end());
    }
    auto speaker = conditioning.at("embedding").at(0).get<std::vector<float>>();
    const int64_t token_shape[] = {1, static_cast<int64_t>(tokens.size())};
    const int64_t prompt_shape[] = {1, static_cast<int64_t>(prompt.size())};
    const int64_t feature_shape[] = {1, static_cast<int64_t>(features.size() / 80), 80};
    const int64_t speaker_shape[] = {1, static_cast<int64_t>(speaker.size())};
    auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    int64_t chunk_seed = p->next_seed;
    p->next_seed += 0x9e3779b9u;
    const std::array<Ort::Value, 5> values = {
        Ort::Value::CreateTensor<int64_t>(memory, tokens.data(), tokens.size(), token_shape, 2),
        Ort::Value::CreateTensor<int64_t>(memory, prompt.data(), prompt.size(), prompt_shape, 2),
        Ort::Value::CreateTensor<float>(memory, features.data(), features.size(), feature_shape, 3),
        Ort::Value::CreateTensor<float>(memory, speaker.data(), speaker.size(), speaker_shape, 2),
        Ort::Value::CreateTensor<int64_t>(memory, &chunk_seed, 1, nullptr, 0),
    };
    constexpr const char* inputs[] = {
        "tokens", "prompt_tokens", "prompt_features", "speaker_embedding", "request_seed",
    };
    constexpr const char* outputs[] = {"waveform"};
    auto result = p->session.Run(Ort::RunOptions{nullptr}, inputs, values.data(), values.size(), outputs, 1);
    const auto size = result.front().GetTensorTypeAndShapeInfo().GetElementCount();
    const auto* samples = result.front().GetTensorData<float>();
    return {samples, samples + size};
}
}  // namespace kitten
