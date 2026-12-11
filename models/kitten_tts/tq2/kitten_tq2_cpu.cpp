#include "kitten_tq2_cpu.h"

#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#ifndef KT2CPU_USE_ORT
#include <ATen/Parallel.h>
#endif

#include "assets.h"
#include "decoder.h"
#include "llama.h"
#include "sampling.h"
#include "text.h"

namespace {
using LanguageModel = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using LanguageContext = std::unique_ptr<llama_context, decltype(&llama_free)>;
thread_local std::string last_error;
std::mutex inference_mutex;
std::once_flag backend_initialized;

struct Cancelled {};

void check_cancel(kt2cpu_cancel cancel, void *data) {
    if (cancel && cancel(data)) throw Cancelled{};
}

kitten::json read_voices(const std::string &path) {
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot open voice conditioning");
    return kitten::json::parse(file);
}

LanguageModel open_language_model(const std::string &path) {
    std::call_once(backend_initialized, [] { ggml_backend_load_all(); llama_backend_init(); });
    auto params = llama_model_default_params();
    params.n_gpu_layers = 0;
    LanguageModel model(llama_model_load_from_file(path.c_str(), params), llama_model_free);
    if (!model) throw std::runtime_error("cannot load the TQ2_1 language model");
    return model;
}

std::vector<int> tokenize(const llama_vocab *vocab, const std::string &text) {
    const int required = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, true);
    if (required >= 0) return {};
    std::vector<int> result(-required);
    const int count = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), false, true);
    if (count < 0) throw std::runtime_error("tokenization failed");
    result.resize(count);
    return result;
}

class Batch {
public:
    explicit Batch(int count, int embedding = 0) : data(llama_batch_init(count, embedding, 1)) {
        data.n_tokens = count;
    }
    ~Batch() { llama_batch_free(data); }
    Batch(const Batch &) = delete;
    Batch &operator=(const Batch &) = delete;

    void position(int index, int position, bool logits) {
        data.pos[index] = position;
        data.n_seq_id[index] = 1;
        data.seq_id[index][0] = 0;
        data.logits[index] = logits;
    }
    llama_batch data;
};
}

struct kt2cpu_model {
    kt2cpu_model(kitten::assets pack, const char *text_data, int threads, int decoder_threads)
        : assets(std::move(pack)), normalizer(text_data), voices(read_voices(assets.voices)),
          voice(assets.config.value("default_voice", "Bruno")), tokens(assets.config.at("token_map")),
          language(open_language_model(assets.model)), decoder(assets.decoder, decoder_threads, 0), threads(threads),
          decoder_threads(decoder_threads) {
        if (!voices.is_object() || !voices.contains(voice)) throw std::runtime_error("default voice is missing");
        if (tokens.base + tokens.count > llama_vocab_n_tokens(llama_model_get_vocab(language.get())))
            throw std::runtime_error("token map exceeds vocabulary");
    }

    std::vector<int> generate(const std::vector<int> &prompt, const std::vector<float> &speaker, int limit,
                              const kitten::sampling &sampling, std::mt19937 &rng, kt2cpu_cancel cancel, void *data) {
        auto params = llama_context_default_params();
        params.n_ctx = prompt.size() + limit;
        params.n_batch = 512;
        params.n_ubatch = 512;
        params.n_threads = threads;
        params.n_threads_batch = threads;
        LanguageContext context(llama_init_from_model(language.get(), params), llama_free);
        if (!context) throw std::runtime_error("cannot initialize speech context");

        {
            Batch batch(1, speaker.size());
            std::copy(speaker.begin(), speaker.end(), batch.data.embd);
            batch.position(0, 0, false);
            if (llama_decode(context.get(), batch.data)) throw std::runtime_error("speaker prefill failed");
        }
        for (size_t offset = 1; offset < prompt.size();) {
            check_cancel(cancel, data);
            const int count = std::min(size_t(512), prompt.size() - offset);
            Batch batch(count);
            for (int i = 0; i < count; ++i) {
                batch.data.token[i] = prompt[offset + i];
                batch.position(i, offset + i, offset + i + 1 == prompt.size());
            }
            if (llama_decode(context.get(), batch.data)) throw std::runtime_error("prompt prefill failed");
            offset += count;
        }

        auto history = prompt;
        std::vector<int> audio;
        const int vocab_size = llama_vocab_n_tokens(llama_model_get_vocab(language.get()));
        Batch step(1);
        for (int i = 0; i < limit; ++i) {
            check_cancel(cancel, data);
            const float *logits = llama_get_logits_ith(context.get(), -1);
            if (!logits) throw std::runtime_error("speech model returned no logits");
            std::vector<float> scores(logits, logits + vocab_size);
            kitten::process(scores, history, prompt.size(), tokens, sampling);
            const int token = kitten::sample(scores, rng, false);
            history.push_back(token);
            if (token == tokens.speech_end || token == tokens.stop) break;
            if (token >= tokens.base && token < tokens.base + tokens.count) audio.push_back(token - tokens.base);
            if (i + 1 < limit) {
                step.data.token[0] = token;
                step.position(0, history.size() - 1, true);
                if (llama_decode(context.get(), step.data)) throw std::runtime_error("speech generation failed");
            }
        }
        return audio;
    }

    std::vector<float> speak(const std::string &text, const char *requested_voice, int32_t seed,
                            kt2cpu_cancel cancel, void *data) {
#ifndef KT2CPU_USE_ORT
        // A later model load can change Torch's process-wide intra-op setting.
        if (at::get_num_threads() != decoder_threads) at::set_num_threads(decoder_threads);
#endif
        const auto &conditioning = voices.at(requested_voice && *requested_voice ? requested_voice : voice.c_str());
        const auto &config = assets.config;
        const auto generation = config.value("generation", kitten::json::object());
        auto spoken = kitten::normalize(text, normalizer);
        const auto chunks = kitten::split(spoken, generation.value("chunk_chars", 380),
                                          generation.value("chunk_min_chars", 130));
        if (chunks.empty()) throw std::runtime_error("no text to speak");

        const auto &preset = config.at("decode_presets").at(config.value("default_preset", "stable"));
        kitten::sampling sampling;
        sampling.temperature = preset.at("temperature");
        sampling.top_k = preset.at("top_k");
        sampling.top_p = preset.at("top_p");
        sampling.min_p = preset.value("min_p", 0.f);
        sampling.window = generation.value("repetition_window", 0);
        const auto *vocab = llama_model_get_vocab(language.get());
        const auto speaker = conditioning.at("speaker").get<std::vector<float>>();
        if (speaker.size() != size_t(llama_model_n_embd(language.get())))
            throw std::runtime_error("speaker projection dimension mismatch");
        const auto ref_text = tokenize(vocab, conditioning.at("transcript"));
        const auto ref_audio = conditioning.at("reference_tokens").get<std::vector<int>>();
        std::vector<int> emotion;
        if (kitten::has_expression(text) && generation.contains("emotion_control"))
            emotion = tokenize(vocab, generation.at("emotion_control"));

        std::mt19937 rng(seed);
        decoder.seed(seed);
        const auto reference = conditioning.dump();
        std::vector<std::vector<float>> waves;
        for (const auto &chunk : chunks) {
            check_cancel(cancel, data);
            const auto prompt = kitten::prompt(tokens, tokenize(vocab, chunk), ref_text, ref_audio, emotion,
                                               generation.value("use_reference_prompt", true));
            const int limit = chunks.size() == 1 ? 1000 :
                std::clamp(int(kitten::characters(chunk) / 20.0 * 25 * 1.8), 200, 1000);
            const auto speech = generate(prompt, speaker, limit, sampling, rng, cancel, data);
            check_cancel(cancel, data);
            waves.push_back(decoder.decode(speech, reference));
        }
        return kitten::join(waves, 0.16f);
    }

    kitten::assets assets;
    kitten_text_processing::Normalizer normalizer;
    kitten::json voices;
    std::string voice;
    kitten::token_map tokens;
    LanguageModel language;
    kitten::decoder decoder;
    int threads;
    int decoder_threads;
};

unsigned kt2cpu_abi_version() { return KT2CPU_ABI_VERSION; }

const char *kt2cpu_last_error() { return last_error.c_str(); }

int kt2cpu_open(const char *assets, const char *text_data, const char *decoder, int threads, int decoder_threads,
               kt2cpu_model **model) try {
    if (!assets || !text_data || !model || threads < 1 || decoder_threads < 1)
        throw std::invalid_argument("expected local assets, text data and positive thread counts");
    *model = nullptr;
    std::lock_guard lock(inference_mutex);
    std::map<std::string, std::string> options{{"--assets", assets}};
    if (decoder && *decoder) options.emplace("--decoder", decoder);
    *model = new kt2cpu_model(kitten::resolve_assets(options), text_data, threads, decoder_threads);
    return 0;
} catch (const std::exception &error) {
    last_error = error.what();
    return -1;
}

void kt2cpu_close(kt2cpu_model *model) { delete model; }

const char *kt2cpu_default_voice(const kt2cpu_model *model) { return model->voice.c_str(); }

size_t kt2cpu_voice_count(const kt2cpu_model *model) { return model->voices.size(); }

const char *kt2cpu_voice_name(const kt2cpu_model *model, size_t index) {
    if (index >= model->voices.size()) return nullptr;
    auto entry = model->voices.cbegin();
    std::advance(entry, index);
    return entry.key().c_str();
}

int kt2cpu_speak(kt2cpu_model *model, const char *text, const char *voice, int32_t seed,
                kt2cpu_cancel cancel, void *data, kt2cpu_audio *output) try {
    if (!model || !text || !*text || !output) throw std::invalid_argument("expected a model, text, and audio output");
    *output = {};
    std::lock_guard lock(inference_mutex);
    check_cancel(cancel, data);
    const auto waveform = model->speak(text, voice, seed, cancel, data);
    check_cancel(cancel, data);
    if (waveform.empty()) throw std::runtime_error("decoder returned no audio");
    auto *samples = static_cast<float *>(std::malloc(waveform.size() * sizeof(float)));
    if (!samples) throw std::bad_alloc();
    std::copy(waveform.begin(), waveform.end(), samples);
    *output = {samples, waveform.size()};
    return 0;
} catch (const Cancelled &) {
    return -2;
} catch (const std::exception &error) {
    last_error = error.what();
    return -1;
}

void kt2cpu_audio_free(kt2cpu_audio *output) {
    if (output) {
        std::free(output->samples);
        *output = {};
    }
}
