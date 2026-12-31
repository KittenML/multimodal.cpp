// model.h - Multimodal.cpp Mithi v1 Flash model stages (CPU, fp32 arithmetic = X tier). Internal to the engine.
//
// Every stage is reentrant: the weights are loaded once (Model::load) and are read-only afterwards; all scratch is
// per call. Stage order per piece (mithi_tts/tts.py:66-102, the publisher reference):
//   1. IndicBERT (ALBERT, 12 shared layers)  -> word vectors (mean of SentencePiece states)   indic_encoder.py:46-58
//   2. writer.read: embeddings + depthwise k7 position conv + 4 pre-norm encoder layers        prosody.py:98-103
//   3. writer decode: KV-cached 4-layer decoder + 13 depth heads; torch's CPU sampler replayed exactly
//   4. decode(): codes -> durations, F0, energy (double, numpy.interp semantics)               prosody.py:26-56
//   5. Kokoro text encoder: embedding, 3 x (conv k5 + LayerNorm + LeakyReLU 0.2), BiLSTM; frame gather
//   6. SineGen + torch.stft (torch CPU op order, RNG continued from the writer)
//   7. decoder blocks + generator + iSTFT: tts08 CPU interpreter graph (tools/export_mithi_decoder.py)
// Stages 1-6 are ported from the phone lane (models/mithi/phone/src/mithi_e2e.cpp, codes identical to the reference
// 12/12 + 40/40 + 8/8 Hindi), stage 3 from the CPU lane's native/writer.cpp (codes identical 300/300).
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

class InferenceModel;

namespace mithi {

// torch's CPU generator (mt19937) with the transforms the reference's ops use.
struct TorchCPURng {
    std::mt19937 mt;
    explicit TorchCPURng(uint64_t seed) : mt((uint32_t)(seed & 0xffffffffu)) {}
    uint32_t random() { return mt(); }
    uint64_t random64() { uint64_t hi = mt(), lo = mt(); return (hi << 32) | lo; }
    float exponential();  // at::exponential (CPU): 53-bit double uniform, -log1p(-u)
    float uniform_f() { return (float)(random() & ((1u << 24) - 1)) * (1.0f / 16777216.0f); }
};

// Front-end products of one piece (frontend helper; see frontend/mithi_fe_helper.py).
struct Piece {
    std::vector<int> ids, tok_word, sp_ids, sp_owner;
    int has_words = 0, n_words = 0, n_ps = 0;
};

struct Settings {
    float writer_temp = 0.7f, top_p = 1.0f, voicing_temp = 0.0f;
    int edge_max = 2;
    double pitch_shift = 0.6;
    int max_phonemes = 400;
    double gap_s = 0.15;
    uint64_t seed = 0;
    bool pin = true;   // hold each thread of the request's team on one of its CPUs
};

struct PieceTiming { double bert = 0, read = 0, writer = 0, textenc = 0, source = 0, decoder = 0; int n_dec = 0; };

struct PieceTrace {   // optional parity outputs
    std::vector<int> dec_ids;
    std::vector<std::array<int, 12>> codes;
};

// Pins the calling thread's OpenMP team: omp_set_num_threads(cpus.size()), team thread t -> cpus[t]. Every parallel
// region of a request then uses exactly this team size, so libgomp reuses these pinned pool threads.
// pin = false sizes the team only and leaves the placing to the system.
void bind_team(const std::vector<int>& cpus, bool pin);

struct Cancelled {};   // thrown by Model::synth_piece when its cancel flag is set

class Model {
 public:
    // pack_dir: manifest.json, mithi_small.msw, mithi_decoder_fp32_arch.json, mithi_decoder_fp32.bin
    static std::unique_ptr<Model> load(const std::string& pack_dir, const std::string& weights, std::string* err);
    ~Model();

    // One piece -> float audio at 24 kHz (unclipped), as Mithi.synth_sentence(). `threads` = this request's team
    // size (the caller has set omp_set_num_threads and pinned the team). dec: this thread's decoder instance.
    // cpus: this request's claimed logical CPUs; the calling thread's OpenMP team is (re)pinned one thread per CPU.
    // cancel (optional): checked between stages; when set, synth_piece throws Cancelled (the decoder forward itself is
    // not interruptible: at most one decoder pass runs after a cancel).
    std::vector<float> synth_piece(const Piece& p, int spk, int lang, int voice_idx, const Settings& s, uint64_t seed,
                                   const std::vector<int>& cpus, InferenceModel& dec, PieceTiming* tm,
                                   PieceTrace* trace, const std::atomic<bool>* cancel = nullptr) const;

    std::unique_ptr<InferenceModel> new_decoder() const;   // one per concurrent request slot

    const std::vector<std::string>& voices() const { return voices_; }
    const std::vector<std::string>& languages() const { return langs_; }
    const std::vector<std::string>& writer_langs() const { return writer_langs_; }
    const Settings& defaults() const { return defaults_; }
    const std::string& manifest_json() const { return manifest_; }
    int voice_index(const std::string& v) const;
    int writer_lang_index(const std::string& l) const;
    bool has_language(const std::string& l) const;
    size_t weight_bytes() const { return weight_bytes_; }

    struct Impl;
 private:
    Model() = default;
    std::unique_ptr<Impl> impl_;
    std::vector<std::string> voices_, langs_, writer_langs_;
    Settings defaults_;
    std::string manifest_, pack_dir_;
    size_t weight_bytes_ = 0;
};

}  // namespace mithi
