// ZONOS3-Mini (Zyphra, Apache-2.0) on the shared ggml: GGUF loading, the backbone, the codec decoder, the speaker
// encoder and the text tokenizer. The math follows the publisher's PyTorch reference (zonos3.reference.lm,
// zonos3.codec, zonos3.tts); tools/convert_zonos3_gguf.py writes the three GGUF files read here.
#pragma once

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "../cohere_asr/pack_file.h"

namespace mm_zonos3 {

constexpr int kCodebooks = 10;
constexpr int kColumns = kCodebooks + 1;  // ten audio columns and the text column of one prompt row
constexpr int kCodes = 4096;
constexpr int kEoa = 4096;
constexpr int kAudioPad = 4097;
constexpr int kVocab = 4098;  // logits per codebook
constexpr int kDim = 1024;
constexpr int kLayers = 11;
constexpr int kTextPad = 8196;
constexpr int kSpeakerDim = 192;
constexpr int kSampleRate = 44100;
constexpr int kSamplesPerFrame = 2940;  // 15 code frames per second
constexpr int kSilence[kCodebooks] = {1918, 746, 3544, 234, 1267, 2914, 3944, 2849, 326, 1337};

// One GGUF file with its tensors on one backend.
class Pack {
 public:
  Pack(const std::filesystem::path& path, const char* arch, ggml_backend_t backend);
  ~Pack();
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;
  ggml_tensor* at(const std::string& name) const;  // throws when missing
  ggml_tensor* find(const std::string& name) const { return ggml_get_tensor(ctx_, name.c_str()); }
  std::vector<float> f32(const std::string& name) const;  // a host copy in F32
  std::vector<std::string> strings(const char* key) const;  // empty when the key is absent

 private:
  std::unique_ptr<mm_cohere_asr::PackFile> file_;
  gguf_context* gguf_ = nullptr;
  ggml_context* ctx_ = nullptr;
  ggml_backend_buffer_t buffer_ = nullptr;
};

// Builds a graph, allocates it, feeds its inputs, runs it and reads its outputs. Reuses its allocator across calls.
class Graph {
 public:
  explicit Graph(ggml_backend_t backend);
  ~Graph();
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  ggml_context* begin();  // a fresh context for the next graph
  // An input tensor filled from data (which must live until run returns).
  ggml_tensor* input(ggml_type type, std::initializer_list<int64_t> shape, const void* data);
  void output(ggml_tensor* tensor, std::vector<float>* into);  // read after the run
  void keep(ggml_tensor* tensor);                              // a node to run that no output depends on
  void run();    // build, then compute
  void build();  // expand and allocate the graph
  // Uploads the inputs from their buffers, computes and reads the outputs; a built graph can be computed again.
  // `meanwhile` runs on the host between the launch and the wait (on the CPU backend: after the compute).
  void compute(const std::function<void()>& meanwhile = {});

 private:
  ggml_backend_t backend_;
  ggml_gallocr_t allocator_ = nullptr;
  ggml_context* ctx_ = nullptr;
  ggml_cgraph* graph_ = nullptr;
  // The context's memory is kept, so a graph built again has its tensors at the same addresses: ggml-cuda replays a
  // captured CUDA graph only when nothing in the graph, tensor headers included, has changed.
  std::unique_ptr<uint8_t[]> memory_;
  std::vector<std::pair<ggml_tensor*, const void*>> inputs_;
  std::vector<std::pair<ggml_tensor*, std::vector<float>*>> outputs_;
  std::vector<ggml_tensor*> kept_;
};

// Persistent F32 tensors (decoding state) in one buffer of the backend, zero filled.
class State {
 public:
  explicit State(ggml_backend_t backend);
  ~State();
  ggml_tensor* add(int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1);
  void allocate();
  ggml_context* context() const { return ctx_; }

 private:
  ggml_backend_t backend_;
  ggml_context* ctx_;
  ggml_backend_buffer_t buffer_ = nullptr;
};

// ---------------------------------------------------------------------------------------------------- backbone

// A prompt: [speaker row][three condition rows][text rows][silence prefill rows].
struct Prompt {
  std::vector<float> speaker;                             // 192 values, or empty for none
  std::array<int32_t, 3> buckets{10, 10, 30};             // loudness, fmax, speaking rate; n = unknown
  std::vector<std::array<int32_t, kColumns>> rows;        // the text and silence rows
  int length() const { return static_cast<int>(rows.size()) + 3 + (speaker.empty() ? 0 : 1); }
};

// The backbone with decoding state for up to `slots` streams, allocated as they appear. Streams that decode occupy
// slots [0, n), so one graph steps them all as one batch; `move` keeps that range dense when a stream ends.
class Backbone {
 public:
  Backbone(const Pack& pack, ggml_backend_t backend, int slots, int context);
  ~Backbone();

  int context() const { return context_; }
  int length(int slot) const { return position_[static_cast<size_t>(slot)]; }
  // Runs a whole prompt into `slot` and returns the last row's logits [kCodebooks * kVocab]. A long prompt is run in
  // chunks; false when `stop` said so between two of them.
  bool prefill(int slot, const Prompt& prompt, std::vector<float>& logits, const std::function<bool()>& stop = {});
  // One row per slot [0, rows.size()); logits gets [rows.size() * kCodebooks * kVocab]. `meanwhile` as in
  // Graph::compute. The graph is built once per batch width and KV span.
  void step(std::span<const std::array<int32_t, kColumns>> rows, std::vector<float>& logits,
            const std::function<void()>& meanwhile = {});
  void move(int from, int to);

 private:
  struct Layer;
  struct Call;
  ggml_tensor* forward(Call& call, ggml_tensor* x);
  ggml_tensor* gdn(Call& call, int layer, ggml_tensor* x);
  ggml_tensor* attention(Call& call, int layer, ggml_tensor* x);
  ggml_tensor* feed_forward(Call& call, int layer, ggml_tensor* x);
  void output(Call& call, ggml_tensor* hidden, std::vector<float>& logits);
  void reserve(int streams);

  const Pack& pack_;
  ggml_backend_t backend_;
  int slots_, context_, capacity_ = 0;  // streams the state holds now
  std::vector<int> position_;
  std::unique_ptr<State> state_;
  std::unique_ptr<Graph> graph_, step_graph_;  // prefill and move; the decode step
  std::unique_ptr<Call> step_call_;             // the built step graph's inputs, rewritten in place
  std::vector<int32_t> step_ids_;
  std::vector<float> step_logits_;
  std::vector<Layer> layers_;
};

// ---------------------------------------------------------------------------------------------------- codec

// The codec decoder's state for one stream (conv histories, attention caches, the iSTFT and resampler tails).
struct CodecStream;

class Codec {
 public:
  Codec(const Pack& pack, ggml_backend_t backend);
  ~Codec();
  std::shared_ptr<CodecStream> open();
  // Decodes the next code frames (-1 leaves that codebook out) and appends the 44.1 kHz samples that are final;
  // `flush` appends the rest. After F frames and a flush exactly 2940 * F samples have been produced.
  void decode(CodecStream& stream, std::span<const std::array<int32_t, kCodebooks>> frames, std::vector<float>& out);
  // `decode` in its two halves: `analyze` is the network (device), `render` the inverse STFTs, mixer and resampler
  // (host) over everything analyzed and not yet rendered.
  void analyze(CodecStream& stream, std::span<const std::array<int32_t, kCodebooks>> frames);
  void render(CodecStream& stream, std::vector<float>& out);
  void flush(CodecStream& stream, std::vector<float>& out);

 private:
  friend struct CodecStream;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ---------------------------------------------------------------------------------------------------- speaker

// MECT-B2: 16 kHz mono in [-1, 1] (at least 25 ms; the first 60 s are used) -> a 192-value speaker embedding.
std::vector<float> speaker_embedding(const Pack& pack, ggml_backend_t backend, const std::vector<float>& pcm16k);

// ---------------------------------------------------------------------------------------------------- text

// SuperBPE-8192: HF's Split + ByteLevel pre-tokenizer and BPE merges. ids are the model's text ids (BPE id + 4)
// between BOS 2 and EOS 3.
class Tokenizer {
 public:
  Tokenizer(const std::vector<std::string>& tokens, const std::vector<std::string>& merges);
  std::vector<int32_t> encode(const std::string& text) const;

 private:
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<std::string, int32_t> ranks_;
};

}  // namespace mm_zonos3
