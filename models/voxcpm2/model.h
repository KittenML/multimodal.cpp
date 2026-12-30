// VoxCPM2 (openbmb, Apache-2.0) on the shared ggml: GGUF loading, the text-semantic and residual language models, the
// local encoder, the local diffusion transformer (flow matching), the causal audio VAE and the tokenizer. The math
// follows the publisher's PyTorch code (OpenBMB/VoxCPM, voxcpm2.py); tools/convert_voxcpm2_gguf.py writes the files.
#pragma once

#include <ggml-backend.h>
#include <ggml.h>
#include <gguf.h>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../cohere_asr/pack_file.h"

namespace mm_voxcpm2 {

constexpr int kHidden = 2048;  // the two language models
constexpr int kSmall = 1024;   // local encoder and local DiT
constexpr int kHeads = 16, kKvHeads = 2, kHeadDim = 128;
constexpr int kBaseLayers = 28, kResidualLayers = 8, kSmallLayers = 12;
constexpr int kLatent = 64, kPatch = 4;
constexpr int kPatchValues = kLatent * kPatch;  // one patch: [64 latents, 4 frames]
constexpr int kSampleRate = 48000, kEncodeRate = 16000;
constexpr int kPatchSamples = 7680;        // 48 kHz samples decoded from one patch (160 ms)
constexpr int kEncodePatchSamples = 2560;  // 16 kHz samples encoded into one patch
constexpr int kAudioStart = 101, kRefStart = 103, kRefEnd = 104;

// One GGUF file with its tensors on one backend.
class Pack {
 public:
  Pack(const std::filesystem::path& path, const char* arch, ggml_backend_t backend);
  ~Pack();
  Pack(const Pack&) = delete;
  Pack& operator=(const Pack&) = delete;
  ggml_tensor* at(const std::string& name) const;  // throws when missing
  ggml_tensor* find(const std::string& name) const { return ggml_get_tensor(ctx_, name.c_str()); }
  std::vector<float> f32(const std::string& name) const;
  std::vector<std::string> strings(const char* key) const;  // empty when the key is absent
  std::vector<int32_t> ints(const char* key) const;

 private:
  std::unique_ptr<mm_cohere_asr::PackFile> file_;
  gguf_context* gguf_ = nullptr;
  ggml_context* ctx_ = nullptr;
  ggml_backend_buffer_t buffer_ = nullptr;
};

// Builds a graph, allocates it, feeds its inputs, runs it and reads its outputs. Reuses its allocator across calls.
// shortcut: the same helper as models/zonos3 (not merged yet); share one when both are in.
class Graph {
 public:
  explicit Graph(ggml_backend_t backend);
  ~Graph();
  Graph(const Graph&) = delete;
  Graph& operator=(const Graph&) = delete;

  ggml_context* begin();  // a fresh context for the next graph
  // An input tensor filled from data, which must stay valid and in place until the last compute.
  ggml_tensor* input(ggml_type type, std::initializer_list<int64_t> shape, const void* data);
  void output(ggml_tensor* tensor, std::vector<float>* into);
  void keep(ggml_tensor* tensor);  // a node to run that no output depends on
  void build();
  void compute();  // uploads the inputs, runs and reads the outputs; a built graph can be computed again
  void run() {
    build();
    compute();
  }

 private:
  ggml_backend_t backend_;
  ggml_gallocr_t allocator_ = nullptr;
  ggml_context* ctx_ = nullptr;
  ggml_cgraph* graph_ = nullptr;
  std::unique_ptr<uint8_t[]> memory_;  // kept, so a rebuilt graph has its tensors at the same addresses
  std::vector<std::pair<ggml_tensor*, const void*>> inputs_;
  std::vector<std::pair<ggml_tensor*, std::vector<float>*>> outputs_;
  std::vector<ggml_tensor*> kept_;
};

// Persistent tensors (decoding state) in one buffer of the backend, zero filled.
class State {
 public:
  explicit State(ggml_backend_t backend);
  ~State();
  ggml_tensor* add(ggml_type type, int64_t n0, int64_t n1 = 1, int64_t n2 = 1, int64_t n3 = 1);
  void allocate();

 private:
  ggml_backend_t backend_;
  ggml_context* ctx_;
  ggml_backend_buffer_t buffer_ = nullptr;
};

// ------------------------------------------------------------------------------------------------- language side

// A run of the prompt: text ids, or audio patches (kPatchValues floats each, latent then frame).
struct Segment {
  std::vector<int32_t> ids;
  std::vector<float> patches;
  int length() const { return static_cast<int>(ids.size() + patches.size() / kPatchValues); }
};

// The flow-matching schedule of one request: the (t, dt) of every Euler step that runs the DiT.
struct Schedule {
  std::vector<float> t, dt;
};
Schedule make_schedule(int steps);

// What the next patch of one stream is made from.
struct Head {
  std::vector<float> lm, residual;  // the two language models' last hidden states
  std::vector<float> patch;         // the previous patch (the DiT's condition)
};

// One stream's input to a step, and what the step returns.
struct StepStream {
  Head head;                       // read, then replaced by the next head
  std::vector<float> noise;        // [kPatchValues], latent then frame like a patch
  const Schedule* schedule = nullptr;
  float cfg = 2.0f;
  std::vector<float> patch;        // the new latent patch
  bool stop = false;               // the stop predictor on the head the patch was made from
};

// The base and residual language models, the local encoder and the DiT, with a KV cache for up to `slots` streams that
// grows as streams and contexts appear. Streams that decode occupy slots [0, n), so one graph steps them as a batch;
// `move` keeps that range dense when one ends.
class Model {
 public:
  Model(const Pack& pack, ggml_backend_t backend, int slots, int context, ggml_type kv_type);
  ~Model();

  int context() const { return context_; }
  // Runs a prompt into `slot`, which will hold at most `rows` positions, and returns the head of its first patch.
  // False when `stop` said so between two chunks.
  bool prefill(int slot, const std::vector<Segment>& prompt, int rows, Head& head, const std::function<bool()>& stop);
  // Makes the next patch of slots [0, streams.size()) and advances both language models over it.
  void step(std::span<StepStream*> streams);
  // Back to the end of the prompt, to generate again.
  void rewind(int slot, int length);
  int length(int slot) const { return position_[static_cast<size_t>(slot)]; }
  void move(int from, int to);

 private:
  struct Layer;
  struct Cache;
  void reserve(int streams, int rows);
  ggml_tensor* linear(ggml_context* c, const char* name, ggml_tensor* x) const;
  ggml_tensor* block(ggml_context* c, const Layer& layer, ggml_tensor* x, ggml_tensor* positions) const;
  ggml_tensor* encode_patches(ggml_context* c, ggml_tensor* patches, ggml_tensor* positions) const;
  ggml_tensor* decoder(ggml_context* c, const std::vector<Layer>& layers, std::vector<Cache>& caches, ggml_tensor* x,
                       ggml_tensor* positions, ggml_tensor* mask, int first_slot, int streams, int rows, int cached,
                       std::vector<ggml_tensor*>& writes) const;
  ggml_tensor* fsq(ggml_context* c, ggml_tensor* x) const;

  const Pack& pack_;
  ggml_backend_t backend_;
  const int slots_, context_;
  const ggml_type kv_type_;
  int capacity_ = 0, rows_ = 0;  // streams and positions per stream the caches hold now
  std::vector<int> position_;
  std::vector<Layer> base_, residual_, encoder_, dit_;
  std::unique_ptr<State> state_;
  std::vector<Cache> base_cache_, residual_cache_;
  std::unique_ptr<Graph> graph_, step_graph_;
  // the built step graph's shape and input buffers
  struct StepInputs;
  std::unique_ptr<StepInputs> step_;
};

// ------------------------------------------------------------------------------------------------------- audio VAE

class Vae {
 public:
  Vae(const Pack& pack, ggml_backend_t backend, int slots);
  ~Vae();
  // 16 kHz mono whose length is a multiple of kEncodePatchSamples -> patches (kPatchValues floats each).
  std::vector<float> encode(const std::vector<float>& pcm);
  // Decodes `count` patches of each of slots [first, first + streams) in order: patches and audio are
  // [streams][count][values]. The decoder's history of a slot carries on from its previous call.
  void decode(int first, int streams, int count, const std::vector<float>& patches, std::vector<float>& audio);
  void reset(int slot);
  void move(int from, int to);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// ------------------------------------------------------------------------------------------------------- text

// The publisher's text ids: HF's byte-fallback BPE over "▁" + text (spaces as "▁"), no BOS, with multi-character
// Chinese tokens split into single characters.
class Tokenizer {
 public:
  Tokenizer(const std::vector<std::string>& tokens, const std::vector<std::string>& merges,
            const std::vector<int32_t>& added);
  std::vector<int32_t> encode(const std::string& text) const;

 private:
  void bpe(const std::string& text, std::vector<int32_t>& out) const;
  std::vector<std::string> tokens_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<uint64_t, std::pair<int32_t, int32_t>> merges_;  // (left, right) -> (rank, merged id)
  std::vector<std::pair<std::string, int32_t>> added_;
};

}  // namespace mm_voxcpm2
