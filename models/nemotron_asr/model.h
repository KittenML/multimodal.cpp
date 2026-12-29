// Nemotron 3.5 ASR streaming on ggml: a cache-aware Conformer encoder (24 layers, 80 ms frames), a language prompt
// projector and an RNN-T prediction network with greedy search. Activations are F32; the pack sets the weight type.
#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <array>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace mm_nemotron {

constexpr int kState = 640;  // prediction network and joint width
constexpr int kBlank = 13087;
constexpr int kLeft = 56;    // encoder frames of history each chunk attends to
constexpr int kMaxSymbols = 10;
constexpr int kDefaultPrompt = 101;  // "auto"
constexpr int kFrameMs = 80;

// Encoder frames for a whole stream of mel 10 ms frames: three convolutions of stride 2, each giving n / 2 + 1.
inline int64_t encoder_frames(int64_t mel) {
  for (int i = 0; i < 3; ++i) mel = mel / 2 + 1;
  return mel;
}

// One stream's part of an encoder step.
struct EncoderInput {
  int slot;             // its attention and convolution caches
  int64_t past;         // encoder frames already computed for this stream
  int64_t mel_frames;   // the stream's total mel frames once it has ended, else -1
  const float* mel;     // 128 x (8 * frames + 7) values starting at mel frame 8 * past - 14, zero outside the stream
  int prompt;
};

struct DecoderState {
  std::array<float, 4 * kState> lstm{};  // h0, c0, h1, c1
  std::array<float, kState> g{};         // the prediction network's last output
  int32_t token = kBlank;
  bool update = true;                    // whether token is still to be fed to the network
};

class Model {
 public:
  // Takes ownership of backend. On the CPU the weights are the mapped pack itself. exact_batches: an F16 or BF16 pack
  // takes the kernels of product() in model.cc that give a request the same words in a batch.
  Model(const std::filesystem::path& pack, int threads, ggml_backend_t backend, bool exact_batches);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  bool gpu() const { return gpu_; }
  // Whether the device has `mib` MiB free; by default, what a full batch adds to one request.
  bool has_room(size_t mib = 2368) const;
  const std::vector<std::string>& pieces() const { return pieces_; }
  bool special(int token) const { return special_.at(token); }
  const std::map<std::string, int>& languages() const { return languages_; }

  int acquire_slot();
  void release_slot(int slot) { free_slots_.push_back(slot); }

  // Runs chunks chunks of chunk encoder frames for every stream, writing kState * chunk * chunks * streams floats.
  // A stream that has not ended must have all those frames; an ended one may have fewer.
  void encode(std::span<const EncoderInput> streams, int chunk, int chunks, float* out);

  // Feeds each state's pending token to the prediction network, then scores window encoder frames per stream.
  // frames holds kState * window * streams floats; ids gets window * streams token ids.
  void decode(std::span<DecoderState* const> states, const float* frames, int window, int32_t* ids);

 private:
  struct Layer;
  struct Weights;
  struct Mapping;
  struct Encoder;
  struct Decoder;
  struct Buffer {
    ggml_context* context = nullptr;
    ggml_backend_buffer_t buffer = nullptr;
    ~Buffer();
  };

  void load_tables(int chunk);
  void grow_slots(int capacity);
  void build_encoder(int streams, int chunk, int chunks);
  void build_decoder(int streams, int window);
  void allocate(ggml_gallocr_t& alloc, ggml_cgraph* graph);

  ggml_backend_t backend_ = nullptr;
  bool gpu_ = false, exact_ = false;  // exact_: Q8_0 on CUDA, and F16 and BF16 there with exact_batches, see product()
  bool f16_activations_ = false;      // an F16 pack on the CPU, see allow_f16_activations() in model.cc
  bool sums16_ = false;               // exact_batches, a 16-bit pack on a GeForce GPU, see product() in model.cc
  bool sums32_ = false;               // exact_batches, a 16-bit pack on ROCm, see product() in model.cc
  bool in_place_ = false;             // attention windows are views, not copies: see build_encoder
  ggml_backend_buffer_t weights_buffer_ = nullptr;
  ggml_context* weights_context_ = nullptr;
  std::unique_ptr<Mapping> mapping_;
  std::unique_ptr<Weights> w_;

  std::vector<std::string> pieces_;
  std::vector<bool> special_;
  std::map<std::string, int> languages_;
  std::vector<float> prompt_bias_;  // 2048 per prompt id: the projector's constant term for that language

  Buffer derived_;
  std::map<int, std::unique_ptr<Buffer>> tables_;                       // per chunk size
  std::map<int, std::vector<ggml_tensor*>> positions_;                  // per chunk size, one per layer
  std::unique_ptr<Buffer> caches_;
  std::vector<std::array<ggml_tensor*, 3>> cache_;                      // per layer: keys, values, convolution
  int capacity_ = 0, slots_ = 0;
  std::vector<int> free_slots_;

  ggml_gallocr_t encoder_alloc_ = nullptr, decoder_alloc_ = nullptr;
  std::vector<uint8_t> encoder_memory_;  // every encoder graph is built here, see build_encoder
  std::unique_ptr<Encoder> encoder_;
  std::unique_ptr<Decoder> decoder_;
};

}  // namespace mm_nemotron
