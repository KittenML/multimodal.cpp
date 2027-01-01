// WeSpeaker ResNet34-LM on ggml: an F32 ResNet over log-mel frames, mean and deviation over time, one linear layer.
// Batch normalisation is folded into the convolutions at load.
#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <filesystem>
#include <memory>
#include <vector>

namespace mm_wespeaker {

constexpr int kEmbedding = 256;
constexpr int kChannels = 256 * 10;  // of a frame before pooling
constexpr int kMaxSeconds = 600;  // the activations of one recording this long take about 2.2 GB on the CPU
constexpr int kMinFrames = 9;  // below this one frame is left after striding, and its deviation is undefined

// Whether the network can run on a ggml backend. A virtual Mac's Metal device has no SIMD-group reductions, so no MEAN
// for the pooling, and ggml aborts on the graph.
bool supports(ggml_backend_t backend);

class Model {
 public:
  // Takes ownership of backend, which is null on a CPU the project's own kernels run on (x86-64 with AVX2). A backend
  // without supports() is freed and those kernels run instead. threads is the number of callers expected at once; a lone
  // caller's kernels use one thread fewer (see the pool).
  // architecture is the pack's general.architecture: another model that carries this network names its own.
  Model(const std::filesystem::path& pack, ggml_backend_t backend, int threads,
        const char* architecture = "wespeaker_resnet");
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  // The front end of a recording (fbank.h). Thread safe.
  std::vector<float> features(const std::vector<float>& pcm, bool subtract_mean = true);

  // feats holds frames x kMels values, row major. Thread safe without a backend; with one, call from one thread.
  // With a backend, count recordings of the same length can follow one another in feats and run as one graph; the
  // result then holds their embeddings in order.
  std::vector<float> embed(const std::vector<float>& feats, int count = 1);
  bool batches() const;

  // The two halves of embed() for a caller that pools the frames itself, as pyannote does with a mask per speaker.
  // frames() takes what embed() takes and returns count x kChannels x *length values: for each recording the 2560
  // channels (256 channels x 10 mel rows, the order the embedding layer reads) each over *length frames. project()
  // applies the embedding layer to count rows of 2 x kChannels statistics. Threading is embed()'s.
  std::vector<float> frames(const std::vector<float>& feats, int count, int* length);
  std::vector<float> project(const std::vector<float>& statistics, int count);

 private:
  struct Net;

  std::unique_ptr<Net> net_;
};

}  // namespace mm_wespeaker
