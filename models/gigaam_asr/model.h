// GigaAM speech recognition: an encoder, a Conformer or a Zapformer, that gives a frame every 40 ms, with one or two heads
// that write them down, each a transducer or a CTC layer, and the publisher's small Conformer that finds speech in long
// recordings. The pack sets the weight type. GPUs run the encoders as ggml graphs, and so do CPUs that cpu_kernels.h has no
// kernels for.
#pragma once

#include "cpu_encoder.h"
#include "encoder.h"
#include "frontend.h"
#include "graphs.h"
#include "pack.h"
#include "search.h"
#include "team.h"

#include <ggml-alloc.h>
#include <ggml-backend.h>

#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace mm_gigaam {

// How a head writes: the pieces of its classes, of which the blank is the one after the last.
struct Writer {
  std::string name;
  std::vector<std::string> pieces;
};

class Model {
 public:
  // device: gives a GPU, which this takes ownership of, and may still be at it. Not valid: the encoders run on the CPU's own
  // kernels, which have to exist. blas: see Weights.
  Model(const std::string& name, const std::filesystem::path& pack, int threads, std::future<ggml_backend_t> device, bool blas);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  bool gpu() const { return weights_ != nullptr; }
  bool transducer() const { return !searches_.empty(); }
  const Frontend& frontend() const { return *frontend_; }
  const Frontend& detector_frontend() const { return *detector_frontend_; }
  const std::vector<Writer>& writers() const { return writers_; }
  bool characters() const { return characters_; }  // the pieces are letters, else SentencePiece's
  const std::vector<std::string>& languages() const { return languages_; }  // that a request can ask for, or empty
  // The embedding of a language, "auto", or a mix such as "ru-en". False: the model does not know it.
  bool language(const std::string& tags, std::vector<float>* embedding) const;

  // What a recording that goes on needs, until it is closed. bad_alloc: no memory for one more.
  void open(Stream* stream) { if (recognizer_) stream->place = recognizer_net().acquire(); }
  void close(Stream* stream) { if (stream->place >= 0) recognizer_net().release(std::exchange(stream->place, -1)); }
  bool live() const { return live_; }  // it was trained to hear chunks

  // The first pass on CUDA or ROCm waits for the driver to load each kernel that it uses, for longer than the pass itself
  // takes. This one, of silence, does that before a recording comes. Elsewhere it does nothing.
  void rehearse();

  // These run the recordings as one batch, padded to the longest one, and return the stride: encoder frame t of
  // recording b is value t + b * stride. A transducer's frame is kState floats, a CTC layer's one label. out: one of each
  // head's, of which only those that `heads` has a bit for are written.
  int encode(std::span<const Features> batch, unsigned heads, std::vector<float>* out);
  int labels(std::span<const Features> batch, unsigned heads, std::vector<int32_t>* out);
  int speech(std::span<const Features> batch, std::vector<float>* probabilities);
  // A transducer head's tokens of what encode() gave.
  void search(size_t head, std::span<const Transducer::Clip> clips);

 private:
  struct Graph;
  template <typename Value>
  int run(CpuEncoder* own, Graph* graph, std::span<const Features> batch, unsigned heads, int values, std::vector<Value>* out);
  void build(Graph& graph, const Layout& layout);
  Net& recognizer_net();
  std::unique_ptr<Transducer> transducer(const Pack& pack, size_t head);

  // The searches of the heads after the first, and a CPU's detector, are loaded from here when a request first needs them.
  const std::filesystem::path path_;

  Team team_;
  ggml_backend_t backend_ = nullptr;
  std::unique_ptr<Weights> weights_;
  std::unique_ptr<Graph> recognizer_, detector_;
  std::unique_ptr<CpuEncoder> cpu_recognizer_, cpu_detector_;
  ggml_gallocr_t alloc_ = nullptr;
  std::unique_ptr<Frontend> frontend_, detector_frontend_;
  std::vector<Writer> writers_;
  std::mutex searches_lock_;
  std::vector<std::unique_ptr<Transducer>> searches_;  // of each head
  bool characters_ = false, live_ = false;
  std::vector<std::string> languages_;
  std::vector<float> language_embedding_;
};

}  // namespace mm_gigaam
