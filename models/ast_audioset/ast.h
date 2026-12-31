// AST AudioSet on ggml: a ViT-B over log-mel patches with a 527-class sound-event head. Activations are F32; the pack
// sets the type of the matrices.
#pragma once

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml.h>

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

namespace mm_ast {

class Model {
 public:
  // Takes ownership of backend. On the CPU the weights are the mapped pack itself.
  Model(const std::filesystem::path& pack, int threads, ggml_backend_t backend);
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  const std::vector<std::string>& labels() const { return labels_; }
  float mean() const { return mean_; }
  float std() const { return std_; }

  // patches holds one clip of kPatches * 256 floats (frontend.h). Returns labels().size() logits. One clip per graph:
  // batching gains 0 % on the CPU and about 5 % on a 4090, and each batched clip costs memory. exact_attention computes
  // softmax attention in F32; otherwise ggml's flash attention runs, which keeps keys and values in F16 on CUDA. An
  // Apple CPU always computes the softmax attention, which is much faster there.
  std::vector<float> run(const std::vector<float>& patches, bool exact_attention, bool apple_cpu_sgemm = true);

 private:
  struct Layer;
  struct Weights;
  struct Mapping;

  ggml_backend_t backend_ = nullptr;
  ggml_backend_buffer_t weights_buffer_ = nullptr;
  ggml_context* weights_context_ = nullptr;
  ggml_gallocr_t allocator_ = nullptr;
  bool fp32_attention_ = false;  // exact attention runs as one FP32 CUDA kernel instead of matrix products
#if defined(__APPLE__) && defined(__aarch64__) && TARGET_OS_OSX
  std::unique_ptr<float[]> apple_f16_sgemm_scratch_;
#endif
  std::unique_ptr<Mapping> mapping_;
  std::unique_ptr<Weights> w_;
  std::vector<std::string> labels_;
  float mean_ = 0, std_ = 1;
};

}  // namespace mm_ast
