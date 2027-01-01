#pragma once

#include <filesystem>
#include <memory>
#include <span>

#include "ggml-backend.h"

namespace mm::smart_turn {

struct Result {
  float probability;
  bool complete;
};

class Model {
 public:
  // CPU and an optional accelerator are borrowed and must outlive the model.
  Model(const std::filesystem::path& path, ggml_backend_t cpu, ggml_backend_t accelerator = nullptr, bool cpu_matmul = false);
  ~Model();

  Result predict(std::span<const float> mono_pcm16k);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace mm::smart_turn
