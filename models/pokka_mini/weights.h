#pragma once

#include "../cohere_asr/pack_file.h"
#include "graph_run.h"

#include <filesystem>
#include <string_view>

namespace mm_pokka {

class Weights {
 public:
  // A nonempty prefix loads a graph's tensors for isolated parity probes.
  Weights(const std::filesystem::path& path, ggml_backend_t backend, std::string_view prefix = {},
          std::string_view preset = {});

  ggml_context* get() const { return context_.get(); }

 private:
  mm_cohere_asr::PackFile pack_;
  ContextPtr context_{nullptr, ggml_free};
  BufferPtr buffer_{nullptr, ggml_backend_buffer_free};
};

}  // namespace mm_pokka
