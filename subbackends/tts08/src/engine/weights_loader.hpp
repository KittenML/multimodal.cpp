#pragma once
#include <string>
#include <vector>
#include <memory>
#include <functional>
#include "layer.hpp"

struct WeightLoadMemoryStats {
    // Largest tensor payload staged by the loader while reading the W1X1 file.
    // This buffer is temporary, but it can still contribute to peak RSS.
    size_t peak_tensor_bytes = 0;
    // The file was memory-mapped (Linux, Android) rather than read with stdio (Windows, Apple, fallback,
    // KITTEN_WEIGHTS_MMAP=0).
    bool mapped = false;
};

// Reads a W1X1 binary weights file and calls load_weights() on each layer
// in the list, matched by the name tag stored in the binary index.
// Throws std::runtime_error on file or format errors.
void load_weights(const std::string& weights_path,
                  std::vector<std::unique_ptr<ILayer>>& layers,
                  WeightLoadMemoryStats* memory_stats = nullptr,
                  const std::function<void(ILayer*)>& after_layer = {});  // kfp16w: called after each layer loads

// Serves load_weights(path, ...) from `read` instead of a W1X1 file (e.g. tensors derived from a GGUF pack at load
// time). The caller registers and clears it (pass an empty function) around the model load, under its own lock.
// `view` (optional) lends a tensor's bytes in place (valid until the load ends, e.g. from a memory-mapped GGUF), so
// read_f32_tensor copies each tensor once instead of through a staging vector, as for a mapped W1X1 file.
using TensorViewFn = std::function<bool(const std::string&, std::vector<int32_t>&, const uint8_t*&, size_t&)>;
void set_weight_source(const std::string& path, ReadTensorFn read, TensorViewFn view = {});
