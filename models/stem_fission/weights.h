// The two GGUF files of Stem Fission v1-Small on one ggml backend, under the publisher's state_dict names.
#pragma once

#include <memory>
#include <string>

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

namespace vc::stem_fission {

struct Component {
  std::unique_ptr<ggml_context, decltype(&ggml_free)> tensors{nullptr, ggml_free};
  std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer{nullptr, ggml_backend_buffer_free};
  std::string join;  // the digest of the key join that the two files of one export share
  ggml_tensor* get(const char* name) const { return ggml_get_tensor(tensors.get(), name); }
};

struct Weights {
  Component encoder, separator;  // 294 and 379 tensors
  size_t bytes() const;          // held on the backend
};

// Binds exactly the 673 F32 tensors by name and shape and copies them to `backend`. Throws std::runtime_error on a
// missing, extra, reshaped or other-type tensor, before anything is allocated for that file. It does not hash the
// files: the download that brings them does.
Weights load_weights(ggml_backend_t backend, const std::string& encoder_path, const std::string& separator_path);

}  // namespace vc::stem_fission
