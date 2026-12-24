#pragma once

// ggml looks for its backend modules next to the program and in the current folder. A package keeps them next to
// libmultimodal, which another program may link (docs/library.md), so look there first.
#include <ggml-backend.h>

#include <mutex>
#ifndef _WIN32
#include <dlfcn.h>

#include <filesystem>
#endif

namespace vc {

inline void load_ggml_backends() {
  static std::once_flag once;
  std::call_once(once, [] {
#ifndef _WIN32
    Dl_info library{};
    if (dladdr(&once, &library) != 0 && library.dli_fname)
      ggml_backend_load_all_from_path(std::filesystem::path(library.dli_fname).parent_path().c_str());
#endif
    if (ggml_backend_reg_count() == 0) ggml_backend_load_all();  // a source build keeps them elsewhere
  });
}

}  // namespace vc
