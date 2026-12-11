// vc/status.h: the C++ status type every core interface returns. No exception crosses a core interface or the C
// ABI; codes are mm_status values (multimodal.h).
#pragma once

#include <cstdint>
#include <string>
#include <utility>

#include "multimodal.h"

namespace vc {

struct Status {
  int32_t code = MM_OK;  // mm_status
  std::string param;     // public error.param ("" = null)
  std::string message;   // public error.message

  bool ok() const { return code == MM_OK; }
  static Status Ok() { return {}; }
  static Status Error(int32_t code, std::string message, std::string param = {}) {
    Status s;
    s.code = code;
    s.message = std::move(message);
    s.param = std::move(param);
    return s;
  }
};

// Fills a mm_error from a Status (err may be NULL). Implemented in core/src/abi/errors.cc.
void fill_error(const Status& s, mm_error* err);

}  // namespace vc
