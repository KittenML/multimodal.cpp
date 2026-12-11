// libFuzzer target for the request front end: multipart/form-data, WAV decoding, header parameters and
// the /v1/audio/speech body validator. Build with clang: -DMM_FUZZ=ON -DMM_SANITIZE=ON, target mm_fuzz_parsers.
#include <cstdint>
#include <string_view>

#include "host.h"
#include "util.h"

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* d, size_t n) {
  if (n == 0) return 0;
  const std::string_view s(reinterpret_cast<const char*>(d) + 1, n - 1);
  switch (d[0] % 4) {
    case 0: {
      std::vector<vc::Part> parts;
      std::string err;
      vc::parse_multipart("multipart/form-data; boundary=XyZ", s, &parts, &err);
      break;
    }
    case 1: {
      std::vector<float> pcm;
      int rate = 0;
      std::string err;
      vc::decode_wav(s, &pcm, &rate, &err);
      break;
    }
    case 2: {
      auto j = vc::json::parse(s, nullptr, false);
      if (!j.is_discarded()) {
        vc::TtsParams p;
        (void)vc::TtsParams::parse(j, &p, 40000);
      }
      break;
    }
    default:
      (void)vc::header_param(s, "boundary");
      (void)vc::valid_request_id(s);
      break;
  }
  return 0;
}
