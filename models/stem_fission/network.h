// The Stem Fission v1-Small network on the shared ggml: the audio encoder and the separator of
// facebookresearch/stem-fission 68b464ec (encoder.py, separator.py). One chunk in, four stems out.
#pragma once

#include <memory>
#include <vector>

#include "ggml-backend.h"
#include "weights.h"

namespace vc::stem_fission {

struct NetworkTimes {
  double front_ms = 0, network_ms = 0, inverse_ms = 0;
};

class Network {
 public:
  Network(const Weights& weights, ggml_backend_t backend);
  ~Network();
  // Planar stereo [2][length] at 44.1 kHz in (at most one chunk), planar [4][2][length] out in kHeadStems order.
  std::vector<float> separate(const std::vector<float>& chunk);
  NetworkTimes times;  // summed over the calls

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vc::stem_fission
