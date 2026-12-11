// models/vieneu/cuda/vn_perth.h: Perth implicit watermark for VieNeu output blocks (VIENEU-21 on the lane).
// The vendor applies resemble-perth 1.0.1 (MIT) to every streamed block on the CPU. Until the native port is in
// (see the original design notes), `available()` is false and the plugin reports marking = none for its output.
#pragma once

#include <string>
#include <vector>

namespace vn {

class Perth {
 public:
  std::string load(const std::string& dir);  // "" when loaded
  bool available() const { return ok_; }
  void apply(std::vector<float>& block, int sample_rate) const;  // in place

 private:
  bool ok_ = false;
};

}  // namespace vn
