// Minimal stand-in for the one ATen type FlashAttention-2's params struct embeds (dropout RNG state).
// Multimodal.cpp never enables dropout; this keeps FA2 buildable without PyTorch.
#pragma once
#include <cstdint>
namespace at {
struct PhiloxCudaState {
  union Payload { uint64_t val; int64_t* ptr; };
  Payload seed_{};
  Payload offset_{};
  uint32_t offset_intragraph_ = 0;
  bool captured_ = false;
};
}  // namespace at
