// vc/tensor.h: VcTensor, the zero-copy hand-off between stages (pointer + dtype + shape + device + stream + event).
// Layout pinned by the static_assert below. Append any new fields.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vc {

enum class DType : uint8_t {
  F32 = 0,
  F16 = 1,
  BF16 = 2,
  I8 = 3,
  U8 = 4,
  I16 = 5,
  I32 = 6,
  I64 = 7,
  Tern2 = 8,  // kt2n packed ternary (2 bits per weight + scales)
  Q8_0 = 9,   // ggml block formats (P tier only)
  Q4_0 = 10,
  F64 = 11,
};

enum class DeviceKind : uint8_t { Cpu = 0, Cuda = 1, Hip = 2 };

inline constexpr int kMaxDims = 6;

struct VcTensor {
  void* data = nullptr;
  int64_t shape[kMaxDims] = {};   // elements per dimension, outermost first
  int64_t stride[kMaxDims] = {};  // in elements; 0 for broadcast dimensions
  uint8_t ndim = 0;
  DType dtype = DType::F32;
  DeviceKind device = DeviceKind::Cpu;
  uint8_t device_index = 0;
  uint32_t flags = 0;             // TensorFlags
  void* stream = nullptr;         // cudaStream_t / hipStream_t that produces it (nullptr = host / default)
  void* ready_event = nullptr;    // cudaEvent_t / hipEvent_t recorded after the producer; nullptr = ready now
};
static_assert(sizeof(VcTensor) == 128, "VcTensor layout is frozen (RFC to change)");

enum TensorFlags : uint32_t {
  kTensorContiguous = 1u << 0,
  kTensorPinnedHost = 1u << 1,  // host memory registered for async copies
  kTensorArenaOwned = 1u << 2,  // lives in the engine arena; never freed by the consumer
};

inline size_t dtype_bits(DType t) {
  switch (t) {
    case DType::F64: case DType::I64: return 64;
    case DType::F32: case DType::I32: return 32;
    case DType::F16: case DType::BF16: case DType::I16: return 16;
    case DType::I8: case DType::U8: return 8;
    case DType::Tern2: return 2;
    case DType::Q8_0: return 8;   // plus block scales (not counted)
    case DType::Q4_0: return 4;
  }
  return 0;
}

inline int64_t numel(const VcTensor& t) {
  int64_t n = 1;
  for (int i = 0; i < t.ndim; ++i) n *= t.shape[i];
  return t.ndim ? n : 0;
}

}  // namespace vc
