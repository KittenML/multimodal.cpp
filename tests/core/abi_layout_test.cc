// Pins the public C ABI layouts (multimodal.h) and the frozen internal ones (vc/*.h). A change here is an ABI change:
// append-only fields need an RFC (the original design notes); anything else bumps MM_ABI_VERSION.
#include <cstddef>

#include "vc/golden.h"
#include "vc/tensor.h"
#include "vc/tile.h"
#include "mm_test.h"
#include "multimodal.h"

#define LAYOUT(T) std::printf("  LAYOUT %-24s size %4zu align %zu\n", #T, sizeof(T), alignof(T))

// x86-64 / arm64 LP64 values (Linux, Android, macOS). Windows LLP64 has the same sizes for these structs because
// they hold no `long`.
static_assert(sizeof(mm_error) == 504, "mm_error ABI layout");
static_assert(offsetof(mm_error, message) == 104, "mm_error.message");
static_assert(sizeof(vc::VcTensor) == 128, "VcTensor");
static_assert(sizeof(vc::RowDesc) == 256, "RowDesc");
static_assert(sizeof(vc::GoldenHeader) == 256, "GoldenHeader");
#include "abi_layout_pins.inc"

TEST(print_layouts) {
  LAYOUT(mm_error);
  LAYOUT(mm_error_info);
  LAYOUT(mm_engine_config);
  LAYOUT(mm_model_desc);
  LAYOUT(mm_model_info);
  LAYOUT(mm_batch_policy);
  LAYOUT(mm_step_info);
  LAYOUT(mm_event);
  LAYOUT(mm_sampler);
  LAYOUT(mm_tts_params);
  LAYOUT(mm_tts_session_params);
  LAYOUT(mm_voice_info);
  LAYOUT(mm_voice_build_params);
  LAYOUT(mm_asr_params);
  LAYOUT(mm_stats);
  CHECK(true);
}

TEST(struct_size_first) {
  CHECK(offsetof(mm_engine_config, struct_size) == 0);
  CHECK(offsetof(mm_model_desc, struct_size) == 0);
  CHECK(offsetof(mm_model_info, struct_size) == 0);
  CHECK(offsetof(mm_batch_policy, struct_size) == 0);
  CHECK(offsetof(mm_step_info, struct_size) == 0);
  CHECK(offsetof(mm_tts_params, struct_size) == 0);
  CHECK(offsetof(mm_tts_session_params, struct_size) == 0);
  CHECK(offsetof(mm_voice_info, struct_size) == 0);
  CHECK(offsetof(mm_voice_build_params, struct_size) == 0);
  CHECK(offsetof(mm_asr_params, struct_size) == 0);
  CHECK(offsetof(mm_stats, struct_size) == 0);
}

TEST_MAIN
