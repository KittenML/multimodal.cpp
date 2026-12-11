// Size pins of the public structs (LP64: Linux / Android / macOS x86-64 and arm64), recorded from the first build
// (GCC 13.3). Appending a field changes a size: update the pin in the same commit.
static_assert(sizeof(mm_error_info) == 24, "mm_error_info");
static_assert(sizeof(mm_engine_config) == 80, "mm_engine_config");
static_assert(sizeof(mm_model_desc) == 72, "mm_model_desc");
static_assert(sizeof(mm_model_info) == 408, "mm_model_info");
static_assert(sizeof(mm_batch_policy) == 164, "mm_batch_policy");
static_assert(sizeof(mm_step_info) == 56, "mm_step_info");
static_assert(sizeof(mm_event) == 152, "mm_event");
static_assert(sizeof(mm_sampler) == 64, "mm_sampler");
static_assert(sizeof(mm_tts_params) == 200, "mm_tts_params");
static_assert(sizeof(mm_tts_session_params) == 168, "mm_tts_session_params");
static_assert(sizeof(mm_voice_info) == 128, "mm_voice_info");
static_assert(sizeof(mm_voice_build_params) == 120, "mm_voice_build_params");
static_assert(sizeof(mm_asr_params) == 144, "mm_asr_params");
static_assert(sizeof(mm_stats) == 112, "mm_stats");
