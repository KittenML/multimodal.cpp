# Multimodal.cpp tests (ctest labels: cpu = runs anywhere with no model files, gpu = needs a device and model packs).
function(mm_add_test name)
  cmake_parse_arguments(T "" "" "SOURCES;LIBS;LABELS" ${ARGN})
  add_executable(${name} ${T_SOURCES})
  target_link_libraries(${name} PRIVATE ${T_LIBS})
  target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/core" "${PROJECT_SOURCE_DIR}/core/src")
  mm_target(${name})
  add_test(NAME ${name} COMMAND ${name})
  set_tests_properties(${name} PROPERTIES LABELS "${T_LABELS}" TIMEOUT 300
    ENVIRONMENT "MM_SOURCE_DIR=${PROJECT_SOURCE_DIR}")
endfunction()

mm_add_test(mm_json_test SOURCES core/json_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_kt2n_elastic_pool_test SOURCES kt2n_elastic_pool_test.cc ../models/kitten_tts/kt2n/src/render/state.cc
    ../models/kitten_tts/kt2n/src/engine/policy.cc ../models/kitten_tts/kt2n/src/core/sha256.cc LABELS cpu)
target_include_directories(mm_kt2n_elastic_pool_test PRIVATE ../models/kitten_tts/kt2n/include ../models/kitten_tts/kt2n/src)
mm_add_test(mm_registry_test SOURCES core/registry_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_layout_test SOURCES core/abi_layout_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_platform_test SOURCES core/platform_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_abi_stub_test SOURCES core/abi_stub_test.cc LIBS multimodal_core LABELS cpu)
mm_add_test(mm_kokoro_lang_test SOURCES core/kokoro_lang_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_kokoro_spoken_text_test SOURCES core/kokoro_spoken_text_test.cc LABELS cpu)
mm_add_test(mm_kokoro_prosody_test SOURCES core/kokoro_prosody_test.cc LABELS cpu)
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
  mm_add_test(mm_kokoro_pool_test SOURCES core/kokoro_pool_test.cc ../models/kokoro/frontend/g2p_helper.cc
      LIBS mm_core_static ${CMAKE_DL_LIBS} LABELS cpu)
  target_compile_definitions(mm_kokoro_pool_test PRIVATE MM_PYTHON="${Python3_EXECUTABLE}")
endif()
mm_add_test(mm_parakeet_missed_speech_test SOURCES core/parakeet_missed_speech_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_data_archive_test SOURCES core/data_archive_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_voxcpm2_text_test SOURCES voxcpm2_text_test.cc ../models/voxcpm2/text.cc LABELS cpu)
mm_add_test(mm_voxcpm2_limit_test SOURCES voxcpm2_limit_test.cc LABELS cpu)
mm_add_test(mm_gguf_files_test SOURCES core/gguf_files_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_file_range_test SOURCES core/file_range_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_read_ahead_test SOURCES core/read_ahead_test.cc LIBS mm_core_static LABELS cpu)
mm_add_test(mm_multimodal_timeout_test SOURCES multimodal_timeout_test.cc LABELS cpu)
mm_add_test(mm_ast_frontend_test SOURCES ast_frontend_test.cc ../models/ast_audioset/frontend.cc LABELS cpu)
mm_add_test(mm_cohere_chunking_test SOURCES cohere_chunking_test.cc ../models/cohere_asr/chunking.cc LIBS mm_core_iface LABELS cpu)
mm_add_test(mm_zonos3_irfft_test SOURCES zonos3_irfft_test.cc LABELS cpu)
mm_add_test(mm_zonos3_limit_test SOURCES zonos3_limit_test.cc LABELS cpu)
mm_add_test(mm_pokka_numbers_test SOURCES pokka_numbers_test.cc ../models/pokka_mini/english_numbers.cc
    ../models/kitten_tts/kt2n/src/textplan/unicode.cc ../models/kitten_tts/kt2n/src/textplan/tokenizer.cc
    ../models/kitten_tts/kt2n/src/core/json.cc LABELS cpu)
target_include_directories(mm_pokka_numbers_test PRIVATE ../models/kitten_tts/kt2n/include ../models/kitten_tts/kt2n/src/core)
mm_add_test(mm_pokka_long_text_test SOURCES pokka_long_text_test.cc ../models/pokka_mini/english_numbers.cc
    ../models/pokka_mini/english_tokens.cc ../models/kitten_tts/kt2n/src/textplan/unicode.cc
    ../models/kitten_tts/kt2n/src/textplan/tokenizer.cc ../models/kitten_tts/kt2n/src/core/json.cc LABELS cpu)
target_include_directories(mm_pokka_long_text_test PRIVATE ../models/kitten_tts/kt2n/include ../models/kitten_tts/kt2n/src/core)
if(TARGET mm_model_pokka_mini)
  find_package(ggml 1.2 CONFIG REQUIRED)
  set(pokka "${PROJECT_SOURCE_DIR}/models/pokka_mini")
  set(kt2n "${PROJECT_SOURCE_DIR}/models/kitten_tts/kt2n")
  mm_add_test(mm_pokka_model_test SOURCES pokka_model_test.cc "${pokka}/english_frontend.cc" "${pokka}/english_numbers.cc"
    "${pokka}/english_pos.cc" "${pokka}/english_tokens.cc" "${pokka}/flow_graph.cc" "${pokka}/frame_noise.cc"
    "${pokka}/lm_graph.cc" "${pokka}/synthesis.cc" "${pokka}/vocos_decoder.cc" "${pokka}/vocos_graph.cc"
    "${pokka}/vocos_istft.cc" "${pokka}/weights.cc" "${kt2n}/src/core/json.cc" "${kt2n}/src/textplan/tokenizer.cc"
    "${kt2n}/src/textplan/unicode.cc" LIBS mm_core_iface mm_platform mm_gguf_pack ggml::ggml LABELS cpu)
  target_include_directories(mm_pokka_model_test PRIVATE "${PROJECT_SOURCE_DIR}/models" "${kt2n}/include"
    "${kt2n}/src/core")
  set_tests_properties(mm_pokka_model_test PROPERTIES SKIP_RETURN_CODE 77)  # no MM_POKKA_GGUF
endif()
# the HIP pool is Linux code: it starts its helpers with pipes and poll
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  mm_add_test(mm_mithi_fe_pool_timeout_test SOURCES mithi_fe_pool_timeout_test.cc ../models/mithi/hip/fe_pool.cc LIBS mm_core_iface LABELS cpu)
  target_include_directories(mm_mithi_fe_pool_timeout_test PRIVATE ../models/mithi/hip ../models/mithi/engine/include)
endif()
mm_add_test(mm_mithi_pack_clauses_test SOURCES mithi_pack_clauses_test.cc LABELS cpu)
target_include_directories(mm_mithi_pack_clauses_test PRIVATE ../models/mithi/phone/frontend)
mm_add_test(mm_chatterbox_dsp_test SOURCES chatterbox_dsp_test.cc LABELS cpu)
mm_add_test(mm_indic_in_parts_test SOURCES indic_in_parts_test.cc LIBS mm_core_iface LABELS cpu)
mm_add_test(mm_cohere_stream_text_test SOURCES cohere_stream_text_test.cc ../models/cohere_asr/stream_text.cc LIBS mm_core_iface LABELS cpu)
mm_add_test(mm_whisper_word_timing_test SOURCES whisper_word_timing_test.cc LABELS cpu)
mm_add_test(mm_whisper_segment_text_test SOURCES whisper_segment_text_test.cc LABELS cpu)
mm_add_test(mm_perth_gguf_test SOURCES perth_gguf_test.cc ../models/ggml_tts/perth.cc LIBS mm_core_static Threads::Threads LABELS cpu)
mm_add_test(mm_kitten_gguf_test SOURCES kitten_gguf_test.cc LABELS cpu)
mm_add_test(mm_voice_detector_test SOURCES voice_detector_test.cc LIBS mm_voice LABELS cpu)
mm_add_test(mm_kitten_asr_prompt_test SOURCES kitten_asr_prompt_test.cc ../models/kitten_asr/native_result.cc
  LIBS mm_core_static LABELS cpu)
mm_add_test(mm_kitten_token_windows_test SOURCES kitten_token_windows_test.cc LABELS cpu)
set(_kitten_frontend ../models/kitten_tts/lite/src/frontend)
mm_add_test(mm_kitten_text_numbers_test SOURCES kitten_text_numbers_test.cc ${_kitten_frontend}/spoken_numbers.cpp
  ${_kitten_frontend}/tts08_text.cpp ${_kitten_frontend}/mini_regex.cpp ${_kitten_frontend}/cephonemizer/phonemizer.cpp
  ${_kitten_frontend}/tiny_en/tts_norm.cpp ${_kitten_frontend}/tiny_en/num_words.cpp LABELS cpu)
# The vendored 0.8 reader has warnings of its own.
set_source_files_properties(${_kitten_frontend}/tts08_text.cpp ${_kitten_frontend}/cephonemizer/phonemizer.cpp
  PROPERTIES COMPILE_OPTIONS "$<IF:$<CXX_COMPILER_ID:MSVC>,/w,-w>")
mm_add_test(mm_ggml_tts_clone_test SOURCES ggml_tts_clone_test.cc LABELS cpu)
mm_add_test(mm_ggml_tts_stream_limits_test SOURCES ggml_tts_stream_limits_test.cc LABELS cpu)
mm_add_test(mm_ggml_tts_refusals_test SOURCES ggml_tts_refusals_test.cc LABELS cpu)
mm_add_test(mm_speech_refused_field_test SOURCES speech_refused_field_test.cc LIBS nlohmann_json::nlohmann_json LABELS cpu)
mm_add_test(mm_ggml_tts_sampling_test SOURCES ggml_tts_sampling_test.cc LIBS mm_core_iface LABELS cpu)
mm_add_test(mm_qwen_reference_cache_test SOURCES qwen_reference_cache_test.cc LIBS Threads::Threads LABELS cpu)
mm_add_test(mm_words_test SOURCES words_test.cc LIBS mm_core_iface LABELS cpu)
mm_add_test(mm_mic_list_test SOURCES mic_list_test.cc LABELS cpu)
mm_add_test(mm_wan_unipc_test SOURCES wan_unipc_test.cc LABELS cpu)
target_include_directories(mm_wan_unipc_test PRIVATE "${PROJECT_SOURCE_DIR}/tools")
mm_add_test(mm_wan_prompt_clean_test SOURCES wan_prompt_clean_test.cc LABELS cpu)
target_include_directories(mm_wan_prompt_clean_test PRIVATE "${PROJECT_SOURCE_DIR}/tools")
mm_add_test(mm_wan_tiles_test SOURCES wan_tiles_test.cc LABELS cpu)
target_include_directories(mm_wan_tiles_test PRIVATE "${PROJECT_SOURCE_DIR}/tools")
if(MM_SERVER_WITH_WAN)
  find_package(ggml 1.2 CONFIG REQUIRED)
  mm_add_test(mm_wan_graph_test SOURCES wan_graph_test.cc LIBS ggml::ggml ggml::ggml-base LABELS cpu)
  target_include_directories(mm_wan_graph_test PRIVATE ${PROJECT_SOURCE_DIR}/models/media ${PROJECT_SOURCE_DIR}/core/include)
  set_tests_properties(mm_wan_graph_test PROPERTIES SKIP_RETURN_CODE 77)
  mm_add_test(mm_paged_blocks_test SOURCES paged_blocks_test.cc LIBS ggml::ggml ggml::ggml-base LABELS cpu)
  target_include_directories(mm_paged_blocks_test PRIVATE ${PROJECT_SOURCE_DIR}/models/media ${PROJECT_SOURCE_DIR}/core/include)
  set_tests_properties(mm_paged_blocks_test PROPERTIES SKIP_RETURN_CODE 77)
endif()
mm_add_test(mm_sha256_test SOURCES sha256_test.cc LABELS cpu)
# Check the legacy float stream under the project's host settings. The second GCC build enables contraction to check
# that the normal sampler still uses separate multiply and add operations.
mm_add_test(mm_portable_random_test SOURCES portable_random_test.cc LIBS mm_core_iface LABELS cpu)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  mm_add_test(mm_portable_random_fused_test SOURCES portable_random_test.cc LIBS mm_core_iface LABELS cpu)
  target_compile_options(mm_portable_random_fused_test PRIVATE -ffp-contract=fast)
  target_compile_definitions(mm_portable_random_fused_test PRIVATE MM_TEST_FUSED)
endif()
mm_add_test(mm_nemotron_diar_cache_test SOURCES nemotron_diar_cache_test.cc ../models/nemotron_diar/speaker_cache.cc
  ../models/nemotron_diar/turns.cc LABELS cpu)
# The Lite engine's int8 GEMM with channel counts that leave a partial vector block, on both copies of the engine and
# whatever MM_MODELS is, so that the cpu-asan build covers them.
if(NOT MSVC AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$" AND MM_CPU_ISA STREQUAL "AVX2")
  foreach(_engine IN ITEMS models/kitten_tts/lite models/kitten_tts/tts08)
    get_filename_component(_name "${_engine}" NAME)
    mm_add_test(mm_${_name}_gemm_tail_test SOURCES kitten_gemm_tail_test.cc
      "${PROJECT_SOURCE_DIR}/${_engine}/src/backend/cpu/ops/gemm.cpp" LABELS cpu)
    target_include_directories(mm_${_name}_gemm_tail_test PRIVATE "${PROJECT_SOURCE_DIR}/${_engine}/src")
    set_source_files_properties("${PROJECT_SOURCE_DIR}/${_engine}/src/backend/cpu/ops/gemm.cpp"
      PROPERTIES COMPILE_OPTIONS -Wno-unused-variable)  # the engine builds without -Wall
  endforeach()
endif()
mm_add_test(mm_qwen3_aligner_test SOURCES qwen3_aligner_test.cc ../models/qwen3_aligner/frontend.cc
  ../models/qwen3_aligner/timing.cc LABELS cpu)
if(WIN32)
  add_library(mm_win_pipe_holder SHARED core/win_pipe_holder.cc)
  target_link_libraries(mm_win_pipe_holder PRIVATE mm_core_iface)
  mm_target(mm_win_pipe_holder)
  mm_add_test(mm_win_spawn_test SOURCES core/win_spawn_test.cc LIBS mm_core_iface mm_win_pipe_holder LABELS cpu)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(TARGET multimodal-server AND TARGET mm_model_stub AND Python3_Interpreter_FOUND)
    add_test(NAME mm_windows_utf8 COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/windows_utf8.py" "$<TARGET_FILE:multimodal-server>")
    set_tests_properties(mm_windows_utf8 PROPERTIES LABELS cpu TIMEOUT 60)
  endif()
endif()

if(TARGET mm_model_nemotron_diar AND (MM_GPU STREQUAL "CUDA" OR APPLE))
  find_package(ggml 1.2 CONFIG REQUIRED)
  if(APPLE)  # the Accelerate attention runs on the CPU
    mm_add_test(mm_nemotron_diar_attention_test SOURCES nemotron_diar_attention_test.cc LIBS ggml::ggml LABELS cpu)
    target_link_libraries(mm_nemotron_diar_attention_test PRIVATE "-framework Accelerate")
  else()
    mm_add_test(mm_nemotron_diar_attention_test SOURCES nemotron_diar_attention_test.cc LIBS ggml::ggml LABELS gpu)
  endif()
  # 77: not a Mac, and no GPU with a fused F32 attention.
  set_tests_properties(mm_nemotron_diar_attention_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TARGET mm_model_qwen3_aligner)
  find_package(ggml 1.2 CONFIG REQUIRED)
  mm_add_test(mm_cpu_gemm_test SOURCES cpu_gemm_test.cc ../models/qwen3_aligner/gelu.cc
    LIBS mm_cpu_gemm mm_core_iface ggml::ggml LABELS cpu)
  if(GGML_BACKEND_DL)
    target_compile_definitions(mm_cpu_gemm_test PRIVATE MM_COHERE_GGML_DISPATCH)
  endif()
endif()

find_package(ggml 1.2 CONFIG QUIET)
if(ggml_FOUND)
  # BiRefNet's own op and its direct convolution. The GPU part runs when the ggml and the machine have one.
  find_package(Threads REQUIRED)
  mm_add_test(mm_birefnet_sample_test SOURCES birefnet_sample_test.cc ../models/media/birefnet.cc
    LIBS ggml::ggml Threads::Threads LABELS cpu)
  if(GGML_BACKEND_DL)  # loadable backends sit in the ggml SDK's bin directory
    set_property(TEST mm_birefnet_sample_test APPEND PROPERTY ENVIRONMENT "BIREFNET_GGML_DIR=${GGML_LIB_DIR}/../bin")
  endif()
endif()

if(MM_SERVER_WITH_REAL_ESRGAN)
  find_package(ggml CONFIG REQUIRED)
  set(real_esrgan_root "${PROJECT_SOURCE_DIR}/models/media")
  mm_add_test(mm_real_esrgan_test SOURCES real_esrgan_test.cc "${real_esrgan_root}/real_esrgan.cc"
    "${real_esrgan_root}/real_esrgan_resize.cc" LIBS ggml::ggml mm_core_iface Threads::Threads LABELS cpu)
  include("${PROJECT_SOURCE_DIR}/cmake/MultimodalRealEsrgan.cmake")
  mm_add_real_esrgan_cpu(mm_real_esrgan_test)
  target_include_directories(mm_real_esrgan_test PRIVATE "${real_esrgan_root}")
  set_tests_properties(mm_real_esrgan_test PROPERTIES SKIP_RETURN_CODE 77)
endif()

if(TARGET mm_model_wespeaker)
  find_package(ggml 1.2 CONFIG REQUIRED)
  mm_add_test(mm_wespeaker_test SOURCES wespeaker_test.cc LIBS mm_core_static ggml::ggml LABELS cpu)
endif()

if(TARGET mm_model_pyannote)
  mm_add_test(mm_pyannote_test SOURCES pyannote_test.cc ../models/pyannote/cluster.cc LIBS mm_platform LABELS cpu)
endif()

if(TARGET mm_model_moonshine_asr AND (NOT GGML_BACKEND_DL OR TARGET mm_model_cohere_asr))  # which brings the CPU modules
  # The plugin's part cutting, with a stand-in for its model.
  find_package(ggml 1.2 CONFIG REQUIRED)
  find_package(Threads REQUIRED)
  mm_add_test(mm_moonshine_parts_test
    SOURCES moonshine_parts_test.cc ../models/moonshine_asr/plugin.cc ../core/src/abi/errors.cc
      ../core/src/platform/platform.cc ../core/src/registry/json_lite.cc
    LIBS ggml::ggml mm_core_iface mm_platform Threads::Threads LABELS cpu)
  target_compile_definitions(mm_moonshine_parts_test PRIVATE MM_STATIC)
  if(GGML_BACKEND_DL)
    target_compile_definitions(mm_moonshine_parts_test PRIVATE MM_COHERE_GGML_DISPATCH)
  endif()
endif()

if(TARGET mm_model_cohere_asr OR TARGET kt2n_ggml)
  # Kernels of tools/ggml_cpu_repack.patch; on a ggml without them the test fails.
  find_package(ggml 1.2 CONFIG REQUIRED)
  mm_add_test(mm_ggml_cpu_repack_test
    SOURCES ggml_cpu_repack_test.cc ../models/kitten_tts/kt2n/src/ggml/device.cc
    LIBS ggml::ggml mm_platform LABELS cpu)
  mm_add_test(mm_ggml_cpu_attention_test
    SOURCES ggml_cpu_attention_test.cc ../models/kitten_tts/kt2n/src/ggml/device.cc
    LIBS ggml::ggml mm_platform LABELS cpu)
  # tools/ggml_alloc_topology.patch; on a ggml without it the test fails.
  mm_add_test(mm_ggml_alloc_topology_test SOURCES ggml_alloc_topology_test.cc LIBS ggml::ggml LABELS cpu)
  # The speech engines' kernels (tools/ggml_round_bf16.patch), which only the release CUDA ggml has.
  include(CheckCXXSymbolExists)
  set(CMAKE_REQUIRED_LIBRARIES ggml::ggml)
  check_cxx_symbol_exists(ggml_round_bf16 ggml.h MM_GGML_HAS_ROUND_BF16)
  unset(CMAKE_REQUIRED_LIBRARIES)
  if(MM_GGML_HAS_ROUND_BF16)
    mm_add_test(mm_ggml_speech_ops_test SOURCES ggml_speech_ops_test.cc ../models/ggml_tts/shared_ggml/compat.cpp
      LIBS ggml::ggml LABELS gpu)
    set_tests_properties(mm_ggml_speech_ops_test PROPERTIES SKIP_RETURN_CODE 77)  # no GPU
  endif()
endif()

# A qwentts.cpp checkout with tools/qwen_tts_sampler_draw.patch applied; without the patch the test fails.
if(MM_QWENTTS_SOURCE)
  find_package(ggml 1.2 CONFIG REQUIRED)
  mm_add_test(mm_ggml_qwen_tts_sampler_test SOURCES qwen_tts_sampler_test.cc LIBS ggml::ggml LABELS cpu)
  target_include_directories(mm_ggml_qwen_tts_sampler_test PRIVATE "${MM_QWENTTS_SOURCE}/src")
endif()

if(TARGET mm_model_cohere_asr)
  find_package(ggml 1.2 CONFIG REQUIRED)
  mm_add_test(mm_cohere_decoder_io_test
    SOURCES cohere_decoder_io_test.cc ../models/cohere_asr/decoder_io.cc
    LIBS ggml::ggml mm_core_iface LABELS cpu)
  mm_add_test(mm_cohere_bf16_matmul_test
    SOURCES cohere_bf16_matmul_test.cc ../models/cohere_asr/bf16_matmul.cc
    LIBS ggml::ggml mm_core_iface LABELS cpu)
  mm_add_test(mm_cohere_pack_file_test
    SOURCES cohere_pack_file_test.cc ../models/cohere_asr/pack_file.cc
    LIBS ggml::ggml ggml::ggml-base mm_core_iface LABELS cpu)
  if(GGML_BACKEND_DL)
    target_compile_definitions(mm_cohere_decoder_io_test PRIVATE MM_COHERE_GGML_DISPATCH)
    target_compile_definitions(mm_cohere_bf16_matmul_test PRIVATE MM_COHERE_GGML_DISPATCH)
    target_compile_definitions(mm_cohere_pack_file_test PRIVATE MM_COHERE_GGML_DISPATCH)
  endif()
  find_package(nlohmann_json 3.10 REQUIRED)
  mm_add_test(mm_cohere_word_timing_test
    SOURCES cohere_word_timing_test.cc ../models/cohere_asr/word_timing.cc
    LIBS nlohmann_json::nlohmann_json LABELS cpu)
endif()
if(APPLE AND TARGET mm_model_cohere_asr)
  # Need ggml with tools/ggml_metal_on_demand.patch and tools/ggml_metal_report_failure.patch.
  mm_add_test(mm_ggml_metal_kernel_test SOURCES ggml_metal_kernel_test.cc
    LIBS ggml::ggml ggml::ggml-base "-framework Metal" objc LABELS cpu)
  mm_add_test(mm_ggml_metal_failure_test SOURCES ggml_metal_failure_test.cc
    LIBS ggml::ggml ggml::ggml-base mm_core_iface "-framework Metal" objc LABELS cpu)
  add_test(NAME mm_ggml_metal_failure_private_test COMMAND mm_ggml_metal_failure_test)
  set_tests_properties(mm_ggml_metal_failure_private_test PROPERTIES LABELS cpu TIMEOUT 300
    ENVIRONMENT "GGML_METAL_SHARED_BUFFERS_DISABLE=1")
  set_tests_properties(mm_ggml_metal_kernel_test mm_ggml_metal_failure_test mm_ggml_metal_failure_private_test
    PROPERTIES SKIP_RETURN_CODE 77)
endif()
if(NOT APPLE AND TARGET mm_model_cohere_asr)
  # Needs ggml with tools/ggml_cuda_flash_f32_sums.patch and an NVIDIA card (skips without one).
  mm_add_test(mm_ggml_cuda_flash_sums_test SOURCES ggml_cuda_flash_sums_test.cc LIBS ggml::ggml ggml::ggml-base LABELS gpu)
  set_tests_properties(mm_ggml_cuda_flash_sums_test PROPERTIES SKIP_RETURN_CODE 77)
  # Needs ggml with tools/ggml_cuda_report_failure.patch and its companions, and a CUDA or ROCm card with nothing else on it.
  mm_add_test(mm_ggml_cuda_failure_test SOURCES ggml_cuda_failure_test.cc LIBS ggml::ggml ggml::ggml-base mm_core_iface LABELS gpu)
  set_tests_properties(mm_ggml_cuda_failure_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  # Needs an Ampere or newer NVIDIA card with tools/ggml_cuda_f16_sums.patch in ggml, or an AMD card.
  mm_add_test(mm_ggml_cuda_long_attention_test SOURCES ggml_cuda_long_attention_test.cc LIBS ggml::ggml ggml::ggml-base LABELS gpu)
  target_include_directories(mm_ggml_cuda_long_attention_test PRIVATE ${PROJECT_SOURCE_DIR}/models/media)
  # ggml's CUDA FP32 matmuls are TF32 unless this is off, and TF32 rounds as much as FP16 does.
  set_tests_properties(mm_ggml_cuda_long_attention_test PROPERTIES SKIP_RETURN_CODE 77 ENVIRONMENT NVIDIA_TF32_OVERRIDE=0)
  set_target_properties(mm_ggml_cuda_failure_test PROPERTIES ENABLE_EXPORTS ON)  # its cuMemSetAccess stands before the driver's
endif()
if(TARGET mm_turbo_engine)
  # Needs an NVIDIA card and MM_TURBO_GGUF, a Chatterbox Turbo GGUF file (skips without them).
  mm_add_test(mm_turbo_busy_card_test SOURCES turbo_busy_card_test.cc LIBS mm_turbo_engine LABELS gpu)
  set_tests_properties(mm_turbo_busy_card_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
  # Needs an NVIDIA card (skips without one).
  mm_add_test(mm_turbo_fft_plan_test SOURCES turbo_fft_plan_test.cc LIBS mm_turbo_engine LABELS gpu)
  set_tests_properties(mm_turbo_fft_plan_test PROPERTIES SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
endif()
if(APPLE AND TARGET mm_model_ast_audioset)
  mm_add_test(mm_ast_apple_sgemm_test SOURCES apple_sgemm_test.cc LIBS ggml::ggml mm_core_iface "-framework Accelerate" LABELS cpu)
endif()
# The C ABI header compiles as C11 and links against the shared library.
add_executable(mm_header_c_test core/multimodal_h_test.c)
target_link_libraries(mm_header_c_test PRIVATE multimodal_core)
set_target_properties(mm_header_c_test PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
if(CMAKE_C_COMPILER_ID STREQUAL "Clang" AND MSVC)
  # clang-cl reads -Wall as every warning and does not take -pedantic.
  target_compile_options(mm_header_c_test PRIVATE /W4 /WX /clang:-pedantic)
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(mm_header_c_test PRIVATE -Wall -Wextra -Werror -pedantic)
endif()
add_test(NAME mm_header_c_test COMMAND mm_header_c_test)
set_tests_properties(mm_header_c_test PROPERTIES LABELS cpu)

if(MM_BUILD_SERVER)
  find_package(nlohmann_json 3.10 REQUIRED)
  mm_add_test(mm_speakers_test SOURCES speakers_test.cc ../server/src/speakers.cc LIBS mm_core_iface nlohmann_json::nlohmann_json LABELS cpu)
  mm_add_test(mm_recording_length_test SOURCES recording_length_test.cc
    LIBS mm_core_iface nlohmann_json::nlohmann_json Threads::Threads LABELS cpu)
  target_include_directories(mm_recording_length_test PRIVATE "${PROJECT_SOURCE_DIR}/server/src")
endif()

# Kernel registration lint (kernels/*/*/kernels.def), the X-macro rule of vc/kernel_registry.h.
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  if(TARGET mm_model_cohere_asr)
    find_package(nlohmann_json 3.10 REQUIRED)
    add_executable(mm_cohere_embedding_probe cohere_embedding_probe.cc ../models/cohere_asr/gguf_pack.cc)
    target_include_directories(mm_cohere_embedding_probe PRIVATE ../models/cohere_asr)
    target_link_libraries(mm_cohere_embedding_probe PRIVATE mm_core_iface ggml::ggml-base nlohmann_json::nlohmann_json)
    mm_target(mm_cohere_embedding_probe)
    add_test(NAME mm_cohere_embedding_fixture COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_cohere_embedding.py" "$<TARGET_FILE:mm_cohere_embedding_probe>")
    set_tests_properties(mm_cohere_embedding_fixture PROPERTIES LABELS cpu TIMEOUT 30)
    add_test(NAME mm_cohere_converter_cli COMMAND "${Python3_EXECUTABLE}"
      "${CMAKE_CURRENT_SOURCE_DIR}/test_safetensors_to_gguf_cli.py")
    set_tests_properties(mm_cohere_converter_cli PROPERTIES LABELS cpu TIMEOUT 30)
  endif()
  add_test(NAME mm_nemotron_converter COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/test_convert_nemotron_asr_gguf.py")
  set_tests_properties(mm_nemotron_converter PROPERTIES LABELS cpu TIMEOUT 30)
  add_test(NAME mm_ast_converter COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_convert_ast_gguf.py")
  set_tests_properties(mm_ast_converter PROPERTIES LABELS cpu TIMEOUT 30)
  add_test(NAME mm_whisper_converter COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_whisper_gguf.py")
  set_tests_properties(mm_whisper_converter PROPERTIES LABELS cpu TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_test(NAME mm_wan_converter COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_convert_wan_gguf.py")
  set_tests_properties(mm_wan_converter PROPERTIES LABELS cpu TIMEOUT 30 SKIP_RETURN_CODE 77)
  add_test(NAME mm_cohere_text_tables COMMAND Python3::Interpreter -I
    "${PROJECT_SOURCE_DIR}/tools/gen_cohere_text_tables.py" --check)
  set_tests_properties(mm_cohere_text_tables PROPERTIES LABELS cpu SKIP_RETURN_CODE 77)
  add_test(NAME mm_xmacro_lint COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/lint_xmacro.py" "${PROJECT_SOURCE_DIR}")
  set_tests_properties(mm_xmacro_lint PROPERTIES LABELS cpu)
  add_test(NAME mm_asr_thread_default COMMAND Python3::Interpreter "${PROJECT_SOURCE_DIR}/tools/test_usable_cpus.py")
  set_tests_properties(mm_asr_thread_default PROPERTIES LABELS cpu)
  add_test(NAME mm_catalog_manifest_test COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_multimodal_catalog.py" --root "${PROJECT_SOURCE_DIR}")
  set_tests_properties(mm_catalog_manifest_test PROPERTIES LABELS cpu)
  add_test(NAME mm_ready_gguf_revision_test COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_ready_gguf_revision.py")
  set_tests_properties(mm_ready_gguf_revision_test PROPERTIES LABELS cpu)
  add_test(NAME mm_gguf_retype_test COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_gguf_retype.py")
  set_tests_properties(mm_gguf_retype_test PROPERTIES LABELS cpu TIMEOUT 30)
  add_test(NAME mm_sidecars_to_gguf_test COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_sidecars_to_gguf.py")
  set_tests_properties(mm_sidecars_to_gguf_test PROPERTIES LABELS cpu)
  add_test(NAME mm_minimax_h3_pack_test COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_minimax_h3_pack.py")
  set_tests_properties(mm_minimax_h3_pack_test PROPERTIES LABELS cpu)
  add_test(NAME mm_model_docs_test COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_model_docs.py" --root "${PROJECT_SOURCE_DIR}")
  set_tests_properties(mm_model_docs_test PROPERTIES LABELS cpu)
  if(TARGET kokoro-g2p)
    add_library(mm_fake_espeak MODULE core/fake_espeak.cc)
    if(MSVC)
      target_compile_options(mm_fake_espeak PRIVATE /utf-8)
    endif()
    add_test(NAME mm_kokoro_g2p_test COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/core/kokoro_g2p_test.py"
      $<TARGET_FILE:kokoro-g2p> $<TARGET_FILE:mm_fake_espeak>)
    set_tests_properties(mm_kokoro_g2p_test PROPERTIES LABELS cpu)
  endif()
  add_test(NAME mm_runner_licenses COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_runner_licenses.py")
  set_tests_properties(mm_runner_licenses PROPERTIES LABELS cpu)
  add_test(NAME mm_package_models COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_package_models.py")
  set_tests_properties(mm_package_models PROPERTIES LABELS cpu)
  add_test(NAME mm_package_release COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_package_release.py")
  set_tests_properties(mm_package_release PROPERTIES LABELS cpu)
  add_test(NAME mm_check_release COMMAND Python3::Interpreter
    "${CMAKE_CURRENT_SOURCE_DIR}/test_check_release.py")
  set_tests_properties(mm_check_release PROPERTIES LABELS cpu)
  if(UNIX)
    add_test(NAME mm_install_script COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/test_install_sh.py")
    set_tests_properties(mm_install_script PROPERTIES LABELS cpu TIMEOUT 180)
  endif()
  add_test(NAME mm_install_ps1 COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/test_install_ps1.py")
  set_tests_properties(mm_install_ps1 PROPERTIES LABELS cpu TIMEOUT 600)
  if(UNIX AND TARGET multimodal AND TARGET multimodal-server AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME multimodal_runner_lifetime COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/cli_frontend/lifetime.py"
      "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:multimodal-server>"
      "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
    set_tests_properties(multimodal_runner_lifetime PROPERTIES LABELS cpu TIMEOUT 30)
    if(TARGET mm_model_stub)
      add_test(NAME multimodal_listen COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/cli_frontend/listen.py"
        "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:multimodal-server>")
      # About 75 s under ThreadSanitizer on a CI runner: every case starts its runners again.
      set_tests_properties(multimodal_listen PROPERTIES LABELS cpu TIMEOUT 120)
      if(MM_SANITIZE STREQUAL "thread")  # and more beside other tests on a slow runner
        set_tests_properties(multimodal_listen PROPERTIES RUN_SERIAL TRUE COST 250 TIMEOUT 180)
      endif()
    endif()
  endif()
  if(TARGET multimodal-server AND TARGET mm_model_stub AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME mm_asr_text COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/asr_text.py" "$<TARGET_FILE:multimodal-server>")
    set_tests_properties(mm_asr_text PROPERTIES LABELS cpu TIMEOUT 120)
    add_test(NAME mm_asr_stream_times COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/asr_stream_times.py" "$<TARGET_FILE:multimodal-server>")
    # About 110 s under ThreadSanitizer. Start it first and give it four of ctest's -j slots: beside tests that mostly wait,
    # it keeps enough of the computer for its deadlines.
    set_tests_properties(mm_asr_stream_times PROPERTIES LABELS cpu TIMEOUT 300 PROCESSORS 4 COST 300)
    add_test(NAME mm_speech_slow_reader COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/speech_slow_reader.py" "$<TARGET_FILE:multimodal-server>")
    set_tests_properties(mm_speech_slow_reader PROPERTIES LABELS cpu TIMEOUT 60)
    add_test(NAME mm_speech_pauses COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/speech_pauses.py" "$<TARGET_FILE:multimodal-server>")
    set_tests_properties(mm_speech_pauses PROPERTIES LABELS cpu TIMEOUT 60)
    if(UNIX AND TARGET multimodal)
      add_test(NAME multimodal_stream_errors COMMAND Python3::Interpreter
        "${CMAKE_CURRENT_SOURCE_DIR}/cli_frontend/stream_errors.py" "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:multimodal-server>"
        "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
      set_tests_properties(multimodal_stream_errors PROPERTIES LABELS cpu TIMEOUT 120)
    endif()
  endif()
  find_package(PNG QUIET)
  if(TARGET multimodal-server AND PNG_FOUND AND NOT CMAKE_CROSSCOMPILING)
    add_test(NAME mm_media_progress COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/media_progress.py" "$<TARGET_FILE:multimodal-server>")
    set_tests_properties(mm_media_progress PROPERTIES LABELS cpu TIMEOUT 30)
  endif()
endif()

if(MM_BUILD_CLI AND NOT CMAKE_CROSSCOMPILING)
  find_package(nlohmann_json 3.10 REQUIRED)
  set(catalog_source "${PROJECT_SOURCE_DIR}/tools/multimodal")
  add_executable(mm_catalog_test catalog_test.cc "${catalog_source}/catalog.cc")
  target_include_directories(mm_catalog_test PRIVATE "${catalog_source}" "${PROJECT_SOURCE_DIR}/core/include"
    "${PROJECT_SOURCE_DIR}/core/platform/include")
  target_link_libraries(mm_catalog_test PRIVATE nlohmann_json::nlohmann_json)
  mm_target(mm_catalog_test)
  add_test(NAME mm_catalog_test COMMAND mm_catalog_test "${PROJECT_SOURCE_DIR}/models/catalog")
  set_tests_properties(mm_catalog_test PROPERTIES LABELS cpu)
  mm_add_test(mm_connection_deadline_test SOURCES connection_deadline_test.cc LABELS cpu)
  target_include_directories(mm_connection_deadline_test PRIVATE "${catalog_source}")
  target_include_directories(mm_connection_deadline_test SYSTEM PRIVATE "${PROJECT_SOURCE_DIR}/models/sano/hip/third_party/httplib")
  find_package(Threads REQUIRED)
  target_link_libraries(mm_connection_deadline_test PRIVATE Threads::Threads)
  find_package(OpenSSL QUIET)
  if(OpenSSL_FOUND)
    target_compile_definitions(mm_connection_deadline_test PRIVATE CPPHTTPLIB_OPENSSL_SUPPORT)
    target_link_libraries(mm_connection_deadline_test PRIVATE OpenSSL::SSL OpenSSL::Crypto)
  endif()
  if(WIN32)
    target_compile_definitions(mm_connection_deadline_test PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
    target_link_libraries(mm_connection_deadline_test PRIVATE ws2_32)
  endif()
  mm_add_test(mm_bundled_dlls_test SOURCES bundled_dlls_test.cc LABELS cpu)
  target_include_directories(mm_bundled_dlls_test PRIVATE "${catalog_source}")
  mm_add_test(mm_mithi_weights_test SOURCES mithi_weights_test.cc LIBS nlohmann_json::nlohmann_json LABELS cpu)
  mm_add_test(mm_media_fields_test SOURCES media_fields_test.cc LIBS nlohmann_json::nlohmann_json LABELS cpu)
  target_include_directories(mm_media_fields_test PRIVATE "${PROJECT_SOURCE_DIR}/server/src")
  target_compile_definitions(mm_media_fields_test PRIVATE MM_CATALOG_DIR="${PROJECT_SOURCE_DIR}/models/catalog")
  if(Python3_Interpreter_FOUND)
    add_test(NAME mm_catalog_config_test COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/test_multimodal_catalog.py" --root "${PROJECT_SOURCE_DIR}"
      --config "$<TARGET_FILE:mm_catalog_test>")
    set_tests_properties(mm_catalog_config_test PROPERTIES LABELS cpu)
    add_test(NAME mm_cpu_limit_asked_test COMMAND Python3::Interpreter
      "${CMAKE_CURRENT_SOURCE_DIR}/test_cpu_limit_asked.py" "${PROJECT_SOURCE_DIR}")
    set_tests_properties(mm_cpu_limit_asked_test PROPERTIES LABELS cpu)
  endif()
endif()
mm_add_test(mm_qwen_image_noise_test SOURCES qwen_image_21_noise_test.cc LIBS mm_core_iface LABELS cpu)
mm_add_test(mm_sano_pack_identity_test SOURCES sano_pack_identity_test.cc LABELS cpu)
mm_add_test(mm_sano_split_test SOURCES sano_split_test.cc "${PROJECT_SOURCE_DIR}/models/sano/src/frontend.cpp" LIBS ${CMAKE_DL_LIBS} LABELS cpu)
if(TARGET mm_sano_cpu_engine)
  mm_add_test(mm_sano_post_filter_test SOURCES sano_post_filter_test.cc LIBS mm_sano_cpu_engine LABELS cpu)
endif()
mm_add_test(mm_diar_gemm_bf16_test SOURCES diar_gemm_bf16_test.cc LABELS cpu)
set_tests_properties(mm_diar_gemm_bf16_test PROPERTIES SKIP_RETURN_CODE 77)  # no AVX-512 BF16 on this machine
mm_add_test(mm_diar_gemm_narrow_test SOURCES diar_gemm_narrow_test.cc LABELS cpu)
set_tests_properties(mm_diar_gemm_narrow_test PROPERTIES SKIP_RETURN_CODE 77)  # no AVX2 on this machine

# Every int8 x int8 routine of the two KittenTTS engine copies against the scalar product, for all byte pairs: one
# build per instruction-set level the compiler has. A level the CPU lacks is reported as skipped. GCC and Clang only.
if(NOT MSVC AND NOT WIN32 AND NOT ANDROID AND NOT IOS)
  include(CheckCXXCompilerFlag)
  set(_int8_arch "${CMAKE_SYSTEM_PROCESSOR}")
  if(APPLE AND CMAKE_OSX_ARCHITECTURES)
    list(GET CMAKE_OSX_ARCHITECTURES 0 _int8_arch)
  endif()
  string(TOLOWER "${_int8_arch}" _int8_arch)
  set(_int8_levels "")
  if(_int8_arch MATCHES "^(x86_64|amd64)$" AND NOT APPLE)
    set(_avx512 -mavx2 -mfma -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl)
    set(_int8_levels avx2 avx512bw avx512vnni)
    set(_int8_flags_avx2 -mavx2 -mfma)
    set(_int8_flags_avx512bw ${_avx512})
    set(_int8_flags_avx512vnni ${_avx512} -mavx512vnni)
    check_cxx_compiler_flag(-mavxvnni MM_HAS_MAVXVNNI)
    if(MM_HAS_MAVXVNNI)
      list(APPEND _int8_levels avxvnni)
      set(_int8_flags_avxvnni -mavx2 -mfma -mavxvnni)
    endif()
  elseif(_int8_arch MATCHES "^(aarch64|arm64)$")
    if(APPLE)
      set(_int8_levels neon)
      set(_int8_flags_neon "")
    else()
      set(_int8_levels armv8 dotprod i8mm)
      set(_int8_flags_armv8 -march=armv8-a)
      set(_int8_flags_dotprod -march=armv8.2-a+dotprod)
      set(_int8_flags_i8mm -march=armv8.6-a+i8mm)
    endif()
  endif()
  foreach(_level IN LISTS _int8_levels)
    foreach(_engine IN ITEMS models/kitten_tts/lite models/kitten_tts/tts08)
      get_filename_component(_name "${_engine}" NAME)
      set(_test mm_int8_dot_${_name}_${_level}_test)
      set(_src "${PROJECT_SOURCE_DIR}/${_engine}/src")
      add_executable(${_test} kitten_int8_dot_test.cc)
      if(_int8_arch MATCHES "^(aarch64|arm64)$")
        target_sources(${_test} PRIVATE "${_src}/backend/cpu/ops/tensor.cpp")  # the fused conv's quantizer
      endif()
      target_include_directories(${_test} PRIVATE "${_src}")
      target_compile_options(${_test} PRIVATE -O2 ${_int8_flags_${_level}} ${MM_SANITIZE_FLAGS})
      target_link_options(${_test} PRIVATE ${MM_SANITIZE_FLAGS})
      add_test(NAME ${_test} COMMAND ${_test})
      set_tests_properties(${_test} PROPERTIES LABELS cpu SKIP_RETURN_CODE 77 TIMEOUT 300)
    endforeach()
  endforeach()
endif()

# Mithi's native text front end. Its word tables are written from the publisher's packages, so the comparison with the
# reference's output runs only with them: -DMM_MITHI_FE_DATA=<mithi-v1-flash-text.tar, extracted>/mithi_fe_data
if(TARGET mithi_fe_cli)
  set(MM_MITHI_FE_DATA "" CACHE PATH "mithi_fe_data/ of Mithi's text data, for mm_mithi_norm_test")
  set(_cases "${PROJECT_SOURCE_DIR}/models/mithi/phone/tests/norm_cases.jsonl")
  if(MM_MITHI_FE_DATA)
    add_test(NAME mm_mithi_norm_test COMMAND mithi_fe_cli norm --data "${MM_MITHI_FE_DATA}" --inp "${_cases}")
    set_tests_properties(mm_mithi_norm_test PROPERTIES LABELS cpu)
  endif()
  # Tables of an earlier version must fail with the way out.
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/mithi_old_pack/maya_tables_common.json" "{}")
  add_test(NAME mm_mithi_old_pack_test
    COMMAND mithi_fe_cli norm --data "${CMAKE_CURRENT_BINARY_DIR}/mithi_old_pack" --inp "${_cases}")
  set_tests_properties(mm_mithi_old_pack_test PROPERTIES LABELS cpu PASS_REGULAR_EXPRESSION "multimodal rm mithi")
endif()
