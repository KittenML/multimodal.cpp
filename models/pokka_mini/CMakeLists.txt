find_package(ggml 1.2 CONFIG REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)
find_package(Threads REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../cohere_asr/pack_file.cmake")

# The tokenizer and Unicode tables are KittenTTS 2's.
set(kt2n "${CMAKE_CURRENT_SOURCE_DIR}/../kitten_tts/kt2n")
add_library(mm_model_pokka_mini OBJECT
  plugin.cc cpu_engine.cc cpu_kernels.cc
  english_frontend.cc english_numbers.cc english_pos.cc english_tokens.cc
  flow_graph.cc frame_noise.cc lm_graph.cc synthesis.cc
  vocos_decoder.cc vocos_graph.cc vocos_istft.cc weights.cc
  "${kt2n}/src/core/json.cc"
  "${kt2n}/src/textplan/tokenizer.cc"
  "${kt2n}/src/textplan/unicode.cc")
target_include_directories(mm_model_pokka_mini PRIVATE .. "${kt2n}/include" "${kt2n}/src/core")
target_link_libraries(mm_model_pokka_mini PUBLIC mm_core_iface mm_platform mm_gguf_pack ggml::ggml
                      PRIVATE nlohmann_json::nlohmann_json Threads::Threads)
# Packages with the cohere-asr runner, which installs this shared ggml and its CPU modules.
if(GGML_BACKEND_DL)
  target_compile_definitions(mm_model_pokka_mini PRIVATE MM_COHERE_GGML_DISPATCH)
elseif(MM_GPU STREQUAL "CUDA")
  target_link_libraries(mm_model_pokka_mini PUBLIC ggml::ggml-cuda)
elseif(MM_GPU STREQUAL "HIP")
  target_link_libraries(mm_model_pokka_mini PUBLIC ggml::ggml-hip)
endif()
# The CPU engine's kernels alone are built for AVX2; the engine runs them only on a CPU that has it.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT CMAKE_OSX_ARCHITECTURES MATCHES "arm64")
  set_source_files_properties(cpu_kernels.cc PROPERTIES COMPILE_OPTIONS
                              "$<IF:$<CXX_COMPILER_ID:MSVC>,/arch:AVX2,-mavx2;-mfma;-mf16c>")
endif()
if(APPLE)
  target_link_libraries(mm_model_pokka_mini PRIVATE "-framework Accelerate")
endif()
# On CUDA and Metal the decode frame and the Vocos are the model's own kernels (kernels/gpu/pokka_mini).
if(MM_GPU STREQUAL "CUDA")
  target_sources(mm_model_pokka_mini PRIVATE gpu_step.cc)
  target_compile_definitions(mm_model_pokka_mini PRIVATE MM_POKKA_GPU)
  target_link_libraries(mm_model_pokka_mini PUBLIC mm_kernels_gpu_pokka_mini)
elseif(APPLE)
  set(metal_step "${PROJECT_SOURCE_DIR}/kernels/gpu/pokka_mini/pokka_step.mm")
  set_source_files_properties("${metal_step}" PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-xobjective-c++;-fobjc-arc")
  target_sources(mm_model_pokka_mini PRIVATE gpu_step.cc "${metal_step}")
  target_include_directories(mm_model_pokka_mini PRIVATE "${PROJECT_SOURCE_DIR}/kernels/gpu/pokka_mini")
  target_compile_definitions(mm_model_pokka_mini PRIVATE MM_POKKA_GPU)
  target_link_libraries(mm_model_pokka_mini PRIVATE "-framework Metal" "-framework Foundation")
endif()
mm_target(mm_model_pokka_mini)
set_target_properties(mm_model_pokka_mini PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
