find_package(ggml 1.2 CONFIG REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../nemotron_asr/nemo_mel.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/../cohere_asr/pack_file.cmake")
add_library(mm_model_nemotron_diar OBJECT plugin.cc model.cc speaker_cache.cc turns.cc)
target_link_libraries(mm_model_nemotron_diar PUBLIC mm_core_iface mm_platform ggml::ggml mm_nemo_mel mm_gguf_pack
  multimodal::cpu_kernels)
# Packages with the cohere-asr runner, which installs this shared ggml and its CPU modules.
if(GGML_BACKEND_DL)
  target_compile_definitions(mm_model_nemotron_diar PRIVATE MM_COHERE_GGML_DISPATCH)
elseif(MM_GPU STREQUAL "CUDA")
  target_link_libraries(mm_model_nemotron_diar PUBLIC ggml::ggml-cuda)
elseif(MM_GPU STREQUAL "HIP")
  target_link_libraries(mm_model_nemotron_diar PUBLIC ggml::ggml-hip)
endif()
# GCC keeps the float comparisons in the CPU GELU's clamp as branches, and so does not vectorise it, without this.
set_source_files_properties(model.cc PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-fno-trapping-math>")
# The NDK's libc++ keeps std::jthread behind this flag.
if(ANDROID)
  target_compile_options(mm_model_nemotron_diar PRIVATE -fexperimental-library)
  target_link_options(mm_model_nemotron_diar INTERFACE -fexperimental-library)
endif()
mm_target(mm_model_nemotron_diar)
set_target_properties(mm_model_nemotron_diar PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
