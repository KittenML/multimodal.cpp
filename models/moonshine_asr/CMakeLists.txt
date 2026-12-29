find_package(ggml 1.2 CONFIG REQUIRED)
add_library(mm_model_moonshine_asr OBJECT plugin.cc model.cc)
target_link_libraries(mm_model_moonshine_asr PUBLIC mm_core_iface mm_platform ggml::ggml)
# Packages with the cohere-asr runner, which installs this shared ggml and its CPU modules.
if(GGML_BACKEND_DL)
  target_compile_definitions(mm_model_moonshine_asr PRIVATE MM_COHERE_GGML_DISPATCH)
elseif(MM_GPU STREQUAL "CUDA")
  target_link_libraries(mm_model_moonshine_asr PUBLIC ggml::ggml-cuda)
elseif(MM_GPU STREQUAL "HIP")
  target_link_libraries(mm_model_moonshine_asr PUBLIC ggml::ggml-hip)
endif()
if(APPLE)
  target_link_libraries(mm_model_moonshine_asr PUBLIC "-framework Accelerate")  # ../apple_sgemm.h
endif()
mm_target(mm_model_moonshine_asr)
set_target_properties(mm_model_moonshine_asr PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
# GCC keeps the float comparisons in the CPU GELU's clamp as branches, and so does not vectorise it, without this.
set_source_files_properties(model.cc PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-fno-trapping-math>")
