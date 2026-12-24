find_package(ggml 1.2 CONFIG REQUIRED)
add_library(mm_model_ast_audioset OBJECT plugin.cc ast.cc frontend.cc)
target_link_libraries(mm_model_ast_audioset PUBLIC mm_core_iface mm_platform ggml::ggml)
# Packages with the cohere-asr runner, which installs this shared ggml and its CPU modules.
if(GGML_BACKEND_DL)
  target_compile_definitions(mm_model_ast_audioset PRIVATE MM_COHERE_GGML_DISPATCH)
elseif(MM_GPU STREQUAL "CUDA")
  target_link_libraries(mm_model_ast_audioset PUBLIC ggml::ggml-cuda)
elseif(MM_GPU STREQUAL "HIP")
  target_link_libraries(mm_model_ast_audioset PUBLIC ggml::ggml-hip)
endif()
# GCC keeps the float comparisons in the CPU GELU's clamp as branches, and so does not vectorise it, without this.
set_source_files_properties(ast.cc PROPERTIES COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-fno-trapping-math>")
if(APPLE)
  target_link_libraries(mm_model_ast_audioset PUBLIC "-framework Accelerate")  # ../apple_sgemm.h
endif()
mm_target(mm_model_ast_audioset)
set_target_properties(mm_model_ast_audioset PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
