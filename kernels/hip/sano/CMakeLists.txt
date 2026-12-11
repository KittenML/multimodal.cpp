# kernels/hip/sano: the Sano HIP kernels.
# Direct-conv / polyphase ConvT / fused post kernels for the frame stage and decoder, FP32 FFMA only (X tier).
# Built only when the GPL Sano plugin is enabled on a HIP build. STATIC (not OBJECT) so the objects reach
# libmultimodal through mm_model_sano's link interface (CMake links OBJECT-library objects only one level deep).
if(NOT MM_GPU STREQUAL "HIP" OR NOT "sano" IN_LIST MM_MODELS)
  return()
endif()
find_package(hip REQUIRED CONFIG)
add_library(mm_kernels_hip_sano STATIC sano_gpu.hip)
set_source_files_properties(sano_gpu.hip PROPERTIES LANGUAGE HIP)
target_include_directories(mm_kernels_hip_sano PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
  "${PROJECT_SOURCE_DIR}/models/sano/hip/src")
target_link_libraries(mm_kernels_hip_sano PUBLIC hip::host)
target_compile_options(mm_kernels_hip_sano PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3>)
mm_cuda_target(mm_kernels_hip_sano)
