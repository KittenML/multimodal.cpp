# kernels/hip/vieneu: VieNeu-specific HIP kernels: bf16 WMMA LM step kernels (vn_lm.hip) and the
# fp32 MOSS-Nano streaming codec kernels (vn_codec.hip). Consumed by models/vieneu/hip (mm_model_vieneu).
if(MM_GPU STREQUAL "HIP")
  add_library(mm_kernels_hip_vieneu STATIC vn_lm.hip vn_codec.hip)  # STATIC: object files of an OBJECT lib do not propagate through mm_model_vieneu
  target_include_directories(mm_kernels_hip_vieneu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
  mm_cuda_target(mm_kernels_hip_vieneu)
  target_compile_options(mm_kernels_hip_vieneu PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3>)
endif()
