# kernels/gpu/vieneu: VieNeu-TTS v3 Turbo CUDA kernels. CUDA builds only: kernels/CMakeLists.txt
# also walks kernels/gpu/* in HIP builds, where the HIP lane provides its own kernels/hip/vieneu.
if(MM_GPU STREQUAL "CUDA")
  add_library(mm_kernels_gpu_vieneu STATIC vn_lm.cu vn_codec.cu)
  target_include_directories(mm_kernels_gpu_vieneu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
  mm_cuda_target(mm_kernels_gpu_vieneu)
  set_target_properties(mm_kernels_gpu_vieneu PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)
  target_compile_options(mm_kernels_gpu_vieneu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
  # the fp32 codec rounds like torch's eager kernels: one rounding per op, no FMA contraction
  set_source_files_properties(vn_codec.cu PROPERTIES COMPILE_OPTIONS "--fmad=false")
  target_link_libraries(mm_kernels_gpu_vieneu PUBLIC CUDA::cudart_static)
endif()
