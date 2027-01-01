# kernels/gpu/pokka_mini: Pokka Mini's decode frame. CUDA builds only; HIP builds run the ggml graph.
if(MM_GPU STREQUAL "CUDA")
  add_library(mm_kernels_gpu_pokka_mini STATIC pokka_step.cu)
  target_include_directories(mm_kernels_gpu_pokka_mini PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
  mm_cuda_target(mm_kernels_gpu_pokka_mini)
  set_target_properties(mm_kernels_gpu_pokka_mini PROPERTIES POSITION_INDEPENDENT_CODE ON CUDA_SEPARABLE_COMPILATION OFF)
  target_compile_options(mm_kernels_gpu_pokka_mini PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
  target_link_libraries(mm_kernels_gpu_pokka_mini PUBLIC CUDA::cudart_static)
endif()
