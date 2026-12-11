# models/kokoro/cuda: the vck-cuda backend of the kokoro plugin (RTX 3060). Included by the shared
# models/kokoro/CMakeLists.txt. CUDA builds only.
#   kokoro_cuda.cu   the forward (stage A + F0/N + decoder time-major packed; generator channel-major per request on
#                    the core vck conv family) with the kernels in kernels/gpu/kokoro/
#   backend_cuda.cc  vc::ModelInstance: G2P helper pool, cross-request batching, events
# Numerics: fp32 X tier. cuBLAS in pedantic fp32 mode (no TF32); no fast math (mm_cuda_target).
if(MM_GPU STREQUAL "CUDA")
  target_sources(mm_model_kokoro PRIVATE "${CMAKE_CURRENT_LIST_DIR}/backend_cuda.cc" "${CMAKE_CURRENT_LIST_DIR}/kokoro_cuda.cu")
  target_compile_definitions(mm_model_kokoro PRIVATE MM_KOKORO_HAS_CUDA=1)
  target_link_libraries(mm_model_kokoro PUBLIC vck CUDA::cublas CUDA::cudart_static)
  mm_cuda_target(mm_model_kokoro)
  set_target_properties(mm_model_kokoro PROPERTIES CUDA_VISIBILITY_PRESET hidden)
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/kokoro_cuda.cu" PROPERTIES COMPILE_OPTIONS "$<$<COMPILE_LANGUAGE:CUDA>:-O3;-Xptxas=-warn-spills>")
  # kokoro_abi_check: correctness + throughput driver through multimodal.h (determinism, batch invariance, closed loop).
  add_executable(kokoro_abi_check "${CMAKE_CURRENT_LIST_DIR}/tools/kokoro_abi_check.cc")
  target_link_libraries(kokoro_abi_check PRIVATE multimodal_core)
  mm_target(kokoro_abi_check)
  set_target_properties(kokoro_abi_check PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
endif()
