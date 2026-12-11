# models/kokoro/hip: the vck-hip backend (RX 7900 XTX). Included by the shared models/kokoro/CMakeLists.txt.
# Own HIP kernels (kernels/hip/kokoro); rocBLAS is linked only for the KK_GEMM=blas comparison mode (the default k_gemm
# path never calls it).
if(MM_GPU STREQUAL "HIP")
  find_package(hip REQUIRED CONFIG)
  find_package(rocblas REQUIRED CONFIG)
  target_sources(mm_model_kokoro PRIVATE ${CMAKE_CURRENT_LIST_DIR}/backend_hip.cc ${CMAKE_CURRENT_LIST_DIR}/kokoro_hip.cpp)
  set_source_files_properties(${CMAKE_CURRENT_LIST_DIR}/kokoro_hip.cpp PROPERTIES LANGUAGE HIP)
  target_compile_definitions(mm_model_kokoro PRIVATE MM_KOKORO_HAS_HIP=1)
  mm_cuda_target(mm_model_kokoro)  # kt2n exact-numerics device flags: no FTZ, IEEE div/sqrt, no fast math
  target_link_libraries(mm_model_kokoro PUBLIC hip::host roc::rocblas)
  # kokoro_abi_check: correctness + throughput driver through multimodal.h (determinism, batch invariance, closed loop).
  add_executable(kokoro_abi_check ${CMAKE_CURRENT_LIST_DIR}/tools/kokoro_abi_check.cc)
  target_link_libraries(kokoro_abi_check PRIVATE multimodal_core)
  mm_target(kokoro_abi_check)
  set_target_properties(kokoro_abi_check PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
endif()
