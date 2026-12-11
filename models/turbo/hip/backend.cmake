# models/turbo/hip: the HIP backend of the chatterbox-turbo plugin (lanes.json backend "vck-hip").
# Included by the shared models/turbo/CMakeLists.txt; adds sources to mm_model_turbo only in HIP builds.
if(MM_GPU STREQUAL "HIP")
  find_package(rocblas REQUIRED CONFIG PATHS /opt/rocm)
  find_package(hip REQUIRED CONFIG PATHS /opt/rocm)
  set(_th "${CMAKE_CURRENT_LIST_DIR}")
  set(_th_hip "${_th}/turbo_t3.cu" "${_th}/s3gen.cu" "${_th}/turbo_hip.cc" "${_th}/t3_pack.cc" "${_th}/perth.cc")
  find_library(MM_SOXR_LIB soxr REQUIRED)  # libsoxr (LGPL-2.1, dynamically linked): Perth's resampler, as python-soxr
  set_source_files_properties(${_th_hip} PROPERTIES LANGUAGE HIP)
  # X tier: FP32 everywhere, no fast math. The render follows the reference's two-rounding elementwise order.
  set_source_files_properties("${_th}/s3gen.cu" PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-fno-fast-math")
  target_sources(mm_model_turbo PRIVATE ${_th_hip} "${_th}/pack.cc" "${_th}/pack_gguf.cc" "${_th}/text.cc")
  set_target_properties(mm_model_turbo PROPERTIES HIP_ARCHITECTURES "${MM_HIP_ARCHS}" HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(mm_model_turbo PRIVATE MM_TURBO_HAS_HIP=1 MM_HIP=1)
  target_compile_options(mm_model_turbo PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-value -Wno-unused-parameter>)
  target_link_libraries(mm_model_turbo PUBLIC vck roc::rocblas hip::host ${MM_SOXR_LIB})
  # Parity / bench C API for the developer tools (never the serving path): -DMM_TURBO_HIP_DEV=ON.
  option(MM_TURBO_HIP_DEV "Build libturbo_hip_dev.so for models/turbo/hip/tools" OFF)
  if(MM_TURBO_HIP_DEV)
    set_source_files_properties("${_th}/dev_api.cc" PROPERTIES LANGUAGE HIP)
    add_library(turbo_hip_dev SHARED "${_th}/dev_api.cc" "${_th}/turbo_t3.cu" "${_th}/s3gen.cu" "${_th}/t3_pack.cc"
      "${_th}/perth.cc" "${_th}/pack.cc" "${_th}/pack_gguf.cc" "${_th}/text.cc"
      "${PROJECT_SOURCE_DIR}/core/src/registry/json_lite.cc")
    set_target_properties(turbo_hip_dev PROPERTIES HIP_ARCHITECTURES "${MM_HIP_ARCHS}" HIP_STANDARD 17)
    target_compile_definitions(turbo_hip_dev PRIVATE MM_HIP=1 MM_TURBO_HAS_HIP=1)
    target_compile_options(turbo_hip_dev PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -Wno-unused-result -Wno-unused-value>)
    target_include_directories(turbo_hip_dev PRIVATE "${_th}")
    target_link_libraries(turbo_hip_dev PRIVATE vck roc::rocblas hip::host ${MM_SOXR_LIB})
  endif()
endif()
