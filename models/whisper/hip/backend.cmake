# models/whisper/hip/backend.cmake: the HIP backend ("vck-hip") of the whisper-turbo plugin.
# Included by models/whisper/CMakeLists.txt (shared). Builds only with MM_GPU=HIP.
if(MM_GPU STREQUAL "HIP")
  find_package(hip REQUIRED)
  find_package(hipblas REQUIRED)
  find_package(hipblaslt REQUIRED)
  set(_vcw_hip_dir "${CMAKE_CURRENT_LIST_DIR}")
  # The lane's HIP kernels (kernels/hip/whisper, registered in its kernels.def) are compiled straight into this OBJECT
  # library: objects of an OBJECT library reached only transitively are not linked into libmultimodal.
  set(_vcw_kernels "${PROJECT_SOURCE_DIR}/kernels/hip/whisper/whisper_kernels.hip")
  # engine.cc holds host and device code (HIP runtime, __half): compile it as HIP with the same host flags as the
  # lane's parity build (hip/build_hip.sh: -Xarch_host -mavx2 -mfma), so the log-mel and beam search numerics match.
  set_source_files_properties("${_vcw_hip_dir}/engine.cc" "${_vcw_kernels}" PROPERTIES LANGUAGE HIP)
  target_sources(mm_model_whisper PRIVATE "${_vcw_hip_dir}/engine.cc" "${_vcw_hip_dir}/plugin_hip.cc" "${_vcw_kernels}")
  target_include_directories(mm_model_whisper PRIVATE "${_vcw_hip_dir}" "${PROJECT_SOURCE_DIR}/kernels/hip/whisper")
  target_compile_definitions(mm_model_whisper PRIVATE MM_WHISPER_HAS_HIP=1)
  target_compile_options(mm_model_whisper PRIVATE
    "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xarch_host -mavx2>" "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xarch_host -mfma>"
    "$<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-result>")
  mm_cuda_target(mm_model_whisper)
  set_target_properties(mm_model_whisper PROPERTIES HIP_VISIBILITY_PRESET hidden)
  target_link_libraries(mm_model_whisper PUBLIC roc::hipblas roc::hipblaslt hip::host)

  # ABI-level parity / closed-loop driver (per-backend target names: the CPU backend builds in the same x86 HIP build) (links only libmultimodal and multimodal.h)
  add_executable(vcw_hip_abi_check "${_vcw_hip_dir}/tools/vcw_abi_check.cc")
  target_link_libraries(vcw_hip_abi_check PRIVATE multimodal_core Threads::Threads)
  # vcwhisper.h-compatible shim over the public ABI (board HTTP front -> ctypes -> multimodal.h -> plugin)
  add_library(vcw_hip_abi_shim SHARED "${_vcw_hip_dir}/tools/vcw_abi_shim.cc")
  target_link_libraries(vcw_hip_abi_shim PRIVATE multimodal_core)
  set_target_properties(vcw_hip_abi_shim PROPERTIES CXX_VISIBILITY_PRESET hidden BUILD_RPATH_USE_ORIGIN ON)
endif()
