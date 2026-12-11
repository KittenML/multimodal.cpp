# models/turbo/cuda: the vck-cuda backend of chatterbox-turbo. X tier: fp32 FFMA, no TF32.
# Included by the shared models/turbo/CMakeLists.txt. Needs cuBLAS, cuFFT, cuDNN 9, libsoxr and nlohmann_json
# (apt: libcudnn9-dev-cuda-12 libsoxr-dev nlohmann-json3-dev).
if(MM_GPU STREQUAL "CUDA")
  set(_tcu "${CMAKE_CURRENT_LIST_DIR}")
  find_package(CUDAToolkit REQUIRED)
  find_package(nlohmann_json 3 REQUIRED)
  find_library(TURBO_CUDNN_LIB cudnn REQUIRED)
  find_path(TURBO_CUDNN_INC cudnn.h PATHS /usr/include /usr/include/x86_64-linux-gnu /usr/local/cuda/include REQUIRED)
  find_library(TURBO_SOXR_LIB soxr REQUIRED)
  find_path(TURBO_SOXR_INC soxr.h REQUIRED)
  add_library(mm_turbo_engine STATIC
    ${_tcu}/ops.cu ${_tcu}/s3gen.cu ${_tcu}/perth.cu ${_tcu}/turbo_t3.cu ${_tcu}/pack.cc ${_tcu}/tokenizer.cc
    ${_tcu}/engine.cc)
  target_include_directories(mm_turbo_engine PUBLIC "${_tcu}" "${TURBO_CUDNN_INC}" "${TURBO_SOXR_INC}")
  target_link_libraries(mm_turbo_engine PUBLIC mm_core_iface vck CUDA::cudart_static CUDA::cublas CUDA::cufft
    "${TURBO_CUDNN_LIB}" "${TURBO_SOXR_LIB}" nlohmann_json::nlohmann_json)
  mm_target(mm_turbo_engine)
  mm_cuda_target(mm_turbo_engine)
  set_target_properties(mm_turbo_engine PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  target_compile_options(mm_turbo_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr -O3>)
  target_sources(mm_model_turbo PRIVATE ${_tcu}/plugin_cuda.cc)
  target_link_libraries(mm_model_turbo PUBLIC mm_turbo_engine)
  target_compile_definitions(mm_model_turbo PRIVATE MM_TURBO_HAS_CUDA=1)
  set_target_properties(mm_model_turbo PROPERTIES POSITION_INDEPENDENT_CODE ON)
  # Lab / parity tool (not part of the library): synthesis, tokenizer and render parity, in-process benches.
  add_executable(turbo-cli ${_tcu}/turbo_cli.cc)
  target_link_libraries(turbo-cli PRIVATE mm_turbo_engine)
  mm_target(turbo-cli)
endif()
