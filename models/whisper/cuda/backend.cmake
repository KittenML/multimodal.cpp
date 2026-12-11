# models/whisper/cuda/backend.cmake: the CUDA backend ("vck-cuda") of the whisper-turbo plugin.
# Included by models/whisper/CMakeLists.txt (shared). Builds only with MM_GPU=CUDA.
#
# Device code (engine.cu, the FlashAttention-2 glue and its hdim64 fp16 forward kernel) goes into a static library
# built for the sm_80+ entries of MM_CUDA_ARCHS only (FA2 needs cp.async / mma.m16n8k16); the host code (plugin,
# transcribe() port, tokenizer) is added to mm_model_whisper. load_cuda refuses devices below 8.0.
#
# FlashAttention-2 v2.6.3 and CUTLASS v3.5.1 (both BSD-3) are compiled from source: set MM_WHISPER_FA2_DIR /
# MM_WHISPER_CUTLASS_DIR to checkouts, or leave them empty to fetch the pinned tags at configure time.
if(MM_GPU STREQUAL "CUDA" AND NOT WIN32)
  set(_vcw_dir "${CMAKE_CURRENT_LIST_DIR}")
  set(MM_WHISPER_FA2_DIR "" CACHE PATH "flash-attention v2.6.3 checkout (empty = fetch)")
  set(MM_WHISPER_CUTLASS_DIR "" CACHE PATH "cutlass v3.5.1 checkout (empty = fetch)")
  if(NOT MM_WHISPER_FA2_DIR OR NOT MM_WHISPER_CUTLASS_DIR)
    include(FetchContent)
    if(NOT MM_WHISPER_FA2_DIR)
      FetchContent_Declare(vcw_fa2 GIT_REPOSITORY https://github.com/Dao-AILab/flash-attention.git GIT_TAG v2.6.3
                           GIT_SHALLOW TRUE GIT_SUBMODULES "")
      FetchContent_GetProperties(vcw_fa2)
      if(NOT vcw_fa2_POPULATED)
        FetchContent_Populate(vcw_fa2)
      endif()
      set(MM_WHISPER_FA2_DIR "${vcw_fa2_SOURCE_DIR}" CACHE PATH "" FORCE)
    endif()
    if(NOT MM_WHISPER_CUTLASS_DIR)
      FetchContent_Declare(vcw_cutlass GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git GIT_TAG v3.5.1
                           GIT_SHALLOW TRUE GIT_SUBMODULES "")
      FetchContent_GetProperties(vcw_cutlass)
      if(NOT vcw_cutlass_POPULATED)
        FetchContent_Populate(vcw_cutlass)
      endif()
      set(MM_WHISPER_CUTLASS_DIR "${vcw_cutlass_SOURCE_DIR}" CACHE PATH "" FORCE)
    endif()
  endif()
  set(_vcw_fa2_kernel "${MM_WHISPER_FA2_DIR}/csrc/flash_attn/src/flash_fwd_hdim64_fp16_sm80.cu")
  if(NOT EXISTS "${_vcw_fa2_kernel}")
    message(FATAL_ERROR "whisper-turbo (vck-cuda): ${_vcw_fa2_kernel} not found (MM_WHISPER_FA2_DIR)")
  endif()

  # sm_80+ subset of the shared arch list ("61-real;75-real;80;86;..." -> "80;86;...").
  set(_vcw_archs "")
  foreach(_a IN LISTS MM_CUDA_ARCHS)
    string(REGEX MATCH "^[0-9]+" _n "${_a}")
    if(_n AND _n GREATER_EQUAL 80)
      list(APPEND _vcw_archs "${_a}")
    endif()
  endforeach()
  if(NOT _vcw_archs)
    message(FATAL_ERROR "whisper-turbo (vck-cuda) needs an sm_80+ entry in MM_CUDA_ARCHS (got ${MM_CUDA_ARCHS})")
  endif()

  find_package(ZLIB REQUIRED)
  add_library(mm_whisper_cuda_dev STATIC
    "${_vcw_dir}/engine.cu" "${_vcw_dir}/gemm_gelu.cu" "${_vcw_dir}/decode_gemm.cu" "${_vcw_dir}/fa2_glue.cu" "${_vcw_dir}/fa2_m64.cu" "${_vcw_fa2_kernel}")
  set_target_properties(mm_whisper_cuda_dev PROPERTIES
    CUDA_ARCHITECTURES "${_vcw_archs}" CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON CUDA_RUNTIME_LIBRARY Static
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden CUDA_VISIBILITY_PRESET hidden)
  target_include_directories(mm_whisper_cuda_dev PRIVATE "${_vcw_dir}")
  target_compile_definitions(mm_whisper_cuda_dev PUBLIC VCW_EMBEDDED_CUDA=1)
  target_compile_options(mm_whisper_cuda_dev PRIVATE
    "$<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;--expt-extended-lambda;-lineinfo>")
  # Our kernels: IEEE numerics (no fast math, no FTZ), as kt2n. FA2: upstream's own flags (built with fast math
  # upstream and in PyTorch), so its numerics match the reference's SDPA flash backend.
  set_source_files_properties("${_vcw_dir}/engine.cu" PROPERTIES COMPILE_OPTIONS "--ftz=false;--prec-div=true;--prec-sqrt=true")
  set_source_files_properties("${_vcw_dir}/gemm_gelu.cu" "${_vcw_dir}/decode_gemm.cu" PROPERTIES COMPILE_OPTIONS "--ftz=false;--prec-div=true;--prec-sqrt=true"
    INCLUDE_DIRECTORIES "${MM_WHISPER_CUTLASS_DIR}/include")
  set_source_files_properties("${_vcw_dir}/fa2_glue.cu" "${_vcw_dir}/fa2_m64.cu" "${_vcw_fa2_kernel}" PROPERTIES
    COMPILE_OPTIONS "--use_fast_math;-U__CUDA_NO_HALF_OPERATORS__;-U__CUDA_NO_HALF_CONVERSIONS__"
    INCLUDE_DIRECTORIES "${MM_WHISPER_FA2_DIR}/csrc/flash_attn/src;${MM_WHISPER_CUTLASS_DIR}/include;${_vcw_dir}/third_party/fa2_shim")
  target_link_libraries(mm_whisper_cuda_dev PUBLIC CUDA::cudart_static CUDA::cublasLt)

  target_sources(mm_model_whisper PRIVATE
    "${_vcw_dir}/plugin_cuda.cc" "${_vcw_dir}/transcribe.cc" "${_vcw_dir}/tokenizer.cc")
  target_include_directories(mm_model_whisper PRIVATE "${_vcw_dir}")
  target_compile_definitions(mm_model_whisper PRIVATE MM_WHISPER_HAS_CUDA=1)
  target_link_libraries(mm_model_whisper PUBLIC mm_whisper_cuda_dev ZLIB::ZLIB CUDA::cudart_static)
endif()
if(MM_GPU STREQUAL "CUDA")
  # Golden test through the public ABI (PLUGIN READY check): vcw_abi_check --pack ... --golden ... --fixtures ...
  add_executable(vcw_abi_check "${CMAKE_CURRENT_LIST_DIR}/tools/abi_check.cc")
  target_link_libraries(vcw_abi_check PRIVATE multimodal_core Threads::Threads)
  set_target_properties(vcw_abi_check PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
endif()
