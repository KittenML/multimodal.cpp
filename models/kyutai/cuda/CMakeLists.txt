# models/kyutai/cuda: Kyutai TTS 1.6B on the native CUDA engine. bf16 X tier; sentencepiece for the text
# front end (Apache-2.0, system package libsentencepiece-dev or SENTENCEPIECE_ROOT).
if(NOT MM_GPU STREQUAL "CUDA")
  message(FATAL_ERROR "models/kyutai needs MM_GPU=CUDA")
endif()
find_package(CUDAToolkit REQUIRED)
find_path(KY_SPM_INCLUDE sentencepiece_processor.h HINTS ${SENTENCEPIECE_ROOT}/include)
find_library(KY_SPM_LIB sentencepiece HINTS ${SENTENCEPIECE_ROOT}/lib)
if(NOT KY_SPM_INCLUDE OR NOT KY_SPM_LIB)
  message(FATAL_ERROR "models/kyutai needs sentencepiece (apt install libsentencepiece-dev or set SENTENCEPIECE_ROOT)")
endif()

# The engine (CUDA kernels + C++ host program), shared by the plugin and the development CLI.
option(MM_KYUTAI_SHARED_CUBLAS "Link Kyutai with the shared cuBLAS shipped in the release" OFF)
set(_ky_blas CUDA::cublas_static CUDA::cublasLt_static)
if(MM_KYUTAI_SHARED_CUBLAS)
  set(_ky_blas CUDA::cublas CUDA::cublasLt)
endif()
add_library(kyutai_engine STATIC kernels.cu engine.cu pack.cc text.cc)
target_include_directories(kyutai_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  PRIVATE ${KY_SPM_INCLUDE})
target_link_libraries(kyutai_engine PUBLIC ${_ky_blas} CUDA::cudart_static ${KY_SPM_LIB} Threads::Threads)
target_link_libraries(kyutai_engine PRIVATE mm_core_iface)
set_target_properties(kyutai_engine PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
  CUDA_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
target_compile_features(kyutai_engine PUBLIC cxx_std_20)
mm_cuda_target(kyutai_engine)
target_compile_options(kyutai_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>)

add_library(mm_model_kyutai OBJECT plugin.cc)
target_link_libraries(mm_model_kyutai PUBLIC mm_core_iface kyutai_engine)
mm_target(mm_model_kyutai)
set_target_properties(mm_model_kyutai PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
  POSITION_INDEPENDENT_CODE ON)

add_executable(ky_cli ../tools/ky_cli.cc)
target_link_libraries(ky_cli PRIVATE kyutai_engine)
target_compile_features(ky_cli PRIVATE cxx_std_20)
