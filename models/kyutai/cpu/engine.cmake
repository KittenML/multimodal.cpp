# Kyutai CPU engine library: pure C++ (no torch, no Python). Included by backend.cmake (plugin)
# and by the standalone tools project (CMakeLists.txt in this directory).
find_package(nlohmann_json 3.10 REQUIRED)
find_package(Threads REQUIRED)
find_path(MM_SPM_INCLUDE sentencepiece_processor.h REQUIRED)
find_library(MM_SPM_LIB NAMES sentencepiece REQUIRED)
set(_vc_kyutai_cpu_dir "${CMAKE_CURRENT_LIST_DIR}")
add_library(mm_kyutai_cpu_engine STATIC
  "${_vc_kyutai_cpu_dir}/src/engine.cc" "${_vc_kyutai_cpu_dir}/src/lm.cc" "${_vc_kyutai_cpu_dir}/src/mimi.cc"
  "${_vc_kyutai_cpu_dir}/src/st.cc" "${_vc_kyutai_cpu_dir}/src/text.cc" "${_vc_kyutai_cpu_dir}/src/util.cc")
target_include_directories(mm_kyutai_cpu_engine PUBLIC "${_vc_kyutai_cpu_dir}/src" ${MM_SPM_INCLUDE})
target_link_libraries(mm_kyutai_cpu_engine PUBLIC nlohmann_json::nlohmann_json Threads::Threads ${MM_SPM_LIB})
option(MM_KYUTAI_AUX_GGUF "Enable experimental Kyutai auxiliary GGUF loading" OFF)
if(MM_KYUTAI_AUX_GGUF)
  find_package(ggml CONFIG REQUIRED)
  target_link_libraries(mm_kyutai_cpu_engine PRIVATE ggml::ggml)
  target_compile_definitions(mm_kyutai_cpu_engine PRIVATE MM_KYUTAI_AUX_GGUF)
endif()
target_compile_features(mm_kyutai_cpu_engine PUBLIC cxx_std_17)
# fp-contract off: no compiler-fused multiply-adds outside the explicit FMA kernels (matches the reference's rounding
# in RoPE, norms and elementwise ops); x86-64 AVX2/FMA build.
if(MSVC)
  target_compile_options(mm_kyutai_cpu_engine PRIVATE /O2 /arch:AVX2 /fp:strict)
  target_include_directories(mm_kyutai_cpu_engine PRIVATE "${_vc_kyutai_cpu_dir}/../../../core/include")
else()
  target_compile_options(mm_kyutai_cpu_engine PRIVATE -O3 -mavx2 -mfma -mf16c -ffp-contract=off -fno-math-errno)
endif()
set_target_properties(mm_kyutai_cpu_engine PROPERTIES POSITION_INDEPENDENT_CODE ON)
