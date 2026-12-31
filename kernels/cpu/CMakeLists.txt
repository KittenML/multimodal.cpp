# Multimodal.cpp CPU libraries:
#   mm_platform  CPU features + thread pool   (core/platform)
#   mm_numerics  PCG64, Philox, portable math  (core/numerics)
#   mm_cpu       GEMM, conv1d, LSTM kernels    (kernels/cpu/{include,src})
# Plugins link mm_cpu. No global -march: the portable TUs must run on any x86-64 / AArch64; only the *_avx2.cpp
# TUs get -mavx2 -mfma. -ffp-contract=off everywhere: the numerics contract fixes every rounding (kernels.h).
set(_vc_cpu_root "${PROJECT_SOURCE_DIR}")
set(_vc_cpu_opts -O3 -ffp-contract=off -fno-math-errno -Wall -Wextra -Wno-unused-parameter)

function(_vc_cpu_lib_flags target)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND MSVC)
    # clang-cl ignores both flags spelled that way (and contracts by default); CMake's /O2 already gives it -O3.
    target_compile_options(${target} PRIVATE /clang:-ffp-contract=off /clang:-fno-math-errno)
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE ${_vc_cpu_opts})
    if(MM_SANITIZE_FLAGS)
      target_compile_options(${target} PRIVATE ${MM_SANITIZE_FLAGS} -fno-omit-frame-pointer)
      target_link_options(${target} INTERFACE ${MM_SANITIZE_FLAGS})
    endif()
  elseif(MSVC)
    target_compile_options(${target} PRIVATE /fp:strict)
  endif()
  target_compile_features(${target} PUBLIC cxx_std_20)
  set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
endfunction()

add_library(mm_platform STATIC
  "${_vc_cpu_root}/core/platform/src/cpu_features.cpp"
  "${_vc_cpu_root}/core/platform/src/thread_pool.cpp")
target_include_directories(mm_platform PUBLIC "${_vc_cpu_root}/core/platform/include")
target_link_libraries(mm_platform PUBLIC Threads::Threads)
_vc_cpu_lib_flags(mm_platform)

add_library(mm_numerics STATIC "${_vc_cpu_root}/core/numerics/src/pcg64.cpp")
target_include_directories(mm_numerics PUBLIC "${_vc_cpu_root}/core/numerics/include")
_vc_cpu_lib_flags(mm_numerics)

set(_vc_cpu_src gemm.cpp conv1d.cpp gemm_avx2.cpp conv1d_avx2.cpp neon.cpp lstm.cpp lstm_avx2.cpp)
list(TRANSFORM _vc_cpu_src PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/src/")
add_library(mm_cpu STATIC ${_vc_cpu_src})
target_include_directories(mm_cpu PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(mm_cpu PUBLIC mm_platform mm_numerics)
_vc_cpu_lib_flags(mm_cpu)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  if(MSVC)
    set(_vc_avx2_options /arch:AVX2)
  else()
    set(_vc_avx2_options -mavx2 -mfma)
  endif()
  set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/src/gemm_avx2.cpp" "${CMAKE_CURRENT_SOURCE_DIR}/src/conv1d_avx2.cpp"
                              "${CMAKE_CURRENT_SOURCE_DIR}/src/lstm_avx2.cpp" PROPERTIES COMPILE_OPTIONS "${_vc_avx2_options}")
endif()
add_library(multimodal::cpu_kernels ALIAS mm_cpu)

if(MM_BUILD_TESTS)
  add_executable(mm_cpu_tests "${_vc_cpu_root}/tests/cpu/test_kernels.cpp")
  target_link_libraries(mm_cpu_tests PRIVATE mm_cpu)
  _vc_cpu_lib_flags(mm_cpu_tests)
  # One test per part, so that ctest -j runs them side by side. Together they run everything `mm_cpu_tests` runs.
  foreach(part conv0 conv1 conv2 conv3 gemm rest)  # longest first
    add_test(NAME mm_cpu_tests_${part} COMMAND mm_cpu_tests ${part})
    # COST: ctest -j starts the longest tests first.
    set_tests_properties(mm_cpu_tests_${part} PROPERTIES LABELS cpu TIMEOUT 600 COST 100)
    if(MSVC OR MM_SANITIZE)
      # Preserve the exhaustive scalar FMA and thread-count cases under MSVC and the sanitizers.
      set_tests_properties(mm_cpu_tests_${part} PROPERTIES TIMEOUT 3600)
    endif()
  endforeach()
  add_executable(mm_cpu_bench "${_vc_cpu_root}/tools/bench/cpu/mm_bench.cpp")
  target_link_libraries(mm_cpu_bench PRIVATE mm_cpu)
  _vc_cpu_lib_flags(mm_cpu_bench)
  # Server-shape thread-pool bench: k request threads on one shared v2 pool vs private pools.
  add_executable(mm_pool_bench "${_vc_cpu_root}/tools/bench/cpu/pool_bench.cpp")
  target_link_libraries(mm_pool_bench PRIVATE mm_cpu)
  _vc_cpu_lib_flags(mm_pool_bench)
endif()
