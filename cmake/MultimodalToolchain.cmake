# Languages, numerics and ISA flags for the native core.

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_C_STANDARD 11)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
if(NOT DEFINED CMAKE_ARCHIVE_OUTPUT_DIRECTORY)
  set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()
if(NOT DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY)
  set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
endif()
if(NOT DEFINED CMAKE_RUNTIME_OUTPUT_DIRECTORY)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

# Reject flags that change floating-point results.
foreach(_var IN ITEMS CMAKE_C_FLAGS CMAKE_CXX_FLAGS CMAKE_CXX_FLAGS_RELEASE CMAKE_CXX_FLAGS_RELWITHDEBINFO)
  if("${${_var}}" MATCHES "(-ffast-math|-Ofast|-funsafe-math-optimizations|-ffinite-math-only)")
    message(FATAL_ERROR "${_var} contains '${CMAKE_MATCH_1}'; Multimodal.cpp needs exact IEEE numerics")
  endif()
endforeach()

# Set the default architecture lists before CMake probes the toolchain.
if(MM_GPU STREQUAL "CUDA")
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89;90;100;120" CACHE STRING "CUDA architectures")
  endif()
  set(MM_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
elseif(MM_GPU STREQUAL "HIP")
  if(NOT DEFINED CMAKE_HIP_ARCHITECTURES)
    set(CMAKE_HIP_ARCHITECTURES "gfx1100" CACHE STRING "AMD GPU targets")
  endif()
  set(MM_HIP_ARCHS "${CMAKE_HIP_ARCHITECTURES}")
  enable_language(HIP)
endif()

# CPU ISA flags for Multimodal.cpp CPU kernels (kernels/cpu, models/kitten_tts/tts08). x86: AVX2 = x86-64-v3 (AVX2, FMA, F16C,
# BMI2): the Zen 2 lane CPU and every Haswell+ host. ARM: Armv8.0 baseline; dotprod / i8mm kernels are compiled
# per function with target attributes and picked at run time (vc/platform.h), so one library serves every phone.
set(MM_CPU_FLAGS "")
if(MM_CPU_ISA STREQUAL "AVX2")
  if(MSVC)
    set(MM_CPU_FLAGS /arch:AVX2)
  else()
    set(MM_CPU_FLAGS -mavx2 -mfma -mf16c -mbmi2)
  endif()
elseif(MM_CPU_ISA STREQUAL "NEON")
  if(NOT ANDROID AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    set(MM_CPU_FLAGS -march=armv8-a)
  endif()
endif()

# mm_target(<target>): Multimodal.cpp code defaults: warnings, no FP contraction on the host, ISA flags.
function(mm_target target)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND MSVC)
    # clang-cl ignores -ffp-contract=off and reads -Wall as every warning. Its floating-point model is precise by default.
    # Windows aligns stacks to 16 bytes only and Clang keeps 32- and 64-byte registers there: without -mstackrealign a
    # value that lies across a 4 KB page slows the thread's kernel for as long as the thread lives.
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:C,CXX>:/W4;/utf-8;/clang:-ffp-contract=off;/clang:-mstackrealign>")
  elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:C,CXX>:-Wall -Wextra -Wno-unused-parameter -ffp-contract=off>)
    if(MM_WERROR)
      target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:-Werror>)
    endif()
    if(MM_SANITIZE_FLAGS)
      target_compile_options(${target} PRIVATE ${MM_SANITIZE_FLAGS} -fno-omit-frame-pointer)
      target_link_options(${target} PRIVATE ${MM_SANITIZE_FLAGS})
    endif()
  elseif(MSVC)
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:/W4;/fp:precise;/utf-8>")
  endif()
  if(MM_CPU_FLAGS)
    target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:C,CXX>:${MM_CPU_FLAGS}>)
  endif()
  target_compile_features(${target} PUBLIC cxx_std_20)
endfunction()

# mm_cuda_target(<target>): CUDA/HIP device code with precise floating-point settings.
function(mm_cuda_target target)
  if(MM_GPU STREQUAL "CUDA")
    set_target_properties(${target} PROPERTIES CUDA_ARCHITECTURES "${MM_CUDA_ARCHS}" CUDA_RUNTIME_LIBRARY Static
      CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON)
    target_compile_options(${target} PRIVATE
      $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --ftz=false --prec-div=true --prec-sqrt=true>)
  elseif(MM_GPU STREQUAL "HIP")
    set_target_properties(${target} PROPERTIES HIP_ARCHITECTURES "${MM_HIP_ARCHS}" HIP_STANDARD 20)
    target_compile_options(${target} PRIVATE
      "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-Xarch_device -ffp-contract=fast-honor-pragmas>"
      "$<$<COMPILE_LANGUAGE:HIP>:-fhip-fp32-correctly-rounded-divide-sqrt;-fno-gpu-flush-denormals-to-zero;-fno-fast-math>")
  endif()
endfunction()

function(mm_print_summary)
  message(STATUS "multimodal ${PROJECT_VERSION}: ${CMAKE_BUILD_TYPE}, ${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
  message(STATUS "multimodal: MM_GPU=${MM_GPU} MM_CPU_ISA=${MM_CPU_ISA} (${MM_CPU_FLAGS}) MM_MODELS=${MM_MODELS} MM_GPL=${MM_GPL}")
  if(MM_GPU STREQUAL "CUDA")
    message(STATUS "multimodal: CUDA archs ${MM_CUDA_ARCHS}")
  elseif(MM_GPU STREQUAL "HIP")
    message(STATUS "multimodal: HIP archs ${MM_HIP_ARCHS}")
  endif()
endfunction()
