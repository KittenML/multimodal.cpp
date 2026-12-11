# models/sano/cpu/backend.cmake: the Sano CPU backend (lanes.json backend "cpu-sano"), included by the
# shared models/sano/CMakeLists.txt. CPU-only builds (MM_GPU=OFF); the CUDA/HIP builds
# carry their own Sano backends. The engine sources are the shared CPU engine in models/sano/src/ (owner sano-cpu;
# kernels.cpp = x86-64 AVX2+FMA, kernels_neon.cpp = AArch64 NEON from sano-phone, same numerics contract).
# No include directory is exported: src/ has a sched.h, which would shadow <sched.h> for every pthread user.
if(MM_GPU STREQUAL "OFF")
  set(_sano_dir "${CMAKE_CURRENT_SOURCE_DIR}")
  execute_process(COMMAND git -C "${_sano_dir}" rev-parse --short=12 HEAD OUTPUT_VARIABLE _sano_git
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  execute_process(COMMAND git -C "${_sano_dir}" status --porcelain src cpu OUTPUT_VARIABLE _sano_dirty
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_sano_dirty)
    set(_sano_git "${_sano_git}-dirty")
  endif()
  if(NOT _sano_git AND EXISTS "${_sano_dir}/cpu/GIT_VERSION")
    file(STRINGS "${_sano_dir}/cpu/GIT_VERSION" _sano_git LIMIT_COUNT 1)
  endif()
  if(MM_CPU_ISA STREQUAL "NEON" OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_sano_kernels "${_sano_dir}/src/kernels_neon.cpp")
    # Android: the package baseline the CLI requires (dotprod + fp16), as for every Android runner.
    if(ANDROID)
      set(_sano_isa -march=armv8.2-a+dotprod+fp16)
    else()
      set(_sano_isa "")
    endif()
  else()
    set(_sano_kernels "${_sano_dir}/src/kernels.cpp")
    set(_sano_isa -mavx2 -mfma)
  endif()
  # eSpeak-ng is dlopen()ed at run time by the front end: nothing GPL is linked (the build is GPL for the weights).
  add_library(mm_sano_cpu_engine STATIC "${_sano_dir}/src/model.cpp" "${_sano_dir}/src/frontend.cpp"
              "${_sano_dir}/src/sched.cpp" ${_sano_kernels})
  if(APPLE AND _sano_kernels MATCHES "kernels_neon\\.cpp$")
    include(CheckCXXSourceCompiles)
    check_cxx_source_compiles([=[
      #include <arm_sme.h>
      #include <arm_sve.h>
      __arm_new("za") __arm_locally_streaming __attribute__((target("sme")))
      static int test_sme() { svzero_za(); return svcntw(); }
      int main() { return test_sme(); }
    ]=] MM_SANO_HAS_APPLE_SME)
    if(MM_SANO_HAS_APPLE_SME)
      target_compile_definitions(mm_sano_cpu_engine PRIVATE SANO_USE_APPLE_SME=1)
    endif()
  endif()
  target_link_libraries(mm_sano_cpu_engine PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
  target_compile_definitions(mm_sano_cpu_engine PUBLIC SANO_GIT="${_sano_git}")
  # Numerics: explicit FMA intrinsics only; no implicit contraction, no fast-math (src/kernels.h contract).
  if(MSVC)
    target_compile_options(mm_sano_cpu_engine PRIVATE /O2 /arch:AVX2 /fp:strict)
  else()
    target_compile_options(mm_sano_cpu_engine PRIVATE -O3 ${_sano_isa} -ffp-contract=off -fno-fast-math)
  endif()
  set_target_properties(mm_sano_cpu_engine PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  mm_target(mm_sano_cpu_engine)
  target_sources(mm_model_sano PRIVATE "${_sano_dir}/cpu/instance.cc")
  target_link_libraries(mm_model_sano PUBLIC mm_sano_cpu_engine)
  target_compile_definitions(mm_model_sano PRIVATE MM_SANO_HAS_CPU=1)
  # Lane tool (not installed): the initial standalone server = parity reference, --synth-jsonl, --bench.
  if(NOT WIN32)
    add_executable(sano_cpu_server "${_sano_dir}/cpu/tools/sano_cpu_server.cpp")
    target_link_libraries(sano_cpu_server PRIVATE mm_sano_cpu_engine)
    target_compile_options(sano_cpu_server PRIVATE -O3 -ffp-contract=off -fno-fast-math)
    mm_target(sano_cpu_server)
  endif()
endif()
