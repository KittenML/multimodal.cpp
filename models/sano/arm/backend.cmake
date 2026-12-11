# models/sano/arm/backend.cmake: the Sano ARM backend (lanes.json backend "arm-sano"), included by the
# shared models/sano/CMakeLists.txt. Built in CPU-only NEON builds (android-arm64 preset,
# Linux arm64); -DMM_SANO_ARM_CHECK=ON also builds it on x86-64 with the AVX2 kernels for cross-ISA byte checks (never
# timing). The engine is the shared Sano CPU engine in models/sano/src (owner sano-cpu; kernels_neon.cpp = this lane);
# arm/phone_engine.cpp adds the phone load path (parallel eSpeak setup, pre-packed weights) and the in-order PCM sink.
# eSpeak-ng is dlopen()ed at run time: nothing GPL is linked (the build is GPL for the weights, MM_GPL=ON).
option(MM_SANO_ARM_CHECK "Build the Sano ARM backend on x86-64 too (cross-ISA checks only)" OFF)
if(MM_GPU STREQUAL "OFF" AND (MM_CPU_ISA STREQUAL "NEON" OR MM_SANO_ARM_CHECK))
  set(_sano_dir "${CMAKE_CURRENT_SOURCE_DIR}")
  # Numerics: explicit FMA intrinsics only; no implicit contraction, no fast-math (src/kernels.h contract). AArch64
  # clang contracts a*b+c by default, which would change the epilogue bytes; -ffp-contract=off keeps them.
  if(MM_CPU_ISA STREQUAL "NEON" OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
    set(_sano_arm_kernels "${_sano_dir}/src/kernels_neon.cpp")
    # Android: the package baseline the CLI requires (dotprod + fp16), as for every Android runner.
    if(ANDROID)
      set(_sano_arm_isa -march=armv8.2-a+dotprod+fp16)
    else()
      set(_sano_arm_isa "")
    endif()
  else()
    set(_sano_arm_kernels "${_sano_dir}/src/kernels.cpp")
    set(_sano_arm_isa -mavx2 -mfma)
  endif()
  set(_sano_arm_flags -O3 ${_sano_arm_isa} -ffp-contract=off -fno-fast-math)
  if(NOT TARGET mm_sano_cpu_engine)  # cpu/backend.cmake (sano-cpu) defines the same engine library when present
    add_library(mm_sano_cpu_engine STATIC "${_sano_dir}/src/model.cpp" "${_sano_dir}/src/frontend.cpp"
                "${_sano_dir}/src/sched.cpp" ${_sano_arm_kernels})
    target_link_libraries(mm_sano_cpu_engine PUBLIC Threads::Threads ${CMAKE_DL_LIBS})
    target_compile_definitions(mm_sano_cpu_engine PUBLIC SANO_GIT="arm")
    target_compile_options(mm_sano_cpu_engine PRIVATE ${_sano_arm_flags})
    set_target_properties(mm_sano_cpu_engine PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
      VISIBILITY_INLINES_HIDDEN ON)
    mm_target(mm_sano_cpu_engine)
  endif()
  add_library(mm_sano_arm STATIC "${_sano_dir}/arm/phone_engine.cpp")
  target_link_libraries(mm_sano_arm PUBLIC mm_sano_cpu_engine)
  target_compile_options(mm_sano_arm PRIVATE ${_sano_arm_flags})
  set_target_properties(mm_sano_arm PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON)
  mm_target(mm_sano_arm)
  target_sources(mm_model_sano PRIVATE "${_sano_dir}/arm/instance.cc")
  target_link_libraries(mm_model_sano PUBLIC mm_sano_arm)
  target_compile_definitions(mm_model_sano PRIVATE MM_SANO_HAS_ARM=1)

  # developer tools (not installed):
  #   sano-phone-cli  in-process engine probe for adb shell (load attribution, kernel bench, profile, loops, --write-packed)
  #   sano-abi-cli    the plugin through the C ABI only (links libmultimodal, nothing else of ours): fixtures, PCM, timing
  add_executable(sano-phone-cli "${_sano_dir}/arm/sano_phone_cli.cpp")
  target_compile_options(sano-phone-cli PRIVATE ${_sano_arm_flags})
  target_link_libraries(sano-phone-cli PRIVATE mm_sano_arm)
  mm_target(sano-phone-cli)
  add_executable(sano-abi-cli "${_sano_dir}/arm/tools/sano_abi_cli.cc" "${PROJECT_SOURCE_DIR}/core/src/registry/json_lite.cc")
  target_link_libraries(sano-abi-cli PRIVATE multimodal_core)
  mm_target(sano-abi-cli)
  set_target_properties(sano-abi-cli PROPERTIES BUILD_RPATH_USE_ORIGIN ON)
  if(ANDROID)
    # initial direct JNI arm of the A/B app harness (parity reference for the plugin path; not the product).
    add_library(sano_jni SHARED "${_sano_dir}/arm/android/native/multimodal_jni.cpp")
    target_link_libraries(sano_jni PRIVATE mm_sano_arm log)
    target_compile_options(sano_jni PRIVATE ${_sano_arm_flags})
    mm_target(sano_jni)
    target_link_options(sano_jni PRIVATE -Wl,-z,max-page-size=16384)
  endif()
endif()
