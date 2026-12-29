# models/kokoro/cpu (also used by the ARM backend): the tts08 CPU executor running the Kokoro
# graph (engine/mm_kokoro.{h,cpp} + models/kitten_tts/tts08), lanes.json backends cpu-avx2 (x86-64-v3) and cpu-neon (arm64).
# Needs the tts08 engine in the build (MM_WITH_TTS08=ON, as the cpu-avx2 and android-arm64 presets set); its CMake
# defines mm_kokoro_static when MM_MODELS has kokoro.
if(TARGET mm_kokoro_static)
  target_sources(mm_model_kokoro PRIVATE "${CMAKE_CURRENT_LIST_DIR}/backend_cpu.cc")
  target_compile_definitions(mm_model_kokoro PRIVATE MM_KOKORO_HAS_CPU=1)
  # arm64: the same backend serves lanes.json "vcn-arm64" (kokoro-phone) unless models/kokoro/arm/ brings its own.
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64" AND NOT EXISTS "${CMAKE_CURRENT_LIST_DIR}/../arm/backend.cmake")
    target_compile_definitions(mm_model_kokoro PRIVATE MM_KOKORO_HAS_ARM=1 MM_KOKORO_ARM_FROM_CPU=1)
  endif()
  target_link_libraries(mm_model_kokoro PRIVATE mm_kokoro_static)
  # kokoro_cpu_check: correctness + closed-loop driver through multimodal.h (determinism, c1 == cN bytes, PCM dump).
  if(MM_BUILD_CLI OR MM_BUILD_TESTS)
    add_executable(kokoro_cpu_check "${CMAKE_CURRENT_LIST_DIR}/tools/kokoro_cpu_check.cc")
    target_link_libraries(kokoro_cpu_check PRIVATE multimodal_core)
    mm_target(kokoro_cpu_check)
  endif()
elseif(MM_GPU STREQUAL "OFF")
  message(WARNING "models/kokoro/cpu: no CPU backend in this build (configure with MM_WITH_TTS08=ON)")
endif()
