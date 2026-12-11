# models/kokoro/arm: lanes.json backend vcn-arm64, Android/Linux arm64 phones. The same tts08 Kokoro
# engine as cpu/ (mm_kokoro_static, NEON kernels) with the phone configuration (fp32 direct or blocked low-memory
# Winograd, NEON 10x8 tile, dynamic tile split on mixed cores) and phoneme input (no Python front end on a phone).
if(TARGET mm_kokoro_static AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
  target_sources(mm_model_kokoro PRIVATE "${CMAKE_CURRENT_LIST_DIR}/backend_arm.cc")
  target_compile_definitions(mm_model_kokoro PRIVATE MM_KOKORO_HAS_ARM=1)
  target_link_libraries(mm_model_kokoro PRIVATE mm_kokoro_static)
endif()
