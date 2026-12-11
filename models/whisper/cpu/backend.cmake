# models/whisper/cpu/backend.cmake: the CPU backend ("cpu-avx2") of the whisper-turbo plugin.
# Included by models/whisper/CMakeLists.txt (shared). Builds only for the AVX2 x86-64 ISA (Zen 2 / Haswell and newer);
# load_cpu() also checks AVX2+FMA+F16C at run time and fails closed (MM_ERR_NO_BACKEND) on older CPUs.
# The kernels (kernels/cpu/whisper: packed-fp16 6x16 FMA GEMM, encoder attention, LayerNorm, GELU, thread pool)
# are compiled into mm_model_whisper here, so kernels/cpu/whisper needs no CMakeLists of its own.
if(WIN32)
  return()  # Windows uses the GGML backend.
endif()
if(MM_CPU_ISA STREQUAL "AVX2" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(_vcw_cpu_dir "${CMAKE_CURRENT_LIST_DIR}")
  set(_vcw_kdir "${PROJECT_SOURCE_DIR}/kernels/cpu/whisper")
  set(_vcw_cpu_srcs "${_vcw_cpu_dir}/whisper_cpu.cc" "${_vcw_cpu_dir}/plugin_cpu.cc" "${_vcw_kdir}/mm_kernels.cc")
  target_sources(mm_model_whisper PRIVATE ${_vcw_cpu_srcs})
  # Same flags as the lab-proven standalone build (cpu/CMakeLists.txt): x86-64-v3, -O3, no errno; mm_target already
  # adds -ffp-contract=off. Never -ffast-math (T0 keeps IEEE fp32 semantics).
  set_source_files_properties(${_vcw_cpu_srcs} PROPERTIES COMPILE_OPTIONS "-march=x86-64-v3;-O3;-fno-math-errno")
  target_include_directories(mm_model_whisper PRIVATE "${_vcw_cpu_dir}" "${_vcw_kdir}")
  target_compile_definitions(mm_model_whisper PRIVATE MM_WHISPER_HAS_CPU=1)
  find_package(Threads REQUIRED)
  target_link_libraries(mm_model_whisper PUBLIC Threads::Threads)
  # Board/ctypes shim over the public ABI (multimodal.h -> libmultimodal -> this plugin): the lab front end drives the
  # production plugin path through it (cpu/bench/board_server.py --lib libvcw_cpu_abi_shim.so).
  add_library(vcw_cpu_abi_shim SHARED "${_vcw_cpu_dir}/tools/vcw_abi_shim.cc")
  target_link_libraries(vcw_cpu_abi_shim PRIVATE multimodal_core)
  set_target_properties(vcw_cpu_abi_shim PROPERTIES CXX_VISIBILITY_PRESET hidden BUILD_RPATH_USE_ORIGIN ON)
endif()
if(MM_CPU_ISA STREQUAL "AVX2" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND MM_BUILD_TESTS)
  # Golden test through the public ABI (needs the 1.6 GB pack and the board's audio; SKIP (77) without them):
  #   VCW_TEST_PACK=/path/to/large-v3-turbo.vcw VCW_TEST_AUDIO=/path/to/audio ctest -R vcw_cpu_plugin
  add_executable(vcw_cpu_plugin_test "${CMAKE_CURRENT_LIST_DIR}/tests/vcw_plugin_test.cc")
  target_link_libraries(vcw_cpu_plugin_test PRIVATE multimodal_core Threads::Threads)
  add_test(NAME vcw_cpu_plugin_golden COMMAND sh -c "if [ -n \"$VCW_TEST_PACK\" ]; then exec $<TARGET_FILE:vcw_cpu_plugin_test> \"$VCW_TEST_PACK\" ${PROJECT_SOURCE_DIR}/config/lanes.json ${CMAKE_CURRENT_LIST_DIR}/tests/golden-eval16.jsonl \"$VCW_TEST_AUDIO\"; else exec $<TARGET_FILE:vcw_cpu_plugin_test>; fi")
  set_tests_properties(vcw_cpu_plugin_golden PROPERTIES SKIP_RETURN_CODE 77 LABELS "cpu;whisper")
endif()
if(MM_CPU_ISA STREQUAL "AVX2" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND MM_BUILD_TESTS)
  # 64-thread submit/cancel storm through the public ABI (plan 2.4; run it in the cpu-tsan preset):
  #   vcw_cpu_cancel_storm <pack> config/lanes.json <wav> 64 2 auto 16
  add_executable(vcw_cpu_cancel_storm "${CMAKE_CURRENT_LIST_DIR}/tests/vcw_cancel_storm.cc")
  target_link_libraries(vcw_cpu_cancel_storm PRIVATE multimodal_core Threads::Threads)
endif()
