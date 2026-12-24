# models/indic/cpu/backend.cmake: the "ort-cpu" backend of the indic-conformer plugin.
# Included by the shared models/indic/CMakeLists.txt. Built only when MM_INDIC_ORT_ROOT points at an ONNX Runtime
# C/C++ release (the pinned one: tools/fetch_ort.sh -> onnxruntime-linux-x64-1.20.1, the vendor recipe's version,
# so the X-tier exactness proofs carry over). x86-64 Linux (AVX2/FMA lane; MLAS dispatches at run time) and Android
# arm64 (ONNX Runtime Android, NEON MLAS). No catalog model needs it: the release runners are built without it.
set(MM_INDIC_ORT_ROOT "" CACHE PATH "ONNX Runtime C/C++ release directory for the indic-conformer ort-cpu backend")
if(MM_INDIC_ORT_ROOT AND (ANDROID OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$"))
  find_library(MM_INDIC_ORT_LIB onnxruntime PATHS "${MM_INDIC_ORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  if(NOT EXISTS "${MM_INDIC_ORT_ROOT}/include/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "MM_INDIC_ORT_ROOT=${MM_INDIC_ORT_ROOT} has no include/onnxruntime_cxx_api.h")
  endif()
  target_sources(mm_model_indic PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/src/plugin_cpu.cc"
    "${CMAKE_CURRENT_LIST_DIR}/src/indic_engine.cpp"
    "${CMAKE_CURRENT_LIST_DIR}/src/fbank.cpp")
  target_include_directories(mm_model_indic PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/include" "${CMAKE_CURRENT_LIST_DIR}/src" "${MM_INDIC_ORT_ROOT}/include")
  # PUBLIC on the OBJECT library: libmultimodal (and the static core) link onnxruntime; the build RPATH points at it.
  target_link_libraries(mm_model_indic PUBLIC "${MM_INDIC_ORT_LIB}")
  target_compile_definitions(mm_model_indic PRIVATE MM_INDIC_HAS_CPU=1)
  # The plugin through the public C ABI only: golden transcripts, level invariance, request contract, cancel.
  add_executable(mm_indic_bench "${CMAKE_CURRENT_LIST_DIR}/tools/mm_indic_bench.cc")
  target_link_libraries(mm_indic_bench PRIVATE multimodal_core)
  mm_target(mm_indic_bench)
  set(MM_INDIC_TEST_PACK "" CACHE PATH "indic-conformer pack directory for the indic_cpu_golden test")
  set(MM_INDIC_TEST_LIST "" CACHE FILEPATH "fixture TSV (id, wav, language, decoder, reference text)")
  if(MM_BUILD_TESTS AND MM_INDIC_TEST_PACK AND MM_INDIC_TEST_LIST)
    add_test(NAME indic_cpu_golden COMMAND mm_indic_bench --pack "${MM_INDIC_TEST_PACK}" --list "${MM_INDIC_TEST_LIST}"
             --lanes "${PROJECT_SOURCE_DIR}/config/lanes.json" --levels 1,4,16 --warm 2 --contract)
    set_tests_properties(indic_cpu_golden PROPERTIES LABELS "cpu;indic" TIMEOUT 1800)
  endif()
  message(STATUS "indic-conformer: ort-cpu backend ON (ONNX Runtime ${MM_INDIC_ORT_ROOT})")
else()
  message(STATUS "indic-conformer: ort-cpu backend OFF (set MM_INDIC_ORT_ROOT on x86-64 Linux)")
endif()
