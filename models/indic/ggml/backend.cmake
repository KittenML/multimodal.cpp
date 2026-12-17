# models/indic/ggml/backend.cmake: the "ggml" backend of the indic-conformer plugin: one GGUF pack
# (tools/convert_nemo_gguf.py), the FastConformer encoder as a GGML graph on the CPU, CUDA, HIP or Metal backend of
# an installed ggml (find_package(ggml)),
# greedy CTC / RNNT on the host. Reuses the request contract of the phone backend (phone/src/phone_backend.cc) and its
# NeMo filterbank, so it needs MM_INDIC_PHONE. No ONNX Runtime, no Python.
option(MM_INDIC_GGML "indic-conformer: build the ggml (GGUF) backend; needs an installed ggml" OFF)
if(MM_INDIC_GGML)
  if(NOT MM_INDIC_PHONE)
    message(FATAL_ERROR "MM_INDIC_GGML needs MM_INDIC_PHONE=ON (shared request contract and filterbank)")
  endif()
  find_package(ggml CONFIG REQUIRED)
  set(_vig "${CMAKE_CURRENT_LIST_DIR}")
  target_sources(mm_model_indic PRIVATE "${_vig}/src/indic_ggml.cpp")
  target_include_directories(mm_model_indic PRIVATE "${_vig}/src")
  target_link_libraries(mm_model_indic PUBLIC ggml::ggml)
  target_compile_definitions(mm_model_indic PRIVATE MM_INDIC_HAS_GGML=1)
  if(GGML_BACKEND_DL)
    target_compile_definitions(mm_model_indic PRIVATE MM_INDIC_LOAD_GGML_BACKENDS)
  endif()
  target_include_directories(mm_model_indic PRIVATE "${PROJECT_SOURCE_DIR}/kernels/cpu/turbo")  # vmath_avx2.h (exp256)
  if(MSVC)
    set_source_files_properties("${_vig}/src/indic_ggml.cpp" PROPERTIES COMPILE_OPTIONS "${MM_CPU_FLAGS}")
  else()
    set_source_files_properties("${_vig}/src/indic_ggml.cpp" PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno;${MM_CPU_FLAGS}")
  endif()
endif()
