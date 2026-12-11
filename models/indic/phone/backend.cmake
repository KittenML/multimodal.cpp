# models/indic/phone/backend.cmake: the "vcn-arm64" backend of the indic-conformer plugin, i.e. the
# native FastConformer encoder + CTC head on the core CPU kernels (kernels/cpu: mm_cpu) and the lane 8x12 NEON GEMM
# (kernels/cpu/indic). Built by default for Android/AArch64; -DMM_INDIC_PHONE=ON also builds it on x86-64, where it
# gives the same bits (used for the off-device quality gate). No ONNX Runtime, no Python.
# Developer tools (ONNX Runtime baseline, CLIs and kernel checks): -DMM_INDIC_PHONE_TOOLS=ON
# (+ -DMM_INDIC_PHONE_ORT_ROOT=<ORT Android AAR dir or Linux release dir> for the bar arm).
if(ANDROID OR CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_vc_indic_phone_default ON)
else()
  set(_vc_indic_phone_default OFF)
endif()
option(MM_INDIC_PHONE "indic-conformer: build the vcn-arm64 (native CPU) backend" ${_vc_indic_phone_default})
option(MM_INDIC_PHONE_TOOLS "indic-conformer: build the phone backend developer tools" OFF)
if(MM_INDIC_PHONE)
  if(NOT TARGET mm_cpu OR NOT TARGET mm_kernels_cpu_indic)
    message(FATAL_ERROR "models/indic/phone needs mm_cpu (kernels/cpu) and mm_kernels_cpu_indic (kernels/cpu/indic)")
  endif()
  set(_vip "${CMAKE_CURRENT_LIST_DIR}")
  get_target_property(_vip_k12 mm_kernels_cpu_indic SOURCE_DIR)
  # gemm12.cpp is compiled into the plugin object library itself (an OBJECT library does not carry the objects of
  # another OBJECT library into libmultimodal); mm_kernels_cpu_indic stays the kernels' own target for the tools.
  set(_vip_src "${_vip}/src/phone_backend.cc" "${_vip}/src/native_encoder.cpp" "${_vip}/src/fbank_phone.cpp"
               "${_vip_k12}/gemm12.cpp")
  target_sources(mm_model_indic PRIVATE ${_vip_src})
  target_include_directories(mm_model_indic PRIVATE "${_vip}/src" "${_vip_k12}")
  target_link_libraries(mm_model_indic PRIVATE mm_cpu)
  target_compile_definitions(mm_model_indic PRIVATE MM_INDIC_HAS_PHONE=1)
  if(CMAKE_SYSTEM_NAME STREQUAL "Darwin" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    target_compile_definitions(mm_model_indic PRIVATE MM_INDIC_ACCELERATE=1)
    target_link_libraries(mm_model_indic PUBLIC "-framework Accelerate")
  endif()
  # numerics contract (mm_target already adds -ffp-contract=off): -O3, errno-free math
  if(MSVC)
    target_compile_definitions(mm_model_indic PRIVATE _USE_MATH_DEFINES)
  else()
    set_source_files_properties(${_vip_src} PROPERTIES COMPILE_OPTIONS "-O3;-fno-math-errno")
  endif()
  if(MM_INDIC_PHONE_TOOLS)
    add_subdirectory("${_vip}/tools" "${CMAKE_BINARY_DIR}/indic_phone_tools")
  endif()
  # Tests (ctest -L indic_phone; also label cpu so `ctest -L cpu` runs them): the 8x12 GEMM is bit-identical to the
  # core scalar spec, NEON exp/sigmoid/swish == scalar, and the plugin's ABI contract (INDIC_PHONE_PACK=<pack> adds
  # the pack-level request checks).
  if(MM_BUILD_TESTS AND NOT ANDROID)
    add_executable(indic_phone_gemm12_check "${_vip}/tools/gemm12_tool.cpp")
    target_link_libraries(indic_phone_gemm12_check PRIVATE mm_kernels_cpu_indic mm_cpu)
    mm_target(indic_phone_gemm12_check)
    add_test(NAME indic_phone_gemm12_check COMMAND indic_phone_gemm12_check check)
    add_executable(indic_phone_vmath_test "${_vip}/tools/vmath_test.cpp")
    target_include_directories(indic_phone_vmath_test PRIVATE "${_vip}/src")
    target_link_libraries(indic_phone_vmath_test PRIVATE mm_cpu)
    mm_target(indic_phone_vmath_test)
    add_test(NAME indic_phone_vmath_test COMMAND indic_phone_vmath_test)
    add_executable(indic_phone_abi_test "${_vip}/tests/indic_phone_abi_test.cc")
    target_link_libraries(indic_phone_abi_test PRIVATE multimodal_core)
    mm_target(indic_phone_abi_test)
    add_test(NAME indic_phone_abi_test COMMAND indic_phone_abi_test)
    set_tests_properties(indic_phone_gemm12_check indic_phone_vmath_test indic_phone_abi_test PROPERTIES
                         LABELS "cpu;indic_phone" TIMEOUT 900)
  endif()
endif()
