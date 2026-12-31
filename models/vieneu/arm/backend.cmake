# models/vieneu/arm/backend.cmake: the arm64 backend "vcn-arm64" of the vieneu-v3-turbo plugin.
# Included by the shared models/vieneu/CMakeLists.txt. Builds on aarch64 only (Android NDK preset android-arm64, or
# aarch64 Linux). Read-only from vieneu-cpu's directory: the LM engine
# models/vieneu/cpu/vieneu_cpu.cpp (its VN_NEON paths) and the native MOSS codec models/vieneu/cpu/codec/moss_codec.cpp
# (arm64 through kernels/cpu/vieneu/vn_avx2_neon.h). Both need the dot-product extension (all target phones have it;
# the loader checks HWCAP_ASIMDDP and fails closed otherwise).
# Optional:
#   -DMM_VIENEU_ORT_DIR=<dir>     ONNX Runtime (include/ or headers/, lib/ or jni/arm64-v8a/): the vendor-graph codec
#                                 ("codec":"ort"; parity reference and the initial path). Not needed for production.
#   -DMM_VIENEU_SEAG2P_DIR=<dir>  SEA-G2P C ABI (include/sea_g2p.h + libsea_g2p_rs.a, tools/build_seag2p.sh): the native
#                                 text frontend (vn_frontend.cc); without it requests must carry phonemes.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64|ARM64)$")
  set(_vn_dir "${CMAKE_CURRENT_LIST_DIR}")
  set(_vn_neon_opts "-march=armv8.2-a+dotprod;-O3;-fno-math-errno;-ffp-contract=off;-Wno-sign-compare;-Wno-unused-function;-Wno-unused-variable;-Wno-unused-parameter;-Wno-missing-field-initializers;-Wno-unused-but-set-variable")
  target_sources(mm_model_vieneu PRIVATE
    "${_vn_dir}/vieneu_arm.cc" "${_vn_dir}/vn_prompt.cc"
    "${_vn_dir}/../cpu/vieneu_cpu.cpp" "${_vn_dir}/../cpu/codec/moss_codec.cpp" "${_vn_dir}/../cpu/vcpk.cc"
    "${_vn_dir}/../cpu/perth.cc")
  set_source_files_properties("${_vn_dir}/../cpu/vieneu_cpu.cpp" "${_vn_dir}/../cpu/codec/moss_codec.cpp"
    "${_vn_dir}/vieneu_arm.cc" "${_vn_dir}/../cpu/perth.cc" PROPERTIES COMPILE_OPTIONS "${_vn_neon_opts}")
  set_source_files_properties("${_vn_dir}/vn_prompt.cc" PROPERTIES COMPILE_OPTIONS "-O2;-Wno-sign-compare")
  find_package(Threads REQUIRED)
  target_link_libraries(mm_model_vieneu PUBLIC Threads::Threads)
  if(APPLE)
    target_link_libraries(mm_model_vieneu PUBLIC "-framework Accelerate")  # prefill GEMMs on SME2 chips
  endif()
  target_compile_definitions(mm_model_vieneu PRIVATE MM_VIENEU_HAS_ARM=1)

  set(MM_VIENEU_ORT_DIR "" CACHE PATH "ONNX Runtime for the optional vendor-graph codec of the vieneu arm64 backend")
  set(_vn_ort_inc "")
  set(_vn_ort_lib "")
  foreach(_d IN ITEMS include headers)
    if(MM_VIENEU_ORT_DIR AND EXISTS "${MM_VIENEU_ORT_DIR}/${_d}/onnxruntime_cxx_api.h")
      set(_vn_ort_inc "${MM_VIENEU_ORT_DIR}/${_d}")
    endif()
  endforeach()
  foreach(_d IN ITEMS lib jni/arm64-v8a)
    if(MM_VIENEU_ORT_DIR AND EXISTS "${MM_VIENEU_ORT_DIR}/${_d}/libonnxruntime.so")
      set(_vn_ort_lib "${MM_VIENEU_ORT_DIR}/${_d}/libonnxruntime.so")
    endif()
  endforeach()
  if(NOT _vn_ort_inc STREQUAL "" AND NOT _vn_ort_lib STREQUAL "")
    add_library(mm_vieneu_ort SHARED IMPORTED)
    set_target_properties(mm_vieneu_ort PROPERTIES IMPORTED_LOCATION "${_vn_ort_lib}" INTERFACE_INCLUDE_DIRECTORIES "${_vn_ort_inc}")
    target_sources(mm_model_vieneu PRIVATE "${_vn_dir}/vn_codec_ort.cc")
    set_source_files_properties("${_vn_dir}/vn_codec_ort.cc" PROPERTIES COMPILE_OPTIONS "-O2;-Wno-sign-compare")
    target_link_libraries(mm_model_vieneu PUBLIC mm_vieneu_ort)
    target_compile_definitions(mm_model_vieneu PRIVATE MM_VIENEU_HAS_ORT=1)
  else()
    message(STATUS "models/vieneu/arm: no ONNX Runtime; native codec only")
  endif()

  set(MM_VIENEU_SEAG2P_DIR "" CACHE PATH "SEA-G2P C ABI (include/sea_g2p.h + libsea_g2p_rs.a) for the vieneu text frontend")
  if(MM_VIENEU_SEAG2P_DIR AND EXISTS "${MM_VIENEU_SEAG2P_DIR}/include/sea_g2p.h" AND EXISTS "${MM_VIENEU_SEAG2P_DIR}/libsea_g2p_rs.a")
    add_library(mm_vieneu_seag2p STATIC IMPORTED)
    set_target_properties(mm_vieneu_seag2p PROPERTIES IMPORTED_LOCATION "${MM_VIENEU_SEAG2P_DIR}/libsea_g2p_rs.a"
      INTERFACE_INCLUDE_DIRECTORIES "${MM_VIENEU_SEAG2P_DIR}/include")
    target_sources(mm_model_vieneu PRIVATE "${_vn_dir}/vn_frontend.cc")
    set_source_files_properties("${_vn_dir}/vn_frontend.cc" PROPERTIES COMPILE_OPTIONS "-O2;-Wno-sign-compare")
    target_link_libraries(mm_model_vieneu PUBLIC mm_vieneu_seag2p ${CMAKE_DL_LIBS})
    target_compile_definitions(mm_model_vieneu PRIVATE MM_VIENEU_HAS_FRONTEND=1)
  else()
    message(STATUS "models/vieneu/arm: no MM_VIENEU_SEAG2P_DIR; text frontend not built (phoneme input only)")
  endif()
endif()
