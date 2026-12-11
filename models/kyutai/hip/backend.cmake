# models/kyutai/hip/backend.cmake: HIP backend of the kyutai-tts plugin (lanes.json backend vck-hip).
# Included by the shared models/kyutai/CMakeLists.txt. Builds the native engine (kyutai_engine.hip + kdep.hip +
# the C++ text front end) as a static library and adds the plugin glue to mm_model_kyutai. Needs libsentencepiece-dev.
if(MM_GPU STREQUAL "HIP")
  find_library(KYH_SPM_LIB sentencepiece REQUIRED)
  find_path(KYH_SPM_INC sentencepiece_processor.h REQUIRED)
  find_package(hip REQUIRED CONFIG PATHS /opt/rocm "$ENV{ROCM_PATH}")
  set(_kyh_dir "${CMAKE_CURRENT_LIST_DIR}")
  add_library(kyutai_hip_engine STATIC "${_kyh_dir}/kyutai_engine.hip" "${_kyh_dir}/kdep.hip" "${_kyh_dir}/kyutai_text.cc")
  set_source_files_properties("${_kyh_dir}/kyutai_engine.hip" "${_kyh_dir}/kdep.hip" PROPERTIES LANGUAGE HIP)
  set_target_properties(kyutai_hip_engine PROPERTIES HIP_ARCHITECTURES "${MM_HIP_ARCHS}" HIP_STANDARD 17
                        HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
                        HIP_VISIBILITY_PRESET hidden)
  target_include_directories(kyutai_hip_engine PRIVATE "${_kyh_dir}" "${KYH_SPM_INC}")
  target_compile_options(kyutai_hip_engine PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -fno-fast-math>)
  target_link_libraries(kyutai_hip_engine PUBLIC "${KYH_SPM_LIB}" hip::host)
  target_sources(mm_model_kyutai PRIVATE "${_kyh_dir}/kyutai_hip_plugin.cc")
  target_compile_definitions(mm_model_kyutai PRIVATE MM_KYUTAI_HAS_HIP=1)
  target_link_libraries(mm_model_kyutai PUBLIC kyutai_hip_engine)
endif()
