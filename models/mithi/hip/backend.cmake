# models/mithi/hip: HIP backend of the "mithi" plugin (RX 7900 XTX gfx1100). Included by
# models/mithi/CMakeLists.txt. Library mithi_hip (kernels/hip/mithi + this directory);
# offline driver mithi_hip_cli (parity, RNG checks, stage timing; not in the serving path).
if(MM_GPU STREQUAL "HIP")
  find_package(hip REQUIRED CONFIG)
  find_package(rocblas REQUIRED CONFIG)
  find_package(rocrand REQUIRED CONFIG)
  find_package(Threads REQUIRED)
  set(_mh "${CMAKE_CURRENT_LIST_DIR}")
  set_source_files_properties("${_mh}/mithi_engine.cpp" PROPERTIES LANGUAGE HIP)
  add_library(mithi_hip STATIC "${_mh}/mithi_engine.cpp" "${_mh}/fe_pool.cc" "${_mh}/hip_backend.cc")
  target_include_directories(mithi_hip PUBLIC "${_mh}" "${_mh}/../engine/include")
  target_link_libraries(mithi_hip PUBLIC mm_core_iface hip::host roc::rocblas roc::rocrand nlohmann_json::nlohmann_json Threads::Threads)
  mm_target(mithi_hip)
  mm_cuda_target(mithi_hip)
  set_target_properties(mithi_hip PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
                        HIP_VISIBILITY_PRESET hidden)
  target_link_libraries(mm_model_mithi PUBLIC mithi_hip)
  target_compile_definitions(mm_model_mithi PRIVATE MM_MITHI_HAS_HIP=1)
  add_executable(mithi_hip_cli "${_mh}/tools/mithi_cli.cc")
  target_link_libraries(mithi_hip_cli PRIVATE mithi_hip)
  mm_target(mithi_hip_cli)
endif()
