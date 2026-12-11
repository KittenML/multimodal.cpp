# models/sano/hip/backend.cmake: the HIP backend of the shared "sano" plugin (lanes.json backend
# "hip-sano"). include()d by models/sano/CMakeLists.txt, so paths use
# CMAKE_CURRENT_LIST_DIR and nothing here may return(). GPL build only (MultimodalOptions refuses sano without MM_GPL).
# The vendored audio.cpp 44ec8089 front end (Apache-2.0, with a local eSpeak voice-selection cache)
# loads eSpeak-ng with dlopen at run time; nothing GPL is linked. Kernels: kernels/hip/sano (mm_kernels_hip_sano).
if(MM_GPU STREQUAL "HIP")
  set(_sano_hip "${CMAKE_CURRENT_LIST_DIR}")
  set(_sano_hip_tp "${_sano_hip}/third_party")
  find_package(nlohmann_json 3.11.3 EXACT REQUIRED CONFIG)
  # Front end: C++17 code kept byte-identical to upstream (its u8string use does not compile as C++20).
  add_library(mm_sano_hip_fe STATIC
    ${_sano_hip_tp}/audiocpp/src/frontend.cpp
    ${_sano_hip_tp}/audiocpp/src/espeak_phonemizer.cpp)
  target_include_directories(mm_sano_hip_fe PUBLIC "${_sano_hip_tp}/audiocpp/include")
  set_target_properties(mm_sano_hip_fe PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON POSITION_INDEPENDENT_CODE ON)
  target_compile_options(mm_sano_hip_fe PRIVATE -O3 -ffp-contract=fast)
  target_link_libraries(mm_sano_hip_fe PUBLIC ${CMAKE_DL_LIBS})

  # Engine: host stages, front-end driver, async batching conductor (STATIC so its objects reach libmultimodal
  # through mm_model_sano's link interface).
  add_library(mm_sano_hip_engine STATIC ${_sano_hip}/src/engine.cpp ${_sano_hip}/src/sano_model.cpp)
  target_include_directories(mm_sano_hip_engine PUBLIC "${_sano_hip}/src" "${_sano_hip_tp}" "${_sano_hip_tp}/audiocpp/include")
  target_link_libraries(mm_sano_hip_engine PUBLIC mm_kernels_hip_sano mm_sano_hip_fe
    nlohmann_json::nlohmann_json Threads::Threads ${CMAKE_DL_LIBS})
  mm_target(mm_sano_hip_engine)
  # Apply -ffp-contract=fast after mm_target to preserve the host duration and token-stage arithmetic.
  target_compile_options(mm_sano_hip_engine PRIVATE -O3 -ffp-contract=fast)
  set_target_properties(mm_sano_hip_engine PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON)

  # SANO-23 competitor executor (MIGraphX on the KittenML ONNX export): bench builds only, never the shipped build.
  option(MM_SANO_HIP_MIGRAPHX "sano-hip bench: compile the MIGraphX competitor executor (options executor=migraphx)" OFF)
  if(MM_SANO_HIP_MIGRAPHX)
    find_package(migraphx REQUIRED CONFIG)
    target_sources(mm_sano_hip_engine PRIVATE ${_sano_hip}/bench/migx_backend.cpp)
    target_compile_definitions(mm_sano_hip_engine PRIVATE SANO_HIP_MIGRAPHX=1)
    target_link_libraries(mm_sano_hip_engine PUBLIC migraphx::c)
  endif()

  target_sources(mm_model_sano PRIVATE ${_sano_hip}/instance.cc)
  target_compile_definitions(mm_model_sano PRIVATE MM_SANO_HAS_HIP=1)
  target_link_libraries(mm_model_sano PUBLIC mm_sano_hip_engine)

  # developer tools (not installed): kernel checks + GPU-only bench, the in-process engine CLI, and a board-harness HTTP
  # front that drives the model only through the C ABI (updated bring-up; multimodal-server is the production server).
  add_executable(sano_bench ${_sano_hip}/tools/sano_bench.cpp)
  target_link_libraries(sano_bench PRIVATE mm_sano_hip_engine)
  mm_target(sano_bench)
  add_executable(sano_cli ${_sano_hip}/tools/sano_cli.cpp)
  target_link_libraries(sano_cli PRIVATE mm_sano_hip_engine)
  mm_target(sano_cli)
  add_executable(sano_abi_server ${_sano_hip}/tools/sano_abi_server.cc)
  target_include_directories(sano_abi_server PRIVATE "${_sano_hip_tp}")
  target_link_libraries(sano_abi_server PRIVATE multimodal_core nlohmann_json::nlohmann_json Threads::Threads)
  mm_target(sano_abi_server)
endif()
