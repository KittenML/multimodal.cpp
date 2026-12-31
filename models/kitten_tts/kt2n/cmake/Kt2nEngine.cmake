# Engine library and its wiring: text normaliser and planning, audio post-processing, voices (voices.kt2n), LM, decoder backend.
#   kt2n_engine_policy   CPU: the reference timing decisions as pure functions (src/engine/policy.*)
#   kt2n_engine          static: the runtime (needs CUDA, HIP or ggml for the LM)
#   libkt2n_engine.so    shared: the C ABI
# Included at the end of the top-level CMakeLists.txt (every component target exists by then).

if(KT2N_BUILD_TESTS)
  enable_testing()  # this file is included before the top-level enable_testing()
endif()

add_library(kt2n_engine_policy STATIC src/engine/policy.cc)
target_include_directories(kt2n_engine_policy PUBLIC "${PROJECT_SOURCE_DIR}/include" "${PROJECT_SOURCE_DIR}/src/engine")
target_link_libraries(kt2n_engine_policy PUBLIC kt2n_core)
target_compile_features(kt2n_engine_policy PUBLIC cxx_std_20)
set_target_properties(kt2n_engine_policy PROPERTIES POSITION_INDEPENDENT_CODE ON)
kt2n_set_warnings(kt2n_engine_policy)

if(KT2N_BUILD_TESTS)
  # policy_test: the reference timing decisions; render_pages_test: the decoder backend's pool page rules.
  add_executable(test_engine_policy "${PROJECT_SOURCE_DIR}/tests/engine/policy_test.cc"
    "${PROJECT_SOURCE_DIR}/tests/engine/render_pages_test.cc")
  target_link_libraries(test_engine_policy PRIVATE kt2n_engine_policy GTest::gtest_main)
  gtest_discover_tests(test_engine_policy DISCOVERY_MODE PRE_TEST PROPERTIES LABELS cpu)
  # Voice cache state machine against a fake loader (CPU only).
  add_executable(test_voice_cache "${PROJECT_SOURCE_DIR}/tests/engine/voice_cache_test.cc"
    "${PROJECT_SOURCE_DIR}/src/engine/voice_cache.cc")
  target_include_directories(test_voice_cache PRIVATE "${PROJECT_SOURCE_DIR}/src/engine")
  target_link_libraries(test_voice_cache PRIVATE GTest::gtest_main Threads::Threads)
  target_compile_features(test_voice_cache PRIVATE cxx_std_20)
  kt2n_set_warnings(test_voice_cache)
  gtest_discover_tests(test_voice_cache DISCOVERY_MODE PRE_TEST PROPERTIES LABELS cpu)
endif()

if(KT2N_HAVE_CUDA OR KT2N_GGML)
  set(_kt2n_engine_sources src/engine/engine.cc src/engine/backends.cc src/engine/text_front.cc
    src/engine/voice_cache.cc)
  set(_kt2n_engine_backend kt2n_cuda)
  if(KT2N_GGML)
    if(KT2N_HAVE_CUDA)
      message(FATAL_ERROR "KT2N_GGML replaces the CUDA and HIP backends: configure with KT2N_CUDA=OFF and KT2N_HIP=OFF")
    endif()
    find_package(ggml 1.2 CONFIG REQUIRED)
    set(KT2N_GPU_LANG CXX)
    list(APPEND _kt2n_engine_sources src/ggml/backends_ggml.cc src/ggml/decoder.cc src/ggml/device.cc
      src/ggml/lm_ggml.cc src/ggml/render_ggml.cc src/ggml/sampler.cc src/ggml/ternary.cc src/ggml/vector_ops.cc)
    add_library(kt2n_ggml INTERFACE)
    target_include_directories(kt2n_ggml BEFORE INTERFACE "${PROJECT_SOURCE_DIR}/src/ggml/host_shim")
    target_link_libraries(kt2n_ggml INTERFACE kt2n_render ggml::ggml)
    target_compile_definitions(kt2n_ggml INTERFACE KT2N_GGML=1 KT2N_ENGINE_WITH_L7=1)
    if(MSVC)  # the x64 packages need AVX2, as their ggml does; other compilers pick the version at run time
      set_property(SOURCE src/ggml/vector_ops.cc APPEND PROPERTY COMPILE_OPTIONS /arch:AVX2)
    endif()
    # GCC keeps loops with std::min and std::max scalar unless told that no floating-point exception is watched.
    set_property(SOURCE src/ggml/vector_ops.cc APPEND PROPERTY COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU>:-fno-trapping-math>")
    set(_kt2n_engine_backend kt2n_ggml)
  endif()
  if(TARGET kt2n_render_cuda)
    list(APPEND _kt2n_engine_sources src/engine/backend_l7.cu)
  endif()
  add_library(kt2n_engine_rt STATIC ${_kt2n_engine_sources})
  target_include_directories(kt2n_engine_rt PUBLIC "${PROJECT_SOURCE_DIR}/include"
    PRIVATE "${PROJECT_SOURCE_DIR}/src/engine" "${PROJECT_SOURCE_DIR}/src/voice" "${PROJECT_SOURCE_DIR}/src/core")
  target_link_libraries(kt2n_engine_rt PUBLIC kt2n_engine_policy kt2n_textplan kt2n_post kt2n_voice_blob
    ${_kt2n_engine_backend} Threads::Threads)
  if(TARGET kt2n_text)
    target_compile_definitions(kt2n_engine_rt PRIVATE KT2N_ENGINE_WITH_TEXT=1)
    target_include_directories(kt2n_engine_rt PRIVATE "${PROJECT_SOURCE_DIR}/src/text" "${KT2N_TEXT_DEPS}/include")
    target_link_libraries(kt2n_engine_rt PUBLIC kt2n_text)
  endif()
  if(TARGET kt2n_render_cuda)
    target_compile_definitions(kt2n_engine_rt PRIVATE KT2N_ENGINE_WITH_L7=1)
    target_link_libraries(kt2n_engine_rt PUBLIC kt2n_render_cuda)
    kt2n_cuda_target(kt2n_engine_rt)
  endif()
  if(TARGET kt2n_render_flow)  # the real decoder: encoder + estimator + HiFT vocoder
    target_compile_definitions(kt2n_engine_rt PRIVATE KT2N_ENGINE_WITH_RENDERER=1)
    target_link_libraries(kt2n_engine_rt PUBLIC kt2n_render_flow)
  endif()
  if(TARGET kt2n_voice_service)
    target_compile_definitions(kt2n_engine_rt PRIVATE KT2N_ENGINE_WITH_VOICE=1)
    target_link_libraries(kt2n_engine_rt PUBLIC kt2n_voice_service)
  endif()
  if(TARGET kt2n_encode)
    target_compile_definitions(kt2n_engine_rt PRIVATE KT2N_ENGINE_WITH_AV=1)
    target_link_libraries(kt2n_engine_rt PUBLIC kt2n_encode)
  endif()
  set_target_properties(kt2n_engine_rt PROPERTIES POSITION_INDEPENDENT_CODE ON LINKER_LANGUAGE ${KT2N_GPU_LANG})
  kt2n_set_warnings(kt2n_engine_rt)

  if(MM_RUNNER_FRAMEWORK)  # an iPhone runner is one library
    add_library(kt2n_engine STATIC ${_kt2n_engine_sources})
  else()
    add_library(kt2n_engine SHARED ${_kt2n_engine_sources})
  endif()
  if(KT2N_BUILD_TESTS)
    target_compile_definitions(kt2n_engine_rt PRIVATE KT2N_ALLOW_TEST_STUBS=1)
    target_compile_definitions(kt2n_engine PRIVATE KT2N_ALLOW_TEST_STUBS=1)
  endif()
  target_include_directories(kt2n_engine PUBLIC "${PROJECT_SOURCE_DIR}/include"
    PRIVATE "${PROJECT_SOURCE_DIR}/src/engine" "${PROJECT_SOURCE_DIR}/src/voice" "${PROJECT_SOURCE_DIR}/src/core")
  target_link_libraries(kt2n_engine PRIVATE kt2n_engine_policy kt2n_textplan kt2n_post kt2n_voice_blob
    ${_kt2n_engine_backend} Threads::Threads)
  if(TARGET kt2n_text)
    target_compile_definitions(kt2n_engine PRIVATE KT2N_ENGINE_WITH_TEXT=1)
    target_include_directories(kt2n_engine PRIVATE "${PROJECT_SOURCE_DIR}/src/text" "${KT2N_TEXT_DEPS}/include")
    target_link_libraries(kt2n_engine PRIVATE kt2n_text)
  endif()
  if(TARGET kt2n_render_cuda)
    target_compile_definitions(kt2n_engine PRIVATE KT2N_ENGINE_WITH_L7=1)
    target_link_libraries(kt2n_engine PRIVATE kt2n_render_cuda)
    kt2n_cuda_target(kt2n_engine)
  endif()
  if(TARGET kt2n_render_flow)
    target_compile_definitions(kt2n_engine PRIVATE KT2N_ENGINE_WITH_RENDERER=1)
    target_link_libraries(kt2n_engine PRIVATE kt2n_render_flow)
  endif()
  if(TARGET kt2n_voice_service)
    target_compile_definitions(kt2n_engine PRIVATE KT2N_ENGINE_WITH_VOICE=1)
    target_link_libraries(kt2n_engine PRIVATE kt2n_voice_service)
  endif()
  if(TARGET kt2n_encode)
    target_compile_definitions(kt2n_engine PRIVATE KT2N_ENGINE_WITH_AV=1)
    target_link_libraries(kt2n_engine PRIVATE kt2n_encode)
  endif()
  set_target_properties(kt2n_engine PROPERTIES LINKER_LANGUAGE ${KT2N_GPU_LANG} C_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
  if(WIN32)
    # The DLL exports the C API (KT2N_API = dllexport); code linking the static runtime uses it directly.
    target_compile_definitions(kt2n_engine PRIVATE KT2N_BUILDING_ENGINE)
    target_compile_definitions(kt2n_engine_rt PUBLIC KT2N_ENGINE_STATIC)
  else()
    if(NOT APPLE)  # a macOS library binds each symbol to the library it was linked from, so nothing needs hiding
      target_link_options(kt2n_engine PRIVATE "LINKER:--exclude-libs,ALL")
    endif()
  endif()


  if(KT2N_BUILD_TESTS)
    add_executable(test_engine_runtime "${PROJECT_SOURCE_DIR}/tests/engine/runtime_test.cc")
    target_link_libraries(test_engine_runtime PRIVATE kt2n_engine_rt kt2n_voice_blob GTest::gtest_main)
    # The voices.kt2n writer for the voice-release test (a synthetic catalogue + saved voice).
    target_include_directories(test_engine_runtime PRIVATE "${PROJECT_SOURCE_DIR}/src/voice" "${PROJECT_SOURCE_DIR}/src/core")
    set_target_properties(test_engine_runtime PROPERTIES LINKER_LANGUAGE ${KT2N_GPU_LANG})
    gtest_discover_tests(test_engine_runtime DISCOVERY_MODE PRE_TEST PROPERTIES LABELS cpu)
    # The voice cache through the C ABI on the CPU stubs (synthetic catalogues).
    add_executable(test_voice_cache_engine "${PROJECT_SOURCE_DIR}/tests/engine/voice_cache_engine_test.cc")
    target_link_libraries(test_voice_cache_engine PRIVATE kt2n_engine_rt kt2n_voice_blob GTest::gtest_main)
    target_include_directories(test_voice_cache_engine PRIVATE "${PROJECT_SOURCE_DIR}/src/voice" "${PROJECT_SOURCE_DIR}/src/core")
    set_target_properties(test_voice_cache_engine PROPERTIES LINKER_LANGUAGE ${KT2N_GPU_LANG})
    gtest_discover_tests(test_voice_cache_engine DISCOVERY_MODE PRE_TEST PROPERTIES LABELS cpu)
    if(MSVC)
      # LINKER_LANGUAGE CUDA leaves out the console subsystem, and main() comes from gtest_main.lib.
      target_link_options(test_engine_runtime PRIVATE /SUBSYSTEM:CONSOLE)
      target_link_options(test_voice_cache_engine PRIVATE /SUBSYSTEM:CONSOLE)
    endif()
  endif()
endif()

if(TARGET kt2n_engine)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  add_library(kt2n::engine ALIAS kt2n_engine)
  # KT2N_UNVERSIONED_LIBRARY (the wheel presets): one file, libkt2n_engine.so (its SONAME too), with no versioned names
  # or symlinks, which a wheel cannot hold.
  option(KT2N_UNVERSIONED_LIBRARY "Build libkt2n_engine.so without version suffixes and symlinks (single-file packaging)" OFF)
  if(KT2N_UNVERSIONED_LIBRARY)
    set_target_properties(kt2n_engine PROPERTIES EXPORT_NAME engine BUILD_RPATH_USE_ORIGIN ON INSTALL_RPATH "$ORIGIN")
  else()
    set_target_properties(kt2n_engine PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 2
      EXPORT_NAME engine BUILD_RPATH_USE_ORIGIN ON INSTALL_RPATH "$ORIGIN")
  endif()
  set_property(TARGET kt2n_engine PROPERTY INTERFACE_INCLUDE_DIRECTORIES
    "$<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>;$<INSTALL_INTERFACE:include>")
  if(NOT MM_RUNNER_FRAMEWORK)
    install(TARGETS kt2n_engine EXPORT kt2nTargets LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
      RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(FILES "${PROJECT_SOURCE_DIR}/include/kt2n/engine.h" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/kt2n)
    install(FILES "${PROJECT_SOURCE_DIR}/LICENSE" "${PROJECT_SOURCE_DIR}/NOTICE"
      DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/kt2n")
    install(DIRECTORY "${PROJECT_SOURCE_DIR}/licenses/" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/kt2n")
    install(EXPORT kt2nTargets NAMESPACE kt2n:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kt2n)
    configure_package_config_file("${PROJECT_SOURCE_DIR}/cmake/kt2nConfig.cmake.in"
      "${CMAKE_CURRENT_BINARY_DIR}/kt2nConfig.cmake" INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kt2n)
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/kt2nConfigVersion.cmake"
      VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/kt2nConfig.cmake"
      "${CMAKE_CURRENT_BINARY_DIR}/kt2nConfigVersion.cmake" DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/kt2n)
  endif()
endif()
