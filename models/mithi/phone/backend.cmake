# models/mithi/phone/backend.cmake: the phone backend of the shared "mithi" plugin.
# Active on Android builds (and on any build with -DMM_MITHI_PHONE=ON, for x86 parity runs). It provides the plugin's
# CPU entry point (mithi::Engine::create) there, so configure those builds with -DMM_MITHI_NO_CPU=ON (mithi-cpu's
# x86 engine in models/mithi/engine is then not added). The text front end is native (phone/frontend.cmake); the GPL
# espeak-ng helper multimodal-gpl-g2p is a separate executable target (never linked into libmultimodal).
option(MM_MITHI_PHONE "Build the mithi-phone backend (Android default)" OFF)
if(ANDROID OR MM_MITHI_PHONE)
  if(NOT MM_MITHI_NO_CPU)
    message(FATAL_ERROR "mithi phone backend: configure with -DMM_MITHI_NO_CPU=ON (it provides mithi::Engine::create)")
  endif()
  include(${CMAKE_CURRENT_LIST_DIR}/frontend.cmake)
  if(NOT TARGET kitten_tts08)
    set(KITTEN_BUILD_C_LIBRARY ON CACHE BOOL "" FORCE)
    set(KITTEN_BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
    set(ENABLE_CUDA OFF CACHE BOOL "" FORCE)
    add_subdirectory(${CMAKE_CURRENT_LIST_DIR}/../../../subbackends/tts08 ${CMAKE_BINARY_DIR}/mithi_phone_tts08 EXCLUDE_FROM_ALL)
  endif()
  add_library(mithi_phone_engine STATIC ${CMAKE_CURRENT_LIST_DIR}/engine/phone_engine.cc)
  target_include_directories(mithi_phone_engine PUBLIC ${CMAKE_CURRENT_LIST_DIR}/../engine/include
    PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../../../subbackends/tts08/src ${CMAKE_CURRENT_LIST_DIR}/src)
  target_compile_definitions(mithi_phone_engine PRIVATE MITHI_PHONE_IS_CPU_ENGINE=1)
  target_compile_features(mithi_phone_engine PUBLIC cxx_std_20)
  # -ffp-contract=off: the scalar glue (decode(), SineGen, sampler) rounds as written, like the reference
  target_compile_options(mithi_phone_engine PRIVATE -O3 -ffp-contract=off)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(mithi_phone_engine PRIVATE -mavx2 -mfma)
  endif()
  target_link_libraries(mithi_phone_engine PUBLIC mithi_fe "$<LINK_LIBRARY:WHOLE_ARCHIVE,kitten_tts08>")
  find_package(OpenMP)
  if(ANDROID)
    target_compile_options(mithi_phone_engine PUBLIC -fopenmp)
    target_link_options(mithi_phone_engine PUBLIC -fopenmp -static-openmp)
    target_link_libraries(mithi_phone_engine PUBLIC dl)
  elseif(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    # No OpenMP runtime on iOS: the parallel loops use tts08's pthread shim (linked into kitten_tts08 on iOS).
    target_include_directories(mithi_phone_engine BEFORE PRIVATE
      ${CMAKE_CURRENT_LIST_DIR}/../../../subbackends/tts08/src/backend/cpu/omp_shim)
    target_compile_options(mithi_phone_engine PRIVATE "SHELL:-Xclang -fopenmp")
  elseif(OpenMP_CXX_FOUND)
    target_link_libraries(mithi_phone_engine PUBLIC OpenMP::OpenMP_CXX)
  endif()
  target_link_libraries(mm_model_mithi PUBLIC mithi_phone_engine)
  if(TARGET multimodal-gpl-g2p AND NOT IOS)  # the server starts it as its own process; it lands beside the server
    add_dependencies(mm_model_mithi multimodal-gpl-g2p)
    install(TARGETS multimodal-gpl-g2p RUNTIME DESTINATION ${MM_EXE_INSTALL_DIR})
  endif()
  target_compile_definitions(mm_model_mithi PRIVATE MM_MITHI_HAS_CPU=1)
  add_executable(mithi_tts_cli ${CMAKE_CURRENT_LIST_DIR}/tools/mithi_tts_cli.cc)
  target_link_libraries(mithi_tts_cli PRIVATE mithi_phone_engine)
  if(ANDROID)
    target_link_options(mithi_tts_cli PRIVATE -static-libstdc++)
  endif()
endif()
