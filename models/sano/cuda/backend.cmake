# SPDX-License-Identifier: GPL-3.0-only
# models/sano/cuda/backend.cmake: the "cuda-sano" backend of the shared "sano" plugin,
# included by models/sano/CMakeLists.txt. CUDA builds only (MM_GPU=CUDA).
# developer tools built here: sano_cli (offline correctness/bench), sano_server (the standalone server, kept as the
# in-process A/B reference) and, with -DSANO_ARMS_ORT_DIR / -DSANO_ARMS_TRT=ON, the SANO-23 competitor arm server.
if(MM_GPU STREQUAL "CUDA")
  set(_sano_cuda "${CMAKE_CURRENT_LIST_DIR}")
  execute_process(COMMAND git -C "${_sano_cuda}" rev-parse --short=12 HEAD
                  OUTPUT_VARIABLE _sano_rev OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(NOT _sano_rev AND EXISTS "${_sano_cuda}/REVISION")
    file(STRINGS "${_sano_cuda}/REVISION" _sano_rev LIMIT_COUNT 1)
  endif()
  if(NOT _sano_rev)
    set(_sano_rev "nogit")
  endif()
  # The engine: front end (eSpeak-ng via dlopen; GPL build only), weight pack, CUDA kernels. C++17 code, kept
  # buildable standalone (models/sano/cuda/CMakeLists.txt). Numerics contract (exact mode = numpy order):
  # no FMA contraction (--fmad=false), no FTZ, IEEE div/sqrt; host code without contraction or fast math.
  add_library(mm_sano_cuda_engine STATIC "${_sano_cuda}/src/pack.cpp" "${_sano_cuda}/src/frontend.cpp"
                                         "${_sano_cuda}/src/g2p_helper.cpp" "${_sano_cuda}/engine.cu")
  target_include_directories(mm_sano_cuda_engine PUBLIC "${_sano_cuda}/src")
  target_link_libraries(mm_sano_cuda_engine PUBLIC Threads::Threads ${CMAKE_DL_LIBS} CUDA::cudart_static)
  mm_cuda_target(mm_sano_cuda_engine)
  set_target_properties(mm_sano_cuda_engine PROPERTIES CXX_STANDARD 17 CUDA_STANDARD 17 POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION OFF CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
  target_compile_options(mm_sano_cuda_engine PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--fmad=false>
                         $<$<COMPILE_LANGUAGE:CXX>:-O3 -ffp-contract=off -fno-fast-math>)

  target_sources(mm_model_sano PRIVATE "${_sano_cuda}/plugin_cuda.cc")
  # PRIVATE: the engine headers (models/sano/cuda/src) never reach the core library's other sources.
  target_link_libraries(mm_model_sano PRIVATE mm_sano_cuda_engine)
  target_compile_definitions(mm_model_sano PRIVATE MM_SANO_HAS_CUDA=1 SANO_ENGINE_REVISION="${_sano_rev}")

  # Out-of-process eSpeak-ng front end (plugin option g2p_helpers > 0); lands next to multimodal-server (bin/).
  add_executable(sano_g2p_helper "${_sano_cuda}/src/g2p_main.cpp" "${_sano_cuda}/src/pack.cpp" "${_sano_cuda}/src/frontend.cpp")
  target_include_directories(sano_g2p_helper PRIVATE "${_sano_cuda}/src")
  target_link_libraries(sano_g2p_helper PRIVATE ${CMAKE_DL_LIBS})
  set_target_properties(sano_g2p_helper PROPERTIES CXX_STANDARD 17)
  target_compile_options(sano_g2p_helper PRIVATE -O3 -ffp-contract=off -fno-fast-math)
  add_executable(sano_cli "${_sano_cuda}/src/cli.cpp")
  target_link_libraries(sano_cli PRIVATE mm_sano_cuda_engine)
  set_target_properties(sano_cli PROPERTIES CXX_STANDARD 17)
  add_executable(sano_server "${_sano_cuda}/src/server.cpp")
  target_compile_definitions(sano_server PRIVATE SANO_ENGINE_REVISION="${_sano_rev}")
  target_link_libraries(sano_server PRIVATE mm_sano_cuda_engine)
  set_target_properties(sano_server PROPERTIES CXX_STANDARD 17)
endif()
