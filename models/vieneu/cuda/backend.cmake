# models/vieneu/cuda/backend.cmake: the "vck-cuda" backend of the shared "vieneu-v3-turbo" plugin,
# included by models/vieneu/CMakeLists.txt. CUDA builds only (MM_GPU=CUDA).
# Kernels: kernels/gpu/vieneu (mm_kernels_gpu_vieneu). Front end: sea-g2p's C ABI, loaded at run time (Apache-2.0).
if(MM_GPU STREQUAL "CUDA")
  set(_vn "${CMAKE_CURRENT_LIST_DIR}")
  option(MM_VIENEU_SHARED_CUBLAS "Link VieNeu with the shared cuBLAS shipped in the release" OFF)
  set(_vn_cublas CUDA::cublas_static)
  if(MM_VIENEU_SHARED_CUBLAS)
    set(_vn_cublas CUDA::cublas)
  endif()
  target_sources(mm_model_vieneu PRIVATE "${_vn}/plugin_cuda.cc" "${_vn}/vn_engine.cc" "${_vn}/vn_conductor.cc"
                                         "${_vn}/vn_frontend.cc" "${_vn}/vn_perth.cc")
  target_link_libraries(mm_model_vieneu PRIVATE mm_kernels_gpu_vieneu ${_vn_cublas} CUDA::cudart_static
                        ${CMAKE_DL_LIBS} Threads::Threads)
  target_include_directories(mm_model_vieneu PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/core/include")
  target_compile_definitions(mm_model_vieneu PRIVATE MM_VIENEU_HAS_CUDA=1)
  add_executable(vn_cli "${_vn}/tools/vn_cli.cc" "${_vn}/vn_engine.cc" "${PROJECT_SOURCE_DIR}/core/src/registry/json_lite.cc")
  target_include_directories(vn_cli PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/core/include")
  target_link_libraries(vn_cli PRIVATE mm_kernels_gpu_vieneu ${_vn_cublas} CUDA::cudart_static Threads::Threads)
endif()
if(MM_GPU STREQUAL "CUDA")
  # parity / timing tools for the front end and the watermark (tools/fe_ref.py, tools/perth_ref.py compare them)
  add_executable(vn_fe_cli "${_vn}/tools/fe_cli.cc" "${_vn}/vn_frontend.cc" "${PROJECT_SOURCE_DIR}/core/src/registry/json_lite.cc")
  target_include_directories(vn_fe_cli PRIVATE "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/core/include")
  target_link_libraries(vn_fe_cli PRIVATE mm_kernels_gpu_vieneu ${CMAKE_DL_LIBS} Threads::Threads)
  add_executable(vn_perth_cli "${_vn}/tools/perth_cli.cc" "${_vn}/vn_perth.cc")
  target_link_libraries(vn_perth_cli PRIVATE ${CMAKE_DL_LIBS} Threads::Threads)
endif()
