# models/indic/hip: backend "vck-hip" of the shared indic-conformer plugin.
# Included by models/indic/CMakeLists.txt. Built only when MM_GPU=HIP: the HIP engine (indic_engine.cpp, kernels in
# kernels/hip/indic/), rocBLAS, the backend (hip_backend.cc), and two developer tools that use only the public multimodal.h ABI.
if(MM_GPU STREQUAL "HIP")
  find_package(hip REQUIRED)
  find_package(rocblas REQUIRED)
  target_sources(mm_model_indic PRIVATE "${CMAKE_CURRENT_LIST_DIR}/hip_backend.cc" "${CMAKE_CURRENT_LIST_DIR}/indic_engine.cpp")
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/indic_engine.cpp" PROPERTIES LANGUAGE HIP)
  target_include_directories(mm_model_indic PRIVATE "${CMAKE_CURRENT_LIST_DIR}")
  target_compile_definitions(mm_model_indic PRIVATE MM_INDIC_HAS_HIP=1)
  target_link_libraries(mm_model_indic PUBLIC hip::host roc::rocblas)
  set_target_properties(mm_model_indic PROPERTIES HIP_VISIBILITY_PRESET hidden)
  if(COMMAND mm_cuda_target)
    mm_cuda_target(mm_model_indic)  # exact numerics (no fast math / FTZ), as the initial hipcc build
  endif()
  add_executable(vc-indic-transcribe "${CMAKE_CURRENT_LIST_DIR}/tools/mm_indic_transcribe.cc")
  target_link_libraries(vc-indic-transcribe PRIVATE multimodal_core)
  mm_target(vc-indic-transcribe)
  add_executable(vc-indic-http "${CMAKE_CURRENT_LIST_DIR}/tools/mm_indic_http.cc")
  target_link_libraries(vc-indic-http PRIVATE multimodal_core)
  mm_target(vc-indic-http)
endif()
