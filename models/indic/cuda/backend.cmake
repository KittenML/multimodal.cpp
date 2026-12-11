# models/indic/cuda/backend.cmake: the vck-cuda backend of the indic-conformer plugin. Included by
# the shared models/indic/CMakeLists.txt; adds sources only in CUDA builds.
if(MM_GPU STREQUAL "CUDA")
  target_sources(mm_model_indic PRIVATE
    "${CMAKE_CURRENT_LIST_DIR}/cuda_backend.cc"
    "${CMAKE_CURRENT_LIST_DIR}/mm_indic.cu")
  target_compile_definitions(mm_model_indic PRIVATE MM_INDIC_HAS_CUDA=1)
  target_link_libraries(mm_model_indic PUBLIC CUDA::cublasLt CUDA::cublas CUDA::cufft CUDA::cudart_static)
  set_target_properties(mm_model_indic PROPERTIES CUDA_VISIBILITY_PRESET hidden)
  mm_cuda_target(mm_model_indic)
endif()
