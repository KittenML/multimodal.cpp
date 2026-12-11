# models/mithi/cuda: CUDA backend of the "mithi" plugin. Included by models/mithi/CMakeLists.txt.
# Library mithi_cuda (kernels/gpu/mithi + this directory) on the core vck conv/LSTM library; CLI mithi_cuda_cli.
if(MM_GPU STREQUAL "CUDA")
  find_package(Threads REQUIRED)
  set(_mk "${CMAKE_CURRENT_LIST_DIR}/../../../kernels/gpu/mithi")
  add_library(mithi_cuda STATIC
    "${_mk}/mk_kernels.cu"
    "${CMAKE_CURRENT_LIST_DIR}/mc_model.cu"
    "${CMAKE_CURRENT_LIST_DIR}/mc_engine.cc")
  target_include_directories(mithi_cuda PUBLIC "${CMAKE_CURRENT_LIST_DIR}" "${_mk}"
                             "${CMAKE_CURRENT_LIST_DIR}/../engine/include")
  target_link_libraries(mithi_cuda PUBLIC vck CUDA::cudart_static CUDA::cufft nlohmann_json::nlohmann_json Threads::Threads)
  mm_cuda_target(mithi_cuda)
  set_target_properties(mithi_cuda PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_options(mithi_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>
                         $<$<COMPILE_LANGUAGE:CXX>:-O3 -ffp-contract=off -Wall -Wno-unused-parameter>)
  target_link_libraries(mm_model_mithi PUBLIC mithi_cuda)
  target_compile_definitions(mm_model_mithi PRIVATE MM_MITHI_HAS_CUDA=1)
  add_executable(mithi_cuda_cli "${CMAKE_CURRENT_LIST_DIR}/tools/mithi_cuda_cli.cc")
  target_link_libraries(mithi_cuda_cli PRIVATE mithi_cuda)
  target_compile_options(mithi_cuda_cli PRIVATE -O2)
endif()
