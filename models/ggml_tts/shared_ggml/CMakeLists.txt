# Stands in for audio.cpp's copy of ggml (AUDIOCPP_GGML_SOURCE_DIR): its `ggml` target is the package's shared ggml,
# with compat.cpp for the calls audio.cpp's copy has and upstream ggml lacks.
find_package(ggml CONFIG REQUIRED)
add_library(ggml STATIC compat.cpp)
set_target_properties(ggml PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_STANDARD 17)
target_link_libraries(ggml PUBLIC ggml::ggml ggml::ggml-base)
# The Linux shared ggml loads its backends as modules; the Windows one links them into ggml.dll.
if(GGML_BACKEND_DL)
  target_compile_definitions(ggml PUBLIC GGML_BACKEND_DL)
endif()
if(MSVC)
  # Not ggml.lib, which is the name of the shared ggml's own import library.
  set_target_properties(ggml PROPERTIES OUTPUT_NAME ggml_compat)
  target_compile_options(ggml PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:/FI${CMAKE_CURRENT_SOURCE_DIR}/compat.h>")
else()
  target_compile_options(ggml PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:SHELL:-include ${CMAKE_CURRENT_SOURCE_DIR}/compat.h>")
endif()
if(GGML_CUDA)
  # audio.cpp asks the CUDA driver for the compute capability when GGML_USE_CUDA is set.
  find_package(CUDAToolkit REQUIRED)
  target_compile_definitions(ggml PUBLIC GGML_USE_CUDA)
  target_link_libraries(ggml PUBLIC CUDA::cuda_driver)
endif()
