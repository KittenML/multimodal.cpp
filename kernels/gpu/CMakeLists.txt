# libvck contains shared convolution, persistent LSTM and normalization kernels with a C ABI in include/vck/vck.h.
# Build flags use C++17 and -O3, with FMA contraction and fast math disabled.
# The conv family is split per tap count (conv/vck_conv1d_k<K>.cu instantiate the tile kernels for one K each) so
# the slowest translation unit compiles in parallel with the others.
if(MM_VCK_ROOT)
  add_library(vck SHARED IMPORTED GLOBAL)
  set_target_properties(vck PROPERTIES
    IMPORTED_LOCATION "${MM_VCK_ROOT}/lib/libvck.so"
    IMPORTED_SONAME "libvck.so"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_SOURCE_DIR}/include")
  if(MM_GPU STREQUAL "CUDA")
    target_link_libraries(vck INTERFACE CUDA::cudart_static)
  else()
    target_compile_definitions(vck INTERFACE VCK_HIP=1)
  endif()
  add_library(multimodal::vck ALIAS vck)
  install(IMPORTED_RUNTIME_ARTIFACTS vck LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
  return()
endif()

set(_vck_src conv/vck_conv1d.cu conv/vck_conv1d_k1.cu conv/vck_conv1d_k2.cu conv/vck_conv1d_k3.cu
  conv/vck_conv1d_k5.cu conv/vck_conv1d_k7.cu conv/vck_conv1d_k11.cu rnn/vck_lstm.cu norm/vck_norm.cu)
list(TRANSFORM _vck_src PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")
add_library(vck SHARED ${_vck_src})
target_compile_definitions(vck PRIVATE VCK_BUILDING_LIBRARY)
if(MM_VCK_SDK_ONLY)
  install(TARGETS vck LIBRARY DESTINATION lib COMPONENT VckSDK)
else()
  install(TARGETS vck LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()
target_include_directories(vck PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
if(MM_GPU STREQUAL "CUDA")
  # The shared kernels are supported on CUDA architectures sm_70 and newer.
  set(_vck_archs ${MM_CUDA_ARCHS})
  list(FILTER _vck_archs EXCLUDE REGEX "^[1-6][0-9](-real|-virtual)?$")
  set_target_properties(vck PROPERTIES CUDA_ARCHITECTURES "${_vck_archs}" CUDA_RUNTIME_LIBRARY Static
    CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  target_compile_options(vck PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -fmad=false -lineinfo>)
  target_link_libraries(vck PUBLIC CUDA::cudart_static)
elseif(MM_GPU STREQUAL "HIP")
  set_source_files_properties(${_vck_src} PROPERTIES LANGUAGE HIP)
  set_target_properties(vck PROPERTIES HIP_ARCHITECTURES "${MM_HIP_ARCHS}" HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON)
  target_compile_definitions(vck PUBLIC VCK_HIP=1)
  target_compile_options(vck PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-O3 -ffp-contract=off -fno-fast-math>)
endif()
add_library(multimodal::vck ALIAS vck)

# Device test against a scalar fp64 CPU reference (accuracy, batch invariance, tuning invariance, LSTM persistent ==
# unrolled bytes): ctest -L gpu. Exit 77 (skip) without a device.
if(MM_BUILD_TESTS)
  add_executable(vck_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/vck_test.cu")
  target_link_libraries(vck_test PRIVATE vck)
  if(MM_GPU STREQUAL "CUDA")
    set_target_properties(vck_test PROPERTIES CUDA_ARCHITECTURES "${_vck_archs}" CUDA_STANDARD 17)
  elseif(MM_GPU STREQUAL "HIP")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/tests/vck_test.cu" PROPERTIES LANGUAGE HIP)
    set_target_properties(vck_test PROPERTIES HIP_ARCHITECTURES "${MM_HIP_ARCHS}" HIP_STANDARD 17)
  endif()
  add_test(NAME vck_test COMMAND vck_test)
  set_tests_properties(vck_test PROPERTIES LABELS gpu TIMEOUT 600 SKIP_RETURN_CODE 77)
  # Regression test: CONTIG-tap convs at long lengths
  add_executable(vck_contig_wide_test "${CMAKE_CURRENT_SOURCE_DIR}/tests/vck_contig_wide_test.cu")
  target_link_libraries(vck_contig_wide_test PRIVATE vck)
  if(MM_GPU STREQUAL "CUDA")
    set_target_properties(vck_contig_wide_test PROPERTIES CUDA_ARCHITECTURES "${_vck_archs}" CUDA_STANDARD 17)
  elseif(MM_GPU STREQUAL "HIP")
    set_source_files_properties("${CMAKE_CURRENT_SOURCE_DIR}/tests/vck_contig_wide_test.cu" PROPERTIES LANGUAGE HIP)
    set_target_properties(vck_contig_wide_test PROPERTIES HIP_ARCHITECTURES "${MM_HIP_ARCHS}" HIP_STANDARD 17)
  endif()
  add_test(NAME vck_contig_wide_test COMMAND vck_contig_wide_test)
  set_tests_properties(vck_contig_wide_test PROPERTIES LABELS gpu TIMEOUT 600 SKIP_RETURN_CODE 77)
endif()
