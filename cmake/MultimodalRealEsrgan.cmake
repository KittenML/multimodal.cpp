# Real-ESRGAN's CPU kernels (models/media/real_esrgan_cpu.cc) into a target.
# cl skips their unroll pragmas and keeps their vector sums in memory, which makes this one file 8 to 10 times slower
# than the same source built by clang-cl (from LLVM, or Visual Studio's "C++ Clang tools"), so clang-cl compiles it on
# x64 Windows. It only needs the ggml headers.
function(mm_add_real_esrgan_cpu target)
  set(source "${PROJECT_SOURCE_DIR}/models/media/real_esrgan_cpu.cc")
  if(NOT (CMAKE_CXX_COMPILER_ID STREQUAL "MSVC" AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "x64"))
    target_sources(${target} PRIVATE "${source}")
    return()
  endif()
  find_program(MM_CLANG_CL clang-cl HINTS "$ENV{VCINSTALLDIR}/Tools/Llvm/x64/bin" REQUIRED)
  set(object "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/real_esrgan_cpu.obj")
  add_custom_command(OUTPUT "${object}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>"
    COMMAND "${MM_CLANG_CL}" /nologo /c /EHsc /std:c++20 -mxsave "$<IF:$<CONFIG:Debug>,/Od;/MDd,/O2;/Ob2;/DNDEBUG;/MD>"
      "/I$<JOIN:$<TARGET_PROPERTY:ggml::ggml,INTERFACE_INCLUDE_DIRECTORIES>,;/I>" "/Fo${object}" "${source}"
    DEPENDS "${source}" "${PROJECT_SOURCE_DIR}/models/media/real_esrgan_cpu_kernel.inc"
      "${PROJECT_SOURCE_DIR}/models/media/real_esrgan_ops.h"
    COMMAND_EXPAND_LISTS VERBATIM)
  # A per-configuration object is linked as a library: CMake does not link one listed as a source.
  add_custom_target(${target}_real_esrgan_cpu DEPENDS "${object}")
  add_dependencies(${target} ${target}_real_esrgan_cpu)
  target_link_libraries(${target} PRIVATE "${object}")
endfunction()
