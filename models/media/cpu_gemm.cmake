# The x86 products of cpu_gemm.h: one library, for the models and the image backends that are linked into one program.
if(NOT TARGET mm_cpu_gemm)
  find_package(ggml CONFIG REQUIRED)
  add_library(mm_cpu_gemm STATIC "${CMAKE_CURRENT_LIST_DIR}/cpu_gemm.cc")
  target_link_libraries(mm_cpu_gemm PUBLIC ggml::ggml)
  # clang's __builtin_cpu_supports reads symbols from compiler-rt, which the Windows linker does not add by itself.
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND MSVC)
    execute_process(COMMAND "${CMAKE_CXX_COMPILER}" /clang:--print-libgcc-file-name /clang:--rtlib=compiler-rt
      OUTPUT_VARIABLE compiler_rt OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
    target_link_libraries(mm_cpu_gemm PUBLIC "${compiler_rt}")
  endif()
  mm_target(mm_cpu_gemm)
endif()
