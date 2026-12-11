# kernels/cpu/indic: IndicConformer-specific CPU kernels: the 8x12 NEON fp32 GEMM (gemm12) used by
# models/indic/phone. Bit-identical to the core scalar spec vc::cpu::gemm_ref (tools: models/indic/phone/tools/
# gemm12_tool.cpp check). Off AArch64 the tile is a scalar std::fma reference (same bits, slow; x86 uses the core path).
add_library(mm_kernels_cpu_indic OBJECT gemm12.cpp)
target_include_directories(mm_kernels_cpu_indic PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(mm_kernels_cpu_indic PUBLIC mm_cpu)
mm_target(mm_kernels_cpu_indic)
if(NOT MSVC)
  target_compile_options(mm_kernels_cpu_indic PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -fno-math-errno>)
endif()
set_target_properties(mm_kernels_cpu_indic PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
                                                      VISIBILITY_INLINES_HIDDEN ON)
