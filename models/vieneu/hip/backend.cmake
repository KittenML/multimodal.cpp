# models/vieneu/hip: the vieneu-hip backend (lanes.json backend "vck-hip").
# Builds only in HIP builds (preset hip-gfx1100): the C++/HIP engine (vn_engine.cc, kernels/hip/vieneu) + the
# multimodal.h ModelInstance (plugin_hip.cc). Tools (pack builder, parity, bench) are Python under hip/tools/.
if(MM_GPU STREQUAL "HIP")
  set(_vnh "${CMAKE_CURRENT_LIST_DIR}")
  set_source_files_properties("${_vnh}/vn_engine.cc" PROPERTIES LANGUAGE HIP)
  target_sources(mm_model_vieneu PRIVATE "${_vnh}/plugin_hip.cc" "${_vnh}/vn_engine.cc" "${_vnh}/vn_pack.cc")
  target_link_libraries(mm_model_vieneu PUBLIC mm_kernels_hip_vieneu)
  target_compile_definitions(mm_model_vieneu PRIVATE MM_VIENEU_HAS_HIP=1)
  target_include_directories(mm_model_vieneu PRIVATE "${_vnh}")
  mm_cuda_target(mm_model_vieneu)
endif()
