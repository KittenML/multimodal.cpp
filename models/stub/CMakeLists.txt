# implementation CPU stub models (stub-tts, stub-asr): no GPU, no model files.
add_library(mm_model_stub OBJECT stub_models.cc)
target_link_libraries(mm_model_stub PUBLIC mm_core_iface)
mm_target(mm_model_stub)
set_target_properties(mm_model_stub PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
