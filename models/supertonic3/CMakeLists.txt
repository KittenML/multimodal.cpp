find_package(ggml 1.2 CONFIG REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../cohere_asr/pack_file.cmake")

add_library(mm_model_supertonic3 OBJECT
  plugin.cc synthesis.cc text.cc text_graph.cc vector_field.cc vocoder.cc)
target_link_libraries(mm_model_supertonic3 PUBLIC mm_core_iface mm_gguf_pack ggml::ggml
                      PRIVATE nlohmann_json::nlohmann_json mm_platform)
if(GGML_BACKEND_DL)
  target_compile_definitions(mm_model_supertonic3 PRIVATE MM_COHERE_GGML_DISPATCH)
endif()
mm_target(mm_model_supertonic3)
set_target_properties(mm_model_supertonic3 PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
