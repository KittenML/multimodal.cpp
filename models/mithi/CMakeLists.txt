# models/mithi: the Multimodal.cpp "mithi" plugin (Mithi v1 Flash). Enable with -DMM_MODELS="stub;mithi".
# Shared file: one plugin, one backend directory per lane:
#   engine/ (mithi-cpu, CPU; builds the tts08 CPU op engine itself, so configure with MM_WITH_TTS08=OFF, the default)
#   cuda/   (mithi-cuda, included when MM_GPU=CUDA)   hip/ (mithi-hip, included when MM_GPU=HIP)
# Each backend directory that exists adds itself through <dir>/backend.cmake (target_sources / links on
# mm_model_mithi and MM_MITHI_HAS_<CPU|CUDA|HIP>=1). A backend whose files are not in this checkout is skipped.
find_package(nlohmann_json 3.10 REQUIRED)
add_library(mm_model_mithi OBJECT plugin.cc)
target_include_directories(mm_model_mithi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
target_link_libraries(mm_model_mithi PUBLIC mm_core_iface nlohmann_json::nlohmann_json)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/engine/CMakeLists.txt" AND NOT MM_MITHI_NO_CPU)
  add_subdirectory(engine "${CMAKE_BINARY_DIR}/mithi_engine")
  target_link_libraries(mm_model_mithi PUBLIC mithi_engine)
  target_compile_definitions(mm_model_mithi PRIVATE MM_MITHI_HAS_CPU=1)
endif()
foreach(_b cuda hip phone)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${_b}/backend.cmake")
    include("${CMAKE_CURRENT_SOURCE_DIR}/${_b}/backend.cmake")
  endif()
endforeach()
# The desktop engines run the text front end as separate native programs, installed beside the server:
# mithi_fe_native and its GPL eSpeak NG helper (phone/frontend.cmake). The phone backend links the front end in.
if(ANDROID OR IOS OR MM_MITHI_PHONE)
  target_compile_definitions(mm_model_mithi PRIVATE MM_MITHI_PHONE_ENGINE=1)
else()
  include("${CMAKE_CURRENT_SOURCE_DIR}/phone/frontend.cmake")
  add_dependencies(mm_model_mithi mithi_fe_native multimodal-gpl-g2p)
  install(TARGETS mithi_fe_native multimodal-gpl-g2p RUNTIME DESTINATION ${MM_EXE_INSTALL_DIR})
  target_link_libraries(mm_model_mithi PUBLIC ${CMAKE_DL_LIBS})  # dladdr, to find them
endif()
mm_target(mm_model_mithi)
set_target_properties(mm_model_mithi PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON
                      POSITION_INDEPENDENT_CODE ON)
