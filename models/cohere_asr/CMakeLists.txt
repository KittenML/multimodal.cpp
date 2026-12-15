find_package(ggml 1.2 CONFIG REQUIRED)
find_package(nlohmann_json 3.10 REQUIRED)
add_library(mm_model_cohere_asr OBJECT plugin.cc transcribe.cc decoder_io.cc)
target_link_libraries(mm_model_cohere_asr PUBLIC mm_core_iface ggml::ggml ggml::ggml-cpu
  PRIVATE nlohmann_json::nlohmann_json)
mm_target(mm_model_cohere_asr)
set_target_properties(mm_model_cohere_asr PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

# Ship the linked ggml runtime with the opt-in Linux package.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  foreach(lib ggml ggml-base ${GGML_AVAILABLE_BACKENDS})
    get_target_property(ggml_library ggml::${lib} IMPORTED_LOCATION)
    if(ggml_library MATCHES "[.]so([.]|$)")
      # ggml exports UNKNOWN imported targets. Follow the SDK's SONAME chain.
      if(ggml_library MATCHES "[.]so$" AND IS_SYMLINK "${ggml_library}")
        file(READ_SYMLINK "${ggml_library}" ggml_soname)
        cmake_path(GET ggml_library PARENT_PATH ggml_libdir)
        cmake_path(ABSOLUTE_PATH ggml_soname BASE_DIRECTORY "${ggml_libdir}" NORMALIZE)
        set(ggml_library "${ggml_soname}")
      endif()
      install(CODE "
        file(INSTALL DESTINATION \"\${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}\" TYPE SHARED_LIBRARY
          FOLLOW_SYMLINK_CHAIN FILES \"${ggml_library}\")
      ")
    endif()
  endforeach()
endif()
