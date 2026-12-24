if(TARGET multimodal AND NOT MM_INSTALL_RUNNER)
  install(TARGETS multimodal RUNTIME DESTINATION bin COMPONENT MultimodalCLI)
  if(COMMAND x_vcpkg_install_local_dependencies)
    x_vcpkg_install_local_dependencies(TARGETS multimodal DESTINATION bin COMPONENT MultimodalCLI)
    install(FILES "${VCPKG_INSTALLED_DIR}/${VCPKG_TARGET_TRIPLET}/share/openssl/copyright"
      DESTINATION share/licenses/openssl COMPONENT MultimodalCLI OPTIONAL)
  endif()
  if(EXISTS "${PROJECT_SOURCE_DIR}/models/catalog")
    install(DIRECTORY "${PROJECT_SOURCE_DIR}/models/catalog"
      DESTINATION share/multimodal COMPONENT MultimodalCLI FILES_MATCHING PATTERN "*.json")
  endif()
  # What another program needs to link a runner's libmultimodal (docs/library.md).
  if(NOT WIN32 AND NOT ANDROID)
    install(FILES "${PROJECT_SOURCE_DIR}/core/include/multimodal.h" DESTINATION include COMPONENT MultimodalCLI)
    install(FILES "${PROJECT_SOURCE_DIR}/cmake/multimodalConfig.cmake" DESTINATION lib/cmake/multimodal
      COMPONENT MultimodalCLI)
  endif()
endif()

if(MSVC AND (MM_INSTALL_RUNNER OR TARGET multimodal))
  set(CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS_SKIP TRUE)
  set(CMAKE_INSTALL_OPENMP_LIBRARIES TRUE)
  include(InstallRequiredSystemLibraries)
  if(MM_INSTALL_RUNNER)
    install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION "${MM_EXE_INSTALL_DIR}"
      COMPONENT MultimodalRunner)
    install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION bin COMPONENT MultimodalHostRuntime)
  else()
    install(FILES ${CMAKE_INSTALL_SYSTEM_RUNTIME_LIBS} DESTINATION bin COMPONENT MultimodalCLI)
  endif()
endif()

if(MM_INSTALL_RUNNER)
  if(NOT TARGET multimodal-server)
    message(FATAL_ERROR "MM_INSTALL_RUNNER requires MM_BUILD_SERVER=ON")
  endif()
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  install(CODE "
    execute_process(
      COMMAND \"${Python3_EXECUTABLE}\" \"${PROJECT_SOURCE_DIR}/tools/package_runner.py\"
        \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${MM_EXE_INSTALL_DIR}\"
        \"$<TARGET_FILE_DIR:multimodal-server>\" \"${MM_INSTALL_SDK_DIRS}\"
      COMMAND_ERROR_IS_FATAL ANY)
  " COMPONENT MultimodalRunner)
endif()
