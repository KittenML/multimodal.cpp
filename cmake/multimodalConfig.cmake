# find_package(multimodal REQUIRED COMPONENTS whisper) defines multimodal::whisper: the libmultimodal of the
# libexec/multimodal/whisper folder of a Linux or macOS package, with multimodal.h (docs/library.md). Each folder
# holds only its own models and all export the same names, so a program links exactly one.
get_filename_component(_mm_prefix "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
# For mm_engine_config.lanes_json: most models are not in the table built into the library.
set(multimodal_LANES_JSON "${_mm_prefix}/libexec/multimodal/share/multimodal/lanes.json")
if(NOT multimodal_FIND_COMPONENTS)
  set(multimodal_FOUND FALSE)
  set(multimodal_NOT_FOUND_MESSAGE "name a runner folder: find_package(multimodal COMPONENTS <folder>)")
endif()
foreach(_mm_runner IN LISTS multimodal_FIND_COMPONENTS)
  set(_mm_library "${_mm_prefix}/libexec/multimodal/${_mm_runner}/libmultimodal${CMAKE_SHARED_LIBRARY_SUFFIX}")
  if(EXISTS "${_mm_library}")
    set(multimodal_${_mm_runner}_FOUND TRUE)
    if(NOT TARGET multimodal::${_mm_runner})
      add_library(multimodal::${_mm_runner} SHARED IMPORTED)
      set_target_properties(multimodal::${_mm_runner} PROPERTIES
        IMPORTED_LOCATION "${_mm_library}" INTERFACE_INCLUDE_DIRECTORIES "${_mm_prefix}/include")
    endif()
  elseif(multimodal_FIND_REQUIRED_${_mm_runner})
    set(multimodal_FOUND FALSE)
    set(multimodal_NOT_FOUND_MESSAGE "no libmultimodal in ${_mm_prefix}/libexec/multimodal/${_mm_runner}")
  endif()
endforeach()
