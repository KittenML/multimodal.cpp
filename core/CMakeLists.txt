# The Multimodal.cpp core: C ABI (multimodal.h), registry + lanes.json, publisher, memory planner, reference conductor,
# marking, platform. Built as one OBJECT library and linked, with every enabled model plugin, into
#   multimodal        libmultimodal.so: the C ABI only (everything else hidden)
#   mm_core_static  the same objects as a static library for C++ tests of internal interfaces

string(TIMESTAMP _vc_now "%Y-%m-%dT%H:%M:%SZ" UTC)
execute_process(COMMAND git -C "${PROJECT_SOURCE_DIR}" rev-parse --short=12 HEAD
  OUTPUT_VARIABLE MM_GIT_SHA OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _vc_git_rc)
if((NOT _vc_git_rc EQUAL 0 OR MM_GIT_SHA STREQUAL "") AND EXISTS "${PROJECT_SOURCE_DIR}/.git_sha")
  file(STRINGS "${PROJECT_SOURCE_DIR}/.git_sha" MM_GIT_SHA LIMIT_COUNT 1)  # written by remote sync scripts
endif()
if(MM_GIT_SHA STREQUAL "")
  set(MM_GIT_SHA "unknown")
endif()

set(_vc_gpu_runtime "none")
set(_vc_archs "")
set(_vc_default_device MM_DEVICE_CPU)
if(MM_GPU STREQUAL "CUDA")
  set(_vc_gpu_runtime "cuda-${CMAKE_CUDA_COMPILER_VERSION}")
  string(REPLACE ";" "," _vc_archs "${MM_CUDA_ARCHS}")
  set(_vc_default_device MM_DEVICE_CUDA)
elseif(MM_GPU STREQUAL "HIP")
  set(_vc_gpu_runtime "hip-${CMAKE_HIP_COMPILER_VERSION}")
  string(REPLACE ";" "," _vc_archs "${MM_HIP_ARCHS}")
  set(_vc_default_device MM_DEVICE_HIP)
endif()

add_library(mm_core_objs OBJECT
  src/abi/multimodal.cc
  src/abi/errors.cc
  src/registry/json_lite.cc
  src/registry/lanes.cc
  src/publisher/publisher.cc
  src/memory/byte_planner.cc
  src/conductor/reference_conductor.cc
  src/marking/null_marker.cc
  src/platform/platform.cc
  "${MM_BUILTIN_MODELS_CC}"
  "${MM_KERNELS_INDEX_CC}")
target_link_libraries(mm_core_objs PUBLIC mm_core_iface)
target_include_directories(mm_core_objs PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_compile_definitions(mm_core_objs PRIVATE
  MM_BUILDING_LIBRARY
  MM_VERSION_STRING="${PROJECT_VERSION}"
  MM_GIT_SHA="${MM_GIT_SHA}"
  MM_CPU_ISA_NAME="${MM_CPU_ISA}"
  MM_GPU_RUNTIME="${_vc_gpu_runtime}"
  MM_GPU_ARCHS="${_vc_archs}"
  MM_GPL_BUILD=$<BOOL:${MM_GPL}>
  MM_DEFAULT_DEVICE_KIND=${_vc_default_device})
mm_target(mm_core_objs)
set_target_properties(mm_core_objs PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)

add_library(multimodal_core SHARED)
set_target_properties(multimodal_core PROPERTIES OUTPUT_NAME multimodal)
target_link_libraries(multimodal_core PRIVATE mm_core_objs ${MM_MODEL_TARGETS} PUBLIC mm_core_iface)
set_target_properties(multimodal_core PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 1 BUILD_RPATH_USE_ORIGIN ON
  INSTALL_RPATH "${MM_INSTALL_ORIGIN}")
if(NOT WIN32 AND NOT APPLE)
  target_link_options(multimodal_core PRIVATE "LINKER:--exclude-libs,ALL")
  if(NOT MM_SANITIZE_FLAGS)  # clang links sanitizer runtimes into executables only
    target_link_options(multimodal_core PRIVATE "LINKER:--no-undefined")
  endif()
endif()
add_library(multimodal::core ALIAS multimodal_core)
# GPU builds link vck so the kernel index can register
# the vck launchers (kernels/gpu/{conv,rnn,norm}/kernels.def). Plugins keep linking multimodal::vck themselves.
if(MM_GPU STREQUAL "CUDA" OR MM_GPU STREQUAL "HIP")
  target_link_libraries(multimodal_core PRIVATE multimodal::vck)
endif()

add_library(mm_core_static STATIC)
target_link_libraries(mm_core_static PUBLIC mm_core_objs ${MM_MODEL_TARGETS})
target_compile_definitions(mm_core_static PUBLIC MM_STATIC)
if(MM_GPU STREQUAL "CUDA" OR MM_GPU STREQUAL "HIP")
  target_link_libraries(mm_core_static PUBLIC multimodal::vck)
endif()

include(GNUInstallDirs)
install(TARGETS multimodal_core LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES include/multimodal.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT Development)

if(TARGET mm_model_tinyasr)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_TINYASR)
endif()
if(TARGET mm_model_cohere_asr)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_COHERE_ASR)
endif()
if(TARGET mm_model_smart_turn)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_SMART_TURN)
endif()
if(TARGET mm_model_tiny_voca)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_TINY_VOCA)
endif()
if(TARGET mm_model_ast_audioset)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_AST_AUDIOSET)
endif()
if(TARGET mm_model_nemotron_diar)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_NEMOTRON_DIAR)
endif()
if(TARGET mm_model_zonos3)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_ZONOS3)
endif()
if(TARGET mm_model_voxcpm2)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_VOXCPM2)
endif()
if(TARGET mm_model_pokka_mini)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_POKKA_MINI)
endif()
if(TARGET mm_model_nemotron_asr)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_NEMOTRON_ASR)
endif()
if(TARGET mm_model_chatterbox)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_CHATTERBOX)
endif()
if(TARGET mm_model_moonshine_asr)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_MOONSHINE_ASR)
endif()
if(TARGET mm_model_qwen3_aligner)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_QWEN3_ALIGNER)
endif()
if(TARGET mm_model_wespeaker)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_WESPEAKER)
endif()
if(TARGET mm_model_pyannote)
  set_property(SOURCE src/registry/lanes.cc APPEND PROPERTY COMPILE_DEFINITIONS MM_HAVE_MODEL_PYANNOTE)
endif()
