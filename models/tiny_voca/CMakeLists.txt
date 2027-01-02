find_package(ggml 1.2 CONFIG REQUIRED)
include("${CMAKE_CURRENT_SOURCE_DIR}/../cohere_asr/pack_file.cmake")
include(FetchContent)

if(TARGET mfe_utf8proc)
  set(tiny_voca_unicode mfe_utf8proc)
else()
  FetchContent_Declare(tiny_voca_utf8proc
    URL https://github.com/JuliaStrings/utf8proc/archive/refs/tags/v2.8.0.tar.gz
    URL_HASH SHA256=a0a60a79fe6f6d54e7d411facbfcc867a6e198608f2cd992490e46f04b1bcecc
    SOURCE_SUBDIR downloaded_sources_only)
  FetchContent_MakeAvailable(tiny_voca_utf8proc)
  add_library(mm_tiny_voca_utf8proc STATIC "${tiny_voca_utf8proc_SOURCE_DIR}/utf8proc.c")
  target_include_directories(mm_tiny_voca_utf8proc PUBLIC "${tiny_voca_utf8proc_SOURCE_DIR}")
  target_compile_definitions(mm_tiny_voca_utf8proc PUBLIC UTF8PROC_STATIC)
  set_target_properties(mm_tiny_voca_utf8proc PROPERTIES POSITION_INDEPENDENT_CODE ON)
  set(tiny_voca_unicode mm_tiny_voca_utf8proc)
  install(FILES "${tiny_voca_utf8proc_SOURCE_DIR}/LICENSE.md" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/utf8proc")
endif()

if(NOT TARGET pcre2-32-static)
  block()
    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_STATIC_LIBS ON)
    set(PCRE2_BUILD_PCRE2_8 OFF)
    set(PCRE2_BUILD_PCRE2_32 ON)
    set(PCRE2_SUPPORT_UNICODE ON)
    set(PCRE2_SUPPORT_JIT OFF)
    set(PCRE2_BUILD_PCRE2GREP OFF)
    set(PCRE2_BUILD_TESTS OFF)
    set(PCRE2_STATIC_PIC ON)
    set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
    set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)
    FetchContent_Declare(tiny_voca_pcre2
      URL https://github.com/PCRE2Project/pcre2/releases/download/pcre2-10.42/pcre2-10.42.tar.gz
      URL_HASH SHA256=c33b418e3b936ee3153de2c61cc638e7e4fe3156022a5c77d0711bcbb9d64f1f
      EXCLUDE_FROM_ALL)
    FetchContent_MakeAvailable(tiny_voca_pcre2)
    install(FILES "${tiny_voca_pcre2_SOURCE_DIR}/LICENCE" DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/pcre2")
  endblock()
endif()

add_library(mm_model_tiny_voca OBJECT
  plugin.cc synthesis.cc pack.cc inference.cc conditioning.cc acoustic_graph.cc duration_graph.cc prosody_graph.cc
  source_filter.cc frontend_assets.cc citation_frontend.cc g2p_graph.cc g2p_word.cc g2p_postprocess.cc g2p_convert.cc
  exceptions.cc homographs.cc lexical_tables.cc lexicon.cc morphology.cc sentence.cc raw_rewrite.cc
  interpreted_tokens.cc rewritten_tokens.cc word_interpretation.cc written_frontend.cc
  comparison_rewrite.cc symbol_cleanup.cc text_surface.cc address_rewrite.cc abbreviation_rewrite.cc
  calendar_rewrite.cc clock_rewrite.cc code_rewrite.cc currency_rewrite.cc fraction_rewrite.cc
  measurement_rewrite.cc number_rewrite.cc numbers.cc telephone_version_rewrite.cc
  ../mithi/phone/frontend/pystr.cc)
target_link_libraries(mm_model_tiny_voca PUBLIC mm_core_iface mm_gguf_pack ggml::ggml
  mm_platform ${tiny_voca_unicode} pcre2-32-static)
if(GGML_BACKEND_DL)
  target_compile_definitions(mm_model_tiny_voca PRIVATE MM_COHERE_GGML_DISPATCH)
else()
  target_link_libraries(mm_model_tiny_voca PUBLIC ggml::ggml-cpu)
endif()
if(MSVC)
  target_compile_options(mm_model_tiny_voca PRIVATE /utf-8)
endif()
mm_target(mm_model_tiny_voca)
set_target_properties(mm_model_tiny_voca PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
