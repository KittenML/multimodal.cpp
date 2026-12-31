# The Kaldi fbank front end (fbank.h) that the speaker models share.
if(NOT TARGET mm_kaldi_fbank)
  add_library(mm_kaldi_fbank STATIC "${CMAKE_CURRENT_LIST_DIR}/fbank.cc")
  target_link_libraries(mm_kaldi_fbank PUBLIC mm_platform)
  # GCC keeps the float comparison in the front end's log floor as a branch, and so does not vectorise it, without this.
  set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/fbank.cc" PROPERTIES COMPILE_OPTIONS
    "$<$<CXX_COMPILER_ID:GNU>:-fno-trapping-math>")
  mm_target(mm_kaldi_fbank)
  set_target_properties(mm_kaldi_fbank PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endif()
