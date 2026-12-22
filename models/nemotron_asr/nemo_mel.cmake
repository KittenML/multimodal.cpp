# The log-mel front end that Nemotron ASR and Nemotron diarization share.
if(NOT TARGET mm_nemo_mel)
  add_library(mm_nemo_mel STATIC "${CMAKE_CURRENT_LIST_DIR}/frontend.cc")
  mm_target(mm_nemo_mel)
  set_target_properties(mm_nemo_mel PROPERTIES CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
endif()
