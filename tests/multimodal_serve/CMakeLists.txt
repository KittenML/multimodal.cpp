if(CMAKE_CROSSCOMPILING)
  return()
endif()

find_package(Python3 COMPONENTS Interpreter QUIET)
if(NOT Python3_Interpreter_FOUND)
  return()
endif()
find_package(Boost 1.74 QUIET)
if(NOT Boost_FOUND)
  message(STATUS "multimodal serve tests need Boost headers for the fake runner")
  return()
endif()
find_package(nlohmann_json 3.10 REQUIRED)

add_executable(mm_serve_fake_runner fake_runner.cc)
target_include_directories(mm_serve_fake_runner PRIVATE "${PROJECT_SOURCE_DIR}/core/include")
target_link_libraries(mm_serve_fake_runner PRIVATE Boost::boost nlohmann_json::nlohmann_json Threads::Threads)
if(WIN32)
  target_compile_definitions(mm_serve_fake_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
  target_link_libraries(mm_serve_fake_runner PRIVATE ws2_32 mswsock)
endif()
mm_target(mm_serve_fake_runner)

foreach(case routing defaults preview_routing video_preview_routing video_size generic_text_encoder server_text_encoder idle lru budget default_budget oversize keep_alone keep_shared streaming queue two_seats video_alone overload trust crash oom_retry exit_retry websocket websocket_deferred live_turns live_waits voices_disabled voices_unpulled sano_catalog sano_auto_device sano_server_pinned_device sano_first_setup share_device share_device_budget load_option recording_load_option changed_files serve_set batch_seats one_batch_seat h3_budget h3_budget_given h3_budget_all offload_auto offload_auto_own_limit offload_auto_unknown offload_auto_fits port_taken ready_signs ps_stop ps_stop_zero ps_stop_loading ps_other_server long_replies endless_headers long_paths deep_json image_form client_gone client_gone_loading memory_gone_loading upload_pause upload_headers downloads downloads_network page page_off page_phone page_prepared earlier_pack page_text_encoder page_precision page_media_settings page_boxes page_draw page_steps page_typing page_same_request page_missing_runner page_unavailable_pack page_offline page_errors page_reload page_two_downloads page_deleted page_player page_time page_quiet page_quiet_cloud page_cloud_stop page_destination page_rename_voice page_find_across page_dictate page_dictate_unpulled page_speech page_files page_choices page_design page_upscaling page_setup page_license limits speech_fields allowed_origin saved_voices memory memory_load interrupt run run_refused offload_own_limit offload_own_budget offload_fills offload_none offload_rounded)
  add_test(NAME mm_serve_${case}
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py" ${case}
      "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:mm_serve_fake_runner>"
      "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
  set_tests_properties(mm_serve_${case} PROPERTIES LABELS "cpu;serve" TIMEOUT 40)
endforeach()
set_tests_properties(mm_serve_queue PROPERTIES TIMEOUT 90)  # its held-stream failsafe is 60 seconds
add_test(NAME mm_serve_buffered_upload_lifetime
  COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py" buffered_upload_lifetime
    "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:mm_serve_fake_runner>"
    "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
set_tests_properties(mm_serve_buffered_upload_lifetime PROPERTIES LABELS "cpu;serve" TIMEOUT 60)
set_tests_properties(mm_serve_video_alone PROPERTIES TIMEOUT 300)  # it sends a 30 MB video: over 60 s under a sanitizer on a busy machine
set_tests_properties(mm_serve_page mm_serve_page_phone mm_serve_page_prepared mm_serve_page_text_encoder mm_serve_page_media_settings mm_serve_page_boxes mm_serve_page_draw mm_serve_page_steps mm_serve_page_typing mm_serve_page_same_request mm_serve_page_missing_runner mm_serve_page_unavailable_pack mm_serve_page_offline mm_serve_page_errors mm_serve_page_reload mm_serve_page_two_downloads mm_serve_page_deleted mm_serve_page_player mm_serve_page_time mm_serve_page_quiet mm_serve_page_quiet_cloud mm_serve_page_cloud_stop mm_serve_page_destination mm_serve_page_rename_voice mm_serve_page_find_across mm_serve_page_dictate mm_serve_page_dictate_unpulled mm_serve_page_speech mm_serve_page_files mm_serve_page_choices mm_serve_page_setup mm_serve_limits mm_serve_page_design mm_serve_page_upscaling mm_serve_page_license PROPERTIES TIMEOUT 90)  # it starts a browser, and waits up to a minute for it
if(MM_SANITIZE STREQUAL "thread")
  # Leave the instrumented large multipart request its existing time budget.
  set_tests_properties(mm_serve_image_form PROPERTIES RUN_SERIAL TRUE COST 250)
endif()

if(NOT WIN32)  # the graphics cards are a stand-in nvidia-smi, a script
  foreach(case limits_devices live_speakers live_speakers_memory devices devices_seats devices_card devices_cpu devices_hidden devices_hidden_empty devices_hidden_high devices_listed devices_asked devices_asked_listed devices_asked_uuid devices_asked_two default_budget_cards default_budget_card devices_late bare_name run_short_card run_playground page_old_card page_no_gpu page_setup_card page_setup_small page_video_change virtual_mac memory_larger memory_larger_streams memory_larger_measured low_memory_larger low_memory_larger_measured gone_folder threads threads_served threads_fixed offload offload_served offload_size offload_limited offload_offered offload_fixed page_offload terminal_output)
    add_test(NAME mm_serve_${case}
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py" ${case}
        "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:mm_serve_fake_runner>"
        "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
    set_tests_properties(mm_serve_${case} PROPERTIES LABELS "cpu;serve" TIMEOUT 40)
  endforeach()
  set_tests_properties(mm_serve_page_offload mm_serve_page_old_card mm_serve_page_no_gpu mm_serve_page_setup_card mm_serve_page_setup_small mm_serve_page_video_change mm_serve_virtual_mac PROPERTIES TIMEOUT 90)  # they start a browser too
endif()
foreach(case playground stuck recording_seats cpu_recording_seats cpu_seats
             memory_turns memory_batch memory_one_by_one memory_session memory_gone memory_limit memory_beside
             memory_shutdown memory_run
             memory_kept memory_kept_card memory_kept_mac memory_dropped runner_ends memory_unlisted default_budget_mac page_engine_stops busy_runner page_textfile)
  add_test(NAME mm_serve_${case}
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py" ${case}
      "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:mm_serve_fake_runner>"
      "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
  set_tests_properties(mm_serve_${case} PROPERTIES LABELS "cpu;serve" TIMEOUT 40)
endforeach()
set_tests_properties(mm_serve_page_engine_stops mm_serve_page_textfile PROPERTIES TIMEOUT 90)  # they start a browser

if(WIN32)
  # Each fixture can launch several runners. Keep the Windows fixtures from competing for their short deadlines.
  get_property(serve_tests DIRECTORY PROPERTY TESTS)
  set_tests_properties(${serve_tests} PROPERTIES RESOURCE_LOCK mm_serve_fake_runner)
  # These fixtures must also run alone against the heavy CPU shards in the same CTest process.
  set_tests_properties(mm_serve_lru mm_serve_budget PROPERTIES RUN_SERIAL TRUE)
endif()

find_program(MM_NODE node)
if(MM_NODE)
  add_test(NAME mm_serve_page_invite COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/invite_test.mjs")
  set_tests_properties(mm_serve_page_invite PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_dictate_rules COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/dictate_test.mjs")
  set_tests_properties(mm_serve_page_dictate_rules PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_textfile_rules COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/textfile_test.mjs")
  set_tests_properties(mm_serve_page_textfile_rules PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_commands COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/commands_test.mjs")
  set_tests_properties(mm_serve_page_commands PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_i18n COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/i18n_test.mjs")
  set_tests_properties(mm_serve_page_i18n PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_boot_restore COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/boot_restore_test.mjs")
  set_tests_properties(mm_serve_page_boot_restore PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_sano_first_setup COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/sano_first_setup_test.mjs")
  set_tests_properties(mm_serve_page_sano_first_setup PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_voice_keyboard COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/voice_keyboard_test.mjs")
  set_tests_properties(mm_serve_page_voice_keyboard PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_music COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/music_test.mjs")
  set_tests_properties(mm_serve_page_music PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_upscale COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/upscale_test.mjs")
  set_tests_properties(mm_serve_page_upscale PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_cast COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/cast_test.mjs")
  set_tests_properties(mm_serve_page_cast PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_speech_queue COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/speech_queue_provenance_test.mjs")
  set_tests_properties(mm_serve_page_speech_queue PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_stream COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/stream_test.mjs")
  set_tests_properties(mm_serve_page_stream PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_pictures COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/pictures_test.mjs")
  set_tests_properties(mm_serve_page_pictures PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_model_suggestion COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/model_suggestion_test.mjs")
  set_tests_properties(mm_serve_page_model_suggestion PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_engine_ended COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/engine_ended_test.mjs")
  set_tests_properties(mm_serve_page_engine_ended PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_design_rules COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/design_test.mjs")
  set_tests_properties(mm_serve_page_design_rules PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_voices COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/voices_test.mjs")
  set_tests_properties(mm_serve_page_voices PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_microphone COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/microphone_test.mjs")
  set_tests_properties(mm_serve_page_microphone PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_transcribe COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/transcribe_test.mjs")
  set_tests_properties(mm_serve_page_transcribe PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_keep COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/keep_test.mjs")
  set_tests_properties(mm_serve_page_keep PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_setup_rule COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/setup_test.mjs")
  set_tests_properties(mm_serve_page_setup_rule PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_cloud COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/cloud_test.mjs")
  set_tests_properties(mm_serve_page_cloud PROPERTIES LABELS "cpu;serve")
endif()
