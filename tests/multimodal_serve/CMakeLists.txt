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
target_link_libraries(mm_serve_fake_runner PRIVATE Boost::boost nlohmann_json::nlohmann_json Threads::Threads)
if(WIN32)
  target_compile_definitions(mm_serve_fake_runner PRIVATE NOMINMAX WIN32_LEAN_AND_MEAN _WIN32_WINNT=0x0A00)
  target_link_libraries(mm_serve_fake_runner PRIVATE ws2_32 mswsock)
endif()
mm_target(mm_serve_fake_runner)

foreach(case routing idle lru budget oversize keep_alone keep_shared streaming queue two_seats overload trust crash oom_retry exit_retry websocket websocket_deferred voices_disabled voices_unpulled share_device share_device_budget load_option h3_budget h3_budget_given h3_budget_all ps_stop ps_stop_zero ps_stop_loading ps_other_server long_replies endless_headers long_paths deep_json image_form client_gone upload_pause upload_headers downloads downloads_network page page_off allowed_origin saved_voices memory memory_load interrupt run run_refused)
  add_test(NAME mm_serve_${case}
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py" ${case}
      "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:mm_serve_fake_runner>"
      "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
  set_tests_properties(mm_serve_${case} PROPERTIES LABELS "cpu;serve" TIMEOUT 40)
endforeach()
set_tests_properties(mm_serve_page PROPERTIES TIMEOUT 90)  # it starts a browser, and waits up to a minute for it

if(NOT WIN32)  # the two graphics cards are a stand-in nvidia-smi, a script
  foreach(case devices devices_seats devices_card devices_cpu)
    add_test(NAME mm_serve_${case}
      COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py" ${case}
        "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:mm_serve_fake_runner>"
        "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
    set_tests_properties(mm_serve_${case} PROPERTIES LABELS "cpu;serve" TIMEOUT 40)
  endforeach()
endif()
foreach(case stuck recording_seats cpu_recording_seats cpu_seats
             memory_turns memory_batch memory_one_by_one memory_session memory_gone memory_limit memory_beside
             memory_shutdown memory_run)
  add_test(NAME mm_serve_${case}
    COMMAND Python3::Interpreter "${CMAKE_CURRENT_SOURCE_DIR}/serve_test.py" ${case}
      "$<TARGET_FILE:multimodal>" "$<TARGET_FILE:mm_serve_fake_runner>"
      "${PROJECT_SOURCE_DIR}/tools/gguf-release.json")
  set_tests_properties(mm_serve_${case} PROPERTIES LABELS "cpu;serve" TIMEOUT 40)
endforeach()

find_program(MM_NODE node)
if(MM_NODE)
  add_test(NAME mm_serve_page_commands COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/commands_test.mjs")
  set_tests_properties(mm_serve_page_commands PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_cast COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/cast_test.mjs")
  set_tests_properties(mm_serve_page_cast PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_stream COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/stream_test.mjs")
  set_tests_properties(mm_serve_page_stream PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_pictures COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/pictures_test.mjs")
  set_tests_properties(mm_serve_page_pictures PROPERTIES LABELS "cpu;serve")
  add_test(NAME mm_serve_page_transcribe COMMAND "${MM_NODE}" "${CMAKE_CURRENT_SOURCE_DIR}/transcribe_test.mjs")
  set_tests_properties(mm_serve_page_transcribe PROPERTIES LABELS "cpu;serve")
endif()
