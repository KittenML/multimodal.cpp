file(MAKE_DIRECTORY "${OUTPUT_DIR}")
set(output "${OUTPUT_DIR}/hello.pcm")
set(metrics "${OUTPUT_DIR}/metrics.jsonl")
set(request "${CLI}" --lanes "${LANES}" --model stub-tts --text hello --output "${output}")

file(WRITE "${output}" "original")
execute_process(COMMAND ${request} --format wav
  RESULT_VARIABLE code OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
file(READ "${output}" existing)
if(NOT code EQUAL 1 OR NOT existing STREQUAL "original" OR NOT stderr MATCHES "^Error:")
  message(FATAL_ERROR "A failed request must leave the original output intact. Exit ${code}\n${stderr}")
endif()

file(REMOVE "${output}")
execute_process(COMMAND ${request} --format wav RESULT_VARIABLE code)
if(NOT code EQUAL 1 OR EXISTS "${output}")
  message(FATAL_ERROR "A failed request created an output file.")
endif()

file(WRITE "${output}" "original")
execute_process(COMMAND ${request} --format pcm --report "${metrics}"
  RESULT_VARIABLE code OUTPUT_VARIABLE stdout ERROR_VARIABLE stderr)
file(SIZE "${output}" size)
file(READ "${metrics}" report)
string(JSON status GET "${report}" status)
if(NOT code EQUAL 0 OR size LESS 100 OR NOT status EQUAL 0
   OR NOT stdout STREQUAL "" OR NOT stderr MATCHES "^Saved ")
  message(FATAL_ERROR "The completed request did not publish audio and metrics. Exit ${code}\n${stderr}")
endif()

execute_process(COMMAND ${request} --unknown yes RESULT_VARIABLE code ERROR_VARIABLE stderr)
if(NOT code EQUAL 2 OR NOT stderr MATCHES "Unknown option --unknown")
  message(FATAL_ERROR "An unknown option was accepted. Exit ${code}\n${stderr}")
endif()
execute_process(COMMAND ${request} --device-kind cuuda RESULT_VARIABLE code ERROR_VARIABLE stderr)
if(NOT code EQUAL 2 OR NOT stderr MATCHES "--device-kind must be")
  message(FATAL_ERROR "An invalid device kind was accepted. Exit ${code}\n${stderr}")
endif()

if(UNIX)
  file(MAKE_DIRECTORY "${OUTPUT_DIR}/result")
  file(CREATE_LINK "${OUTPUT_DIR}/result" "${OUTPUT_DIR}/alias" SYMBOLIC)
  set(new_output "${OUTPUT_DIR}/result/aliased.pcm")
  execute_process(COMMAND "${CLI}" --lanes "${LANES}" --model stub-tts --text hello
    --format pcm --output "${new_output}" --report "${OUTPUT_DIR}/alias/aliased.pcm"
    RESULT_VARIABLE code ERROR_VARIABLE stderr)
  if(NOT code EQUAL 2 OR EXISTS "${new_output}" OR NOT stderr MATCHES "must refer to different files")
    message(FATAL_ERROR "An aliased report must be refused before writing output. Exit ${code}\n${stderr}")
  endif()
endif()

file(GLOB staging "${OUTPUT_DIR}/.multimodal-*")
if(staging)
  message(FATAL_ERROR "The CLI left temporary output after the request.")
endif()
