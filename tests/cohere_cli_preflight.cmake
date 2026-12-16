execute_process(
  COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind cpu
    --pack missing-cohere.gguf --audio missing-cohere.wav --language invalid
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status STREQUAL "2" OR NOT output STREQUAL "" OR NOT error MATCHES "invalid --language")
  message(FATAL_ERROR "Expected a language error before opening model weights, got ${status}: ${output}${error}")
endif()

foreach(control "{\"transcript_mode\":\"fast\"}" "{\"transcript_mode\":1}" "{\"beam\":2}" "[]" "not json")
  execute_process(
    COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind cpu
      --pack missing-cohere.gguf --audio missing-cohere.wav --control "${control}"
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT status STREQUAL "2" OR NOT output STREQUAL "" OR NOT error MATCHES "invalid --control")
    message(FATAL_ERROR "Expected a control error before opening model weights for ${control}, got ${status}: ${output}${error}")
  endif()
endforeach()

foreach(kind cuda hip metal vulkan)
  execute_process(
    COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind "${kind}" --device 2147483647
      --lane cpu-x86_64 --lanes "${LANES}" --pack missing-cohere.gguf --audio missing-cohere.wav
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
  if(NOT status STREQUAL "1" OR NOT output STREQUAL "" OR NOT error MATCHES "device 2147483647 is unavailable")
    message(FATAL_ERROR "Expected an unavailable ${kind} device error before opening model weights, got ${status}: ${output}${error}")
  endif()
endforeach()

execute_process(
  COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind vulkan
    --lane vulkan --lanes "${LANES}" --pack missing-cohere.gguf --audio missing-cohere.wav
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status STREQUAL "1" OR NOT output STREQUAL "" OR NOT error MATCHES "no active backend")
  message(FATAL_ERROR "Expected an inactive Vulkan lane, got ${status}: ${output}${error}")
endif()

execute_process(
  COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind cpu
    --pack missing-cohere.gguf --audio missing-cohere.wav
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status STREQUAL "1" OR NOT output STREQUAL "" OR NOT error MATCHES "cannot open Cohere GGUF")
  message(FATAL_ERROR "Expected the built-in CPU lane to reach model loading, got ${status}: ${output}${error}")
endif()
