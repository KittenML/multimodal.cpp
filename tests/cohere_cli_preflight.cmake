execute_process(
  COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind cpu --lanes "${LANES}"
    --pack missing-cohere.gguf --audio missing-cohere.wav --language invalid
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status STREQUAL "2" OR NOT output STREQUAL "" OR NOT error MATCHES "invalid --language")
  message(FATAL_ERROR "Expected a language error before opening model weights, got ${status}: ${output}${error}")
endif()
