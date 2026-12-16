execute_process(
  COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind cpu --lanes "${LANES}"
    --pack missing-cohere.gguf --audio missing-cohere.wav --language invalid
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status STREQUAL "2" OR NOT output STREQUAL "" OR NOT error MATCHES "invalid --language")
  message(FATAL_ERROR "Expected a language error before opening model weights, got ${status}: ${output}${error}")
endif()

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
  COMMAND "${CLI}" --model cohere-transcribe-2.0 --device-kind cuda --device 2147483647
    --lane nvidia --lanes "${LANES}" --pack missing-cohere.gguf --audio missing-cohere.wav
  RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status STREQUAL "1" OR NOT output STREQUAL "" OR NOT error MATCHES "device 2147483647 is unavailable")
  message(FATAL_ERROR "Expected an unavailable CUDA device error on the NVIDIA lane, got ${status}: ${output}${error}")
endif()
