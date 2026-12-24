# Builds against an installed package: cmake -S examples/c -B build -DCMAKE_PREFIX_PATH=<package folder>
cmake_minimum_required(VERSION 3.16)
project(multimodal_examples C)

# The runner folder each program links (docs/library.md says which folder holds which model).
set(TRANSCRIBE_RUNNER kitten-asr CACHE STRING "Runner folder of the speech-to-text model")
set(SPEAK_RUNNER kitten-tts CACHE STRING "Runner folder of the text-to-speech model")
find_package(multimodal REQUIRED COMPONENTS ${TRANSCRIBE_RUNNER} ${SPEAK_RUNNER})

add_executable(transcribe transcribe.c)
target_link_libraries(transcribe PRIVATE multimodal::${TRANSCRIBE_RUNNER})
add_executable(speak speak.c)
target_link_libraries(speak PRIVATE multimodal::${SPEAK_RUNNER})
foreach(program transcribe speak)
  target_compile_definitions(${program} PRIVATE MM_LANES_JSON="${multimodal_LANES_JSON}")
endforeach()
