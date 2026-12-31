# Stem Fission v1-Small. Not yet one of MM_MODELS: the C API has no separation task. Builds on its own against the
# shared ggml:
#   cmake -S models/stem_fission -B build/stem -DCMAKE_PREFIX_PATH=<ggml> && cmake --build build/stem && ctest --test-dir build/stem
cmake_minimum_required(VERSION 3.20)
project(mm_stem_fission CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(ggml CONFIG REQUIRED)
find_package(Threads REQUIRED)

add_library(mm_stem_fission_request STATIC request.cc wav.cc dsp.cc)
target_include_directories(mm_stem_fission_request PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}"
                           "${CMAKE_CURRENT_SOURCE_DIR}/../../core/include"
                           "${CMAKE_CURRENT_SOURCE_DIR}/../../core/platform/include")
target_link_libraries(mm_stem_fission_request PUBLIC Threads::Threads)

add_executable(mm-stem-fission cli.cc network.cc weights.cc)
target_link_libraries(mm-stem-fission PRIVATE mm_stem_fission_request ggml::ggml)

enable_testing()
add_executable(mm_stem_fission_request_test request_test.cc)
target_link_libraries(mm_stem_fission_request_test PRIVATE mm_stem_fission_request)
add_test(NAME stem_fission_request COMMAND mm_stem_fission_request_test)
