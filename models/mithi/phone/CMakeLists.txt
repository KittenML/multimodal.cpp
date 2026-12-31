# Mithi phone lane (Multimodal.cpp): stage benches for Android arm64 (and host Linux for parity checks).
#   mm_dec_bench  - Multimodal.cpp decoder stage on the tts08 CPU engine (NEON fp32 kernels), engine sources unchanged
#   ort_dec_bench - competitor: ONNX Runtime (prebuilt official package) on the exported ONNX decoder stage
# Configure: cmake -S models/mithi/phone -B build -DTTS08_DIR=<repo>/models/kitten_tts/tts08 [-DORT_DIR=<aar dir>]
#            plus the NDK toolchain file for Android (scripts/build_phone.sh).
cmake_minimum_required(VERSION 3.18)
project(mithi_phone CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(TTS08_DIR "" CACHE PATH "models/kitten_tts/tts08")
set(ORT_DIR "" CACHE PATH "unpacked onnxruntime-android AAR (headers/, jni/arm64-v8a/) or an ORT release dir (include/, lib/)")

# The tts08 engine with its own flags (-O3 -ffast-math -fno-finite-math-only, NEON on arm64): its C library target
# built static (all engine sources); the bench uses the C++ InferenceModel API from it. Whole-archive linking keeps
# the self-registering CPU backend object.
set(KITTEN_BUILD_C_LIBRARY ON CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(KITTEN_BUILD_PYTHON_MODULE OFF CACHE BOOL "" FORCE)
set(ENABLE_CUDA OFF CACHE BOOL "" FORCE)
add_subdirectory(${TTS08_DIR} tts08 EXCLUDE_FROM_ALL)

add_executable(mm_dec_bench src/mm_dec_bench.cpp)
target_link_libraries(mm_dec_bench PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,kitten_tts08>")
target_include_directories(mm_dec_bench PRIVATE ${TTS08_DIR}/src)
find_package(OpenMP)
if(ANDROID)
  target_compile_options(mm_dec_bench PRIVATE -fopenmp)
  target_link_options(mm_dec_bench PRIVATE -fopenmp -static-openmp)
  target_link_libraries(mm_dec_bench PRIVATE dl)
elseif(OpenMP_CXX_FOUND)
  target_link_libraries(mm_dec_bench PRIVATE OpenMP::OpenMP_CXX)
endif()

# Native end-to-end Mithi pipeline (all model stages; front-end products precomputed). -ffp-contract=off keeps the
# scalar double/float glue (decode(), SineGen, sampler) rounding exactly as written, like the reference.
add_executable(mithi_e2e src/mithi_e2e.cpp)
target_link_libraries(mithi_e2e PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,kitten_tts08>")
target_include_directories(mithi_e2e PRIVATE ${TTS08_DIR}/src)
target_compile_options(mithi_e2e PRIVATE -O3 -ffp-contract=off)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(mithi_e2e PRIVATE -mavx2 -mfma)
endif()
if(ANDROID)
  target_compile_options(mithi_e2e PRIVATE -fopenmp)
  target_link_options(mithi_e2e PRIVATE -fopenmp -static-openmp)
  target_link_libraries(mithi_e2e PRIVATE dl)
elseif(OpenMP_CXX_FOUND)
  target_link_libraries(mithi_e2e PRIVATE OpenMP::OpenMP_CXX)
endif()

add_executable(conv_tile_test src/conv_tile_test.cpp)
target_link_libraries(conv_tile_test PRIVATE "$<LINK_LIBRARY:WHOLE_ARCHIVE,kitten_tts08>")
target_include_directories(conv_tile_test PRIVATE ${TTS08_DIR}/src)
if(ANDROID)
  target_compile_options(conv_tile_test PRIVATE -fopenmp)
  target_link_options(conv_tile_test PRIVATE -fopenmp -static-openmp)
  target_link_libraries(conv_tile_test PRIVATE dl)
elseif(OpenMP_CXX_FOUND)
  target_link_libraries(conv_tile_test PRIVATE OpenMP::OpenMP_CXX)
endif()

if(ORT_DIR)
  add_executable(ort_dec_bench src/ort_dec_bench.cpp)
  if(EXISTS ${ORT_DIR}/headers)
    target_include_directories(ort_dec_bench PRIVATE ${ORT_DIR}/headers)
    target_link_libraries(ort_dec_bench PRIVATE ${ORT_DIR}/jni/arm64-v8a/libonnxruntime.so)
  else()
    target_include_directories(ort_dec_bench PRIVATE ${ORT_DIR}/include)
    target_link_libraries(ort_dec_bench PRIVATE ${ORT_DIR}/lib/libonnxruntime.so)
  endif()
  target_compile_options(ort_dec_bench PRIVATE -O2)
endif()
