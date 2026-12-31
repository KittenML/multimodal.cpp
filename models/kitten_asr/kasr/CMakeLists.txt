# Kitten ASR engine: libkasr (include/kasr.h) on llama.cpp's libllama and libmtmd, linked in statically, with ggml
# from llama.cpp (static) or, with -DKASR_SYSTEM_GGML=ON, the package's shared ggml (find_package).
#
# llama.cpp is not in this repository. Fetch https://github.com/ggml-org/llama.cpp at
# 9048bad8d6e3a0f9f1726e238e451181c7e02613, apply llama.cpp.patch (KittenML's changes) and pass the checkout as
# KASR_LLAMA_DIR. tools/build_kitten_asr_sdk.sh does all three and installs the SDK (component "sdk"):
#   include/kasr.h, lib/libkasr.so (bin/kasr.dll on Windows) and share/licenses/kitten-asr/.
cmake_minimum_required(VERSION 3.18)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(kitten_asr_cpu C CXX)
endif()
if(WIN32)
    set(_kasr_arch "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}")
    if(NOT _kasr_arch)
        set(_kasr_arch "${CMAKE_SYSTEM_PROCESSOR}")
    endif()
    string(TOLOWER "${_kasr_arch}" _kasr_arch)
    if(NOT _kasr_arch MATCHES "^(x64|amd64|x86_64)$")
        message(FATAL_ERROR "The speech recognition CPU engine on Windows requires an x64 build.")
    endif()
endif()

set(KASR_INSTALL_DIR "lib" CACHE STRING "install folder of the ASR library")
option(KASR_SYSTEM_GGML "Link the shared ggml package (with the Kitten ASR patches) instead of llama.cpp's copy" OFF)
set(KASR_LLAMA_DIR "" CACHE PATH "llama.cpp checkout at 9048bad with llama.cpp.patch applied")
if(NOT EXISTS "${KASR_LLAMA_DIR}/ggml/include/ggml.h")
    message(FATAL_ERROR "Set KASR_LLAMA_DIR to the patched llama.cpp checkout (see tools/build_kitten_asr_sdk.sh)")
endif()
set(_kasr_ggml_include "${KASR_LLAMA_DIR}/ggml/include")
set(_kasr_ggml ggml)
if(KASR_SYSTEM_GGML)
    find_package(ggml CONFIG REQUIRED)
    set(LLAMA_USE_SYSTEM_GGML ON)
    set(_kasr_ggml_include "${GGML_INCLUDE_DIR}")
    set(_kasr_ggml ggml::ggml)
    set(_kasr_ggml_dl ${GGML_BACKEND_DL})  # the config does not pass the define on; overwritten below
endif()
file(STRINGS "${_kasr_ggml_include}/ggml.h" _kasr_type REGEX "GGML_TYPE_KASR_Q8")
if(NOT _kasr_type)
    message(FATAL_ERROR "${_kasr_ggml_include}/ggml.h lacks the Kitten ASR weight types (llama.cpp.patch)")
endif()

# llama.cpp as a library only: no tools, server, tests, network or video
set(BUILD_SHARED_LIBS OFF)
set(LLAMA_STANDALONE OFF)
set(LLAMA_BUILD_COMMON OFF)
set(LLAMA_BUILD_TOOLS OFF)
set(LLAMA_BUILD_TESTS OFF)
set(LLAMA_BUILD_EXAMPLES OFF)
set(LLAMA_BUILD_SERVER OFF)
set(LLAMA_BUILD_APP OFF)
set(LLAMA_BUILD_UI OFF)
set(LLAMA_BUILD_MTMD ON)
set(LLAMA_OPENSSL OFF)
set(LLAMA_SUBPROCESS OFF)
set(LLAMA_ALL_WARNINGS OFF)
set(MTMD_VIDEO OFF)
set(GGML_NATIVE OFF)          # never tune for the build machine: the SDK runs elsewhere
set(GGML_OPENMP OFF)          # ggml's own thread pool: no OpenMP runtime to ship
set(GGML_BLAS OFF)
set(GGML_LLAMAFILE ON)        # tiled f16/bf16/q8_0 matrix kernels on the CPU
if(APPLE)
    option(GGML_METAL "Build the Metal backend" ON)
    set(GGML_METAL_EMBED_LIBRARY ON)
    set(GGML_BACKEND_DL OFF)
    set(GGML_ACCELERATE OFF)
    set(CMAKE_INSTALL_RPATH "@loader_path")
else()
    set(GGML_METAL OFF)
    set(GGML_BACKEND_DL OFF)
    set(GGML_CPU_ALL_VARIANTS OFF)
    set(CMAKE_INSTALL_RPATH "$ORIGIN")
    if(GGML_HIP AND CMAKE_HIP_COMPILER_ROCM_ROOT)
        list(APPEND CMAKE_INSTALL_RPATH "${CMAKE_HIP_COMPILER_ROCM_ROOT}/lib")
    endif()
endif()
set(CMAKE_BUILD_WITH_INSTALL_RPATH ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_subdirectory("${KASR_LLAMA_DIR}" llama.cpp)
if(KASR_SYSTEM_GGML)  # keeps the shared ggml's LayerNorm unfused (llama.cpp.patch, mtmd)
    target_compile_definitions(mtmd PRIVATE KASR_SYSTEM_GGML)
endif()

# Intel Skylake to Cascade Lake (JCC erratum): a jump that crosses a 32-byte boundary skips the uop cache, so a size
# change in unrelated code could slow the packed decoder kernels by 10%. Keep every jump inside those boundaries.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND NOT KASR_SYSTEM_GGML)
    if(MSVC)
        target_compile_options(ggml-cpu PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:/QIntel-jcc-erratum>")
    elseif(CMAKE_C_COMPILER_ID STREQUAL "GNU")
        target_compile_options(ggml-cpu PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:-Wa,-mbranches-within-32B-boundaries>")
    else()
        target_compile_options(ggml-cpu PRIVATE "$<$<COMPILE_LANGUAGE:C,CXX>:-mbranches-within-32B-boundaries>")
    endif()
endif()

# Explicit test targets. They do not add a binary to ordinary SDK builds/install.
if(NOT KASR_SYSTEM_GGML)
    add_executable(kasr-packed-math-test EXCLUDE_FROM_ALL tests/packed_math.cpp)
    target_compile_features(kasr-packed-math-test PRIVATE cxx_std_17)
    target_link_libraries(kasr-packed-math-test PRIVATE ggml ggml-cpu)
    add_executable(kasr-busy-cpu-test EXCLUDE_FROM_ALL tests/busy_cpu.cpp)
    target_compile_features(kasr-busy-cpu-test PRIVATE cxx_std_17)
    target_link_libraries(kasr-busy-cpu-test PRIVATE ggml ggml-cpu)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "iOS")
    add_library(kasr STATIC src/kasr.cpp)
else()
    add_library(kasr SHARED src/kasr.cpp)
endif()
target_include_directories(kasr PUBLIC include)
target_link_libraries(kasr PRIVATE llama mtmd ${_kasr_ggml})
if(_kasr_ggml_dl)  # kasr_backend_init then loads the backends that lie beside the library
    target_compile_definitions(kasr PRIVATE GGML_BACKEND_DL)
endif()
if(KASR_SYSTEM_GGML AND CMAKE_SYSTEM_NAME STREQUAL "Linux")  # a symbol only a loaded backend has fails the build
    target_link_options(kasr PRIVATE "LINKER:--no-undefined")
endif()
target_compile_features(kasr PRIVATE cxx_std_17)
set_target_properties(kasr PROPERTIES CXX_VISIBILITY_PRESET hidden)
# Bundle the native dependencies without exporting their ggml or llama symbols.
if(APPLE AND NOT CMAKE_SYSTEM_NAME STREQUAL "iOS")
    target_link_options(kasr PRIVATE "LINKER:-exported_symbol,_kasr_*")
elseif(CMAKE_SYSTEM_NAME MATCHES "Linux" OR ANDROID)
    target_link_libraries(kasr PRIVATE dl)
    target_link_options(kasr PRIVATE "LINKER:--exclude-libs,ALL")
endif()

install(TARGETS kasr LIBRARY DESTINATION ${KASR_INSTALL_DIR} COMPONENT sdk
        ARCHIVE DESTINATION ${KASR_INSTALL_DIR} COMPONENT sdk
        RUNTIME DESTINATION bin COMPONENT sdk)
install(FILES include/kasr.h DESTINATION include COMPONENT sdk)
install(FILES "${KASR_LLAMA_DIR}/LICENSE" DESTINATION share/licenses/kitten-asr RENAME LICENSE-llama.cpp COMPONENT sdk)
install(FILES LICENSE DESTINATION share/licenses/kitten-asr RENAME LICENSE-kitten-asr COMPONENT sdk)
install(FILES NOTICE DESTINATION share/licenses/kitten-asr RENAME NOTICE-kitten-asr COMPONENT sdk)
