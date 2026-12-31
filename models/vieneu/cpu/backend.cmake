# models/vieneu/cpu/backend.cmake: the "vcn-x86" backend of the vieneu-v3-turbo plugin.
# Included by models/vieneu/CMakeLists.txt with CMAKE_CURRENT_SOURCE_DIR =
# models/vieneu. Needs: x86_64 with AVX2/FMA at run time, cargo (the Rust frontend: SEA-G2P core + HF tokenizers,
# fetched at a pinned sha256 by frontend/prepare_sea_g2p.sh) and libsoxr (Perth's resampler, LGPL-2.1, linked
# dynamically). Without them the backend is skipped (the plugin then reports MM_ERR_NO_BACKEND for vcn-x86).
option(MM_VIENEU_CPU "Build the VieNeu x86 CPU backend (vcn-x86; needs cargo and libsoxr)" ON)
if(MM_VIENEU_CPU AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND NOT ANDROID)
  find_program(MM_CARGO cargo HINTS "$ENV{HOME}/.cargo/bin")
  find_library(MM_SOXR_LIB soxr)
  find_path(MM_SOXR_INC soxr.h)
  set(_vn_bash bash)
  set(_vn_missing "")
  if(NOT MM_CARGO)
    list(APPEND _vn_missing "Rust with Cargo on your path (https://rustup.rs/)")
  endif()
  if(NOT MM_SOXR_LIB OR NOT MM_SOXR_INC)
    list(APPEND _vn_missing "libsoxr")
  endif()
  set(_vn_environment "CARGO=${MM_CARGO}")
  if(MSVC)
    find_program(MM_VIENEU_BASH bash HINTS "$ENV{ProgramFiles}/Git/bin" "$ENV{ProgramW6432}/Git/bin"
      NO_DEFAULT_PATH)
    find_package(Python3 3.11 QUIET COMPONENTS Interpreter)
    if(NOT MM_VIENEU_BASH)
      list(APPEND _vn_missing "the bash of Git for Windows (https://gitforwindows.org/)")
    endif()
    if(NOT Python3_Interpreter_FOUND)
      list(APPEND _vn_missing "Python 3.11 or newer")
    endif()
    set(_vn_bash "${MM_VIENEU_BASH}")
    list(APPEND _vn_environment "PYTHON=${Python3_EXECUTABLE}"
      "CARGO_TARGET_X86_64_PC_WINDOWS_MSVC_LINKER=${CMAKE_LINKER}")
  endif()
  if(NOT _vn_missing)
    set(_vn "${CMAKE_CURRENT_SOURCE_DIR}/cpu")
    set(_vn_fe "${CMAKE_CURRENT_BINARY_DIR}/vieneu_frontend")
    set(_vn_fe_lib "${_vn_fe}/target/release/libvieneu_frontend.a")
    if(MSVC)
      set(_vn_fe_lib "${_vn_fe}/target/release/vieneu_frontend.lib")
    endif()
    add_custom_command(
      OUTPUT "${_vn_fe_lib}"
      COMMAND ${CMAKE_COMMAND} -E env ${_vn_environment} "${_vn_bash}" "${_vn}/frontend/build_frontend.sh" "${_vn_fe}"
      DEPENDS "${_vn}/frontend/src/lib.rs" "${_vn}/frontend/Cargo.toml" "${_vn}/frontend/prepare_sea_g2p.sh"
              "${_vn}/frontend/build_frontend.sh" "${_vn}/../../../tools/cargo_notices.py"
      COMMENT "cargo: VieNeu text frontend (SEA-G2P 0.9.1 core + tokenizers 0.22.2)"
      VERBATIM)
    add_custom_target(mm_vieneu_frontend DEPENDS "${_vn_fe_lib}")
    if(MM_INSTALL_RUNNER)
      install(DIRECTORY "${_vn_fe}/licenses/" DESTINATION "${CMAKE_INSTALL_BINDIR}/licenses/vieneu-frontend")
    endif()
    add_dependencies(mm_model_vieneu mm_vieneu_frontend)
    set(_vn_src "${_vn}/plugin_cpu.cc" "${_vn}/perth.cc" "${_vn}/vieneu_cpu.cpp" "${_vn}/codec/moss_codec.cpp" "${_vn}/vcpk.cc")
    target_sources(mm_model_vieneu PRIVATE ${_vn_src})
    # Exactness: no FMA contraction outside the explicit intrinsics (the LM is bit-identical to its initial build;
    # prompt embeddings repeat numpy's fp32 adds). MWAITX is compiled in and used only when CPUID reports it.
    if(MSVC)
      set_source_files_properties(${_vn_src} PROPERTIES COMPILE_OPTIONS "/O2;/arch:AVX2;/fp:strict;/utf-8")
      target_link_libraries(mm_model_vieneu PUBLIC ws2_32 bcrypt ntdll userenv advapi32)
    else()
      set_source_files_properties(${_vn_src} PROPERTIES COMPILE_OPTIONS
        "-O3;-mavx2;-mfma;-mf16c;-mbmi2;-mmwaitx;-ffp-contract=off;-fno-math-errno;-Wno-unused-function")
      target_link_libraries(mm_model_vieneu PUBLIC ${CMAKE_DL_LIBS} pthread m)
    endif()
    target_include_directories(mm_model_vieneu PRIVATE "${MM_SOXR_INC}")
    target_compile_definitions(mm_model_vieneu PRIVATE MM_VIENEU_HAS_CPU=1)
    target_link_libraries(mm_model_vieneu PUBLIC "${_vn_fe_lib}" "${MM_SOXR_LIB}")
    message(STATUS "vieneu: cpu backend vcn-x86 enabled (cargo ${MM_CARGO}, soxr ${MM_SOXR_LIB})")
  else()
    list(JOIN _vn_missing " and " _vn_missing)
    # A runner built for packaging must not ship without this backend: its model would not load. A GPU package
    # names its CPU fallback vieneu-cpu.
    if(MM_INSTALL_RUNNER MATCHES "^vieneu(-cpu)?$")
      message(FATAL_ERROR "vieneu: the vcn-x86 CPU backend needs ${_vn_missing}. Install what is missing, then build "
        "the runner again. docs/build.md lists the setup.")
    endif()
    message(STATUS "vieneu: cpu backend vcn-x86 disabled (missing: ${_vn_missing})")
  endif()
endif()
