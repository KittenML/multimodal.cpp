// models/vieneu/cuda/vn_dl.h: load a shared library at run time (sea-g2p for the front end, libsoxr for the watermark).
#pragma once

#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace vn {

#ifdef _WIN32
inline constexpr const char* kSeaG2pLibrary = "sea_g2p_rs.dll";
inline constexpr const char* kSoxrLibrary = "soxr.dll";
// A plain name is looked up beside the program only, never in the current directory or on PATH.
inline void* open_library(const std::string& name) {
  const bool plain = name.find_first_of("/\\") == std::string::npos;
  return LoadLibraryExA(name.c_str(), nullptr, plain ? LOAD_LIBRARY_SEARCH_APPLICATION_DIR : LOAD_WITH_ALTERED_SEARCH_PATH);
}
inline void* library_symbol(void* library, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name));
}
inline void close_library(void* library) { FreeLibrary(static_cast<HMODULE>(library)); }
inline std::string library_error() { return "Windows error " + std::to_string(GetLastError()); }
#else
inline constexpr const char* kSeaG2pLibrary = "libsea_g2p_rs.so";
inline constexpr const char* kSoxrLibrary = "libsoxr.so.0";
inline void* open_library(const std::string& name) { return dlopen(name.c_str(), RTLD_NOW | RTLD_LOCAL); }
inline void* library_symbol(void* library, const char* name) { return dlsym(library, name); }
inline void close_library(void* library) { dlclose(library); }
inline std::string library_error() { return dlerror(); }
#endif

}  // namespace vn
