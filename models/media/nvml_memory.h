#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#endif

namespace vc::media {

// Free memory of an NVIDIA GPU with every program on it counted: under WSL, CUDA itself reports only what this process took.
// SIZE_MAX when the driver's library does not say.
inline size_t nvml_free_memory(const char* pci_bus_id) {
#if defined(__linux__) && !defined(__ANDROID__)
  struct Memory { unsigned long long total, free, used; };
  struct Library {
    int (*find)(const char*, void**) = nullptr;
    int (*read)(void*, Memory*) = nullptr;
    Library() {
      void* library = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
      if (!library) return;
      const auto start = reinterpret_cast<int (*)()>(dlsym(library, "nvmlInit_v2"));
      if (!start || start() != 0) return;
      find = reinterpret_cast<decltype(find)>(dlsym(library, "nvmlDeviceGetHandleByPciBusId_v2"));
      read = reinterpret_cast<decltype(read)>(dlsym(library, "nvmlDeviceGetMemoryInfo"));
    }
  };
  static const Library library;
  void* device = nullptr;
  Memory memory{};
  if (pci_bus_id && library.find && library.read && library.find(pci_bus_id, &device) == 0 && library.read(device, &memory) == 0)
    return size_t(memory.free);
#else
  (void)pci_bus_id;
#endif
  return SIZE_MAX;
}

}  // namespace vc::media
