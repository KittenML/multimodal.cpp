// libgomp keeps a team of threads for every thread that has run a parallel region, and counts the threads of all teams.
// With more of them than CPUs it stops spinning before a waiting thread sleeps, so every barrier of every later graph
// sleeps and wakes. A thread that computed something once, a loading thread for example, releases its team here.
#pragma once

#if defined(__linux__) && !defined(__ANDROID__)
#include <dlfcn.h>
#endif

namespace vc::platform {

// Ends the OpenMP team of the calling thread. Its next parallel region starts a new one. No effect inside a parallel
// region, without libgomp, or on another system.
inline void release_openmp_team() {
#if defined(__linux__) && !defined(__ANDROID__)
  // Looked up at run time: the program that loads models does not link OpenMP, its engines and ggml backends do.
  if (void* gomp = dlopen("libgomp.so.1", RTLD_LAZY | RTLD_NOLOAD)) {
    if (const auto pause = reinterpret_cast<int (*)(int)>(dlsym(gomp, "omp_pause_resource_all")))
      pause(2);  // omp_pause_hard: the threads end
    dlclose(gomp);
  }
#endif
}

}  // namespace vc::platform
