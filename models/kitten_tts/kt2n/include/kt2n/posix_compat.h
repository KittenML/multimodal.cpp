// The few Linux and POSIX calls that the engine, the command line tool and the tests make and that a system lacks, so
// that code reads the same on all of them: over Win32 on Windows (src/core/platform.cc), and thread pinning on macOS and Android.
#pragma once

#if defined(_WIN32)

#include <io.h>       // read / write / close (UCRT POSIX names)
#include <process.h>  // getpid (UCRT POSIX name of _getpid)
#include <stddef.h>
#include <stdint.h>
#include <time.h>  // struct timespec (C11)

// Environment (UCRT _putenv_s; it also updates the process environment block that the CUDA driver reads).
int setenv(const char* name, const char* value, int overwrite);
int unsetenv(const char* name);

// Clocks and sleeps. CLOCK_MONOTONIC is the performance counter (what std::chrono::steady_clock reads on MSVC).
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
int clock_gettime(int clock_id, struct timespec* ts);
// Waits on the performance counter, yielding the core (kt2n::platform::sleep_us): Windows sleeps would round a
// 20 us poll pause up to 1-15.6 ms.
int nanosleep(const struct timespec* req, struct timespec* rem);

// Thread pinning: an affinity mask over logical CPUs 0-63 (SetThreadAffinityMask).
typedef struct {
  unsigned long long mask;
} cpu_set_t;
#define CPU_SETSIZE 64
#define CPU_ZERO(set) ((set)->mask = 0ull)
#define CPU_SET(cpu, set) ((set)->mask |= 1ull << (cpu))
// `thread` is std::thread::native_handle() (a HANDLE on MSVC). Returns 0 on success.
int pthread_setaffinity_np(void* thread, size_t size, const cpu_set_t* set);

#elif defined(__APPLE__)

#include <pthread.h>
#include <stddef.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>

// macOS cannot pin a thread to a core: the call reports success and does nothing.
typedef struct {
  unsigned long long mask;
} cpu_set_t;
#define CPU_SETSIZE 64
#define CPU_ZERO(set) ((set)->mask = 0ull)
#define CPU_SET(cpu, set) ((set)->mask |= 1ull << (cpu))
inline int pthread_setaffinity_np(pthread_t, size_t, const cpu_set_t*) { return 0; }

#elif defined(__ANDROID__)

#include <pthread.h>
#include <sched.h>

// Android's C library pins by thread id only.
inline int pthread_setaffinity_np(pthread_t thread, size_t size, const cpu_set_t* set) {
  return sched_setaffinity(pthread_gettid_np(thread), size, set);
}

#endif
