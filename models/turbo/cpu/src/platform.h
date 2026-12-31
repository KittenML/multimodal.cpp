// Thread placement and huge-page hints for the turbo CPU teams: Linux/Android pin each team thread to its CPU and
// ask for transparent huge pages; macOS has neither API, so team threads ask for the fast cores through QoS instead.
#pragma once

#include <sys/mman.h>

#include <cstddef>
#if defined(__linux__)
#include <sched.h>
#elif defined(__APPLE__)
#include <pthread.h>
#include <pthread/qos.h>
#endif

inline bool mm_pin_teams = true;  // cleared under a CPU quota: the system places the threads

inline void mm_pin_thread(int cpu) {
#if defined(__linux__)
  if (cpu >= 0 && mm_pin_teams) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
  }
#elif defined(__APPLE__)
  (void)cpu;
  // Spin-barrier teams split work evenly, so one thread parked on an E-core stalls the whole team.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#else
  (void)cpu;
#endif
}

inline void mm_advise_huge(void* p, size_t bytes, bool huge) {
#if defined(MADV_HUGEPAGE)
  madvise(p, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
  (void)p, (void)bytes, (void)huge;
#endif
}
