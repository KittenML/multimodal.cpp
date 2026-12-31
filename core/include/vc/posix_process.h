#pragma once

#include <fcntl.h>
#if !defined(__ANDROID__) || __ANDROID_API__ >= 28
#include <spawn.h>
#endif
#include <sys/socket.h>
#include <unistd.h>

namespace vc {

inline int pipe_cloexec(int fds[2]) {
#if defined(__APPLE__)
  if (pipe(fds) != 0) return -1;
  if (fcntl(fds[0], F_SETFD, FD_CLOEXEC) != -1 && fcntl(fds[1], F_SETFD, FD_CLOEXEC) != -1) return 0;
  close(fds[0]);
  close(fds[1]);
  return -1;
#else
  return pipe2(fds, O_CLOEXEC);
#endif
}

inline int socketpair_cloexec(int fds[2]) {
#if defined(__APPLE__)
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) return -1;
  if (fcntl(fds[0], F_SETFD, FD_CLOEXEC) != -1 && fcntl(fds[1], F_SETFD, FD_CLOEXEC) != -1) return 0;
  close(fds[0]);
  close(fds[1]);
  return -1;
#else
  return socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds);
#endif
}

#if !defined(__ANDROID__) || __ANDROID_API__ >= 28
inline int spawn_with_pipes(pid_t* pid, const char* program, const posix_spawn_file_actions_t* actions,
                            char* const argv[], char* const envp[], bool search_path = false) {
  const auto spawn = search_path ? posix_spawnp : posix_spawn;
#if defined(__APPLE__)
  posix_spawnattr_t attributes;
  int rc = posix_spawnattr_init(&attributes);
  if (rc != 0) return rc;
  // Keep unrelated descriptors closed while another thread is marking its pipe FD_CLOEXEC.
  rc = posix_spawnattr_setflags(&attributes, POSIX_SPAWN_CLOEXEC_DEFAULT);
  if (rc == 0) rc = spawn(pid, program, actions, &attributes, argv, envp);
  posix_spawnattr_destroy(&attributes);
  return rc;
#else
  return spawn(pid, program, actions, nullptr, argv, envp);
#endif
}
#endif

}  // namespace vc
