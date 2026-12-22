#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace vc::media {

// Runs jobs 0..count-1 on up to `workers` threads, in order of index. make_job() runs once per thread and returns the
// function that does one job, so a file handle or scratch memory can live in it. The first exception stops the
// remaining jobs and is rethrown to the caller.
template <class MakeJob>
void parallel_load(size_t count, size_t workers, const MakeJob& make_job) {
  std::atomic<size_t> next{0};
  std::exception_ptr error;
  std::mutex error_mutex;
  const auto run = [&] {
    try {
      auto job = make_job();
      for (size_t index; (index = next++) < count;) job(index);
    } catch (...) {
      next = count;
      std::lock_guard lock(error_mutex);
      if (!error) error = std::current_exception();
    }
  };
  workers = std::min({workers, count, size_t(std::max(1u, std::thread::hardware_concurrency()))});
  std::vector<std::thread> threads;
  try {
    for (size_t i = 1; i < workers; ++i) threads.emplace_back(run);
  } catch (const std::system_error&) {  // no more threads: the ones that started do the work
  }
  run();
  for (auto& thread : threads) thread.join();
  if (error) std::rethrow_exception(error);
}

}  // namespace vc::media
