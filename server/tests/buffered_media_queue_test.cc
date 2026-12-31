// Check that the media queue prepares the next request while one runs, starts it only after that, and cancels a preparation.
#include "buffered_media_queue.h"

#include <array>
#include <chrono>
#include <cstdio>
#include <future>

using namespace std::chrono_literals;

struct Result final : vc::Sink {
  std::promise<int> status;
  void on_headers(const vc::json&) override {}
  void on_audio(std::string&&, bool, int64_t) override {}
  void on_event(const vc::json&) override {}
  void on_done(int code, vc::json) override { status.set_value(code); }
};

int main() {
  const auto fail = [](const char* what) { return std::printf("FAIL: %s\n", what), 1; };
  std::promise<void> go;
  const auto release = go.get_future().share();
  std::atomic<bool> prepared{false}, ordered{false}, gave_up{false}, unneeded{false};
  std::promise<void> preparing, waiting;
  const auto sinks = std::array{std::make_shared<Result>(), std::make_shared<Result>(), std::make_shared<Result>()};
  std::array<uint64_t, 3> ids{};
  vc::BufferedMediaQueue queue([] {});
  // Nothing runs before the first request, so its own preparation is left out.
  queue.submit(0, sinks[0], [&] { return release.wait(), vc::json(); }, &ids[0], [&](const std::atomic<bool>&) { unneeded = true; });
  queue.submit(0, sinks[1], [&] { ordered = prepared.load(); waiting.get_future().wait(); return vc::json(); }, &ids[1],
               [&](const std::atomic<bool>&) { preparing.set_value(); std::this_thread::sleep_for(50ms); prepared = true; });
  queue.submit(0, sinks[2], [] { return vc::json(); }, &ids[2], [&](const std::atomic<bool>& cancelled) {
    waiting.set_value();
    while (!cancelled) std::this_thread::sleep_for(1ms);
    gave_up = true;
  });
  queue.start(true);
  if (preparing.get_future().wait_for(10s) != std::future_status::ready) {
    queue.cancel(ids[1], 0);
    go.set_value();
    return fail("the second request is prepared while the first runs");
  }
  go.set_value();
  if (sinks[0]->status.get_future().get() != MM_OK || sinks[1]->status.get_future().get() != MM_OK || !ordered)
    return fail("a request starts after its preparation");
  if (unneeded) return fail("the first request has nothing to wait for");
  queue.cancel(ids[2], 0);
  if (sinks[2]->status.get_future().get() != MM_ERR_CANCELLED || !gave_up) return fail("cancel reaches the preparation");
  // A running request sees its cancellation, by a cancel and by a shutdown.
  for (const bool shutdown : {false, true}) {
    const auto running = std::make_shared<Result>();
    std::promise<void> started;
    uint64_t id = 0;
    queue.submit(0, running, [&] {
      started.set_value();
      while (!queue.cancelled()) std::this_thread::sleep_for(1ms);
      return vc::json();
    }, &id);
    started.get_future().wait();
    shutdown ? queue.stop() : queue.cancel(id, 0);
    if (running->status.get_future().get() != MM_ERR_CANCELLED) return fail("a running request sees its cancellation");
  }
  std::puts("buffered media queue ok");
}
